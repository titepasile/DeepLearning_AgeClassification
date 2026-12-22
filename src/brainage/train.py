"""Training loop for one cross-validation fold.

Per epoch: train with augmentation and the balanced sampler, validate without
augmentation, log, save checkpoints. What the lecture asks for (W03/W04):

* the five lines of a training step (zero_grad, forward, loss, backward, step);
* ``model.train()`` / ``model.eval()`` switched correctly;
* early stopping on the validation metric, best checkpoint kept;
* fixed seeds; device-independent code (``torch.accelerator``);
* mixed precision and gradient accumulation for 3D volumes on small GPUs.

Everything a run produces lands in ``runs/<name>/fold<k>/``:

    config.json            all settings of the run
    history.csv            one row per epoch: losses, metrics, learning rate, time
    best.pt                weights of the epoch with the lowest validation balanced MAE
    last.pt                full state after the last epoch (resume after a Colab disconnect)
    val_predictions.csv    predictions of best.pt for the validation fold (out-of-fold)
"""

from __future__ import annotations

import json
import math
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from monai.utils import set_determinism

from brainage.augment import train_transforms
from brainage.dataset import AgeScaler, make_loaders
from brainage.losses import AgeSexLoss
from brainage.metrics import summary
from brainage.models import SFCNAgeSex, resnet18_age_sex


@dataclass
class TrainConfig:
    name: str = "resnet18_medicalnet"
    model: str = "resnet18"  # "resnet18" (grading point 6) or "sfcn" (grading point 7)
    pretrained: bool = True  # MedicalNet weights; only for resnet18
    channels: tuple[int, ...] = (32, 64, 128, 256, 256)  # own model only: one entry per block (width and depth)
    fold: int = 0
    epochs: int = 100
    batch_size: int = 8
    grad_accum: int = 1  # effective batch = batch_size * grad_accum
    lr: float = 1e-3  # heads, or the whole network when it is trained from scratch
    backbone_lr: float = 1e-4  # pretrained backbone (W06: smaller rate for pretrained layers)
    weight_decay: float = 1e-4
    warmup_epochs: int = 5
    sex_weight: float = 0.5
    dropout: float = 0.3
    aug_strength: float = 1.0
    gpu_augment: bool = True  # augment on the GPU (much faster than Colab's 2 CPU cores)
    balanced: bool = True
    patience: int = 25  # early stopping: epochs without improvement
    min_epochs: int = 30  # never stop before this epoch
    seed: int = 42
    amp: bool = True  # mixed precision on CUDA
    num_workers: int = 2
    max_minutes: float | None = None  # stop cleanly before a Colab session ends; resume later
    limit: int | None = None  # smoke tests only: use the first N training subjects

    @property
    def run_dir_name(self) -> str:
        return f"{self.name}/fold{self.fold}"


def build_model(cfg: TrainConfig) -> torch.nn.Module:
    if cfg.model == "resnet18":
        return resnet18_age_sex(pretrained=cfg.pretrained, dropout=cfg.dropout)
    if cfg.model == "sfcn":
        return SFCNAgeSex(channels=tuple(cfg.channels), dropout=cfg.dropout)
    raise ValueError(f"Unknown model {cfg.model!r}")


def build_optimizer(model: torch.nn.Module, cfg: TrainConfig) -> torch.optim.Optimizer:
    """AdamW; a pretrained backbone gets the smaller learning rate."""
    if cfg.model == "resnet18" and cfg.pretrained:
        groups = [
            {"params": model.backbone.parameters(), "lr": cfg.backbone_lr},
            {"params": model.heads.parameters(), "lr": cfg.lr},
        ]
    else:
        groups = [{"params": model.parameters(), "lr": cfg.lr}]
    return torch.optim.AdamW(groups, weight_decay=cfg.weight_decay)


def warmup_cosine(cfg: TrainConfig):
    """Linear warm-up, then cosine decay to 1 % of the start rate (factor per epoch)."""

    def factor(epoch: int) -> float:
        if epoch < cfg.warmup_epochs:
            return (epoch + 1) / cfg.warmup_epochs
        progress = (epoch - cfg.warmup_epochs) / max(1, cfg.epochs - cfg.warmup_epochs)
        return 0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * min(progress, 1.0)))

    return factor


def default_device() -> torch.device:
    if torch.accelerator.is_available():
        return torch.accelerator.current_accelerator()
    return torch.device("cpu")


@torch.no_grad()
def predict(model: torch.nn.Module, loader, scaler: AgeScaler, device: torch.device, amp: bool = False) -> pd.DataFrame:
    """Age in years and probability of 'female' for every subject in ``loader``."""
    model.eval()
    rows = []
    for batch in loader:
        with torch.autocast(device_type=device.type, enabled=amp and device.type == "cuda"):
            age_out, sex_logit = model(batch["image"].to(device, non_blocking=True))
        ages = scaler.inverse(age_out.float().cpu().numpy())
        probs = torch.sigmoid(sex_logit.float()).cpu().numpy()
        ids = batch["ixi_id"].tolist() if torch.is_tensor(batch["ixi_id"]) else list(batch["ixi_id"])
        rows += [{"ixi_id": int(i), "age_pred": float(a), "sex_prob": float(p)} for i, a, p in zip(ids, ages, probs)]
    return pd.DataFrame(rows)


def _rng_state() -> dict:
    state = {"python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state()}
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    return state


def _set_rng_state(state: dict) -> None:
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if "cuda" in state and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["cuda"])


def train_fold(
    cfg: TrainConfig,
    subjects: pd.DataFrame,
    cache_dir: Path | str,
    runs_dir: Path | str,
    resume: bool = True,
    device: torch.device | None = None,
    verbose: bool = True,
) -> pd.DataFrame:
    """Train one fold; returns the epoch history. Resumes from last.pt if present."""
    device = device or default_device()
    out = Path(runs_dir) / cfg.run_dir_name
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(asdict(cfg), indent=2))

    set_determinism(seed=cfg.seed)
    torch.backends.cudnn.benchmark = True  # fixed input size: let cuDNN pick the fastest kernels

    # Augmentation on the GPU when there is one: on Colab's 2 CPU cores, augmenting a
    # 1-million-voxel volume per sample made one epoch take minutes.
    augment_on_gpu = cfg.gpu_augment and device.type == "cuda"
    augment = train_transforms(cfg.aug_strength)
    augment.set_random_state(seed=cfg.seed)
    train_loader, val_loader, scaler = make_loaders(
        subjects, cfg.fold, cache_dir, None if augment_on_gpu else augment, batch_size=cfg.batch_size,
        num_workers=cfg.num_workers, balanced=cfg.balanced, seed=cfg.seed, limit=cfg.limit,
    )
    val_subjects = val_loader.dataset.subjects

    model = build_model(cfg).to(device)
    optimizer = build_optimizer(model, cfg)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, warmup_cosine(cfg))
    use_amp = cfg.amp and device.type == "cuda"
    grad_scaler = torch.amp.GradScaler(device.type, enabled=use_amp)
    loss_fn = AgeSexLoss(sex_weight=cfg.sex_weight)

    start_epoch, best, history = 0, math.inf, []
    last_path = out / "last.pt"
    if resume and last_path.exists():
        # map to CPU: RNG states must stay CPU tensors; model and optimizer move themselves to the GPU
        state = torch.load(last_path, map_location="cpu", weights_only=False)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        grad_scaler.load_state_dict(state["grad_scaler"])
        _set_rng_state(state["rng"])
        train_loader.generator.set_state(state["loader_generator"])
        if train_loader.sampler is not None and hasattr(train_loader.sampler, "generator"):
            train_loader.sampler.generator.set_state(state["sampler_generator"])
        start_epoch, best, history = state["epoch"] + 1, state["best"], state["history"]
        if verbose:
            print(f"Resuming {cfg.run_dir_name} at epoch {start_epoch} (best balanced MAE so far {best:.2f} y)")

    t_start = time.time()
    for epoch in range(start_epoch, cfg.epochs):
        t_epoch = time.time()

        # ---- training ------------------------------------------------------------
        model.train()
        sums = {"total": 0.0, "age": 0.0, "sex": 0.0}
        n_steps = 0
        optimizer.zero_grad(set_to_none=True)
        for step, batch in enumerate(train_loader):
            image = batch["image"].to(device, non_blocking=True)
            if augment_on_gpu:
                with torch.no_grad():
                    image = torch.stack([augment(img) for img in image])
                if hasattr(image, "as_tensor"):  # MONAI MetaTensor -> plain tensor
                    image = image.as_tensor()
            age_t = scaler.transform(batch["age"]).to(device)
            sex_t = batch["sex"].to(device)
            with torch.autocast(device_type=device.type, enabled=use_amp):
                age_pred, sex_logit = model(image)
            parts = loss_fn(age_pred.float(), sex_logit.float(), age_t, sex_t)
            grad_scaler.scale(parts["total"] / cfg.grad_accum).backward()
            if (step + 1) % cfg.grad_accum == 0:
                grad_scaler.step(optimizer)
                grad_scaler.update()
                optimizer.zero_grad(set_to_none=True)
            for k in sums:
                sums[k] += parts[k].item()
            n_steps += 1
        scheduler.step()

        # ---- validation (no augmentation, eval mode) -----------------------------
        preds = predict(model, val_loader, scaler, device, amp=use_amp)
        val = val_subjects[["ixi_id", "age", "sex", "site", "age_group"]].merge(preds, on="ixi_id")
        metrics = summary(val)
        with torch.no_grad():
            val_age_loss = np.abs(scaler.transform(val["age_pred"]) - scaler.transform(val["age"])).mean()

        record = {
            "epoch": epoch,
            "train loss": sums["total"] / max(n_steps, 1),
            "train age loss": sums["age"] / max(n_steps, 1),
            "train sex loss": sums["sex"] / max(n_steps, 1),
            "val age loss": float(val_age_loss),
            **{f"val {k}": float(v) for k, v in metrics.items()},
            "lr": optimizer.param_groups[-1]["lr"],
            "seconds": time.time() - t_epoch,
        }
        improved = record["val balanced MAE"] < best
        if improved:
            best = record["val balanced MAE"]
            torch.save({"model": model.state_dict(), "epoch": epoch, "config": asdict(cfg),
                        "age_scaler": asdict(scaler)}, out / "best.pt")
            val.to_csv(out / "val_predictions.csv", index=False)
        record["best"] = improved
        history.append(record)
        pd.DataFrame(history).to_csv(out / "history.csv", index=False)

        torch.save(
            {
                "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(), "grad_scaler": grad_scaler.state_dict(),
                "rng": _rng_state(), "loader_generator": train_loader.generator.get_state(),
                "sampler_generator": train_loader.sampler.generator.get_state()
                if train_loader.sampler is not None and hasattr(train_loader.sampler, "generator") else None,
                "epoch": epoch, "best": best, "history": history,
            },
            last_path,
        )

        if verbose:
            print(
                f"[{cfg.run_dir_name}] epoch {epoch:3d}  train {record['train loss']:.3f}  "
                f"val bal. MAE {record['val balanced MAE']:5.2f} y  MAE {record['val MAE']:5.2f} y  "
                f"sex bal. acc {record['val sex balanced accuracy']:.2f}  "
                f"{record['seconds']:.0f}s{'  *' if improved else ''}"
            )

        # ---- early stopping and time budget --------------------------------------
        best_epoch = max(r["epoch"] for r in history if r["best"])
        if epoch + 1 >= cfg.min_epochs and epoch - best_epoch >= cfg.patience:
            if verbose:
                print(f"Early stopping: no improvement since epoch {best_epoch}")
            break
        if cfg.max_minutes and (time.time() - t_start) / 60 > cfg.max_minutes:
            if verbose:
                print(f"Time budget of {cfg.max_minutes} min reached; resume later from {last_path}")
            break

    return pd.DataFrame(history)


def is_finished(cfg: TrainConfig, runs_dir: Path | str) -> bool:
    """True if this fold reached its last epoch or stopped early (resume is not needed)."""
    hist = Path(runs_dir) / cfg.run_dir_name / "history.csv"
    if not hist.exists():
        return False
    h = pd.read_csv(hist)
    if len(h) == 0:
        return False
    last, best_epoch = int(h["epoch"].iloc[-1]), int(h.loc[h["best"], "epoch"].max())
    return last + 1 >= cfg.epochs or (last + 1 >= cfg.min_epochs and last - best_epoch >= cfg.patience)
