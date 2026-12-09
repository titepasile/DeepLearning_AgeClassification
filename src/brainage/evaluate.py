"""Evaluation after training (grading points 8 and 10).

* ``out_of_fold`` - the validation predictions of all five folds together: every
  development subject predicted exactly once by a model that never saw it. This is
  the honest basis for comparing models and settings.
* ``fit_bias_correction`` - brain-age models pull predictions toward the mean age
  (old subjects too young, young ones too old). A linear correction fitted on the
  out-of-fold predictions only (never on the test set) removes this systematic part:
  predicted = a * true + b  ->  corrected = (predicted - b) / a.
* ``predict_test`` - ensemble of the five fold models on the test set: age averaged,
  sex probabilities averaged. Run this ONCE, at the very end (W03: "Testset genau
  einmal am Schluss").
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from brainage.dataset import AgeScaler, make_eval_loader
from brainage.metrics import report, summary
from brainage.train import TrainConfig, build_model, default_device, predict

N_FOLDS = 5


def out_of_fold(run_dir: Path | str) -> pd.DataFrame:
    """Validation predictions of all folds of one run (``runs/<name>``)."""
    frames = []
    for fold in range(N_FOLDS):
        path = Path(run_dir) / f"fold{fold}" / "val_predictions.csv"
        if path.exists():
            frames.append(pd.read_csv(path).assign(fold=fold))
    if not frames:
        raise FileNotFoundError(f"No val_predictions.csv under {run_dir}")
    return pd.concat(frames, ignore_index=True)


def compare_runs(runs_dir: Path | str, names) -> pd.DataFrame:
    """One row per run: out-of-fold metrics (and how many folds are done)."""
    rows = {}
    for name in names:
        oof = out_of_fold(Path(runs_dir) / name)
        rows[name] = summary(oof).to_dict() | {"folds": oof["fold"].nunique(), "n": len(oof)}
    return pd.DataFrame(rows).T


@dataclass
class BiasCorrection:
    slope: float
    intercept: float

    def apply(self, age_pred):
        return (np.asarray(age_pred) - self.intercept) / self.slope


MIN_SLOPE = 0.3  # below this the model has hardly learned age; dividing by the slope would explode


def fit_bias_correction(oof: pd.DataFrame) -> BiasCorrection:
    """Fit predicted = slope * true + intercept on out-of-fold predictions.

    Returns the identity (slope 1, intercept 0) if the slope is too small to be useful.
    """
    slope, intercept = np.polyfit(oof["age"], oof["age_pred"], 1)
    if slope < MIN_SLOPE:
        print(f"Bias correction skipped: slope {slope:.2f} < {MIN_SLOPE} (model has not learned age yet)")
        return BiasCorrection(1.0, 0.0)
    return BiasCorrection(float(slope), float(intercept))


def load_fold_model(run_dir: Path | str, fold: int, device: torch.device):
    state = torch.load(Path(run_dir) / f"fold{fold}" / "best.pt", map_location=device, weights_only=False)
    cfg = TrainConfig(**{**state["config"], "pretrained": False})  # weights come from the checkpoint
    model = build_model(cfg).to(device)
    model.load_state_dict(state["model"])
    return model, AgeScaler(**state["age_scaler"])


def predict_test(
    run_dir: Path | str, subjects: pd.DataFrame, cache_dir: Path | str, device: torch.device | None = None,
    batch_size: int = 8,
) -> pd.DataFrame:
    """Ensemble prediction of the five fold models on the test set."""
    device = device or default_device()
    test = subjects[subjects["split"] == "test"].reset_index(drop=True)
    loader = make_eval_loader(test, cache_dir, batch_size=batch_size)
    per_fold = []
    for fold in range(N_FOLDS):
        model, scaler = load_fold_model(run_dir, fold, device)
        per_fold.append(predict(model, loader, scaler, device).set_index("ixi_id"))
    ensemble = pd.concat(per_fold).groupby(level=0).mean().reset_index()
    return test[["ixi_id", "age", "sex", "site", "age_group"]].merge(ensemble, on="ixi_id")


def final_report(run_dir: Path | str, subjects: pd.DataFrame, cache_dir: Path | str, device=None) -> dict:
    """Test-set report with and without bias correction (fitted on out-of-fold data)."""
    oof = out_of_fold(run_dir)
    correction = fit_bias_correction(oof)
    test = predict_test(run_dir, subjects, cache_dir, device)
    corrected = test.assign(age_pred=correction.apply(test["age_pred"]))
    return {
        "correction": correction,
        "raw": report(test),
        "corrected": report(corrected),
        "predictions": test.assign(age_pred_corrected=corrected["age_pred"]),
    }
