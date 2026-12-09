"""Train one configuration on one or more cross-validation folds.

Examples (from the repo root):

    # smoke test on the CPU: 16 subjects, 2 epochs
    python scripts/train.py --name smoke --model resnet18 --no-pretrained --folds 0 --epochs 2 --limit 16 --batch-size 4

    # main run: pretrained ResNet-18, all five folds
    python scripts/train.py --name resnet18_medicalnet --model resnet18 --folds 0 1 2 3 4

    # own model, stop after 3 h and continue later with the same command
    python scripts/train.py --name sfcn --model sfcn --lr 3e-4 --dropout 0.5 --max-minutes 180

Networks trained from scratch (--no-pretrained, --model sfcn) should get --lr 3e-4: in
the pre-flight check (notebook 03) 1e-3 made the evaluation-mode results unstable.

A fold that is already finished is skipped; an interrupted fold resumes from last.pt.
Every option not given keeps the default of brainage.train.TrainConfig.
"""

from __future__ import annotations

import argparse
import os
import sys
from dataclasses import fields
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from brainage.dataset import load_subjects  # noqa: E402
from brainage.train import TrainConfig, is_finished, train_fold  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Train brain-age models on cross-validation folds.")
    parser.add_argument("--data-root", type=Path, default=Path(os.environ.get("BRAINAGE_DATA_ROOT", REPO_ROOT / "data")))
    parser.add_argument("--runs-dir", type=Path, default=Path(os.environ.get("BRAINAGE_RUNS_DIR", REPO_ROOT / "runs")))
    parser.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--no-resume", action="store_true", help="start from scratch even if last.pt exists")
    parser.add_argument("--no-pretrained", action="store_true", help="ResNet-18 from random weights")
    for f in fields(TrainConfig):
        if f.name in ("fold", "pretrained"):
            continue
        flag = "--" + f.name.replace("_", "-")
        if f.type in ("bool", bool):
            parser.add_argument(flag, type=lambda s: s.lower() in ("1", "true", "yes"), default=None)
        else:
            caster = {"int": int, "float": float, "str": str}.get(str(f.type).split(" ")[0], None)
            if caster is None:  # optional numbers
                caster = float if "float" in str(f.type) else int
            parser.add_argument(flag, type=caster, default=None)
    args = parser.parse_args()

    overrides = {f.name: getattr(args, f.name) for f in fields(TrainConfig) if getattr(args, f.name, None) is not None}
    if args.no_pretrained:
        overrides["pretrained"] = False
    if overrides.get("model") == "sfcn":
        overrides["pretrained"] = False

    subjects = load_subjects(args.data_root / "subjects.csv")
    cache_dir = args.data_root / "cache"
    for fold in args.folds:
        cfg = TrainConfig(**{**overrides, "fold": fold})
        if not args.no_resume and is_finished(cfg, args.runs_dir):
            print(f"{cfg.run_dir_name}: already finished, skipped")
            continue
        train_fold(cfg, subjects, cache_dir, args.runs_dir, resume=not args.no_resume)


if __name__ == "__main__":
    main()
