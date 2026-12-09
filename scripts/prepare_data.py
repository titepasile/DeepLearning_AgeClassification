"""Build everything training needs from the raw scans and the clean label table.

1. data/subjects.csv   one row per usable subject with age, sex, site, age group
                       and its split ("test" or "fold0".."fold4"). Fixed seed, so
                       every teammate gets the identical split.
2. data/cache/template.npy   average head of 45 training subjects (15 per site),
                       the common space every scan is rigidly registered to.
3. data/cache/*.npy    preprocessed volumes (96 x 120 x 88, float16, ~2 MB each),
                       see src/brainage/preprocess.py.

Usage (from the repo root):

    python scripts/prepare_data.py              # split + cache, skips cached scans
    python scripts/prepare_data.py --overwrite  # rebuild the whole cache
    python scripts/prepare_data.py --workers 2

Run data/dataset/clean.py first if the raw label table changed.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from brainage.data import build_subject_table  # noqa: E402
from brainage.preprocess import build_template, preprocess_file  # noqa: E402
from brainage.split import make_splits, split_summary  # noqa: E402

TEMPLATE_SUBJECTS_PER_SITE = 15
SEED = 42

_template = None  # set in each worker process


def _init_worker(template_path: str) -> None:
    global _template
    _template = np.load(template_path)


def cache_one(job: tuple[str, str]) -> str:
    scan_path, cache_path = job
    volume = preprocess_file(scan_path, _template)
    np.save(cache_path, volume.astype(np.float16))
    return cache_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Create data/subjects.csv and the preprocessed cache.")
    parser.add_argument("--data-root", type=Path, default=Path(os.environ.get("BRAINAGE_DATA_ROOT", REPO_ROOT / "data")))
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    parser.add_argument("--overwrite", action="store_true", help="rebuild cached volumes that already exist")
    args = parser.parse_args()

    data_root = args.data_root
    img_dir = data_root / "img" / "IXI-T1"
    cache_dir = data_root / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    subjects, report = build_subject_table(data_root / "dataset_clean.xlsx", img_dir)
    subjects = make_splits(subjects)
    subjects["scan"] = subjects["path"].map(lambda p: Path(p).name)
    subjects["cache"] = subjects["ixi_id"].map(lambda i: f"IXI{i:03d}.npy")

    csv_path = data_root / "subjects.csv"
    columns = ["ixi_id", "site", "age", "sex", "age_group", "split", "strata", "scan", "cache"]
    subjects[columns].to_csv(csv_path, index=False, float_format="%.4f")
    print(f"{report.n_subjects} usable subjects -> {csv_path}")
    print(split_summary(subjects).round(1).to_string())

    template_path = cache_dir / "template.npy"
    if args.overwrite or not template_path.exists():
        # Template from training subjects only (never the test set), same number per site.
        dev = subjects[subjects["split"] != "test"]
        chosen = dev.groupby("site", observed=True).sample(n=TEMPLATE_SUBJECTS_PER_SITE, random_state=SEED)
        print(f"\nBuilding template from {len(chosen)} training subjects ...")
        start = time.time()
        np.save(template_path, build_template(list(chosen["path"])))
        print(f"  saved {template_path} ({time.time() - start:.0f} s)")

    jobs = [
        (str(row.path), str(cache_dir / row.cache))
        for row in subjects.itertuples()
        if args.overwrite or not (cache_dir / row.cache).exists()
    ]
    print(f"\nPreprocessing {len(jobs)} scans with {args.workers} workers -> {cache_dir}")
    start = time.time()
    with ProcessPoolExecutor(max_workers=args.workers, initializer=_init_worker, initargs=(str(template_path),)) as pool:
        for done, _ in enumerate(pool.map(cache_one, jobs, chunksize=4), start=1):
            if done % 50 == 0 or done == len(jobs):
                print(f"  {done}/{len(jobs)}  ({time.time() - start:.0f} s)")
    print("Done.")


if __name__ == "__main__":
    main()
