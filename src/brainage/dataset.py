"""PyTorch Dataset, balanced sampler and age scaling (W04: "Dataset -> DataLoader").

* ``BrainAgeDataset`` reads the cached, preprocessed volumes and returns image,
  age and sex. Augmentation is passed in for training only.
* ``balanced_sampler`` draws every age group x sex cell equally often, so the
  70+ group and the minority sex of each age group are not under-represented
  (the regression version of class weights, W03).
* ``AgeScaler`` standardises the age target with the mean/SD of the training
  fold only (W05: statistics only from the training data, otherwise leakage).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from monai.data import DataLoader  # seeds the random transforms separately in every worker
from torch.utils.data import Dataset, WeightedRandomSampler

SEX_TO_LABEL = {"male": 0.0, "female": 1.0}  # positive class of the sex head = female


def load_subjects(csv_path: Path | str) -> pd.DataFrame:
    """Read data/subjects.csv (written by scripts/prepare_data.py)."""
    return pd.read_csv(csv_path)


def fold_frames(subjects: pd.DataFrame, fold: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Training and validation subjects for one cross-validation fold.

    The test set is never part of either.
    """
    dev = subjects[subjects["split"] != "test"]
    val = dev[dev["split"] == f"fold{fold}"]
    train = dev[dev["split"] != f"fold{fold}"]
    return train.reset_index(drop=True), val.reset_index(drop=True)


@dataclass
class AgeScaler:
    """z-score for the age target, fitted on the training fold only."""

    mean: float
    std: float

    @classmethod
    def fit(cls, ages) -> "AgeScaler":
        ages = np.asarray(ages, dtype=np.float64)
        return cls(mean=float(ages.mean()), std=float(ages.std()))

    def transform(self, ages):
        return (ages - self.mean) / self.std

    def inverse(self, scaled):
        return scaled * self.std + self.mean


class BrainAgeDataset(Dataset):
    """One item = {"image": (1, 96, 120, 88) float32, "age": years, "sex": 0/1, "ixi_id"}."""

    def __init__(self, subjects: pd.DataFrame, cache_dir: Path | str, transform: Callable | None = None) -> None:
        self.subjects = subjects.reset_index(drop=True)
        self.cache_dir = Path(cache_dir)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.subjects)

    def __getitem__(self, index: int) -> dict:
        row = self.subjects.iloc[index]
        volume = np.load(self.cache_dir / row["cache"]).astype(np.float32)
        image = torch.from_numpy(volume)[None]  # add channel axis
        if self.transform is not None:
            image = self.transform(image)
        return {
            "image": image,
            "age": torch.tensor(row["age"], dtype=torch.float32),
            "sex": torch.tensor(SEX_TO_LABEL[row["sex"]], dtype=torch.float32),
            "ixi_id": int(row["ixi_id"]),
        }


def balanced_weights(subjects: pd.DataFrame, columns=("age_group", "sex")) -> np.ndarray:
    """Weight 1 / (size of the subject's cell): every cell gets the same total weight."""
    cell = subjects[list(columns)].astype(str).agg("|".join, axis=1)
    return (1.0 / cell.map(cell.value_counts())).to_numpy()


def balanced_sampler(subjects: pd.DataFrame, seed: int = 42, columns=("age_group", "sex")) -> WeightedRandomSampler:
    """Sampler that draws every age group x sex cell equally often, with replacement.

    One epoch still has len(subjects) draws; small cells are drawn several times
    (with fresh augmentation each time), large cells less than once on average.
    """
    generator = torch.Generator().manual_seed(seed)
    weights = torch.as_tensor(balanced_weights(subjects, columns), dtype=torch.double)
    return WeightedRandomSampler(weights, num_samples=len(subjects), replacement=True, generator=generator)


def make_loaders(
    subjects: pd.DataFrame,
    fold: int,
    cache_dir: Path | str,
    train_transform: Callable | None,
    batch_size: int = 8,
    num_workers: int = 0,
    balanced: bool = True,
    seed: int = 42,
    limit: int | None = None,
) -> tuple[DataLoader, DataLoader, AgeScaler]:
    """Training and validation DataLoaders for one fold, plus the fold's age scaler.

    ``limit`` keeps only the first N training and N // 2 validation subjects (smoke tests).
    """
    train_df, val_df = fold_frames(subjects, fold)
    if limit:
        train_df, val_df = train_df.head(limit), val_df.head(max(limit // 2, 2))
    scaler = AgeScaler.fit(train_df["age"])
    train_ds = BrainAgeDataset(train_df, cache_dir, train_transform)
    val_ds = BrainAgeDataset(val_df, cache_dir, transform=None)  # no augmentation on validation
    sampler = balanced_sampler(train_df, seed) if balanced else None
    generator = torch.Generator().manual_seed(seed)
    persistent = num_workers > 0
    train_loader = DataLoader(
        train_ds, batch_size=batch_size, sampler=sampler, shuffle=sampler is None,
        num_workers=num_workers, generator=generator, drop_last=True,
        pin_memory=torch.cuda.is_available(), persistent_workers=persistent,
    )
    val_loader = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers,
        pin_memory=torch.cuda.is_available(), persistent_workers=persistent,
    )
    return train_loader, val_loader, scaler


def make_eval_loader(subjects: pd.DataFrame, cache_dir: Path | str, batch_size: int = 8, num_workers: int = 0) -> DataLoader:
    """Loader without augmentation, in fixed order (validation, test, predictions)."""
    return DataLoader(
        BrainAgeDataset(subjects, cache_dir, transform=None), batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=torch.cuda.is_available(),
    )
