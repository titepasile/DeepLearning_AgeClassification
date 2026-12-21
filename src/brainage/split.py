"""Stratified train/validation/test split.

* 20 % of the subjects form a fixed test set, opened only once at the end.
* The rest is divided into 5 cross-validation folds.
* Stratified by age group x sex x site, so every split has the same age, sex and
  scanner mix (W03: "Stratifizieren", rubric: "Untergruppen berücksichtigen").

Some age x sex x site cells are too small to be spread over the splits (IOP has
no men aged 50-59 and only 1 man aged 70+). Such cells fall back to the coarser
key age group x sex, and if that is still too small, to the age group alone.
IXI has one scan per person, so a subject-level split is automatically a
person-level split (no person in two splits).
"""

from __future__ import annotations

import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split

TEST_FRACTION = 0.2
N_FOLDS = 5
SEED = 42
STRATA_LEVELS = (["age_group", "sex", "site"], ["age_group", "sex"], ["age_group"])


def strata_key(subjects: pd.DataFrame, min_count: int) -> pd.Series:
    """One label per subject; cells with fewer than ``min_count`` subjects use a coarser key."""
    key = pd.Series(index=subjects.index, dtype="object")
    for columns in STRATA_LEVELS:
        candidate = subjects[columns].astype(str).agg("|".join, axis=1)
        counts = candidate.map(candidate.value_counts())
        fill = key.isna() & (counts >= min_count)
        key[fill] = candidate[fill]
    # whatever is still unassigned (tiny age group) gets the coarsest key
    coarsest = subjects[STRATA_LEVELS[-1]].astype(str).agg("|".join, axis=1)
    return key.fillna(coarsest)


def make_splits(
    subjects: pd.DataFrame,
    test_fraction: float = TEST_FRACTION,
    n_folds: int = N_FOLDS,
    seed: int = SEED,
) -> pd.DataFrame:
    """Return ``subjects`` with a ``split`` column: "test" or "fold0" ... "fold{n-1}".

    Each fold is the validation set once; the other folds are the training set.
    """
    out = subjects.copy()

    # A cell needs enough subjects to appear in the test set and in every fold.
    min_count = n_folds + int(round(n_folds * test_fraction / (1 - test_fraction))) + 1
    out["strata"] = strata_key(out, min_count)

    dev_idx, test_idx = train_test_split(
        out.index, test_size=test_fraction, stratify=out["strata"], random_state=seed
    )
    out.loc[test_idx, "split"] = "test"

    dev = out.loc[dev_idx]
    folds = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    for fold, (_, val_pos) in enumerate(folds.split(dev.index, dev["strata"])):
        out.loc[dev.index[val_pos], "split"] = f"fold{fold}"
    return out


def split_summary(subjects: pd.DataFrame) -> pd.DataFrame:
    """Counts and mean age per split, to check that the stratification worked."""
    summary = subjects.groupby("split").agg(
        subjects=("ixi_id", "size"),
        age_mean=("age", "mean"),
        pct_female=("sex", lambda s: 100 * (s == "female").mean()),
    )
    for column in ("age_group", "site"):
        # astype(str): joining categorical column labels fails in older pandas (e.g. on Colab)
        summary = summary.join(pd.crosstab(subjects["split"], subjects[column].astype(str)))
    return summary
