"""Evaluation metrics (grading point 3), decided before any training.

Age (regression, W03):
* MAE in years - "on average off by X years"; the main number.
* Age-group-balanced MAE - mean of the six per-group MAEs, so 70+ counts as much
  as 60-69 (the regression counterpart of "accuracy is misleading for rare classes").
* RMSE (penalises large errors more), Pearson r.
* Mean error (predicted - true) per age group: shows the pull toward the mean age
  (old subjects predicted too young, young ones too old).

Sex (binary classification, W03), "female" is the positive class:
* Sensitivity = share of women recognised as women, specificity = share of men
  recognised as men. For our goal both mistakes are equally bad (no sex is more
  important), so we want both to be high and not just one of them.
* Balanced accuracy = mean of sensitivity and specificity. Unlike plain accuracy it
  does not look good just because one sex is more common (55 % women).
* Accuracy, and ROC-AUC, which does not depend on the 0.5 threshold.

Fairness / subgroups (W07, "inklusives Testen und Berichten"):
* Every metric is also reported per site, per sex and per age group.

Expected input: one row per subject with columns
age, age_pred, sex ("male"/"female"), sex_prob (probability of female),
site, age_group.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, roc_auc_score

from brainage.data import AGE_GROUPS


def age_metrics(df: pd.DataFrame) -> dict[str, float]:
    err = df["age_pred"] - df["age"]
    per_group = df.assign(abs_err=err.abs()).groupby("age_group", observed=True)["abs_err"].mean()
    return {
        "MAE": err.abs().mean(),
        "balanced MAE": per_group.reindex(AGE_GROUPS).mean(),
        "RMSE": np.sqrt((err**2).mean()),
        "r": np.corrcoef(df["age"], df["age_pred"])[0, 1] if df["age_pred"].std() > 0 else np.nan,
        "mean error": err.mean(),
    }


def sex_metrics(df: pd.DataFrame, threshold: float = 0.5) -> dict[str, float]:
    y_true = (df["sex"] == "female").astype(int)
    y_pred = (df["sex_prob"] >= threshold).astype(int)
    auc = roc_auc_score(y_true, df["sex_prob"]) if y_true.nunique() == 2 else np.nan
    women, men = y_true == 1, y_true == 0
    return {
        "accuracy": (y_true == y_pred).mean(),
        "balanced accuracy": balanced_accuracy_score(y_true, y_pred),
        "sensitivity": (y_pred[women] == 1).mean() if women.any() else np.nan,
        "specificity": (y_pred[men] == 0).mean() if men.any() else np.nan,
        "ROC-AUC": auc,
    }


def summary(df: pd.DataFrame) -> pd.Series:
    """All headline metrics in one row."""
    return pd.Series({**age_metrics(df), **{f"sex {k}": v for k, v in sex_metrics(df).items()}})


def by_group(df: pd.DataFrame, column: str) -> pd.DataFrame:
    """Headline metrics per value of ``column`` (site, sex or age_group)."""
    rows = {}
    for value, part in df.groupby(column, observed=True):
        age = age_metrics(part)
        sex = sex_metrics(part)
        rows[value] = {
            "n": len(part),
            "MAE": age["MAE"],
            "mean error": age["mean error"],
            "sex accuracy": sex["accuracy"],
        }
    return pd.DataFrame(rows).T


def report(df: pd.DataFrame) -> dict[str, pd.DataFrame | pd.Series]:
    """Everything the evaluation section shows: overall and per subgroup."""
    return {
        "overall": summary(df),
        "per age group": by_group(df, "age_group"),
        "per sex": by_group(df, "sex"),
        "per site": by_group(df, "site"),
    }
