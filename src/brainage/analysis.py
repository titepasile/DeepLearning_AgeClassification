"""Error analysis (grading point 10) and Grad-CAM (bonus, grading point 11).

Error analysis works on any table with one row per subject and the columns
age, age_pred, sex, sex_prob, site, age_group (out-of-fold or test predictions):

* ``with_errors``      adds signed and absolute error and the sex prediction
* ``worst_cases``      the largest age errors, to look at the scans themselves
* ``error_by``         mean signed error and MAE per group; a positive mean error in
                       the young groups and a negative one in the old groups is the
                       pull toward the mean age
* ``site_check``       mean signed error per site *within* each age group: if one
                       scanner is predicted systematically younger at the same true
                       age, the model uses the scanner as a shortcut
* ``sex_mistakes``     the subjects whose sex was predicted wrong
* ``head_volume`` and ``size_baseline``  how well does head size alone predict sex?
                       If size alone is almost as good as the CNN, the CNN probably
                       mostly uses size as well
* ``paired_comparison`` are two models really different, or is it chance? Both
                       models predicted the same subjects, so we compare their errors
                       subject by subject (Wilcoxon test and bootstrap)

Grad-CAM: which regions push the predicted age up (or the sex logit toward
"female")? Uses MONAI's ``GradCAM`` on the last convolutional block. We scale the
map to 0-1 ourselves (1 = most important): MONAI's default ``postprocessing``
maps the largest value to 0 and the smallest to 1, which flips the map.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from monai.visualize import GradCAM
from scipy.stats import wilcoxon
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from torch import nn

from brainage.data import AGE_GROUPS


def with_errors(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["error"] = out["age_pred"] - out["age"]
    out["abs_error"] = out["error"].abs()
    out["sex_pred"] = np.where(out["sex_prob"] >= 0.5, "female", "male")
    out["sex_correct"] = out["sex_pred"] == out["sex"]
    return out


def worst_cases(df: pd.DataFrame, n: int = 10) -> pd.DataFrame:
    cols = ["ixi_id", "site", "sex", "age", "age_pred", "error", "sex_prob"]
    return with_errors(df).nlargest(n, "abs_error")[cols]


def error_by(df: pd.DataFrame, column: str) -> pd.DataFrame:
    e = with_errors(df)
    return e.groupby(column, observed=True).agg(
        n=("error", "size"),
        mean_error=("error", "mean"),
        MAE=("abs_error", "mean"),
        sex_accuracy=("sex_correct", "mean"),
    )


def site_check(df: pd.DataFrame) -> pd.DataFrame:
    """Mean signed error (years) per age group and site; NaN where a cell is empty."""
    e = with_errors(df)
    return e.pivot_table(index="age_group", columns="site", values="error", aggfunc="mean", observed=True)


def sex_mistakes(df: pd.DataFrame) -> pd.DataFrame:
    """Subjects with the wrong predicted sex, most confident mistakes first."""
    e = with_errors(df)
    wrong = e[~e["sex_correct"]].copy()
    wrong["confidence"] = np.where(wrong["sex_pred"] == "female", wrong["sex_prob"], 1 - wrong["sex_prob"])
    cols = ["ixi_id", "site", "age", "sex", "sex_pred", "sex_prob", "confidence", "error"]
    return wrong.sort_values("confidence", ascending=False)[cols]


def head_volume(cache_dir: Path | str, cache_files, background: float) -> np.ndarray:
    """Head volume in litres: voxels inside the head mask (not background) x 8 mm^3.

    Rigid registration keeps the real size, so this is the real head size.
    """
    vols = []
    for f in cache_files:
        img = np.load(Path(cache_dir) / f)
        vols.append(float((img > background + 0.01).sum()) * 8 / 1e6)
    return np.array(vols)


def size_baseline(df: pd.DataFrame, volume_col: str = "head_volume") -> pd.Series:
    """Sex from head volume only: logistic regression, trained per fold like the CNN.

    ``df`` needs the columns fold, sex and ``volume_col`` (development subjects only).
    Returns out-of-fold metrics that can be put next to the CNN's.
    """
    prob = pd.Series(np.nan, index=df.index)
    for fold in sorted(df["fold"].unique()):
        train, val = df[df["fold"] != fold], df[df["fold"] == fold]
        clf = LogisticRegression().fit(train[[volume_col]], train["sex"] == "female")
        prob[val.index] = clf.predict_proba(val[[volume_col]])[:, 1]
    y = (df["sex"] == "female").astype(int)
    pred = (prob >= 0.5).astype(int)
    return pd.Series({
        "accuracy": (pred == y).mean(),
        "balanced accuracy": balanced_accuracy_score(y, pred),
        "sensitivity": (pred[y == 1] == 1).mean(),
        "specificity": (pred[y == 0] == 0).mean(),
        "ROC-AUC": roc_auc_score(y, prob),
    })


def _balanced_mae(df: pd.DataFrame, abs_err: np.ndarray) -> float:
    return pd.Series(abs_err, index=df.index).groupby(df["age_group"], observed=True).mean().reindex(AGE_GROUPS).mean()


def paired_comparison(a: pd.DataFrame, b: pd.DataFrame, n_boot: int = 2000, seed: int = 0) -> pd.Series:
    """Compare two models on the same subjects (e.g. out-of-fold predictions of two runs).

    Wilcoxon signed-rank test on the absolute errors per subject, and a bootstrap
    95 % interval for the difference in balanced MAE (a minus b; positive = b is better).
    """
    m = a.merge(b, on=["ixi_id", "age", "age_group"], suffixes=("_a", "_b"))
    err_a = (m["age_pred_a"] - m["age"]).abs().to_numpy()
    err_b = (m["age_pred_b"] - m["age"]).abs().to_numpy()
    rng = np.random.default_rng(seed)
    diffs = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(m), len(m))
        part = m.iloc[idx].reset_index(drop=True)
        diffs.append(_balanced_mae(part, err_a[idx]) - _balanced_mae(part, err_b[idx]))
    return pd.Series({
        "n subjects": len(m),
        "balanced MAE a": _balanced_mae(m, err_a),
        "balanced MAE b": _balanced_mae(m, err_b),
        "difference a - b": _balanced_mae(m, err_a) - _balanced_mae(m, err_b),
        "95 % CI low": np.percentile(diffs, 2.5),
        "95 % CI high": np.percentile(diffs, 97.5),
        "b better for (% of subjects)": 100 * (err_b < err_a).mean(),
        "Wilcoxon p-value": wilcoxon(err_a, err_b).pvalue,
    })


# ------------------------------------------------------------------------- Grad-CAM


class _OutputsAsColumns(nn.Module):
    """GradCAM expects one tensor of class scores: column 0 = age, column 1 = sex logit."""

    def __init__(self, model: nn.Module) -> None:
        super().__init__()
        self.model = model

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        age, sex = self.model(x)
        return torch.stack([age, sex], dim=1)


def gradcam_layer(model: nn.Module) -> str:
    """Name of the layer Grad-CAM looks at (the last block with a usable resolution)."""
    if hasattr(model, "backbone"):  # ResNet-18: last residual stage, 3 x 4 x 3 at our input size
        return "model.backbone.layer4"
    return "model.features.15"  # SFCN-style: ReLU after the 4th block, 6 x 7 x 5


def gradcam(model: nn.Module, image: torch.Tensor, target: str = "age") -> np.ndarray:
    """Grad-CAM map (same shape as the image, values 0-1) for one volume of shape (1, D, H, W).

    target="age": regions that push the predicted age up.
    target="sex": regions that push the prediction toward "female".
    1 = most important region, 0 = not important (or pushing the other way, which the
    ReLU inside Grad-CAM sets to 0).
    """
    wrapped = _OutputsAsColumns(model).eval()
    # no MONAI postprocessing: its default_normalizer maps max -> 0 and min -> 1
    cam = GradCAM(nn_module=wrapped, target_layers=gradcam_layer(model), postprocessing=lambda x: x)
    device = next(model.parameters()).device
    with torch.enable_grad():
        heat = cam(x=image[None].to(device), class_idx=0 if target == "age" else 1)
    heat = heat[0, 0].detach().float().cpu().numpy()
    low, high = heat.min(), heat.max()
    return (heat - low) / (high - low) if high > low else np.zeros_like(heat)
