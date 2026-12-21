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

Grad-CAM: which regions push the predicted age up (or the sex logit toward
"female")? Uses MONAI's ``GradCAM`` on the last convolutional block.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch
from monai.visualize import GradCAM
from torch import nn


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
    if hasattr(model, "backbone"):  # ResNet-18: last residual stage, 6 x 8 x 6 at our input size
        return "model.backbone.layer4"
    return "model.features.15"  # SFCN-style: ReLU after the 4th block, 6 x 7 x 5


def gradcam(model: nn.Module, image: torch.Tensor, target: str = "age") -> np.ndarray:
    """Grad-CAM map (same shape as the image, values 0-1) for one volume of shape (1, D, H, W).

    target="age": regions that push the predicted age up.
    target="sex": regions that push the prediction toward "female".
    """
    wrapped = _OutputsAsColumns(model).eval()
    cam = GradCAM(nn_module=wrapped, target_layers=gradcam_layer(model))
    device = next(model.parameters()).device
    with torch.enable_grad():
        heat = cam(x=image[None].to(device), class_idx=0 if target == "age" else 1)
    return heat[0, 0].detach().cpu().numpy()
