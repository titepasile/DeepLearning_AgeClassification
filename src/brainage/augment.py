"""Random data augmentation for training (grading point 4).

Rules from the lecture (W04) and how they apply here:

* "Das Label muss korrekt bleiben": nothing may change what the label depends on.
  Age shows up as brain shrinkage and larger ventricles, so there is no elastic
  deformation (it would fake or hide exactly that). Head size is a cue for sex, so
  scaling stays small (+-5 %).
* "Anwendungsspezifisch denken": realistic variation between scans is
  - geometric: the head lies slightly differently in the scanner -> small rotation
    and shift (registration already removes most of it); left-right flip, because
    the brain is roughly symmetric and age/sex do not depend on the side;
  - photometric: other scanners give other contrast, smooth brightness gradients
    (bias field) and noise -> gamma contrast, bias field, noise, blur. This also
    works against the scanner-contrast shortcut found in notebook 02.
* "Nur im Training": validation and test data go through no random transform.

The cached volumes are z-scored with air at -3 (see preprocess.py). The transforms
run on a shifted copy where air is 0, so rotations pad with air and the
multiplicative bias field leaves air dark; the shift is undone at the end.
"""

from __future__ import annotations

import math

import torch
from monai.transforms import (
    Compose,
    Lambda,
    RandAdjustContrast,
    RandAffine,
    RandBiasField,
    RandFlip,
    RandGaussianNoise,
    RandGaussianSmooth,
)

from brainage.preprocess import BACKGROUND_VALUE

ROTATE_DEG = 10
TRANSLATE_VOXELS = 4  # 8 mm at 2 mm voxels
SCALE = 0.05


def _air_to_zero(x):
    return x - BACKGROUND_VALUE


def _air_back(x):
    return x + BACKGROUND_VALUE


def _as_float32(x):
    if hasattr(x, "as_tensor"):  # MONAI MetaTensor -> plain tensor (same device)
        x = x.as_tensor()
    return torch.as_tensor(x, dtype=torch.float32)


# Module-level functions instead of lambdas: DataLoader workers on Windows (spawn)
# have to pickle the transforms, and lambdas cannot be pickled.


def train_transforms(strength: float = 1.0) -> Compose:
    """Random transforms for one (1, D, H, W) tensor. ``strength`` scales all
    ranges (0 = no augmentation), handy for the parameter study (grading point 9)."""
    rot = math.radians(ROTATE_DEG) * strength
    return Compose(
        [
            Lambda(_air_to_zero),  # air -> 0
            # geometric
            RandAffine(
                prob=0.8,
                rotate_range=(rot, rot, rot),
                translate_range=(TRANSLATE_VOXELS * strength,) * 3,
                scale_range=(SCALE * strength,) * 3,
                mode="bilinear",
                padding_mode="zeros",
            ),
            RandFlip(prob=0.5, spatial_axis=0),  # axis 0 = left-right in RAS
            # photometric
            RandBiasField(prob=0.3, coeff_range=(0.0, 0.3 * strength)),
            RandAdjustContrast(prob=0.3, gamma=(1 - 0.2 * strength, 1 + 0.2 * strength)),
            RandGaussianSmooth(prob=0.2, sigma_x=(0.5, 1.0), sigma_y=(0.5, 1.0), sigma_z=(0.5, 1.0)),
            RandGaussianNoise(prob=0.2, mean=0.0, std=0.05 * strength),
            Lambda(_air_back),  # air back to -3
            Lambda(_as_float32),
        ]
    )
