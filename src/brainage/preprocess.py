"""Deterministic preprocessing: every scan ends up in the same orientation, position,
voxel size, shape and intensity scale, so the model has to read the brain, not the
scanner.

Findings from notebooks/01_dataset_analysis.ipynb and how they are handled here:

* All scans are stored sagittally (PSR)       -> ``Orientationd`` to RAS.
* IOP scans have 146 slices, HH/Guys 150      -> ``Spacingd`` to 2 mm isotropic, then every
                                                 scan is resampled into the same
                                                 96 x 120 x 88 grid (``RigidToTemplated``).
* Field of view and head tilt differ          -> rigid registration (rotation + shift only)
  (HH shows more neck, heads tilted up to 14°)   to a template built from training
                                                 subjects. Rigid keeps head size, which is a
                                                 real cue for sex.
* IOP raw intensities are ~7x higher          -> ``HeadNormalized``: clip bright outliers,
                                                 z-score with the head voxels of that scan
                                                 only; air is set to one constant.

Random augmentation is not part of this module: it runs on the fly during training.
"""

from __future__ import annotations

from collections.abc import Hashable, Mapping, Sequence

import numpy as np
import SimpleITK as sitk
import torch
from monai.config import KeysCollection
from monai.transforms import (
    Compose,
    EnsureChannelFirstd,
    EnsureTyped,
    LoadImaged,
    MapTransform,
    Orientationd,
    Spacingd,
)
from scipy import ndimage

SPACING_MM = 2.0
# (R, A, S) in voxels at 2 mm = 192 x 240 x 176 mm: room for every head in IXI.
OUTPUT_SHAPE = (96, 120, 88)
TOP_MARGIN = 2  # voxels of air kept above the head when the template grid is set up

HEAD_THRESHOLD = 0.1  # fraction of the 99th percentile that separates head from air
CLIP_PERCENTILES = (0.5, 99.5)
BACKGROUND_VALUE = -3.0  # constant for air after z-scoring; below every head voxel

REGISTRATION_SEED = 0


# --------------------------------------------------------------------------- masks


def head_mask(volume: np.ndarray) -> np.ndarray:
    """Boolean mask of the whole head (scalp, skull, brain) in a RAS volume.

    Threshold at 10 % of the 99th percentile, remove thin noise, keep the largest
    connected component, then close gaps and fill holes, so dark structures inside
    the head (skull bone, CSF, sinuses) count as head, not as air.
    """
    threshold = HEAD_THRESHOLD * np.percentile(volume, 99)
    mask = ndimage.binary_opening(volume > threshold, iterations=2)
    labels, n = ndimage.label(mask)
    if n == 0:
        raise ValueError("No head found in volume")
    sizes = ndimage.sum(mask, labels, range(1, n + 1))
    mask = labels == (int(np.argmax(sizes)) + 1)
    mask = ndimage.binary_closing(mask, iterations=3)
    mask = ndimage.binary_fill_holes(mask)
    for z in range(mask.shape[2]):  # holes open towards the neck are only closed slice by slice
        mask[:, :, z] = ndimage.binary_fill_holes(mask[:, :, z])
    return mask


# ------------------------------------------------------------------ crop (template grid)


def _crop_or_pad_axis(volume: np.ndarray, axis: int, start: int, size: int) -> np.ndarray:
    """Take ``size`` voxels starting at ``start`` along ``axis``; pad with 0 where out of range."""
    length = volume.shape[axis]
    src_lo, src_hi = max(start, 0), min(start + size, length)
    out_shape = list(volume.shape)
    out_shape[axis] = size
    out = np.zeros(out_shape, dtype=volume.dtype)
    dst = [slice(None)] * volume.ndim
    src = [slice(None)] * volume.ndim
    dst[axis] = slice(src_lo - start, src_hi - start)
    src[axis] = slice(src_lo, src_hi)
    out[tuple(dst)] = volume[tuple(src)]
    return out


def crop_to_head(volume: np.ndarray, shape: Sequence[int] = OUTPUT_SHAPE, top_margin: int = TOP_MARGIN) -> np.ndarray:
    """Crop/pad a RAS volume to ``shape``: centred on the head left-right and
    front-back, anchored at the top of the head along S. Used to set up the
    template grid; the scans themselves are placed into it by registration."""
    coords = np.argwhere(head_mask(volume))
    lo, hi = coords.min(axis=0), coords.max(axis=0)
    out = volume
    for axis in (0, 1):
        centre = (lo[axis] + hi[axis]) // 2
        out = _crop_or_pad_axis(out, axis, int(centre - shape[axis] // 2), shape[axis])
    top = hi[2] + top_margin
    return _crop_or_pad_axis(out, 2, int(top - shape[2] + 1), shape[2])


# ---------------------------------------------------------------------- registration


def _to_sitk(volume: np.ndarray) -> sitk.Image:
    image = sitk.GetImageFromArray(np.ascontiguousarray(np.transpose(volume, (2, 1, 0)), dtype=np.float32))
    image.SetSpacing((SPACING_MM,) * 3)
    return image


def _from_sitk(image: sitk.Image) -> np.ndarray:
    return np.transpose(sitk.GetArrayFromImage(image), (2, 1, 0))


def register_rigid(template: np.ndarray, moving: np.ndarray) -> tuple[np.ndarray, sitk.Transform]:
    """Rotate and shift ``moving`` onto ``template`` (6 degrees of freedom, mutual
    information, 3 resolution levels) and resample it into the template grid."""
    fixed, mov = _to_sitk(template), _to_sitk(moving)
    initial = sitk.CenteredTransformInitializer(
        fixed, mov, sitk.Euler3DTransform(), sitk.CenteredTransformInitializerFilter.MOMENTS
    )
    reg = sitk.ImageRegistrationMethod()
    reg.SetMetricAsMattesMutualInformation(numberOfHistogramBins=32)
    reg.SetMetricSamplingStrategy(reg.RANDOM)
    reg.SetMetricSamplingPercentage(0.2, seed=REGISTRATION_SEED)
    reg.SetInterpolator(sitk.sitkLinear)
    reg.SetOptimizerAsRegularStepGradientDescent(learningRate=1.0, minStep=1e-3, numberOfIterations=200)
    reg.SetOptimizerScalesFromPhysicalShift()
    reg.SetShrinkFactorsPerLevel([4, 2, 1])
    reg.SetSmoothingSigmasPerLevel([2, 1, 0])
    reg.SetInitialTransform(initial, inPlace=False)
    transform = reg.Execute(fixed, mov)
    resampled = sitk.Resample(mov, fixed, transform, sitk.sitkLinear, 0.0)
    return _from_sitk(resampled), transform


# ---------------------------------------------------------------------- intensities


def normalise_head(volume: np.ndarray) -> np.ndarray:
    """Clip bright outliers and z-score with the statistics of the head voxels.

    Uses only this scan's own voxels, so there is no information leak between
    subjects or splits. The head ends up with mean 0 and SD 1. Everything outside
    the head is set to one fixed value: left as it is, the z-scored air would be
    about -2.1 at Guys/HH but -1.4 at IOP, which would give away the site.
    """
    mask = head_mask(volume)
    low, high = np.percentile(volume[mask], CLIP_PERCENTILES)
    clipped = np.clip(volume, low, high)
    head = clipped[mask]
    out = (clipped - head.mean()) / head.std()
    out[~mask] = BACKGROUND_VALUE
    return out.astype(np.float32)


# ------------------------------------------------------------------- MONAI pipeline


def load_ras_2mm(key: str = "image") -> Compose:
    """Load a NIfTI file, reorient to RAS and resample to 2 mm isotropic."""
    return Compose(
        [
            LoadImaged(keys=key, image_only=True),
            EnsureChannelFirstd(keys=key),
            Orientationd(keys=key, axcodes="RAS"),
            Spacingd(keys=key, pixdim=(SPACING_MM,) * 3, mode="bilinear"),
        ]
    )


class RigidToTemplated(MapTransform):
    """Rigidly register each channel to ``template`` and resample into its grid."""

    def __init__(self, keys: KeysCollection, template: np.ndarray) -> None:
        super().__init__(keys)
        self.template = np.asarray(template, dtype=np.float32)

    def __call__(self, data: Mapping[Hashable, torch.Tensor]) -> dict:
        d = dict(data)
        for key in self.key_iterator(d):
            channels = [register_rigid(self.template, np.asarray(c, dtype=np.float32))[0] for c in d[key]]
            d[key] = torch.as_tensor(np.stack(channels))
        return d


class HeadNormalized(MapTransform):
    """MONAI wrapper for :func:`normalise_head` (expects channel-first data)."""

    def __call__(self, data: Mapping[Hashable, torch.Tensor]) -> dict:
        d = dict(data)
        for key in self.key_iterator(d):
            d[key] = torch.as_tensor(np.stack([normalise_head(np.asarray(c)) for c in d[key]]))
        return d


def deterministic_transforms(template: np.ndarray, key: str = "image") -> Compose:
    """NIfTI path -> (1, 96, 120, 88) float32 tensor, aligned to ``template``.

    Run once per scan and cache the result; augmentations come on top during training.
    """
    return Compose(
        [
            load_ras_2mm(key),
            RigidToTemplated(keys=key, template=template),
            HeadNormalized(keys=key),
            EnsureTyped(keys=key, dtype=torch.float32, track_meta=False),
        ]
    )


def preprocess_file(path, template: np.ndarray) -> np.ndarray:
    """Preprocess one scan file; returns a (96, 120, 88) float32 array."""
    return deterministic_transforms(template)({"image": str(path)})["image"][0].numpy()


# ------------------------------------------------------------------------- template


def load_volume(path) -> np.ndarray:
    """One scan as a RAS, 2 mm numpy volume (no registration, no normalisation)."""
    return load_ras_2mm()({"image": str(path)})["image"][0].numpy().astype(np.float32)


def build_template(paths: Sequence, iterations: int = 2) -> np.ndarray:
    """Average template from several scans (use training subjects only).

    Start: the first scan, cropped around the head. Each iteration registers every
    scan rigidly to the current template and averages the normalised results, so
    the template is not biased towards one person's head position.
    """
    volumes = [load_volume(p) for p in paths]
    template = crop_to_head(volumes[0])
    for _ in range(iterations):
        aligned = [normalise_head(register_rigid(template, v)[0]) for v in volumes]
        template = np.mean(aligned, axis=0)
        # back to an image-like scale (air 0) so mutual information has clean edges
        template = template - template.min()
    return template.astype(np.float32)
