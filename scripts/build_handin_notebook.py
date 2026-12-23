"""Build notebooks/BrainAge_Handin.ipynb: one self-contained Colab notebook.

The code cells are taken from the tested modules in src/brainage/ and
data/dataset/clean.py (imports between the modules are removed, everything else is
copied as it is), so notebook and repository cannot drift apart. Re-run this script
after changing a module:

    python scripts/build_handin_notebook.py

Note: the notebook is written without outputs. The handed-in version with outputs
was downloaded from Colab after a run with ROLE = "NONE"; rebuilding overwrites it.
"""

from __future__ import annotations

import ast
from pathlib import Path

import nbformat as nbf

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT = REPO_ROOT / "notebooks" / "BrainAge_Handin.ipynb"

# names that only make sense in a script file
SKIP_NAMES = {"HERE", "DEFAULT_INPUT", "DEFAULT_OUTPUT", "main"}

cells: list = []


def md(text: str) -> None:
    cells.append(nbf.v4.new_markdown_cell(text.strip()))


def code(text: str) -> None:
    cells.append(nbf.v4.new_code_cell(text.strip()))


def module(path: str, title: str) -> None:
    """One code cell with the top-level code of a module, minus intra-project imports."""
    source = (REPO_ROOT / path).read_text(encoding="utf-8")
    lines = source.splitlines()
    tree = ast.parse(source)
    parts = [f"# ---- {title}  (source: {path}) ----", "from __future__ import annotations"]
    previous = "Import"
    for node in tree.body:
        if isinstance(node, ast.Expr) and isinstance(getattr(node, "value", None), ast.Constant):
            continue  # module docstring: shown as markdown instead
        if isinstance(node, ast.ImportFrom) and node.module == "__future__":
            continue
        if isinstance(node, ast.ImportFrom) and (node.module or "").startswith("brainage"):
            continue
        if isinstance(node, ast.If):  # if __name__ == "__main__":
            continue
        names = set()
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
            names = {node.name}
        elif isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            names = {t.id for t in targets if isinstance(t, ast.Name)}
        if names & SKIP_NAMES:
            continue
        start = min([node.lineno] + [d.lineno for d in getattr(node, "decorator_list", [])])
        kind = "def" if isinstance(node, (ast.FunctionDef, ast.ClassDef)) else type(node).__name__.replace("ImportFrom", "Import")
        if kind == "def" or kind != previous:
            parts.append("\n" if kind == "def" else "")  # two blank lines before a def/class, one otherwise
        previous = kind
        parts.append("\n".join(lines[start - 1 : node.end_lineno]))
    code("\n".join(parts))


# =============================================================================== title

md(r"""
# Brain Age and Sex from 3D T1 MRI

**Deep Learning (BSc Business AI, FHNW, HS 2026) – project notebook with experiment journal**

Team: Vanessa, Melissa and Elisa

In this project we train 3D CNNs that look at one T1-weighted brain MRI and predict two things: the **age** of the person (regression, in years) and their **sex** (binary classification). We use the IXI dataset, which has 561 usable subjects from three hospitals in London.

**Why predict the age from a brain scan?** The brain changes with age: it slowly shrinks, and the fluid-filled spaces inside it (the ventricles) get bigger. A model that learns these changes from healthy people can estimate a "brain age". In research, the difference between this brain age and the real age (the *brain-age gap*) is used as a sign of brain health: a brain that looks older than the person's real age has been linked to several diseases (Cole et al., see sources). The sex is a second, easier task, and it helps us to check what the model looks at.

The notebook follows the 11 points of the grading sheet. Every section has the code, the output and a short journal entry where we write down what we found and what we decided.

| # | Section |
|---|---|
| 1 | Dataset analysis |
| 2 | Data preparation and splitting |
| 3 | Metrics |
| 4 | Data augmentation |
| 5 | Loss function |
| 6 | Baseline: existing model (3D ResNet-18, MedicalNet) |
| 7 | Own model (SFCN-style CNN) |
| – | Training |
| 8 | Performance analysis and comparison |
| 9 | Parameter studies (incl. the design of our own model) |
| 10 | Error analysis (incl. final test evaluation) |
| 11 | Bonus: explainability (Grad-CAM) |

### How to run (Colab)

The notebook is handed in with all outputs, so it can be read without running anything. To run it again:

1. *Runtime → Change runtime type → T4 GPU* (or a faster GPU).
2. The notebook needs our preprocessed data. `DRIVE_DIR` in the next cell points to a Google Drive folder with `brainage_cache.zip` (preprocessed volumes, label tables and three raw sample scans) and the `runs/` folder with all training results. The IXI dataset itself is public (brain-development.org), but the preprocessed cache and the training runs are only in our project folder on Drive.
3. Choose `ROLE` in the next cell and run all cells. `ROLE` selects which group of training runs is trained (see "Experiments" before section 8). With `ROLE = "NONE"` nothing is trained and the notebook only analyses the saved runs. If Colab disconnects during training, running the notebook again continues where it stopped.
4. Sections 8–11 read all finished runs from `runs/`.
""")

code(r'''
ROLE = "NONE"       # "A": ResNet-18 final (5 folds) | "B": own model final (5 folds)
                    # "C": parameter studies (fold 0) | "D": batch size and own-model design (fold 0)
                    # "ALL": everything that is not finished yet | "NONE": no training, only analysis
MAX_MINUTES = 200   # stop training cleanly before the Colab session ends; re-run to resume
RUN_TEST = False    # True only ONCE, at the very end: final evaluation on the test set
SMOKE_TEST = False  # True: tiny runs (2 epochs, 16 subjects) to check that every cell works

DRIVE_DIR = "/content/drive/MyDrive/DeepLearning_AgeClassification"  # shared folder (shortcut in My Drive)
''')

code(r'''
import os
import sys
import zipfile
from pathlib import Path

IN_COLAB = "google.colab" in sys.modules

if IN_COLAB:
    from google.colab import drive

    drive.mount("/content/drive", force_remount=True)  # sees files and shortcuts added after an earlier mount
    get_ipython().run_line_magic("pip", "install -q monai SimpleITK nibabel python-calamine")
    DATA_ROOT = Path("/content/data")  # fast local disk; the zip is unpacked once per session
    if not (DATA_ROOT / "subjects.csv").exists():
        DATA_ROOT.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(Path(DRIVE_DIR) / "brainage_cache.zip") as zf:
            zf.extractall(DATA_ROOT)
    RUNS_DIR = Path(DRIVE_DIR) / ("runs_smoke" if SMOKE_TEST else "runs")
    FIG_DIR = Path(DRIVE_DIR) / "figures"
else:  # local run from the repository (notebooks/ folder)
    REPO_ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
    DATA_ROOT = Path(os.environ.get("BRAINAGE_DATA_ROOT", REPO_ROOT / "data"))
    RUNS_DIR = Path(os.environ.get("BRAINAGE_RUNS_DIR", REPO_ROOT / ("runs_smoke" if SMOKE_TEST else "runs")))
    FIG_DIR = REPO_ROOT / "reports" / "figures"

if SMOKE_TEST:
    FIG_DIR = RUNS_DIR / "figures"  # keep test output away from the real figures
CACHE_DIR = DATA_ROOT / "cache"
SAMPLE_DIRS = [DATA_ROOT / "samples", DATA_ROOT / "img" / "IXI-T1"]  # raw scans for the preprocessing demo
RUNS_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR.mkdir(parents=True, exist_ok=True)
print("data:", DATA_ROOT, "| runs:", RUNS_DIR)
''')

code(r'''
import json
import math
import random
import re
import time
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from IPython.display import display

warnings.filterwarnings("ignore", category=UserWarning)
pd.set_option("display.precision", 2)
plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False})
SEX_COLORS = {"female": "#C44E52", "male": "#4C72B0"}
SITE_COLORS = {"Guys": "#55A868", "HH": "#8172B2", "IOP": "#DD8452"}

DEVICE = torch.accelerator.current_accelerator() if torch.accelerator.is_available() else torch.device("cpu")
print("device:", DEVICE, torch.cuda.get_device_name(0) if torch.cuda.is_available() else "")


def save(fig, name):
    fig.savefig(FIG_DIR / f"handin_{name}.png", bbox_inches="tight")
''')

# =============================================================== 1. dataset analysis

md(r"""
## 1. Dataset analysis

We use the T1-weighted scans of the IXI dataset (brain-development.org). T1-weighted is a standard type of MRI image of the head, in which grey matter, white matter and fluid have clearly different brightness. There are 581 scans in NIfTI format (a common file format for 3D medical images). They are stored as sagittal slices with 256 × 256 × 130–150 voxels (3D pixels) of 0.94 × 0.94 × 1.2 mm. The scans come from three hospitals with different scanners: Guy's Hospital "Guys" (Philips 1.5 T, 322 scans), Hammersmith Hospital "HH" (Philips 3 T, 185) and the Institute of Psychiatry "IOP" (GE 1.5 T, 74). The label table `IXI.xls` has 619 rows with age, sex and some more demographic information.

At first we thought there were 619 images, but 619 is only the number of rows in the label table. After cleaning (section 2), **561 subjects** have both a scan and a valid label.
""")

module("src/brainage/data.py", "constants and scan/label join")

code(r'''
subjects = pd.read_csv(DATA_ROOT / "subjects.csv")
subjects["age_group"] = pd.Categorical(subjects["age_group"], categories=AGE_GROUPS, ordered=True)
subjects["site"] = pd.Categorical(subjects["site"], categories=SITES)

print(f"{len(subjects)} subjects, age {subjects.age.min():.1f}-{subjects.age.max():.1f} "
      f"(mean {subjects.age.mean():.1f}, SD {subjects.age.std():.1f}); "
      f"{(subjects.sex == 'female').sum()} female, {(subjects.sex == 'male').sum()} male")

group_sex = pd.crosstab(subjects.age_group, subjects.sex, margins=True, margins_name="total")
group_sex["% female"] = 100 * group_sex["female"] / group_sex["total"]
display(group_sex)
''')

code(r'''
fig, axes = plt.subplots(1, 2, figsize=(14, 4))
bins = np.arange(15, 91, 5)
axes[0].hist([subjects.loc[subjects.sex == s, "age"] for s in ("female", "male")], bins=bins, stacked=True,
             label=["female", "male"], color=[SEX_COLORS["female"], SEX_COLORS["male"]], edgecolor="white")
for edge in AGE_GROUP_EDGES[1:-1]:
    axes[0].axvline(edge, color="grey", ls=":", lw=1)
axes[0].set(xlabel="Age (years)", ylabel="Subjects", title="Age by sex (dotted: age-group borders)")
axes[0].legend(frameon=False)

counts = pd.crosstab(subjects.age_group, subjects.sex).reindex(AGE_GROUPS)
x = np.arange(len(AGE_GROUPS))
for i, sex in enumerate(("female", "male")):
    bars = axes[1].bar(x + (i - 0.5) * 0.38, counts[sex], 0.38, label=sex, color=SEX_COLORS[sex])
    axes[1].bar_label(bars, padding=2, fontsize=9)
axes[1].axhline(len(subjects) / 12, color="grey", ls="--", lw=1, label="even split")
axes[1].set_xticks(x, AGE_GROUPS)
axes[1].set(xlabel="Age group", ylabel="Subjects", title="Subjects per age group and sex")
axes[1].legend(frameon=False)
save(fig, "1_age_sex")
plt.show()
''')

code(r'''
per_site = subjects.groupby("site", observed=True).agg(
    subjects=("ixi_id", "size"), age_mean=("age", "mean"), age_median=("age", "median"),
    pct_female=("sex", lambda s: 100 * (s == "female").mean()), pct_60_plus=("age", lambda a: 100 * (a >= 60).mean()),
)
display(per_site)
display(pd.crosstab([subjects.age_group, subjects.sex], subjects.site))

fig, axes = plt.subplots(1, 3, figsize=(13, 3.4), sharex=True, sharey=True)
for ax, site in zip(axes, SITES):
    ages = subjects.loc[subjects.site == site, "age"]
    ax.hist(ages, bins=bins, color=SITE_COLORS[site], edgecolor="white")
    ax.axvline(ages.mean(), color="black", lw=1)
    ax.set(title=f"{site} (n = {len(ages)}, mean {ages.mean():.1f} y)", xlabel="Age (years)")
axes[0].set_ylabel("Subjects")
save(fig, "1_age_by_site")
plt.show()
''')

md(r"""
**Journal – findings of the dataset analysis**

| # | What we found | What we do about it |
|---|---|---|
| 1 | Only 561 of the 581 scans can be used: 18 scans have no label row, and 2 subjects have duplicate rows that contradict each other | we clean the table with fixed rules, so it can be repeated (section 2) |
| 2 | The ages are spread quite evenly between 20 and 75, but the 70+ group (57) is only half as big as the others, and only 19 people are 75 or older | balanced sampling over the age groups; we report the MAE per age group and expect bigger errors for the oldest people |
| 3 | 55 % are women overall, but only 39 % in 30–39 and 65 % in 70+ | we stratify and sample by age group × sex and report the sex metrics per age group |
| 4 | **Site and age are mixed up**: the median age at IOP is 36, at Guys 53, and IOP has no men aged 50–59 | we stratify the split by site and look at the errors per site, because the model could use the hospital as a shortcut |
| 5 | The raw intensities at IOP are about 7× higher and the grey/white contrast is lower | intensity normalisation per scan and photometric augmentation |
| 6 | IOP scans have 146 slices, the others 150; all are stored sagittally (orientation code PSR) | we reorient and resample every scan to the same grid, so the image size does not give away the site |
| 7 | The field of view and the head tilt differ (HH shows more of the neck, tilt up to 14°) | rigid registration to a common template |
| 8 | You can see age in the images: older people have bigger ventricles and wider sulci | the signal is there, but the augmentation must not change the shape of the brain |

**Data check by hand.** At the start of the project we checked the data ourselves: we compared the IDs in the Excel table with the image files to make sure that every ID belongs to an image, and we looked for duplicates. This matches finding 1. We also looked at the scans in a 3D viewer (ITK-SNAP) to check the image quality. In this notebook we show example slices in sections 2.3, 4 and 10.
""")

# ======================================================= 2. preparation and splitting

md(r"""
## 2. Data preparation and splitting

We prepare the data in four steps. Every step follows fixed rules, so anyone can repeat it and gets the same result:

1. **Cleaning the labels** (`clean`): the raw `IXI.xls` (619 rows) becomes a table of 563 subjects. We drop rows without age, merge duplicate IDs if they agree on age and sex, drop the two subjects whose duplicates contradict each other (IXI219, IXI328) and blank out impossible values. Every change is written to a log.
2. **Joining labels and scans**: we read the ID and the site from the file name (`IXI031-Guys-0797-T1.nii.gz`). 20 scans have no usable label and are left out, so we end up with 561 subjects.
3. **Split**: we keep 20 % as a test set (113 subjects) and split the other 448 into 5 cross-validation folds. All splits are stratified by age group × sex × site. With only a few hundred subjects, one single validation set would be small and quite random, so we use cross-validation.
4. **Preprocessing** of every scan, done once and saved as float16 arrays.
""")

md(r"""
### 2.1 Label cleaning

The raw label table has missing values, duplicate IDs and some impossible entries. Our cleaning script applies six fixed rules and writes every change into a log:

1. Drop rows without age. The age is our regression target, so these rows cannot be used (26 of them have no scan date, 3 have no date of birth).
2. Check that the age matches study date − date of birth. Differences are only logged, because the AGE column is the official value.
3. Merge duplicate IDs. If the rows agree on age (within 0.1 years) and sex, we keep the row with the most filled-in information. If they disagree on age or sex, we drop the subject, because we cannot know which label is true.
4. Replace the code 0 in height, weight and the other demographic columns with an empty cell, because 0 means "not given".
5. Replace impossible heights (outside 120–220 cm) and weights (outside 30–200 kg) with empty cells. The model does not use these columns, but they should not mislead anyone.
6. Store the date of birth as a real date (the raw table mixes text and Excel dates).

This step only cleans the table. Matching the rows to the scan files is done by `build_subject_table` (code cell in section 1). The next cell contains the cleaning code; the cell after it runs it again on the raw table and shows the log.
""")
module("data/dataset/clean.py", "label cleaning")

code(r'''
raw_table = DATA_ROOT / "dataset" / "IXI.xls"
if raw_table.exists():
    rerun_path = RUNS_DIR / "dataset_clean_rerun.xlsx"
    cleaned = clean(raw_table, rerun_path)
    log = pd.read_excel(rerun_path, sheet_name="cleaning_log")
    display(log.groupby("action").size().rename("rows / subjects").to_frame())
    display(log[log.action == "dropped subject"])
else:
    print("IXI.xls not found - skipping the re-run of the cleaning step")
''')

md(r"""
### 2.2 Split

We split the 561 subjects once, with a fixed seed (42):

- 20 % (113 subjects) form the **test set**. We use it only once, at the very end (section 10).
- The other 448 subjects (the development set) are divided into **5 cross-validation folds**. In each run the model trains on four folds (about 358 subjects) and is validated on the fifth (about 90).
- The split is **stratified** by age group × sex × site, so every part has the same mix of ages, sexes and hospitals.

Some age group × sex × site cells are too small to be spread over all parts (IOP has no men aged 50–59 and only one man over 70). For these cells we fall back to age group × sex, and if that is still too small, to the age group alone. IXI has only one scan per person, so no person can end up in two parts.

The next cell contains the split code; the cell after it checks that the split can be reproduced exactly from the seed.
""")
module("src/brainage/split.py", "stratified split")

code(r'''
# The split is fixed in subjects.csv (seed 42). Re-computing it from scratch must give the identical split.
recomputed = make_splits(subjects.drop(columns=["split", "strata"]))
assert (recomputed["split"].values == subjects["split"].values).all(), "split is not reproducible"
print("Split reproduced exactly from seed", SEED)
display(split_summary(subjects))
''')

md(r"""
### 2.3 Preprocessing

The goal of the preprocessing is that every scan has the same orientation, position, voxel size, image size and intensity scale. Then the model has to look at the brain and cannot recognise the scanner from these technical details. Every step answers one finding from section 1:

| Finding (section 1) | Preprocessing step |
|---|---|
| All scans are stored sagittally (PSR: the axes point to posterior, superior and right) | reorient to the standard orientation RAS (right, anterior, superior) |
| IOP scans have 146 slices, the others 150 | resample to 2 mm voxels and put every scan into the same grid of 96 × 120 × 88 voxels |
| Field of view and head tilt differ (HH shows more of the neck, tilt up to 14°) | rigid registration (only rotation and shift) to a template built from 45 training subjects. Rigid registration keeps the head size, which is a real cue for sex |
| Raw intensities at IOP are about 7× higher | clip very bright outliers, then z-score with the voxels inside the head only (mean 0, SD 1); the air is set to the constant −3 |

Every scan is preprocessed once and saved, so the training does not have to repeat it. The random augmentation is not part of this step; it runs during training (section 4). The next cell contains the preprocessing code, followed by a demo on three raw scans and a check of the result.
""")
module("src/brainage/preprocess.py", "preprocessing")

code(r'''
# Demo on raw sample scans: before (raw, only reoriented) and after preprocessing.
template = np.load(CACHE_DIR / "template.npy")
samples = [(sid, next((d / f for d in SAMPLE_DIRS if (d / f).exists()), None))
           for sid, f in [(172, "IXI172-Guys-0982-T1.nii.gz"), (95, "IXI095-HH-1390-T1.nii.gz"), (462, "IXI462-IOP-1042-T1.nii.gz")]]
samples = [(sid, p) for sid, p in samples if p is not None]

if samples:
    fig, axes = plt.subplots(len(samples), 4, figsize=(12, 3 * len(samples)))
    for row, (sid, path) in zip(np.atleast_2d(axes), samples):
        raw = load_volume(path)  # RAS, 2 mm, not registered, not normalised
        pre = preprocess_file(path, template)
        info = subjects.set_index("ixi_id").loc[sid]
        row[0].imshow(raw[raw.shape[0] // 2].T, cmap="gray", origin="lower")
        row[1].imshow(raw[:, :, raw.shape[2] // 2].T, cmap="gray", origin="lower")
        row[2].imshow(pre[pre.shape[0] // 2].T, cmap="gray", origin="lower", vmin=BACKGROUND_VALUE, vmax=3)
        row[3].imshow(pre[:, :, pre.shape[2] // 2].T, cmap="gray", origin="lower", vmin=BACKGROUND_VALUE, vmax=3)
        row[0].set_ylabel(f"{info.site} IXI{sid:03d}\n{info.age:.0f} y", rotation=0, ha="right", va="center")
        for ax, t in zip(row, ["raw sagittal", "raw axial", "preprocessed sagittal", "preprocessed axial"]):
            ax.set(title=t, xticks=[], yticks=[])
    fig.tight_layout()
    save(fig, "2_preprocessing_demo")
    plt.show()
else:
    print("No raw sample scans available - skipping the demo")
''')

code(r'''
# Check on the cache: same intensity scale at every site? Can the site still be recognised?
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

check = subjects.groupby("site", observed=True).sample(n=30, random_state=0)
hist_bins = np.linspace(-3, 4, 71)
feats, rows = [], []
for r in check.itertuples():
    vol = np.load(CACHE_DIR / r.cache).astype(np.float32)
    head = vol[vol > BACKGROUND_VALUE]
    feats.append(np.histogram(head, bins=hist_bins, density=True)[0])
    rows.append({"site": r.site, "shape": str(vol.shape), "head mean": head.mean(), "head SD": head.std(), "air": vol.min()})
display(pd.DataFrame(rows).groupby(["site", "shape"]).mean().round(2))
clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced"))
acc = cross_val_score(clf, np.array(feats), check.site.astype(str), cv=5, scoring="balanced_accuracy").mean()
print(f"Site recognisable from the intensity histogram: balanced accuracy {acc:.2f} (chance 0.33)")
''')

md(r"""
**Journal.** After preprocessing, all volumes have the same shape (96 × 120 × 88 at 2 mm), the same orientation and the same position. Inside the head the intensities have mean 0 and SD 1, and the air is always −3. So the size and the intensity scale do not show the hospital anymore. But the **contrast** of the scanner (3 T vs 1.5 T, different vendors) still does: a simple classifier can still tell the site from the intensity histogram. Preprocessing cannot remove this. We deal with it through the site-stratified split, photometric augmentation and by checking the errors per site (section 10).
""")

md(r"""
### 2.4 Dataset, balanced sampler and age scaling

This part connects the preprocessed scans to PyTorch:

- The **dataset** reads one preprocessed volume and returns the image, the age and the sex. During training it also applies the augmentation.
- The **balanced sampler** draws every age group × sex cell equally often in each epoch. So the small groups (e.g. people over 70, or the less common sex in an age group) are not under-represented. This is the regression version of class weights.
- The **age scaler** standardises the age target with the mean and SD of the training folds only. If we also used the validation data for this, information from the validation data would leak into the training.

The next cell contains the code; the cell after it shows how often each group is drawn in fold 0.
""")
module("src/brainage/dataset.py", "dataset and sampler")

code(r'''
train0, val0 = fold_frames(subjects, fold=0)
cells0 = train0[["age_group", "sex"]].astype(str).agg(" ".join, axis=1)
w = balanced_weights(train0)
draws = pd.Series(w, index=train0.index).groupby(cells0).sum() / w.sum() * len(train0)
display(pd.DataFrame({"in training fold 0": cells0.value_counts(), "draws per epoch (balanced)": draws}).round(1).sort_index())
''')

md(r"""
**Journal.** We could delete subjects until all groups have the same size, but that would throw away 39–57 % of the data. Instead, the sampler draws every age group × sex cell equally often per epoch. For example, men over 70 are drawn about 2.3× as often as their share, and each time with a different augmentation. We standardise the age target with the mean and SD of the training fold only, so no information from the validation data leaks in.
""")

# =========================================================================== 3. metrics

md(r"""
## 3. Metrics

We decided on the metrics before any training (grading point 3). In this notebook "y" means years.

**Age (regression):**
- **MAE** (mean absolute error) in years: on average, the prediction is this many years off.
- **Age-group-balanced MAE:** the mean of the six MAEs per age group, so the small 70+ group counts as much as every other group. This is our **main metric**. A normal MAE can look good while a rare group is bad, in the same way as the accuracy for rare classes.
- RMSE (punishes large errors more) and Pearson's r.
- The mean error (predicted − true) per age group. It shows the typical pull toward the mean age: old people are predicted too young and young people too old.

**Sex (binary classification, "female" is the positive class):**
- **Sensitivity** = share of women recognised as women, **specificity** = share of men recognised as men. For us both mistakes are equally bad, so both should be high.
- **Balanced accuracy** = mean of sensitivity and specificity. Unlike the normal accuracy, it does not look good just because one sex is more common (55 % women).
- Accuracy, and the ROC-AUC, which does not depend on the 0.5 threshold.

**Subgroups:** every metric is also reported per site, per sex and per age group.

The next cell contains the metric code; the cell after it computes the trivial baselines.
""")
module("src/brainage/metrics.py", "metrics")

code(r'''
# Trivial baselines: always the training fold's mean age, always the majority sex.
rows = []
for fold in range(5):
    tr, va = fold_frames(subjects, fold)
    pred = va.assign(age_pred=tr.age.mean(), sex_prob=float((tr.sex == "female").mean() >= 0.5))
    rows.append(summary(pred).rename(f"fold{fold}"))
baselines = pd.DataFrame(rows)
baselines.loc["mean"] = baselines.mean()
display(baselines[["MAE", "balanced MAE", "RMSE", "sex accuracy", "sex balanced accuracy", "sex sensitivity",
                   "sex specificity", "sex ROC-AUC"]])
tr, va = fold_frames(subjects, 0)
display(by_group(va.assign(age_pred=tr.age.mean(), sex_prob=1.0), "age_group"))
''')

md(r"""
**Journal.** Our main metric for age is the **age-group-balanced MAE**. The reason: a constant guess is only about 4 years off for 40–49-year-olds, but 23 years off for 20–29 and 27 years for 70+, and the normal MAE would hide this. For sex we look at **sensitivity** (women recognised as women) and **specificity** (men recognised as men). For our goal neither mistake is worse than the other, so we want both to be high, and the balanced accuracy is simply the mean of the two. We also report the ROC-AUC, because it does not depend on the 0.5 threshold. Every model has to clearly beat the trivial baselines: balanced MAE 15.0 years, MAE 14.5 years, sex accuracy 55 % and balanced accuracy 50 % (the baseline always says "female", so sensitivity 100 % and specificity 0 %). We also report all metrics per site, sex and age group.
""")

# ====================================================================== 4. augmentation

md(r"""
## 4. Data augmentation

During training, every volume is changed randomly each time it is drawn (grading point 4). So the network sees slightly different images every epoch and memorises the training set less. We chose the transforms with three rules:

- **The label must stay correct.** Age shows up as brain shrinkage and larger ventricles, so we do not use elastic deformation, which would fake or hide exactly that. Head size is a cue for sex, so scaling stays small (±5 %).
- **Only realistic variation.** Geometric: the head lies a bit differently in the scanner → small rotations and shifts (the registration already removes most of it), and a left-right flip, because the brain is roughly symmetric and age and sex do not depend on the side. Photometric: other scanners give other contrast, smooth brightness gradients (bias field) and noise → gamma contrast, bias field, noise and blur. This also works against the scanner contrast that is still visible after preprocessing (section 2.3).
- **Only during training.** Validation and test data are never augmented.

One technical detail: in the preprocessed volumes the air is −3. The transforms work on a shifted copy where the air is 0, so that rotations fill the new corners with air and the bias field leaves the air dark. At the end the shift is undone.

The next cell contains the augmentation code, followed by four random augmentations of one scan.
""")
module("src/brainage/augment.py", "augmentation")

code(r'''
example = subjects[(subjects.split != "test") & (subjects.age > 70)].iloc[0]
volume = torch.from_numpy(np.load(CACHE_DIR / example.cache).astype(np.float32))[None]
augment = train_transforms()
fig, axes = plt.subplots(2, 5, figsize=(13, 5.2))
for col in range(5):
    img = (volume if col == 0 else augment(volume))[0].numpy()
    axes[0, col].imshow(img[img.shape[0] // 2].T, cmap="gray", origin="lower", vmin=BACKGROUND_VALUE, vmax=3)
    axes[1, col].imshow(img[:, :, img.shape[2] // 2].T, cmap="gray", origin="lower", vmin=BACKGROUND_VALUE, vmax=3)
    axes[0, col].set_title("original" if col == 0 else f"augmented {col}")
for ax in axes.flat:
    ax.set(xticks=[], yticks=[])
fig.suptitle(f"IXI{example.ixi_id:03d}, {example.age:.0f} y: one scan, four random augmentations", y=1.01)
save(fig, "4_augmentation")
plt.show()
''')

md(r"""
**Journal.** The augmentation moves and rotates the image a bit, mirrors it and changes the brightness and contrast. The shape of the brain and the size of the ventricles stay the same as in the original, so the age label is still correct. Validation and test images are never augmented. In parameter study P3 we turned the augmentation off to see how much it actually helps (section 9).
""")

# ============================================================================= 5. loss

md(r"""
## 5. Loss function

Our network has two outputs, so the loss has two parts (grading point 5):

| Task | Output | Activation | Loss |
|---|---|---|---|
| Age (regression) | 1 neuron | none (linear) | L1 (= MAE) |
| Sex (2 classes) | 1 neuron (logit) | sigmoid, inside the loss | binary cross-entropy (`BCEWithLogitsLoss`) |

- **L1 instead of MSE:** MSE squares the error, so an error of 4 years counts 16 times as much as an error of 1 year, and a few unusual subjects would pull the whole model. L1 also optimises our reported metric (MAE) directly.
- **Logits into the loss:** `BCEWithLogitsLoss` applies the sigmoid itself, which is numerically more stable than applying it in the network.
- The age target is standardised (section 2.4), so both parts of the loss have a similar size at the start. The weight `sex_weight` (0.5) balances them.

The next cell contains the loss code, followed by a small example.
""")
module("src/brainage/losses.py", "loss")

code(r'''
scaler0 = AgeScaler.fit(train0.age)
loss_fn = AgeSexLoss(sex_weight=0.5)
ages, sex = torch.tensor([25.0, 75.0]), torch.tensor([1.0, 0.0])
for name, age_pred, logit in [("perfect", ages, torch.tensor([8.0, -8.0])),
                              ("mean age, unsure sex", torch.full((2,), train0.age.mean()), torch.zeros(2)),
                              ("10 y off, wrong sex", ages + 10, torch.tensor([-3.0, 3.0]))]:
    p = loss_fn(scaler0.transform(age_pred), logit, scaler0.transform(ages), sex)
    print(f"{name:22s} total {p['total']:.3f}  age {p['age']:.3f}  sex {p['sex']:.3f}")
''')

md(r"""
**Journal.** Our loss is the sum of two parts: L1 for the age and binary cross-entropy (with logits) for the sex. We took L1 and not MSE because the MAE is our main metric, and because with MSE a few subjects with very large errors would have a big influence on the training. BCE is the standard loss for binary classification. We weight the sex part with 0.5, because sex is much easier to learn than age and we did not want it to dominate. The small example above shows that the loss behaves as expected: a perfect prediction gives almost 0, guessing the mean age is clearly worse, and being 10 years off with the wrong sex is the worst.
""")

# =========================================================================== 6 + 7 models

md(r"""
## 6. Baseline: existing model and 7. Own model

Both networks have the same structure: a 3D backbone that turns the volume into features, and two small heads on top (age in years and the sex logit).

- **Existing model (grading point 6):** MONAI's 3D ResNet-18 with weights from MedicalNet, which was pretrained on 23 3D medical datasets. The weights are downloaded automatically on first use.
- **Own model (grading point 7):** a small CNN in the style of SFCN ("Simple Fully Convolutional Network", Peng et al., 2021), which was designed for brain age. It has five blocks of 3×3×3 convolution → BatchNorm → max-pooling → ReLU, then a 1×1×1 convolution, global average pooling and dropout. It has 2.95 M parameters, compared to 33 M for the ResNet-18.

The next cell contains the code of both models; the cells after it count the parameters and show the output shape after every block.
""")
module("src/brainage/models.py", "models")

code(r'''
x = torch.zeros(1, 1, 96, 120, 88)
for name, model in [("3D ResNet-18 (grading point 6)", resnet18_age_sex()), ("SFCN-style (grading point 7)", SFCNAgeSex())]:
    model.eval()
    with torch.no_grad():
        a, s = model(x)
    print(f"{name:32s} {count_parameters(model) / 1e6:5.1f} M parameters, outputs {tuple(a.shape)} and {tuple(s.shape)}")
''')

code(r'''
# Architecture of both networks: output shape after every main block for one input volume (1 x 96 x 120 x 88).
for name, model in [("3D ResNet-18 (MedicalNet)", resnet18_age_sex()), ("Own model (SFCN-style)", SFCNAgeSex())]:
    print(f"{name}: {count_parameters(model) / 1e6:.1f} M parameters")
    display(pd.DataFrame(layer_table(model)))
''')

md(r"""
**Journal.** *Grading point 6 (existing model):* we use a 3D ResNet-18. It is an established architecture with skip connections, and there are MedicalNet weights that were pretrained on 23 3D medical datasets, so we can try transfer learning. The pretrained backbone gets a small learning rate (1e-4) and the new heads a bigger one (1e-3).

*Grading point 7 (own model):* our own network is based on the idea of SFCN (Peng et al., 2021), a small network that was made for brain age. We built it ourselves in PyTorch: five blocks of 3×3×3 convolution → BatchNorm → max-pooling → ReLU, then a 1×1×1 convolution, global average pooling and dropout 0.5. Compared to the paper we changed a few things for our task: two heads (age and sex) instead of one, our input size of 96 × 120 × 88, and normal regression with L1 instead of the age bins the paper uses. The tables above show how the image gets smaller and the number of channels grows from block to block. With 2.95 M instead of 33 M parameters it should overfit less on only about 358 training subjects per fold. To check whether this size really fits our data, we also trained a version with half the channels and a version with one block less (section 9.2). Both models use the same heads, data and training, so the comparison in section 8 is fair.
""")

# =========================================================================== training

md(r"""
## Training

This part contains the code for training one cross-validation fold. In every epoch the model is trained with augmentation and the balanced sampler, then validated without augmentation. A clean training loop needs:

- the five parts of a training step: reset the gradients, forward pass, loss, backward pass, optimiser step;
- `model.train()` during training and `model.eval()` during validation (important because of BatchNorm and dropout);
- early stopping on the validation metric, keeping the best checkpoint;
- fixed seeds, and code that runs on any device;
- mixed precision and gradient accumulation, because 3D volumes need a lot of GPU memory.

Everything a run produces is saved in `runs/<name>/fold<k>/`:

| File | Content |
|---|---|
| `config.json` | all settings of the run |
| `history.csv` | one row per epoch: losses, metrics, learning rate, time |
| `best.pt` | weights of the epoch with the lowest validation balanced MAE |
| `last.pt` | the full state after the last epoch, to continue after a Colab disconnect |
| `val_predictions.csv` | predictions of `best.pt` for the validation fold |

The next cell only defines the training functions; the training itself starts after the experiment table below.
""")
module("src/brainage/train.py", "training loop")
md(r"""
### Evaluation helpers

These functions are used after training (sections 8 and 10):

- `out_of_fold` collects the validation predictions of all five folds. So every one of the 448 development subjects is predicted exactly once, by a model that never saw it. This is the fair basis for comparing models and settings.
- `fit_bias_correction`: brain-age models pull their predictions toward the mean age (old people too young, young people too old). A linear correction, fitted only on the out-of-fold predictions and never on the test set, removes this systematic part: if predicted = a · true + b, then corrected = (predicted − b) / a.
- `predict_test` averages the five fold models on the test set (ages averaged, sex probabilities averaged). It is run only once, at the very end.
""")
module("src/brainage/evaluate.py", "evaluation")
md(r"""
### Analysis helpers (used in sections 8, 10 and 11)

These functions are used for the error analysis (grading point 10) and for Grad-CAM (section 11). They work on any table with one row per subject (out-of-fold or test predictions):

| Function | What it does |
|---|---|
| `with_errors` | adds the signed and absolute age error and the predicted sex |
| `worst_cases` | the largest age errors, so we can look at these scans |
| `error_by` | mean error and MAE per group. A positive mean error in the young groups and a negative one in the old groups is the pull toward the mean age |
| `site_check` | mean error per site *within* each age group. If one scanner were predicted younger at the same true age, the model would use the scanner as a shortcut |
| `sex_mistakes` | the subjects whose sex was predicted wrong |
| `head_volume`, `size_baseline` | how well does head size alone predict the sex? If size alone is almost as good as the CNN, the CNN probably also mostly uses the size |
| `paired_comparison` | are two models really different, or is it chance? Both predicted the same subjects, so we compare their errors subject by subject (Wilcoxon test and bootstrap) |
| `gradcam` | Grad-CAM map for the age or the sex output (section 11) |
""")
module("src/brainage/analysis.py", "error analysis, model comparison and Grad-CAM")

md(r"""
### Experiments

| Run | Folds | What it answers |
|---|---|---|
| `F1_resnet18_medicalnet` | 0–4 | final ResNet-18 with MedicalNet weights (grading points 6, 8) |
| `F2_sfcn` | 0–4 | final own model (grading points 7, 8) |
| `P0_resnet18_medicalnet` | 0 | reference for the parameter studies (40 epochs) |
| `P1_resnet18_scratch` | 0 | transfer learning: does pretraining help? |
| `P2_lr_low` | 0 | learning rate: heads 3e-4, backbone 3e-5 |
| `P3_no_augmentation` | 0 | augmentation: what happens without it? |
| `P4_seed43` | 0 | P0 with another seed: how much do results move by chance? |
| `P5_batch4` | 0 | batch size 4 instead of 8 |
| `P6_batch16` | 0 | batch size 16 instead of 8 |
| `S1_sfcn_half_width` | 0 | own model with half the channels (0.7 M parameters) |
| `S2_sfcn_4_blocks` | 0 | own model with one block less (1.2 M parameters) |

The same for all runs: AdamW (weight decay 1e-4), 5 warm-up epochs and then cosine decay, batch size 8 (except P5 and P6), mixed precision, loss L1(age) + 0.5 × BCE(sex), balanced sampling and seed 42. Early stopping: we stop after 25 epochs without improvement of the validation balanced MAE, but never before epoch 30 (for the 40-epoch studies: 15 and 15). Networks trained from scratch use learning rate 3e-4, because in our first test runs 1e-3 made the BatchNorm results in evaluation mode unstable. The S runs use the same settings as `F2_sfcn`, so we can compare them with fold 0 of `F2_sfcn`. We trained the final ResNet-18 runs on a free Colab T4 and all other runs on a Colab Pro A100 (the epoch times in section 9 are from the A100).
""")

code(r'''
FINAL = dict(epochs=60, patience=25, min_epochs=30)
STUDY = dict(epochs=40, patience=15, min_epochs=15)
EXPERIMENTS = {
    "F1_resnet18_medicalnet": (dict(model="resnet18", pretrained=True, **FINAL), [0, 1, 2, 3, 4]),
    "F2_sfcn": (dict(model="sfcn", pretrained=False, lr=3e-4, dropout=0.5, **FINAL), [0, 1, 2, 3, 4]),
    "P0_resnet18_medicalnet": (dict(model="resnet18", pretrained=True, **STUDY), [0]),
    "P1_resnet18_scratch": (dict(model="resnet18", pretrained=False, lr=3e-4, **STUDY), [0]),
    "P2_lr_low": (dict(model="resnet18", pretrained=True, lr=3e-4, backbone_lr=3e-5, **STUDY), [0]),
    "P3_no_augmentation": (dict(model="resnet18", pretrained=True, aug_strength=0.0, **STUDY), [0]),
    "P4_seed43": (dict(model="resnet18", pretrained=True, seed=43, **STUDY), [0]),
    "P5_batch4": (dict(model="resnet18", pretrained=True, batch_size=4, **STUDY), [0]),
    "P6_batch16": (dict(model="resnet18", pretrained=True, batch_size=16, **STUDY), [0]),
    "S1_sfcn_half_width": (dict(model="sfcn", pretrained=False, lr=3e-4, dropout=0.5,
                                channels=(16, 32, 64, 128, 128), **FINAL), [0]),
    "S2_sfcn_4_blocks": (dict(model="sfcn", pretrained=False, lr=3e-4, dropout=0.5,
                              channels=(32, 64, 128, 256), **FINAL), [0]),
}
ROLES = {"A": ["F1_resnet18_medicalnet"], "B": ["F2_sfcn"],
         "C": ["P0_resnet18_medicalnet", "P1_resnet18_scratch", "P2_lr_low", "P3_no_augmentation", "P4_seed43"],
         "D": ["P5_batch4", "P6_batch16", "S1_sfcn_half_width", "S2_sfcn_4_blocks"],
         "ALL": list(EXPERIMENTS), "NONE": []}
FINAL_CANDIDATES = ["F1_resnet18_medicalnet", "F2_sfcn"]
STUDY_RUNS = ["P0_resnet18_medicalnet", "P1_resnet18_scratch", "P2_lr_low", "P3_no_augmentation", "P4_seed43",
              "P5_batch4", "P6_batch16"]
DESIGN_RUNS = ["F2_sfcn", "S1_sfcn_half_width", "S2_sfcn_4_blocks"]  # fold 0 of each

if SMOKE_TEST:  # tiny runs that only check that every cell works
    EXPERIMENTS = {name: ({**cfg, "epochs": 2, "min_epochs": 1, "patience": 5, "limit": 16, "batch_size": 4,
                           "pretrained": False}, folds) for name, (cfg, folds) in EXPERIMENTS.items()}


def config_for(name, fold):
    cfg, _ = EXPERIMENTS[name]
    # Augmentation runs on the GPU, so loading needs no worker processes (and cannot hang in them).
    return TrainConfig(name=name, fold=fold, max_minutes=MAX_MINUTES, num_workers=0, gpu_augment=True, **cfg)
''')

code(r'''
t0 = time.time()
for name in ROLES[ROLE]:
    for fold in EXPERIMENTS[name][1]:
        cfg = config_for(name, fold)
        if is_finished(cfg, RUNS_DIR):
            print(f"{cfg.run_dir_name}: finished")
            continue
        if (time.time() - t0) / 60 > MAX_MINUTES:
            print("Time budget used up - run this cell again in a new session to continue")
            break
        train_fold(cfg, subjects, CACHE_DIR, RUNS_DIR, verbose=True)
''')

# ===================================================================== 8. performance

md(r"""
## 8. Performance analysis and comparison

We compare the models on their **out-of-fold predictions**. This means that every one of the 448 development subjects is predicted exactly once, by the model of the fold that did not see it during training. The test set stays closed until the very end.
""")

code(r'''
def finished_runs(names, n_folds):
    return [n for n in names if all((RUNS_DIR / n / f"fold{f}" / "val_predictions.csv").exists() for f in range(n_folds))]


def plot_curves(name):
    folds = sorted(p.name for p in (RUNS_DIR / name).glob("fold*") if (p / "history.csv").exists())
    fig, axes = plt.subplots(1, 3, figsize=(15, 3.6))
    for f in folds:
        h = pd.read_csv(RUNS_DIR / name / f / "history.csv")
        line = axes[0].plot(h["epoch"], h["train age loss"], label=f"{f} train")[0]
        axes[0].plot(h["epoch"], h["val age loss"], ls="--", color=line.get_color(), label=f"{f} val")
        axes[1].plot(h["epoch"], h["val balanced MAE"], label=f)
        axes[2].plot(h["epoch"], h["val sex balanced accuracy"], label=f)
    axes[0].set(title="Age loss (L1, standardised)", xlabel="epoch")
    axes[1].set(title="Validation balanced MAE (years)", xlabel="epoch")
    axes[2].set(title="Validation sex balanced accuracy", xlabel="epoch")
    for ax in axes:
        ax.legend(fontsize=7, frameon=False)
    fig.suptitle(name, y=1.02)
    save(fig, f"8_curves_{name}")
    plt.show()


final_runs = finished_runs(FINAL_CANDIDATES, 5)
for name in final_runs:
    plot_curves(name)
if final_runs:
    comparison = compare_runs(RUNS_DIR, final_runs)
    display(comparison[["balanced MAE", "MAE", "RMSE", "r", "mean error", "sex balanced accuracy", "sex sensitivity",
                        "sex specificity", "sex ROC-AUC", "n"]])
    BEST = comparison["balanced MAE"].astype(float).idxmin()
    print("Best model on out-of-fold data:", BEST)
else:
    BEST = None
    print("No final run with all 5 folds yet")
''')

code(r'''
if BEST:
    oof = out_of_fold(RUNS_DIR / BEST)
    for name, table in report(oof).items():
        print(name)
        display(table)
    corr = fit_bias_correction(oof)
    fig, ax = plt.subplots(figsize=(5.5, 5.5))
    for site in SITES:
        part = oof[oof.site == site]
        ax.scatter(part.age, part.age_pred, s=10, alpha=0.6, color=SITE_COLORS[site], label=site)
    ax.plot([18, 90], [18, 90], color="grey", ls="--", label="perfect")
    ax.plot([18, 90], [corr.slope * 18 + corr.intercept, corr.slope * 90 + corr.intercept], color="black",
            label=f"fit, slope {corr.slope:.2f}")
    ax.set(xlabel="True age (years)", ylabel="Predicted age (years)", title=f"Out-of-fold predictions: {BEST}")
    ax.legend(frameon=False)
    save(fig, "8_oof_scatter")
    plt.show()
''')

code(r'''
# Sex: confusion matrix, sensitivity / specificity and ROC curve (out-of-fold)
from sklearn.metrics import confusion_matrix, roc_curve

if BEST:
    oof = out_of_fold(RUNS_DIR / BEST)
    y_true, y_pred = (oof.sex == "female").astype(int), (oof.sex_prob >= 0.5).astype(int)
    print(f"Confusion matrix, {BEST}, out-of-fold (female = positive class):")
    display(pd.DataFrame(confusion_matrix(y_true, y_pred, labels=[1, 0]),
                         index=["true female", "true male"], columns=["predicted female", "predicted male"]))
    fig, ax = plt.subplots(figsize=(4.8, 4.8))
    for name in final_runs:
        part = out_of_fold(RUNS_DIR / name)
        m = sex_metrics(part)
        fpr, tpr, _ = roc_curve(part.sex == "female", part.sex_prob)
        ax.plot(fpr, tpr, label=f"{name}: AUC {m['ROC-AUC']:.4f}, sens. {m['sensitivity']:.3f}, spec. {m['specificity']:.3f}")
    ax.plot([0, 1], [0, 1], color="grey", ls="--", label="chance")
    ax.set(xlabel="1 - specificity (men predicted as female)", ylabel="sensitivity (women found)",
           title="ROC curve for sex, out-of-fold")
    ax.legend(frameon=False, fontsize=7, loc="lower right")
    save(fig, "8_sex_roc")
    plt.show()

if {"F1_resnet18_medicalnet", "F2_sfcn"} <= set(final_runs):
    print("Is the difference between the two models real or just chance? a = ResNet-18, b = own model, same subjects")
    display(paired_comparison(out_of_fold(RUNS_DIR / "F1_resnet18_medicalnet"),
                              out_of_fold(RUNS_DIR / "F2_sfcn")).map(lambda v: f"{v:.4g}").to_frame("value"))
''')

md(r"""
**Journal – comparison** (out-of-fold, 448 subjects)

| | ResNet-18 (MedicalNet) | Own SFCN-style model |
|---|---|---|
| balanced MAE | 6.58 y | **5.54 y** |
| MAE / RMSE | 6.61 y / 8.39 y | 5.48 y / 7.08 y |
| Pearson r | 0.86 | 0.90 |
| sex balanced accuracy | 98 % | 98 % |
| sex sensitivity / specificity | 100 % / 97 % | 100 % / 97 % |
| sex ROC-AUC | 1.00 | 1.00 |

- Both models are much better than the trivial baselines (15.0 y and 50 %). The SFCN has 63 % less error than always guessing the mean age.
- **Sex:** with the SFCN only 7 of 448 subjects get the wrong sex: 1 of 248 women and 6 of 200 men (confusion matrix above). So the model makes more mistakes with men than with women, but both values are high. We look at these 7 cases in section 10.
- **Is the SFCN really better or was it luck?** Both models predict the same 448 subjects, so we can compare them pair by pair. The SFCN is 1.04 y better in balanced MAE, the bootstrap 95 % interval is 0.61 to 1.46 y (it does not include 0), the SFCN is closer to the true age for 60 % of the subjects, and the Wilcoxon test gives p = 5·10⁻⁷. So the difference is not just chance.
- **Learning curves:** in the first ~35 epochs the validation error jumps a lot (single epochs up to 24 y for the ResNet and 45 y for the SFCN). We think this comes from the BatchNorm statistics with small batches (8) and a high learning rate. When the cosine schedule lowers the learning rate, the curves become calm. Training and validation loss end at about the same level (0.4–0.5), so we do not see overfitting in 60 epochs. The best epochs are in the last third, so a bit longer training might still help.
- **Our choice: SFCN.** It has the lower out-of-fold balanced MAE (this was our rule before training) and it needs 11× fewer parameters. Transfer learning from MedicalNet did not help in our case (see P1 in section 9).
""")

# ================================================================ 9. parameter studies

md(r"""
## 9. Parameter studies

### 9.1 Training parameters (ResNet-18)

We always change only one thing compared to the reference run `P0` (same fold, same 40 epochs, same seed). `P4_seed43` has exactly the same settings as `P0`, only another seed. So the difference between `P0` and `P4` shows how much the result changes just by chance. We call this the **noise floor**: if a change is smaller than that, we cannot say that it really has an effect.
""")

code(r'''
rows = {}
for name in STUDY_RUNS:
    path = RUNS_DIR / name / "fold0" / "history.csv"
    if not path.exists():
        continue
    h = pd.read_csv(path)
    best = h.loc[h["val balanced MAE"].idxmin()]
    rows[name] = {"best epoch": int(best["epoch"]), "balanced MAE": best["val balanced MAE"], "MAE": best["val MAE"],
                  "sex bal. acc.": best["val sex balanced accuracy"], "sex AUC": best["val sex ROC-AUC"],
                  "epochs run": len(h)}
studies = pd.DataFrame(rows).T
if len(studies):
    if {"P0_resnet18_medicalnet", "P4_seed43"} <= set(studies.index):
        noise = abs(studies.loc["P0_resnet18_medicalnet", "balanced MAE"] - studies.loc["P4_seed43", "balanced MAE"])
        print(f"Noise floor (P0 vs. seed 43): {noise:.2f} years")
    if "P0_resnet18_medicalnet" in studies.index:
        studies["vs. P0"] = studies["balanced MAE"] - studies.loc["P0_resnet18_medicalnet", "balanced MAE"]
    display(studies)
    fig, ax = plt.subplots(figsize=(8, 3.2))
    studies["balanced MAE"].astype(float).plot.barh(ax=ax, color="#4C72B0")
    ax.set(xlabel="Validation balanced MAE, fold 0 (years, lower is better)", title="Parameter studies")
    save(fig, "9_parameter_studies")
    plt.show()
else:
    print("No parameter study finished yet")
''')

md(r"""
**Journal – parameter studies** (ResNet-18, fold 0, 40 epochs; reference P0 = 7.79 y)

| Run | What we changed | Balanced MAE vs P0 | What we learn |
|---|---|---|---|
| P1 | no pretraining (from scratch) | −0.35 y | a bit better than with MedicalNet weights. The pretrained features (from segmentation tasks) do not help for age with only about 358 training subjects per fold |
| P2 | learning rates divided by 3 | −0.08 y | inside the noise floor, so the learning rate was not a problem |
| P3 | no augmentation | +0.50 y | clearly worse. The best epoch is already epoch 9 and early stopping ends the run at epoch 25: without augmentation the network overfits very fast |
| P4 | only another seed (43) | −0.20 y | this is our **noise floor**: differences smaller than ~0.2 y can be pure chance |
| P5 | batch size 4 | +0.15 y | inside the noise floor |
| P6 | batch size 16 | +0.08 y | inside the noise floor |

The most important result is P3: augmentation is the setting that matters most. Batch size (4, 8 or 16) and a smaller learning rate make no real difference. With the warm-up and the cosine schedule even batch 4 trains fine. Batch 16 was a bit faster per epoch on the A100 (12.3 s vs 13.3 s for batch 4).

Limitation: every setting was trained only once on one fold, and our noise floor comes from only one pair of runs. So it is only a rough estimate.
""")

md(r"""
### 9.2 Design of our own model (width and depth)

Is our own model too big, too small or about right for about 358 training subjects per fold? We trained two smaller versions on fold 0 with exactly the same settings as `F2_sfcn` (60 epochs, seed 42) and compare them with fold 0 of `F2_sfcn`.
""")

code(r'''
rows, curves = {}, {}
for name in DESIGN_RUNS:
    folder = RUNS_DIR / name / "fold0"
    if not (folder / "history.csv").exists():
        continue
    h = pd.read_csv(folder / "history.csv")
    channels = tuple(json.loads((folder / "config.json").read_text()).get("channels", (32, 64, 128, 256, 256)))
    best = h.loc[h["val balanced MAE"].idxmin()]
    rows[name] = {"channels per block": str(channels), "parameters (M)": count_parameters(SFCNAgeSex(channels=channels)) / 1e6,
                  "best epoch": int(best["epoch"]), "balanced MAE": best["val balanced MAE"], "MAE": best["val MAE"],
                  "sex bal. acc.": best["val sex balanced accuracy"], "epochs run": len(h)}
    curves[name] = h
design = pd.DataFrame(rows).T
if len(design):
    if "F2_sfcn" in design.index:
        design["vs. F2_sfcn"] = design["balanced MAE"].astype(float) - float(design.loc["F2_sfcn", "balanced MAE"])
    display(design)
    fig, ax = plt.subplots(figsize=(8, 3.4))
    for name, h in curves.items():
        ax.plot(h["epoch"], h["val balanced MAE"].rolling(5, min_periods=1).mean(), label=name)
    ax.set(xlabel="epoch", ylabel="balanced MAE (years)", ylim=(4, 16),
           title="Validation balanced MAE, fold 0 (moving average over 5 epochs)")
    ax.legend(frameon=False)
    save(fig, "9_design_study")
    plt.show()
else:
    print("No design run finished yet")
''')

md(r"""
**Journal – design of our own model** (fold 0, 60 epochs; noise floor ~0.2 y from 9.1)

| Run | Channels per block | Parameters | Balanced MAE | vs F2 |
|---|---|---|---|---|
| F2_sfcn (our model) | 32, 64, 128, 256, 256 | 2.95 M | 5.96 y | – |
| S1: half width | 16, 32, 64, 128, 128 | 0.74 M | 6.12 y | +0.16 y |
| S2: only 4 blocks | 32, 64, 128, 256 | 1.18 M | 6.80 y | +0.84 y |

- **Width:** with half the channels (4× fewer parameters) the result is only 0.16 y worse, which is inside the noise floor. So the model could be even smaller. We kept the original width because it was a little better and training is fast anyway.
- **Depth:** with only 4 blocks the error is 0.84 y higher, much more than the noise floor. After 4 blocks the feature map is still 6 × 7 × 5 voxels and every output only "sees" a part of the brain. With the 5th block the network sees a bigger part of the brain at once. We think this is why depth matters more than width here.
- The sex results are almost the same for all three versions (97–100 % balanced accuracy).
- Conclusion for the design: our 5-block model was a good choice. Making it deeper would probably not help much, because the input (96 × 120 × 88) is already reduced to 3 × 3 × 2 after 5 poolings.
""")

# ===================================================================== 10. error analysis

md("## 10. Error analysis\n\nWhere does the model make mistakes, and why? The helper functions are defined in the training section (analysis helpers).")

code(r'''
if BEST:
    oof = out_of_fold(RUNS_DIR / BEST)
    e = with_errors(oof)
    display(error_by(oof, "age_group"))
    display(error_by(oof, "site"))
    display(error_by(oof, "sex"))
    print("Mean signed error (predicted - true) per age group and site:")
    display(site_check(oof).round(1))
    print("Largest errors:")
    worst = worst_cases(oof, 10)
    display(worst)

    fig, axes = plt.subplots(1, 2, figsize=(13, 4))
    for site in SITES:
        part = e[e.site == site]
        axes[0].scatter(part.age, part.error, s=10, alpha=0.6, color=SITE_COLORS[site], label=site)
    axes[0].axhline(0, color="grey", lw=1)
    axes[0].set(xlabel="True age (years)", ylabel="Predicted - true (years)", title="Error vs. age (pull toward the mean?)")
    axes[0].legend(frameon=False)
    e.boxplot(column="error", by="site", ax=axes[1], grid=False)
    axes[1].axhline(0, color="grey", lw=1)
    axes[1].set(title="Error per site", xlabel="", ylabel="Predicted - true (years)")
    fig.suptitle("")
    save(fig, "10_errors")
    plt.show()

    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6))
    for ax, r in zip(axes, worst.head(3).itertuples()):
        vol = np.load(CACHE_DIR / f"IXI{r.ixi_id:03d}.npy").astype(np.float32)
        ax.imshow(vol[vol.shape[0] // 2].T, cmap="gray", origin="lower", vmin=BACKGROUND_VALUE, vmax=3)
        ax.set(title=f"IXI{r.ixi_id:03d} ({r.site}): {r.age:.0f} y, predicted {r.age_pred:.0f} y", xticks=[], yticks=[])
    save(fig, "10_worst_cases")
    plt.show()
''')

md(r"""
### Wrongly classified sex

Which subjects got the wrong sex, and could head size explain it? To check this, we also predict the sex only from the head volume (logistic regression, trained per fold like the CNN). If head size alone is almost as good as the CNN, the CNN probably also uses mostly the size.
""")

code(r'''
dev = subjects[subjects.split != "test"].copy()
dev["fold"] = dev.split.str[-1].astype(int)
dev["head_volume"] = head_volume(CACHE_DIR, dev.cache, BACKGROUND_VALUE)
print("Head volume in litres (inside the head mask, rigid registration keeps the real size):")
display(dev.groupby("sex").head_volume.describe()[["count", "mean", "std", "min", "max"]].round(2))

if BEST:
    oof = out_of_fold(RUNS_DIR / BEST)
    display(pd.DataFrame({"head volume only": size_baseline(dev), f"CNN ({BEST})": pd.Series(sex_metrics(oof))}).round(3))
    mistakes = sex_mistakes(oof).merge(dev[["ixi_id", "head_volume"]], on="ixi_id")
    print(f"{len(mistakes)} of {len(oof)} subjects got the wrong sex (out-of-fold):")
    display(mistakes)

    fig, axes = plt.subplots(1, 1 + min(len(mistakes), 4), figsize=(3.6 * (1 + min(len(mistakes), 4)), 3.6), squeeze=False)
    ax = axes[0, 0]
    for sex in ("female", "male"):
        ax.hist(dev.loc[dev.sex == sex, "head_volume"], bins=30, alpha=0.6, color=SEX_COLORS[sex], label=sex)
    for v in mistakes.head_volume:
        ax.axvline(v, color="black", lw=1)
    ax.set(xlabel="Head volume (litres)", ylabel="Subjects", title="Head volume (black: wrong sex)")
    ax.legend(frameon=False)
    for ax, r in zip(axes[0, 1:], mistakes.head(4).itertuples()):
        vol = np.load(CACHE_DIR / f"IXI{r.ixi_id:03d}.npy").astype(np.float32)
        ax.imshow(vol[:, :, vol.shape[2] // 2].T, cmap="gray", origin="lower", vmin=BACKGROUND_VALUE, vmax=3)
        ax.set(title=f"IXI{r.ixi_id:03d} ({r.site}), {r.age:.0f} y\ntrue {r.sex}, predicted {r.sex_pred} ({r.confidence:.2f})",
               xticks=[], yticks=[])
    fig.tight_layout()
    save(fig, "10_sex_mistakes")
    plt.show()
''')

md(r"""
### Final evaluation on the test set

Run **once**, at the very end, for the model chosen on out-of-fold data (`BEST`). Ensemble of the five fold models; reported raw and with the linear bias correction fitted on the out-of-fold predictions.
""")

code(r'''
if RUN_TEST and BEST:
    result = final_report(RUNS_DIR / BEST, subjects, CACHE_DIR, DEVICE)
    result["predictions"].to_csv(RUNS_DIR / BEST / "test_predictions.csv", index=False)
    print(result["correction"])
    for variant in ("raw", "corrected"):
        print(f"===== test set, {variant} =====")
        for name, table in result[variant].items():
            print(name)
            display(table)
elif (RUNS_DIR / str(BEST) / "test_predictions.csv").exists():
    test_pred = pd.read_csv(RUNS_DIR / BEST / "test_predictions.csv")
    print("Saved test predictions of", BEST, "(evaluated once; shown again without re-running the models)")
    for variant, frame in (("raw", test_pred), ("corrected", test_pred.assign(age_pred=test_pred.age_pred_corrected))):
        print(f"===== test set, {variant} =====")
        for name, table in report(frame).items():
            print(name)
            display(table)
else:
    print("Test set not evaluated yet (set RUN_TEST = True once all final runs are finished)")
''')

md(r"""
**Journal – error analysis** (out-of-fold predictions of the SFCN, 448 subjects; test set at the end)

- **Pull toward the mean age:** young people are predicted too old (mean error +4.7 y for 20–29) and old people too young (−4.2 y for 70+). This is a known problem in brain age models. The bias correction (slope 0.84, intercept 8.3, fitted only on out-of-fold data) removes this on the test set (20–29: −0.2 y, 70+: +0.3 y), but the test balanced MAE goes up from 5.08 to 5.58 y. The reason is that the correction also makes the random error 19 % bigger. This is why we report the raw result as our main result.
- **Sites:** MAE Guys 5.39 y, HH 5.70 y, IOP 5.32 y, mean error 0.0 / +1.4 / +0.2 y. Inside the age groups, the differences between the sites change sign (e.g. IOP −7.7 y at 60–69 but +0.8 y at 30–39), and the groups are small (only 55 IOP subjects). So we do not see a systematic scanner effect and no sign of a site shortcut.
- **Largest age errors (17–24 y):** 8 of the 10 are young adults (20–41 y) who are predicted 17–24 years too old, 7 of the 10 are women, and they come from all three sites. We do not know if these brains really look older or if the scans have a quality problem. At the start we checked that every ID belongs to the right image and looked at the scans in ITK-SNAP for the image quality, so a mix-up of labels is unlikely. To find out, we would have to look at these particular scans again in detail.
- **Wrong sex (7 of 448):** 6 men predicted as women and 1 woman predicted as man. All 7 are close to the decision line (confidence 50–64 %), so the model was not sure. The men that were predicted as women all have a small head for a man (3.17–3.55 L, the male mean is 3.61 L), and the woman predicted as man (IXI370) has the biggest head of all women (3.85 L). So the head size clearly plays a role in the mistakes.
- **Does the CNN only measure head size?** Only head volume in a logistic regression already gives 88 % balanced accuracy (sensitivity 91 %, specificity 84 %, AUC 0.95). So head size is a strong hint, and this is why we used rigid and not affine registration. But the CNN reaches 98 % and AUC 1.00, so it must use more than only the size.
- **Test set** (evaluated once, average of the 5 fold models): balanced MAE 5.08 y, MAE 4.95 y, RMSE 6.49 y, r 0.92, sex balanced accuracy 99 % (sensitivity 100 %, specificity 98 %), AUC 1.00. Only one test subject got the wrong sex: IXI278, a 20-year-old man from HH, with exactly 50 % probability. The test result is a bit better than out-of-fold (5.54 y), which makes sense because averaging five models reduces the error. Per site: Guys 4.45 y, HH 5.46 y, IOP 6.10 y (only 13 subjects).
""")

# ============================================================================ 11. Grad-CAM

md(r"""
## 11. Bonus: explainability with Grad-CAM

Which regions does the network use? Grad-CAM takes the feature maps of one convolutional block, weights them by their gradient with respect to one output and scales the result up to the size of the volume (MONAI `GradCAM`). We use the output of block 4 (6 × 7 × 5 voxels). The output of block 5 (3 × 3 × 2 voxels) would be too coarse to show anything. For **age** the map shows the regions that push the predicted age up, for **sex** the regions that push the prediction toward "female". We show it for a young man and an old woman from the validation set of fold 0, with the fold-0 model of the best run. All slices use the same colour scale from 0 to 1, where 1 is the most important region. We scale the map ourselves: MONAI's default scaling does it the other way round (largest value → 0, smallest → 1), see the journal below.
""")

code(r'''
if BEST:
    model, _ = load_fold_model(RUNS_DIR / BEST, 0, DEVICE)
    _, val_fold0 = fold_frames(subjects, 0)
    chosen = [val_fold0.loc[(val_fold0.age - a).abs().idxmin()] for a in (25, 75)]
    for target in ("age", "sex"):
        fig, axes = plt.subplots(len(chosen), 3, figsize=(11, 3.6 * len(chosen)))
        for row, subj in zip(axes, chosen):
            vol = torch.from_numpy(np.load(CACHE_DIR / subj.cache).astype(np.float32))[None]
            heat = gradcam(model, vol, target=target)
            img = vol[0].numpy()
            cx, cy, cz = (s // 2 for s in img.shape)
            for ax, (im, hm, t) in zip(row, [(img[cx].T, heat[cx].T, "sagittal"), (img[:, cy].T, heat[:, cy].T, "coronal"),
                                             (img[:, :, cz].T, heat[:, :, cz].T, "axial")]):
                ax.imshow(im, cmap="gray", origin="lower", vmin=BACKGROUND_VALUE, vmax=3)
                ax.imshow(hm, cmap="jet", alpha=0.35, origin="lower", vmin=0, vmax=1)  # same 0-1 scale for every slice
                ax.set(title=t, xticks=[], yticks=[])
            row[0].set_ylabel(f"IXI{subj.ixi_id:03d}\n{subj.age:.0f} y, {subj.sex}", rotation=0, ha="right", va="center")
        fig.suptitle(f"Grad-CAM for the {target} output ({BEST}, fold 0)", y=1.0)
        fig.tight_layout()
        save(fig, f"11_gradcam_{target}")
        plt.show()
''')

md(r"""
**Journal – Grad-CAM**

- **Scaling:** in our first version the maps were upside down. We noticed that MONAI's `GradCAM` scales the map by default with `ScaleIntensity(minv=1.0, maxv=0.0)`, so the largest value becomes 0 and the smallest 1. With the jet colour map, blue was the most important region and red the least important one, and we read the maps the wrong way round. Now we switch MONAI's scaling off and scale the map ourselves (0 = not important, 1 = most important). The maps above are the corrected ones.
- **Age:** for both subjects the map is close to 0 in most of the brain and has one clear hot spot that lies *outside* the brain: at the skull base / upper neck behind the throat for the 25-year-old man, and in the face behind the nose and eyes for the 76-year-old woman. For the woman there are also weaker spots in the temporal lobe and at the top of the head. Bone, sinuses and soft tissue also change with age, so these regions really contain age information, but they are not "brain age". So we cannot say from Grad-CAM that the model uses only the brain, and part of the prediction may come from tissue around the brain. Because we scale every map to its own maximum, a weaker but broad signal over the whole brain can still be there; it is just much smaller than the hot spot.
- **Sex:** the brain itself is the lowest part of the map (blue). The higher values lie at the outline of the head (skin and skull), at the back of the head, in the face and in the corners of the image around the head. At this resolution this means the model looks at where the head ends, so at the size and shape of the head. This fits section 10: head size alone already gives 88 % balanced accuracy. So for the sex the model probably uses head size and shape much more than the brain tissue.
- **Limitations:** the maps are very coarse (block 4 has only 6 × 7 × 5 voxels), we only show two subjects from one fold, and Grad-CAM shows where the gradient is large, not why. To check if the model really needs the tissue outside the brain, we would train on skull-stripped scans and compare the MAE, or use occlusion maps.

## Conclusion

Our own SFCN-style CNN (2.95 M parameters) predicts the age of 113 unseen test subjects with a balanced MAE of 5.1 years (MAE 5.0 y, r 0.92) and the sex with 99 % balanced accuracy. This is a third of the error of the trivial baseline.

**What worked:** preprocessing that aligns the heads but keeps their size (rigid registration), balanced sampling over age group and sex, augmentation (without it the network overfits after 9 epochs) and a small network with 5 blocks. The paired test shows that our own model is really better than the ResNet-18 (1.0 y, p < 0.001).

**What did not help:** transfer learning from MedicalNet (ResNet-18 6.6 y, and training from scratch was not worse), a smaller learning rate, another batch size, and the bias correction on the test set.

**Limitations:** only 561 subjects from three London hospitals, no external test data, a pull toward the mean age (+4.7 y for the 20s, −4.2 y for the 70+), all parameter studies on one fold with one seed, and Grad-CAM shows that the model also uses tissue outside the brain (skull base and face for the age, the outline of the head for the sex).

**Next steps:** train on skull-stripped scans to see how much of the result comes from the brain itself, test on another dataset (e.g. from another country or scanner), look again at the scans with the largest errors, try test-time augmentation, and use occlusion maps for better explanations.

### Sources

- IXI Dataset, brain-development.org.
- Peng, H. et al. (2021). Accurate brain age prediction with lightweight deep neural networks. *Medical Image Analysis* 68. (SFCN)
- Chen, S., Ma, K., Zheng, Y. (2019). Med3D: Transfer Learning for 3D Medical Image Analysis. arXiv:1904.00625. (MedicalNet)
- Cardoso, M. J. et al. (2022). MONAI: An open-source framework for deep learning in healthcare. arXiv:2211.02701.
- He, K. et al. (2016). Deep Residual Learning for Image Recognition. *CVPR*. (ResNet)
- Loshchilov, I., Hutter, F. (2019). Decoupled Weight Decay Regularization. *ICLR*. (AdamW)
- Cole, J. H. et al. (2018). Brain age and other bodily 'ages': implications for neuropsychiatry. *Molecular Psychiatry*. (pull toward the mean, bias correction)
- Selvaraju, R. R. et al. (2017). Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization. *ICCV*.
""")

# ==================================================================================== save

nb = nbf.v4.new_notebook()
nb["cells"] = cells
nb["metadata"] = {
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python"},
    "accelerator": "GPU",
    "colab": {"provenance": [], "gpuType": "T4"},
}
for c in nb["cells"]:  # every code cell must at least compile
    if c["cell_type"] == "code":
        compile(c["source"].replace("get_ipython()", "None"), "<cell>", "exec")
nbf.write(nb, OUT)
print(f"wrote {OUT} ({sum(c['cell_type'] == 'code' for c in cells)} code cells)")
