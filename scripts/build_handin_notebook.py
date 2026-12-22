"""Build notebooks/BrainAge_Handin.ipynb: one self-contained Colab notebook.

The code cells are taken from the tested modules in src/brainage/ and
data/dataset/clean.py (imports between the modules are removed, everything else is
copied as it is), so notebook and repository cannot drift apart. Re-run this script
after changing a module:

    python scripts/build_handin_notebook.py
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
        parts.append("")
        parts.append("\n".join(lines[start - 1 : node.end_lineno]))
    code("\n".join(parts))


def docstring(path: str) -> str:
    return ast.get_docstring(ast.parse((REPO_ROOT / path).read_text(encoding="utf-8"))) or ""


# =============================================================================== title

md(r"""
# Brain Age and Sex from 3D T1 MRI

**Deep Learning (BSc Business AI, FHNW, HS 2026) – project notebook with experiment journal**

Team: _names_

A 3D CNN predicts **age** (regression, in years) and **sex** (binary classification) from one T1-weighted brain MRI of the IXI dataset (561 usable subjects, three London hospitals). The notebook follows the 11 points of the grading rubric; every section has the code, its output and a short journal entry.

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
| 9 | Parameter studies |
| 10 | Error analysis (incl. final test evaluation) |
| 11 | Bonus: explainability (Grad-CAM) |

### How to run (Colab)

1. *Runtime → Change runtime type → T4 GPU.*
2. The shared Drive folder (`DRIVE_DIR` below) holds `brainage_cache.zip` (preprocessed volumes, label tables, three raw sample scans) and the `runs/` folder with all training results. Every teammate adds a shortcut to it in "My Drive".
3. Set `ROLE` in the next cell and run all cells. Each teammate trains a different part; results land in the shared `runs/` folder. A disconnected session continues where it stopped when the notebook is run again.
4. Sections 8–11 read all runs in `runs/`, so whoever runs the notebook last sees everything.
""")

code(r'''
# ---- settings: change only this cell ----------------------------------------------------
ROLE = "A"          # "A": ResNet-18 final (5 folds) | "B": own model final (5 folds)
                    # "C": parameter studies (fold 0) | "NONE": no training, only analysis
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

**Data.** IXI dataset (brain-development.org), T1-weighted scans: 581 volumes in NIfTI format, stored sagittally, 256 × 256 × 130–150 voxels of 0.94 × 0.94 × 1.2 mm, from three hospitals: Guy's (322 scans), Hammersmith "HH" (185) and the Institute of Psychiatry "IOP" (74). The label table `IXI.xls` has 619 rows with age, sex and further demographics.

The "619 images" in the project list are the rows of the label table, not scans. After cleaning (section 2) **561 subjects** have both a scan and a valid label.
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

| # | Finding | Consequence |
|---|---|---|
| 1 | 561 of 581 scans usable (18 scans without label row, 2 subjects with contradicting duplicate rows) | rule-based, reproducible cleaning (section 2) |
| 2 | Age spread fairly evenly from 20 to 75; the 70+ group (57) is half the size of the others, only 19 subjects ≥ 75 | balanced sampling over age groups; report MAE per age group; expect larger errors for the oldest |
| 3 | 55 % female overall, but 39 % in 30–39 and 65 % in 70+ | stratify and sample by age group × sex; report sex metrics per age group |
| 4 | **Site is confounded with age**: IOP median age 36 vs 53 at Guys; no IOP men aged 50–59 | stratify the split by site; report errors per site (shortcut risk, W07) |
| 5 | IOP raw intensities ~7× higher, lower grey/white contrast | per-scan intensity normalisation; photometric augmentation |
| 6 | IOP scans have 146 slices, the others 150; all stored sagittally (PSR) | reorient, resample and bring every scan into one fixed grid, so the shape does not reveal the site |
| 7 | Field of view and head tilt differ (HH shows more neck, tilt up to 14°) | rigid registration to a common template |
| 8 | Age is visible: older subjects have larger ventricles and wider sulci | the signal is there; augmentation must not deform the brain |

A manual look at 2–3 scans per site in ITK-SNAP confirmed orientation, contrast and field of view. _(team: confirm or adjust)_
""")

# ======================================================= 2. preparation and splitting

md(r"""
## 2. Data preparation and splitting

Four steps, each rule-based and reproducible:

1. **Label cleaning** (`clean`): raw `IXI.xls` (619 rows) → 563 subjects. Rows without age dropped, duplicate IDs merged when they agree on age and sex, subjects with contradicting duplicates dropped (IXI219, IXI328), impossible metadata blanked. Every change is logged.
2. **Join with the scans**: ID and site parsed from the filename (`IXI031-Guys-0797-T1.nii.gz`); 20 scans without a usable label row are excluded → 561 subjects.
3. **Split**: 20 % test set (113), 5 cross-validation folds on the remaining 448, stratified by age group × sex × site (W03: "Stratifizieren", rubric: "Untergruppen berücksichtigen"). With a few hundred subjects a single validation set is too small and too random, so cross-validation (W03, exception for small medical datasets).
4. **Preprocessing** of every scan, once, cached as float16 arrays.
""")

md("### 2.1 Label cleaning\n\n" + docstring("data/dataset/clean.py").split("Cleaning rules:")[-1].strip())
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

md("### 2.2 Split\n\n" + docstring("src/brainage/split.py"))
module("src/brainage/split.py", "stratified split")

code(r'''
# The split is fixed in subjects.csv (seed 42). Re-computing it from scratch must give the identical split.
recomputed = make_splits(subjects.drop(columns=["split", "strata"]))
assert (recomputed["split"].values == subjects["split"].values).all(), "split is not reproducible"
print("Split reproduced exactly from seed", SEED)
display(split_summary(subjects))
''')

md("### 2.3 Preprocessing\n\n" + docstring("src/brainage/preprocess.py"))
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
**Journal.** After preprocessing every volume has the same shape (96 × 120 × 88 at 2 mm), orientation and position, head intensities have mean 0 and SD 1 and air the constant −3 at all sites, so neither geometry nor the intensity scale reveals the hospital any more. The scanner **contrast** (3 T vs 1.5 T, different vendors) still does: a simple classifier recognises the site from the intensity histogram. Preprocessing cannot remove this; it is handled by the site-stratified split, photometric augmentation and the per-site error analysis (section 10).
""")

md("### 2.4 Dataset, balanced sampler, age scaling\n\n" + docstring("src/brainage/dataset.py"))
module("src/brainage/dataset.py", "dataset and sampler")

code(r'''
train0, val0 = fold_frames(subjects, fold=0)
cells0 = train0[["age_group", "sex"]].astype(str).agg(" ".join, axis=1)
w = balanced_weights(train0)
draws = pd.Series(w, index=train0.index).groupby(cells0).sum() / w.sum() * len(train0)
display(pd.DataFrame({"in training fold 0": cells0.value_counts(), "draws per epoch (balanced)": draws}).round(1).sort_index())
''')

md(r"""
**Journal.** Instead of deleting subjects until all groups are equal (that would cost 39–57 % of the data), every age group × sex cell is drawn equally often per epoch; e.g. men over 70 about 2.3× as often as their share, each time with a different augmentation. The age target is standardised with the training fold's mean and SD only (W05: no leakage).
""")

# =========================================================================== 3. metrics

md("## 3. Metrics\n\n" + docstring("src/brainage/metrics.py"))
module("src/brainage/metrics.py", "metrics")

code(r'''
# Trivial baselines (W05): always the training fold's mean age, always the majority sex.
rows = []
for fold in range(5):
    tr, va = fold_frames(subjects, fold)
    pred = va.assign(age_pred=tr.age.mean(), sex_prob=float((tr.sex == "female").mean() >= 0.5))
    rows.append(summary(pred).rename(f"fold{fold}"))
baselines = pd.DataFrame(rows)
baselines.loc["mean"] = baselines.mean()
display(baselines[["MAE", "balanced MAE", "RMSE", "sex accuracy", "sex balanced accuracy", "sex ROC-AUC"]])
tr, va = fold_frames(subjects, 0)
display(by_group(va.assign(age_pred=tr.age.mean(), sex_prob=1.0), "age_group"))
''')

md(r"""
**Journal.** The **age-group-balanced MAE** is the main metric: a constant guess is only ~4 years off for 40–49-year-olds but 23 years for 20–29 and 27 years for 70+; plain MAE would hide that. Every model must clearly beat the trivial baselines: balanced MAE 15.0 years, MAE 14.5 years, sex accuracy 55 % / balanced accuracy 50 %. All metrics are also reported per site, sex and age group (W07, "inklusives Testen und Berichten").
""")

# ====================================================================== 4. augmentation

md("## 4. Data augmentation\n\n" + docstring("src/brainage/augment.py"))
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
**Journal.** Position, flip, brightness gradient and contrast change; the brain's shape and the ventricle size stay as in the original, so the age label stays correct (W04: "Das Label muss korrekt bleiben"). Validation and test images are never augmented. The augmentation strength is a parameter of the parameter study (section 9).
""")

# ============================================================================= 5. loss

md("## 5. Loss function\n\n" + docstring("src/brainage/losses.py"))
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

# =========================================================================== 6 + 7 models

md("## 6. Baseline: existing model and 7. Own model\n\n" + docstring("src/brainage/models.py"))
module("src/brainage/models.py", "models")

code(r'''
x = torch.zeros(1, 1, 96, 120, 88)
for name, model in [("3D ResNet-18 (grading point 6)", resnet18_age_sex()), ("SFCN-style (grading point 7)", SFCNAgeSex())]:
    model.eval()
    with torch.no_grad():
        a, s = model(x)
    print(f"{name:32s} {count_parameters(model) / 1e6:5.1f} M parameters, outputs {tuple(a.shape)} and {tuple(s.shape)}")
''')

md(r"""
**Journal.** *Grading point 6:* the 3D ResNet-18 is an established architecture (skip connections, W04), and MedicalNet weights pretrained on 23 3D medical datasets make transfer learning possible (W06): pretrained backbone with a small learning rate (1e-4), new heads with a larger one (1e-3). *Grading point 7:* the own model follows the idea of SFCN, a network designed for brain age: five blocks of 3×3×3 convolution → BatchNorm → max-pooling → ReLU, a 1×1×1 convolution, global average pooling and dropout 0.5. With 2.9 M instead of 33 M parameters it is less prone to overfitting on 448 training subjects. Both share the same two heads, data and training, so the comparison in section 8 is fair.
""")

# =========================================================================== training

md("## Training\n\n" + docstring("src/brainage/train.py"))
module("src/brainage/train.py", "training loop")
md("### Evaluation helpers\n\n" + docstring("src/brainage/evaluate.py"))
module("src/brainage/evaluate.py", "evaluation")

md(r"""
### Experiments and roles

| Run | Who | Folds | What it answers |
|---|---|---|---|
| `F1_resnet18_medicalnet` | A | 0–4 | final ResNet-18 with MedicalNet weights (grading points 6, 8) |
| `F2_sfcn` | B | 0–4 | final own model (grading points 7, 8) |
| `P0_resnet18_medicalnet` | C | 0 | reference for the parameter studies (40 epochs) |
| `P1_resnet18_scratch` | C | 0 | transfer learning: does pretraining help? (W06) |
| `P2_lr_low` | C | 0 | learning rate: heads 3e-4, backbone 3e-5 |
| `P3_no_augmentation` | C | 0 | augmentation: what happens without it? |
| `P4_seed43` | C | 0 | P0 with another seed: how much do results move by chance? |

Fixed for all runs: AdamW (weight decay 1e-4), 5 warm-up epochs then cosine decay, batch 8, mixed precision, early stopping after 25 epochs without improvement on the validation balanced MAE (never before epoch 30; 15 for the 40-epoch studies), loss L1(age) + 0.5 × BCE(sex), balanced sampling, seed 42. Networks trained from scratch use learning rate 3e-4: in the pre-flight check, 1e-3 made BatchNorm's evaluation-mode results unstable.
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
}
ROLES = {"A": ["F1_resnet18_medicalnet"], "B": ["F2_sfcn"],
         "C": ["P0_resnet18_medicalnet", "P1_resnet18_scratch", "P2_lr_low", "P3_no_augmentation", "P4_seed43"],
         "ALL": list(EXPERIMENTS), "NONE": []}
FINAL_CANDIDATES = ["F1_resnet18_medicalnet", "F2_sfcn"]
STUDY_RUNS = ["P0_resnet18_medicalnet", "P1_resnet18_scratch", "P2_lr_low", "P3_no_augmentation", "P4_seed43"]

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

Models are compared on their **out-of-fold predictions**: every one of the 448 development subjects predicted exactly once, by the model of the fold that did not train on it. The test set stays closed until the end (W03).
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
    display(comparison[["balanced MAE", "MAE", "RMSE", "r", "mean error", "sex balanced accuracy", "sex ROC-AUC", "n"]])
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

md(r"""
**Journal – comparison**

- ResNet-18 (MedicalNet): balanced MAE 6.58 y, MAE 6.61 y, r 0.86, sex balanced accuracy 98 %, AUC 1.00.
- Own SFCN-style model: balanced MAE 5.54 y, MAE 5.48 y, r 0.90, sex balanced accuracy 98 %, AUC 1.00.
- Both vs the trivial baselines (15.0 y / 50 %): the age error drops by more than half (by 63 % for the SFCN); sex is almost perfect.
- Learning curves: validation is very noisy in the first ~35 epochs (single-epoch spikes up to 24 y for ResNet-18 and 45 y for the SFCN). They come from BatchNorm running statistics with batches of 8 at a high learning rate and calm down as the cosine schedule lowers the rate. Training and validation L1 loss end at about the same level (0.4–0.5 standardised), so neither model overfits within 60 epochs; the best epochs lie in the last third (ResNet-18: epochs 51–55), so longer training might still help a little.
- Chosen model: **SFCN** – 1.0 y lower out-of-fold balanced MAE than ResNet-18 on the same 448 subjects (the selection rule fixed before training), with 11× fewer parameters. Transfer learning from MedicalNet did not pay off here (see P1 below).
""")

# ================================================================ 9. parameter studies

md(r"""
## 9. Parameter studies

One factor at a time against the reference `P0` (same fold, same 40 epochs, same seed). The difference between `P0` and `P4_seed43` (identical settings, other seed) is the **noise floor**: a change smaller than that is chance, not an effect.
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
**Journal – parameter studies** (fold 0, 40 epochs; P0 = 7.79 y)

| Run | Change | Balanced MAE vs P0 | Interpretation |
|---|---|---|---|
| P1 | no pretraining (from scratch) | −0.35 y | slightly better than pretrained, just above the noise floor: MedicalNet's segmentation features give no advantage for age on 448 subjects |
| P2 | learning rates ÷ 3 | −0.08 y | within the noise floor: the learning rate is not the bottleneck |
| P3 | no augmentation | +0.50 y | clearly worse; best epoch 9, early stopping at epoch 25 – without augmentation the network overfits almost at once |
| P4 | seed 43 | −0.20 y (= noise floor) | differences below ~0.2 y are chance |

Caveat: one fold and one seed per setting; the noise floor comes from a single pair of runs and is a rough estimate.
""")

# ===================================================================== 10. error analysis

md("## 10. Error analysis\n\n" + docstring("src/brainage/analysis.py"))
module("src/brainage/analysis.py", "error analysis and Grad-CAM")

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
**Journal – error analysis** (out-of-fold, SFCN, 448 subjects; test set separately)

- Pull toward the mean: mean error +4.7 y in 20–29 and −4.2 y in 70+ (young brains predicted too old, old ones too young). The bias correction (slope 0.84, intercept 8.3, fitted on out-of-fold data) removes this on the test set (mean error per group within ±3.4 y, 20–29: −0.2 y, 70+: +0.3 y) but raises the test balanced MAE from 5.08 to 5.58 y: dividing by the slope also stretches the random error by 19 %. We therefore report the raw ensemble as the main result.
- Sites: MAE Guys 5.39 y, HH 5.70 y, IOP 5.32 y; mean error −0.0 / +1.4 / +0.2 y. Within age groups the site differences change sign from group to group (e.g. IOP −7.7 y at 60–69 but +0.8 y at 30–39) and the cells are small (IOP: 55 subjects in total), so there is no systematic scanner shift – no sign of a site shortcut.
- Sex: MAE women 5.36 y, men 5.64 y; sex accuracy women 100 %, men 97 %.
- Largest errors (17–24 y): 8 of the 10 are young adults (20–41 y) predicted 17–24 years too old, 7 of the 10 are women, from all three sites; the two under-predictions are men of 62 and 72 y. Whether these brains really look older (biological variation) or the scans have quality problems needs a visual check of the volumes.
- Test set (once, ensemble of the 5 fold models): balanced MAE 5.08 y, MAE 4.95 y, RMSE 6.49 y, r 0.92, sex balanced accuracy 99 %, AUC 1.00 – slightly better than out-of-fold (5.54 y), as expected when five models are averaged. Per site: Guys 4.45 y, HH 5.46 y, IOP 6.10 y (only 13 subjects).
""")

# ============================================================================ 11. Grad-CAM

md(r"""
## 11. Bonus: explainability with Grad-CAM

Which regions push the predicted age up? Grad-CAM weights the feature maps of the last convolutional block by their gradient with respect to the age output (MONAI `GradCAM`). Shown for a young and an old validation subject of fold 0, with the fold-0 model of the best run.
""")

code(r'''
if BEST:
    model, _ = load_fold_model(RUNS_DIR / BEST, 0, DEVICE)
    _, val_fold0 = fold_frames(subjects, 0)
    chosen = [val_fold0.loc[(val_fold0.age - a).abs().idxmin()] for a in (25, 75)]
    fig, axes = plt.subplots(len(chosen), 3, figsize=(11, 3.6 * len(chosen)))
    for row, subj in zip(axes, chosen):
        vol = torch.from_numpy(np.load(CACHE_DIR / subj.cache).astype(np.float32))[None]
        heat = gradcam(model, vol, target="age")
        img = vol[0].numpy()
        cx, cy, cz = (s // 2 for s in img.shape)
        for ax, (im, hm, t) in zip(row, [(img[cx].T, heat[cx].T, "sagittal"), (img[:, cy].T, heat[:, cy].T, "coronal"),
                                         (img[:, :, cz].T, heat[:, :, cz].T, "axial")]):
            ax.imshow(im, cmap="gray", origin="lower", vmin=BACKGROUND_VALUE, vmax=3)
            ax.imshow(hm, cmap="jet", alpha=0.35, origin="lower", vmin=0, vmax=1)  # same 0-1 scale for every slice
            ax.set(title=t, xticks=[], yticks=[])
        row[0].set_ylabel(f"IXI{subj.ixi_id:03d}\n{subj.age:.0f} y, {subj.sex}", rotation=0, ha="right", va="center")
    fig.suptitle(f"Grad-CAM for the age output ({BEST}, fold 0)", y=1.0)
    fig.tight_layout()
    save(fig, "11_gradcam")
    plt.show()
''')

md(r"""
**Journal – Grad-CAM**: On one fixed 0–1 colour scale the map is almost uniform (red) over the whole volume for both subjects: at the 6 × 7 × 5 resolution of block 4, Grad-CAM does not single out one structure. The only structure is *lower* relevance (blue) around the brainstem, the skull base and the neck, plus a temporal spot and the vertex in the 76-year-old. So the age estimate draws on the whole brain rather than on one region – consistent with ageing as global atrophy and with global average pooling – and the neck and field of view are the least relevant parts, which argues against a field-of-view shortcut. Limitation: coarse maps, two subjects, one fold; occlusion maps or Grad-CAM on block 3 (12 × 15 × 11) would localise better.

## Conclusion

Our own SFCN-style CNN (2.9 M parameters) predicts age on 113 unseen test subjects with a balanced MAE of 5.1 years (MAE 5.0 y, r 0.92) and sex with 99 % balanced accuracy – a third of the trivial baseline's error. What worked: preprocessing that aligns heads but keeps their size (rigid registration), balanced sampling, augmentation (without it the network overfits from epoch 9) and a small network; transfer learning from MedicalNet did not help (ResNet-18 6.6 y, and training it from scratch was not worse). Limitations: 561 subjects from three London scanners, no external test data, a remaining pull toward the mean age (+4.7 y in the 20s, −4.2 y in the 70+), and parameter studies on a single fold. Next steps: an external test cohort, longer training, a width/depth study of the SFCN, test-time augmentation and occlusion maps for explainability.

### Sources

- IXI Dataset, brain-development.org.
- Peng, H. et al. (2021). Accurate brain age prediction with lightweight deep neural networks. *Medical Image Analysis* 68. (SFCN)
- Chen, S., Ma, K., Zheng, Y. (2019). Med3D: Transfer Learning for 3D Medical Image Analysis. arXiv:1904.00625. (MedicalNet)
- Cardoso, M. J. et al. (2022). MONAI: An open-source framework for deep learning in healthcare. arXiv:2211.02701.
- Lecture Deep Learning (FHNW, HS 2026), weeks W01–W07.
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
