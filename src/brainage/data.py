"""Load the IXI label table, index the T1 scans and join them into one subject table.

The label table is produced by ``data/dataset/clean.py`` (raw IXI.xls ->
data/dataset_clean.xlsx), which already removes rows without age and resolves
duplicate IDs. The same rules are repeated here as a safety net, so this module
also works on an uncleaned table:

* A subject needs a scan and a label row (joined on the IXI ID).
* Duplicate label rows are merged when they agree on age and sex; the row with
  the most filled-in metadata is kept.
* Duplicates that disagree on age (> 0.1 years) or sex are dropped, because we
  cannot know which label is true.
* Rows without an age are dropped.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

SCAN_PATTERN = re.compile(r"^IXI(?P<ixi_id>\d{3})-(?P<site>[A-Za-z]+)-(?P<scan_no>\d{4})-T1\.nii\.gz$")

# Column names in data/dataset_clean.xlsx
COL_ID = "IXI_ID"
COL_SEX = "SEX_ID (1=m, 2=f)"
COL_AGE = "AGE"
METADATA_COLS = ["HEIGHT", "WEIGHT", "ETHNIC_ID", "MARITAL_ID", "OCCUPATION_ID", "QUALIFICATION_ID"]

SEX_NAMES = {1: "male", 2: "female"}
SITES = ["Guys", "HH", "IOP"]

# Age groups used for analysis, stratification and balanced sampling.
# The lowest group starts at 0 so a subject aged 19.98 lands in 20-29.
AGE_GROUP_EDGES = [0, 30, 40, 50, 60, 70, float("inf")]
AGE_GROUPS = ["20-29", "30-39", "40-49", "50-59", "60-69", "70+"]

AGE_CONFLICT_TOLERANCE = 0.1  # years


@dataclass
class CleaningReport:
    """What happened between the raw label table and the final subject table."""

    n_label_rows: int = 0
    n_label_ids: int = 0
    n_scans: int = 0
    scans_without_label: list[int] = field(default_factory=list)
    labels_without_scan: list[int] = field(default_factory=list)
    duplicate_ids: list[int] = field(default_factory=list)
    conflicts: dict[int, str] = field(default_factory=dict)
    missing_age: list[int] = field(default_factory=list)
    n_subjects: int = 0

    def summary(self) -> pd.DataFrame:
        """The cleaning steps as a small table, from label rows to usable subjects."""
        n_matched = self.n_scans - len(self.scans_without_label)
        rows = [
            ("Rows in the label table", self.n_label_rows),
            ("Distinct IXI IDs in the label table", self.n_label_ids),
            ("T1 scans on disk", self.n_scans),
            ("Scans without a label row (excluded)", len(self.scans_without_label)),
            ("Scans with a label", n_matched),
            ("  of those with duplicate label rows", len(self.duplicate_ids)),
            ("Dropped: duplicates disagree on age or sex", len(self.conflicts)),
            ("Dropped: no age", len(self.missing_age)),
            ("Usable subjects", self.n_subjects),
        ]
        return pd.DataFrame(rows, columns=["step", "count"]).set_index("step")


def index_scans(img_dir: Path | str) -> pd.DataFrame:
    """List the T1 scans in ``img_dir`` with ID and site parsed from the filename."""
    img_dir = Path(img_dir)
    records = []
    for path in sorted(img_dir.glob("*.nii.gz")):
        match = SCAN_PATTERN.match(path.name)
        if match is None:
            raise ValueError(f"Unexpected scan filename: {path.name}")
        records.append({"ixi_id": int(match["ixi_id"]), "site": match["site"], "path": path})
    scans = pd.DataFrame(records)
    if scans["ixi_id"].duplicated().any():
        raise ValueError("More than one T1 scan for the same IXI ID")
    return scans


def load_labels(xlsx_path: Path | str) -> pd.DataFrame:
    """Read the label table and give the columns we use short names."""
    labels = pd.read_excel(xlsx_path, sheet_name=0, engine="openpyxl")
    labels = labels.dropna(subset=[COL_ID]).copy()
    labels[COL_ID] = labels[COL_ID].astype(int)
    return labels.rename(columns={COL_ID: "ixi_id", COL_SEX: "sex_id", COL_AGE: "age"})


def _merge_duplicates(rows: pd.DataFrame) -> tuple[pd.Series | None, str | None]:
    """Reduce the label rows of one subject to a single row, or explain why not."""
    if len(rows) == 1:
        return rows.iloc[0], None
    reasons = []
    ages = rows["age"].dropna()
    if len(ages) and ages.max() - ages.min() > AGE_CONFLICT_TOLERANCE:
        reasons.append(f"age {ages.min():.1f} vs {ages.max():.1f}")
    if rows["sex_id"].nunique() > 1:
        reasons.append("sex differs")
    if reasons:
        return None, "; ".join(reasons)
    # Prefer the row with the most filled-in metadata (zeros mean "unknown").
    filled = (rows[METADATA_COLS].fillna(0) != 0).sum(axis=1)
    return rows.loc[filled.idxmax()], None


def build_subject_table(xlsx_path: Path | str, img_dir: Path | str) -> tuple[pd.DataFrame, CleaningReport]:
    """Join scans and labels into one row per usable subject.

    Returns the subject table (ixi_id, site, path, age, sex, age_group) and a
    report of every scan or label row that was excluded.
    """
    labels = load_labels(xlsx_path)
    scans = index_scans(img_dir)

    report = CleaningReport(
        n_label_rows=len(labels),
        n_label_ids=labels["ixi_id"].nunique(),
        n_scans=len(scans),
    )
    label_ids = set(labels["ixi_id"])
    scan_ids = set(scans["ixi_id"])
    report.scans_without_label = sorted(scan_ids - label_ids)
    report.labels_without_scan = sorted(label_ids - scan_ids)

    matched = labels[labels["ixi_id"].isin(scan_ids)]
    report.duplicate_ids = sorted(matched.loc[matched["ixi_id"].duplicated(), "ixi_id"].unique().tolist())

    kept = []
    for ixi_id, rows in matched.groupby("ixi_id", sort=True):
        row, conflict = _merge_duplicates(rows)
        if conflict is not None:
            report.conflicts[int(ixi_id)] = conflict
            continue
        if pd.isna(row["age"]):
            report.missing_age.append(int(ixi_id))
            continue
        kept.append(row)

    subjects = pd.DataFrame(kept)[["ixi_id", "age", "sex_id"]].merge(scans, on="ixi_id", how="inner")
    subjects["ixi_id"] = subjects["ixi_id"].astype(int)
    subjects["age"] = subjects["age"].astype(float)
    subjects["sex"] = subjects["sex_id"].astype(int).map(SEX_NAMES)
    subjects["age_group"] = pd.cut(
        subjects["age"], bins=AGE_GROUP_EDGES, labels=AGE_GROUPS, right=False
    )
    subjects["site"] = pd.Categorical(subjects["site"], categories=SITES)
    subjects = subjects[["ixi_id", "site", "age", "sex", "age_group", "path"]]
    subjects = subjects.sort_values("ixi_id").reset_index(drop=True)

    report.n_subjects = len(subjects)
    return subjects, report


def read_scan_headers(paths) -> pd.DataFrame:
    """Shape, voxel size and orientation of each scan, read from the NIfTI header only."""
    import nibabel as nib

    records = []
    for path in paths:
        img = nib.load(str(path))
        shape = img.shape
        zooms = img.header.get_zooms()[:3]
        records.append(
            {
                "path": path,
                "shape": "x".join(str(s) for s in shape),
                "voxel_mm": "x".join(f"{z:.2f}" for z in zooms),
                "orientation": "".join(nib.aff2axcodes(img.affine)),
            }
        )
    return pd.DataFrame(records)
