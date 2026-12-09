"""Index the T1 scans and join them with the clean label table.

Cleaning the label table is the job of ``data/dataset/clean.py`` (raw IXI.xls ->
data/dataset_clean.xlsx): it drops rows without age and resolves duplicate IDs.
This module does not repeat those rules. It only checks that the table it gets is
clean and stops with a clear error otherwise, so a rule can never drift apart
between the two files.

What happens here:

* Scan filenames are parsed into IXI ID and site (``IXI031-Guys-0797-T1.nii.gz``).
* Scans and label rows are joined on the IXI ID; scans without a label row are
  excluded and listed in the report.
* Sex and age group are added as readable columns.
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

SEX_NAMES = {1: "male", 2: "female"}
SITES = ["Guys", "HH", "IOP"]

# Age groups used for analysis, stratification and balanced sampling.
# The lowest group starts at 0 so a subject aged 19.98 lands in 20-29.
AGE_GROUP_EDGES = [0, 30, 40, 50, 60, 70, float("inf")]
AGE_GROUPS = ["20-29", "30-39", "40-49", "50-59", "60-69", "70+"]


@dataclass
class JoinReport:
    """What happened when the clean label table was joined with the scan files."""

    n_label_rows: int = 0
    n_scans: int = 0
    scans_without_label: list[int] = field(default_factory=list)
    labels_without_scan: list[int] = field(default_factory=list)
    n_subjects: int = 0

    @property
    def n_label_ids(self) -> int:
        return self.n_label_rows  # the clean table has one row per subject

    def summary(self) -> pd.DataFrame:
        rows = [
            ("Subjects in the clean label table", self.n_label_rows),
            ("  without a scan", -len(self.labels_without_scan)),
            ("T1 scans on disk", self.n_scans),
            ("  without a label row (excluded)", -len(self.scans_without_label)),
            ("Usable subjects (scan + label)", self.n_subjects),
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
    if scans.empty:
        raise ValueError(f"No T1 scans found in {img_dir}")
    if scans["ixi_id"].duplicated().any():
        raise ValueError("More than one T1 scan for the same IXI ID")
    return scans


def load_labels(xlsx_path: Path | str) -> pd.DataFrame:
    """Read the clean label table (first sheet) and check that it really is clean."""
    labels = pd.read_excel(xlsx_path, sheet_name=0, engine="openpyxl")
    labels[COL_ID] = labels[COL_ID].astype(int)
    labels = labels.rename(columns={COL_ID: "ixi_id", COL_SEX: "sex_id", COL_AGE: "age"})

    problems = []
    duplicated = sorted(labels.loc[labels["ixi_id"].duplicated(), "ixi_id"].unique().tolist())
    if duplicated:
        problems.append(f"duplicate IXI IDs {duplicated[:10]}")
    if labels["age"].isna().any():
        problems.append(f"{labels['age'].isna().sum()} rows without age")
    if not labels["sex_id"].isin(SEX_NAMES).all():
        problems.append("sex codes other than 1 and 2")
    if problems:
        raise ValueError(
            f"{xlsx_path} is not a clean label table ({'; '.join(problems)}). "
            "Run data/dataset/clean.py first."
        )
    return labels


def build_subject_table(xlsx_path: Path | str, img_dir: Path | str) -> tuple[pd.DataFrame, JoinReport]:
    """Join scans and clean labels into one row per usable subject.

    Returns the subject table (ixi_id, site, age, sex, age_group, path) and a report
    of the scans and label rows that could not be matched.
    """
    labels = load_labels(xlsx_path)
    scans = index_scans(img_dir)

    label_ids, scan_ids = set(labels["ixi_id"]), set(scans["ixi_id"])
    report = JoinReport(
        n_label_rows=len(labels),
        n_scans=len(scans),
        scans_without_label=sorted(scan_ids - label_ids),
        labels_without_scan=sorted(label_ids - scan_ids),
    )

    subjects = labels[["ixi_id", "age", "sex_id"]].merge(scans, on="ixi_id", how="inner")
    subjects["age"] = subjects["age"].astype(float)
    subjects["sex"] = subjects["sex_id"].astype(int).map(SEX_NAMES)
    subjects["age_group"] = pd.cut(subjects["age"], bins=AGE_GROUP_EDGES, labels=AGE_GROUPS, right=False)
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
        zooms = img.header.get_zooms()[:3]
        records.append(
            {
                "path": path,
                "shape": "x".join(str(s) for s in img.shape),
                "voxel_mm": "x".join(f"{z:.2f}" for z in zooms),
                "orientation": "".join(nib.aff2axcodes(img.affine)),
            }
        )
    return pd.DataFrame(records)
