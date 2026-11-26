"""Clean the raw IXI demographics table and write data/dataset_clean.xlsx.
Cleaning rules:
1. Drop rows without AGE. Age is the regression target, so these rows are useless.
   (26 of them have DATE_AVAILABLE = 0, i.e. no scan date; 3 have no date of birth.)
2. Check that AGE matches STUDY_DATE - DOB; log mismatches (kept, AGE is the official value).
3. Merge duplicate IXI IDs:
   - rows agree on age (within 0.1 years) and sex -> keep the row with the most
     filled-in metadata, drop the others;
   - rows disagree on age or sex -> drop the subject completely, because we
     cannot know which label is true.
4. Replace "unknown" codes with empty cells: 0 in HEIGHT, WEIGHT and the
   *_ID metadata columns means "not given".
5. Replace impossible HEIGHT (outside 120-220 cm) and WEIGHT (outside 30-200 kg)
   with empty cells. These columns are not model inputs, but must not mislead anyone.
6. Store DOB as a real date (the raw table mixes text and Excel dates).

The scans are not checked here: matching rows to scan files happens in
src/brainage/data.py, so this table also keeps subjects whose scan is missing.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
DEFAULT_INPUT = HERE / "IXI.xls"
DEFAULT_OUTPUT = HERE.parent / "dataset_clean.xlsx"

COL_ID = "IXI_ID"
COL_SEX = "SEX_ID (1=m, 2=f)"
COL_AGE = "AGE"
CODE_COLS = ["ETHNIC_ID", "MARITAL_ID", "OCCUPATION_ID", "QUALIFICATION_ID"]
METADATA_COLS = ["HEIGHT", "WEIGHT", *CODE_COLS]

AGE_TOLERANCE = 0.1  # years: duplicates closer than this count as the same age
HEIGHT_RANGE = (120, 220)  # cm
WEIGHT_RANGE = (30, 200)  # kg
DAYS_PER_YEAR = 365.25


class Log:
    """Collects one entry per dropped or changed row."""

    def __init__(self) -> None:
        self.entries: list[dict] = []

    def add(self, ixi_id: int, action: str, reason: str) -> None:
        self.entries.append({"IXI_ID": int(ixi_id), "action": action, "reason": reason})

    def frame(self) -> pd.DataFrame:
        return pd.DataFrame(self.entries, columns=["IXI_ID", "action", "reason"])


def read_raw(path: Path) -> pd.DataFrame:
    table = pd.read_excel(path, sheet_name="Table", engine="calamine")
    table[COL_ID] = table[COL_ID].astype(int)
    table["DOB"] = pd.to_datetime(table["DOB"].astype("string"), errors="coerce").dt.normalize()
    return table


def drop_missing_age(table: pd.DataFrame, log: Log) -> pd.DataFrame:
    missing = table[COL_AGE].isna()
    for row in table[missing].itertuples(index=False):
        if row.DATE_AVAILABLE == 0:
            reason = "no age: no scan date (DATE_AVAILABLE = 0)"
        elif pd.isna(row.DOB):
            reason = "no age: no date of birth"
        else:
            reason = "no age"
        log.add(row.IXI_ID, "dropped row", reason)
    return table[~missing].copy()


def check_age_consistency(table: pd.DataFrame, log: Log) -> None:
    computed = (table["STUDY_DATE"] - table["DOB"]).dt.days / DAYS_PER_YEAR
    off = (computed - table[COL_AGE]).abs() > AGE_TOLERANCE
    for ixi_id, age, comp in zip(table.loc[off, COL_ID], table.loc[off, COL_AGE], computed[off]):
        log.add(ixi_id, "kept, check", f"AGE {age:.2f} but STUDY_DATE - DOB gives {comp:.2f}")


def merge_duplicates(table: pd.DataFrame, log: Log) -> pd.DataFrame:
    filled = (table[METADATA_COLS].fillna(0) != 0).sum(axis=1)
    keep_index = []
    for ixi_id, rows in table.groupby(COL_ID, sort=True):
        if len(rows) == 1:
            keep_index.append(rows.index[0])
            continue

        conflicts = []
        if rows[COL_AGE].max() - rows[COL_AGE].min() > AGE_TOLERANCE:
            conflicts.append(f"age {rows[COL_AGE].min():.2f} vs {rows[COL_AGE].max():.2f}")
        if rows[COL_SEX].nunique() > 1:
            conflicts.append("sex differs")
        if conflicts:
            log.add(ixi_id, "dropped subject", f"{len(rows)} rows disagree: " + "; ".join(conflicts))
            continue

        best = filled.loc[rows.index].idxmax()
        keep_index.append(best)
        log.add(ixi_id, f"merged {len(rows)} rows", "duplicate rows agree on age and sex; kept the most complete row")
    return table.loc[keep_index].copy()


def blank_unknown_values(table: pd.DataFrame, log: Log) -> pd.DataFrame:
    table[METADATA_COLS] = table[METADATA_COLS].astype("Float64")
    for col in METADATA_COLS:
        table.loc[table[col] == 0, col] = pd.NA

    for col, (low, high), unit in (("HEIGHT", HEIGHT_RANGE, "cm"), ("WEIGHT", WEIGHT_RANGE, "kg")):
        bad = table[col].notna() & ~table[col].between(low, high)
        for ixi_id, value in zip(table.loc[bad, COL_ID], table.loc[bad, col]):
            log.add(ixi_id, f"cleared {col}", f"{value:g} {unit} is outside {low}-{high} {unit}")
        table.loc[bad, col] = pd.NA
    return table


def clean(input_path: Path, output_path: Path) -> pd.DataFrame:
    log = Log()
    raw = read_raw(input_path)

    table = drop_missing_age(raw, log)
    check_age_consistency(table, log)
    table = merge_duplicates(table, log)
    table = blank_unknown_values(table, log)
    table = table.sort_values(COL_ID).reset_index(drop=True)

    log_frame = log.frame()
    with pd.ExcelWriter(output_path, engine="openpyxl") as writer:
        table.to_excel(writer, sheet_name="Table", index=False)
        log_frame.to_excel(writer, sheet_name="cleaning_log", index=False)

    print(f"Read    {len(raw)} rows, {raw[COL_ID].nunique()} IXI IDs from {input_path}")
    print(f"Wrote   {len(table)} subjects to {output_path}")
    print(f"Sex     {table[COL_SEX].map({1: 'male', 2: 'female'}).value_counts().to_dict()}")
    print(f"Age     {table[COL_AGE].min():.1f}-{table[COL_AGE].max():.1f} years, mean {table[COL_AGE].mean():.1f}")
    print("Log     " + ", ".join(f"{n} x {a}" for a, n in log_frame["action"].value_counts().items()))
    return table


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    clean(args.input, args.output)


if __name__ == "__main__":
    main()
