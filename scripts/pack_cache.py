"""Pack everything the Colab notebook needs into one archive for Google Drive.

    python scripts/pack_cache.py            # -> data/brainage_cache.zip (~1.1 GB)

Contents (paths inside the zip, unpacked to /content/data in Colab):

    subjects.csv               561 subjects with split
    dataset_clean.xlsx         clean label table + cleaning_log
    dataset/IXI.xls            raw label table (to re-run the cleaning step)
    cache/*.npy                preprocessed volumes + registration template
    samples/*.nii.gz           three raw scans (one per site) for the preprocessing demo

Stored without compression: float16 MRI volumes barely compress, and unpacking
stays fast. Upload the zip to the shared Drive folder.
"""

from __future__ import annotations

import sys
import zipfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SAMPLE_SCANS = ["IXI172-Guys-0982-T1.nii.gz", "IXI095-HH-1390-T1.nii.gz", "IXI462-IOP-1042-T1.nii.gz"]


def main() -> None:
    data = REPO_ROOT / "data"
    target = data / "brainage_cache.zip"
    entries = [
        (data / "subjects.csv", "subjects.csv"),
        (data / "dataset_clean.xlsx", "dataset_clean.xlsx"),
        (data / "dataset" / "IXI.xls", "dataset/IXI.xls"),
        *[(p, f"cache/{p.name}") for p in sorted((data / "cache").glob("*.npy"))],
        *[(data / "img" / "IXI-T1" / name, f"samples/{name}") for name in SAMPLE_SCANS],
    ]
    missing = [str(src) for src, _ in entries if not src.exists()]
    if missing or not any(arc.startswith("cache/IXI") for _, arc in entries):
        sys.exit(f"Missing files (run scripts/prepare_data.py first): {missing[:5]}")
    with zipfile.ZipFile(target, "w", compression=zipfile.ZIP_STORED) as zf:
        for src, arc in entries:
            zf.write(src, arcname=arc)
    print(f"{len(entries)} files -> {target} ({target.stat().st_size / 1e9:.2f} GB)")


if __name__ == "__main__":
    main()
