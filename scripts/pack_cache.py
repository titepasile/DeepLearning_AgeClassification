"""Pack the preprocessed cache and subjects.csv into one archive for Google Drive.

    python scripts/pack_cache.py            # -> data/brainage_cache.zip (~1.1 GB)

Upload the zip to the shared Drive folder. The Colab notebook copies it to the
fast local disk (/content) and unpacks it there, so training never reads 561 small
files over the slow Drive connection. Stored without compression: float16 MRI
volumes barely compress, and unpacking stays fast.
"""

from __future__ import annotations

import sys
import zipfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    data = REPO_ROOT / "data"
    target = data / "brainage_cache.zip"
    files = [data / "subjects.csv", *sorted((data / "cache").glob("*.npy"))]
    missing = [f for f in files[:2] if not f.exists()]
    if missing:
        sys.exit(f"Missing {missing}: run scripts/prepare_data.py first")
    with zipfile.ZipFile(target, "w", compression=zipfile.ZIP_STORED) as zf:
        for path in files:
            zf.write(path, arcname=path.relative_to(data).as_posix())
    print(f"{len(files)} files -> {target} ({target.stat().st_size / 1e9:.2f} GB)")


if __name__ == "__main__":
    main()
