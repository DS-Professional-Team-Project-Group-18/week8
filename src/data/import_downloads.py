"""Copy NESO CSVs downloaded in a browser into a dated snapshot folder.

Use this when the NESO site cannot be reached from a script. Save the files into
data/incoming/ (set in config.yaml, or pass another folder), then run:

    python -m src.data.import_downloads [folder]

Files are sorted by name into the same layout download_data.py creates, with a
metadata.json (file, source page, import time, bytes, rows, SHA-256). As with
downloads, files are copied into a temporary folder first, so a failed import
never leaves a half-filled snapshot.
"""

from __future__ import annotations

import json
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

from src.config import ROOT, get_logger, load_config, project_path, setup_logging
from src.data.download_data import count_rows, finish_snapshot, sha256_of

log = get_logger(__name__)

PATTERNS = {
    "constraint_breakdown": "constraint-breakdown-*.csv",
    "generation_mix": "df_fuel_ckan*.csv",
    "day_ahead_flows": "day-ahead-constraint*.csv",
}


def import_folder(incoming: Path) -> Path:
    """Copy recognised NESO CSVs from ``incoming`` into a new snapshot folder.

    Parameters
    ----------
    incoming : Path
        Folder holding the CSVs downloaded in a browser.

    Returns
    -------
    Path
        The snapshot folder that was written.

    Raises
    ------
    FileNotFoundError
        If no recognised NESO files are found (no snapshot is created).
    """
    cfg = load_config()
    raw_dir = project_path(cfg["paths"]["raw"])
    now = datetime.now()
    tmp = raw_dir / f".importing_{now:%Y%m%d_%H%M%S}"
    tmp.mkdir()
    found = 0
    try:
        for name, pattern in PATTERNS.items():
            files = sorted(incoming.glob(pattern))
            if not files:
                log.warning("No %s files (%s) in %s", name, pattern, incoming)
                continue
            folder = tmp / name
            folder.mkdir()
            meta = {
                "dataset": name,
                "page": cfg["neso"]["datasets"][name]["page"],
                "licence": "NESO Open Data Licence",
                "attribution": cfg["neso"]["attribution"],
                "files": [],
            }
            for f in files:
                dest = folder / f.name
                shutil.copy2(f, dest)
                meta["files"].append(
                    {
                        "file": f.name,
                        "imported_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                        "bytes": dest.stat().st_size,
                        "rows": count_rows(dest),
                        "sha256": sha256_of(dest),
                    }
                )
                found += 1
            (folder / "metadata.json").write_text(json.dumps(meta, indent=2))
            log.info("%s: %d files imported", name, len(files))
        if not found:
            raise FileNotFoundError(f"No NESO CSV files found in {incoming}")
    except Exception:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    snapshot = finish_snapshot(tmp, raw_dir, now)
    log.info("Snapshot saved to %s", snapshot)
    return snapshot


if __name__ == "__main__":
    setup_logging()
    default = ROOT / load_config()["paths"]["incoming"]
    import_folder(Path(sys.argv[1]) if len(sys.argv) > 1 else default)
