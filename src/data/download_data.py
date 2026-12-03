"""Download the three NESO datasets into a dated snapshot folder.

Each run creates data/raw/snapshot_<YYYYMMDD>/<dataset>/ with every CSV in the
dataset and a metadata.json recording source URL, download time, size, rows
and SHA-256 checksum. Raw files are never edited afterwards.

Files are first downloaded into a hidden temporary folder; only when every
download has finished is it renamed to ``snapshot_<date>``. A failed run
therefore never leaves an empty or half-filled snapshot, and a second run on
the same day gets its own folder (``snapshot_<date>_<time>``) instead of
overwriting the first.

Usage:
    python -m src.data.download_data            # all datasets
    python -m src.data.download_data --only constraint_breakdown
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

import requests

from src.config import get_logger, load_config, project_path, setup_logging

log = get_logger(__name__)
TIMEOUT_SECONDS = 120
CHUNK_BYTES = 1 << 20  # read and write 1 MB at a time


def list_csv_resources(api_url: str, package_id: str) -> list[dict]:
    """Return the CSV resources of a NESO CKAN dataset.

    Parameters
    ----------
    api_url : str
        CKAN ``package_show`` URL.
    package_id : str
        NESO dataset id.

    Returns
    -------
    list of dict
        One ``{"name", "url"}`` entry per CSV file.

    Raises
    ------
    requests.HTTPError
        If the API answers with an error status.
    RuntimeError
        If the API reports an error or the dataset has no CSV files.
    """
    resp = requests.get(api_url, params={"id": package_id}, timeout=TIMEOUT_SECONDS)
    resp.raise_for_status()
    body = resp.json()
    if not body.get("success"):
        raise RuntimeError(f"NESO API returned an error for {package_id}: {body}")
    resources = [
        {"name": r.get("name", ""), "url": r["url"]}
        for r in body["result"]["resources"]
        if str(r.get("format", "")).lower() == "csv" or r["url"].lower().endswith(".csv")
    ]
    if not resources:
        raise RuntimeError(f"No CSV files found in dataset {package_id}")
    return resources


def sha256_of(path: Path) -> str:
    """Return the SHA-256 checksum of a file.

    Parameters
    ----------
    path : Path
        File to hash.

    Returns
    -------
    str
        Hexadecimal checksum.
    """
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(CHUNK_BYTES), b""):
            h.update(chunk)
    return h.hexdigest()


def count_rows(path: Path) -> int:
    """Return the number of data rows in a CSV file (lines minus the header).

    Parameters
    ----------
    path : Path
        CSV file.

    Returns
    -------
    int
        Number of rows, never below 0.
    """
    with path.open("rb") as f:
        return max(sum(1 for _ in f) - 1, 0)


def download_file(url: str, dest: Path) -> dict:
    """Stream a file to disk and return its metadata.

    Parameters
    ----------
    url : str
        File URL.
    dest : Path
        Where to save it.

    Returns
    -------
    dict
        File name, source URL, download time, size, rows and SHA-256 checksum.

    Raises
    ------
    requests.RequestException
        If the download fails.
    """
    with requests.get(url, stream=True, timeout=TIMEOUT_SECONDS) as r:
        r.raise_for_status()
        with dest.open("wb") as f:
            for chunk in r.iter_content(CHUNK_BYTES):
                f.write(chunk)
    return {
        "file": dest.name,
        "source_url": url,
        "downloaded_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "bytes": dest.stat().st_size,
        "rows": count_rows(dest),
        "sha256": sha256_of(dest),
    }


def finish_snapshot(tmp: Path, raw_dir: Path, now: datetime) -> Path:
    """Rename a finished temporary folder to its snapshot name.

    Parameters
    ----------
    tmp : Path
        Temporary folder holding the downloaded datasets.
    raw_dir : Path
        The ``data/raw`` folder.
    now : datetime
        Time of the run, used in the folder name.

    Returns
    -------
    Path
        ``snapshot_<YYYYMMDD>``, or ``snapshot_<YYYYMMDD>_<HHMMSS>`` if today's
        snapshot already exists (raw files are never overwritten).
    """
    final = raw_dir / f"snapshot_{now:%Y%m%d}"
    if final.exists():
        final = raw_dir / f"snapshot_{now:%Y%m%d_%H%M%S}"
    tmp.rename(final)
    return final


def download_all(only: str | None = None) -> Path:
    """Download every configured dataset into a new dated snapshot folder.

    Parameters
    ----------
    only : str, optional
        Download just this dataset (its name in config.yaml).

    Returns
    -------
    Path
        The snapshot folder that was written.

    Raises
    ------
    ValueError
        If ``only`` is not a dataset name in config.yaml.
    requests.RequestException, RuntimeError
        If a download fails. The temporary folder is removed and no snapshot is created.
    """
    cfg = load_config()
    datasets = cfg["neso"]["datasets"]
    if only and only not in datasets:
        raise ValueError(f"Unknown dataset {only!r}; choose one of {list(datasets)}")
    raw_dir = project_path(cfg["paths"]["raw"])
    now = datetime.now()
    tmp = raw_dir / f".downloading_{now:%Y%m%d_%H%M%S}"
    tmp.mkdir()
    try:
        for name, info in datasets.items():
            if only and name != only:
                continue
            folder = tmp / name
            folder.mkdir()
            meta = {
                "dataset": name,
                "page": info["page"],
                "licence": "NESO Open Data Licence",
                "attribution": cfg["neso"]["attribution"],
                "files": [],
            }
            for res in list_csv_resources(cfg["neso"]["api"], info["package_id"]):
                filename = res["url"].rsplit("/", 1)[-1]
                log.info("Downloading %s / %s", name, filename)
                meta["files"].append(download_file(res["url"], folder / filename))
            (folder / "metadata.json").write_text(json.dumps(meta, indent=2))
            log.info("%s: %d files downloaded", name, len(meta["files"]))
    except Exception:
        shutil.rmtree(tmp, ignore_errors=True)  # no half-filled snapshot is left behind
        log.error("Download failed - no snapshot created")
        raise
    snapshot = finish_snapshot(tmp, raw_dir, now)
    log.info("Snapshot saved to %s", snapshot)
    return snapshot


if __name__ == "__main__":
    setup_logging()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", help="download one dataset by its config name")
    args = parser.parse_args()
    download_all(args.only)
