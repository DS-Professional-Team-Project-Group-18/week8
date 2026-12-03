"""Load and clean the three NESO datasets from a snapshot folder.

D1 constraint breakdown: one row per day, all yearly files combined.
D2 generation mix: half-hourly, DATETIME in UTC.
D3 day-ahead flows and limits: half-hourly per constraint group, local GB time.

Each loader records how many duplicate rows it removed from the raw files in
``df.attrs["raw_duplicates"]``, so the data quality report can show them.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import get_logger

log = get_logger(__name__)

# A snapshot is only usable when these dataset folders hold at least one CSV
REQUIRED_DATASETS = ("constraint_breakdown", "generation_mix")
ISO_DATE = r"^\d{4}-\d{2}-\d{2}$"
UK_DATE = r"^\d{1,2}/\d{1,2}/\d{4}$"


def snake(name: str) -> str:
    """Turn a column header into a snake_case name.

    Parameters
    ----------
    name : str
        Original header, for example ``"Thermal Volume (MWh)"``.

    Returns
    -------
    str
        Lower-case name with ``_`` between words, for example ``"thermal_volume_mwh"``.
    """
    s = re.sub(r"[^0-9a-zA-Z]+", "_", str(name).strip().lstrip("﻿")).strip("_")
    return s.lower()


def find_column(columns: list[str], *keywords: str, exclude: tuple[str, ...] = ()) -> str:
    """Return the single column whose name contains every keyword.

    Parameters
    ----------
    columns : list of str
        Column names to search.
    *keywords : str
        Words that must all appear in the name (case is ignored).
    exclude : tuple of str, optional
        Words that must not appear in the name.

    Returns
    -------
    str
        The one matching column name.

    Raises
    ------
    KeyError
        If no column, or more than one column, matches.
    """
    hits = [c for c in columns if all(k in c.lower() for k in keywords) and not any(x in c.lower() for x in exclude)]
    if len(hits) != 1:
        raise KeyError(f"Expected one column containing {keywords}, found {hits} in {columns}")
    return hits[0]


def csv_files(folder: Path) -> list[Path]:
    """Return the CSV files in a dataset folder, sorted by name.

    Parameters
    ----------
    folder : Path
        Dataset folder inside a snapshot.

    Returns
    -------
    list of Path
        CSV files (``.csv`` or compressed ``.csv.*``).

    Raises
    ------
    FileNotFoundError
        If the folder holds no CSV files.
    """
    files = sorted(folder.glob("*.csv*"))
    if not files:
        raise FileNotFoundError(f"No CSV files in {folder}")
    return files


def is_complete_snapshot(folder: Path, required: tuple[str, ...] = REQUIRED_DATASETS) -> bool:
    """Return True if every required dataset folder in ``folder`` holds a CSV file.

    Parameters
    ----------
    folder : Path
        A ``snapshot_*`` folder.
    required : tuple of str, optional
        Dataset folder names that must be present.

    Returns
    -------
    bool
        True when the snapshot can be used by the pipeline.
    """
    return all(any((folder / name).glob("*.csv*")) for name in required)


def latest_snapshot(raw_dir: Path, pinned: str | None = None) -> Path:
    """Return the snapshot folder to use.

    Parameters
    ----------
    raw_dir : Path
        The ``data/raw`` folder.
    pinned : str, optional
        A snapshot date such as ``"20261203"`` to always use that snapshot.
        ``None`` or ``"latest"`` means the newest complete snapshot.

    Returns
    -------
    Path
        The chosen ``data/raw/snapshot_*`` folder. Empty or half-finished
        folders are skipped, so a failed download cannot become "latest".

    Raises
    ------
    FileNotFoundError
        If the pinned snapshot is missing or no complete snapshot exists.
    """
    if pinned and str(pinned).lower() != "latest":
        folder = raw_dir / f"snapshot_{pinned}"
        if not is_complete_snapshot(folder):
            raise FileNotFoundError(f"Pinned snapshot {folder} is missing or incomplete")
        return folder
    snaps = sorted(p for p in raw_dir.glob("snapshot_*") if p.is_dir() and is_complete_snapshot(p))
    if not snaps:
        raise FileNotFoundError(f"No complete snapshot in {raw_dir}. Run: python -m src.data.download_data")
    return snaps[-1]


def parse_dates(values: pd.Series) -> pd.Series:
    """Parse the dates of one file with one explicit format.

    Each file is checked on its own, so a file written as 01/04/2018 is always
    read day-first and can never be confused with a file written as 2018-04-01.
    A time part after the date (``2017-04-01 00:00`` or ``2017-04-01T00:00``) is ignored.

    Parameters
    ----------
    values : pd.Series
        Date values from one file.

    Returns
    -------
    pd.Series
        Dates as ``datetime64``; empty cells become ``NaT``.

    Raises
    ------
    ValueError
        If the file mixes date formats or uses an unknown format.
    """
    text = values.astype(str).str.strip().str.split(r"[ T]", n=1, regex=True).str[0]
    present = text[~text.isin(["", "nan", "NaT", "None"])]
    if present.str.match(ISO_DATE).all():
        return pd.to_datetime(text, format="%Y-%m-%d", errors="coerce")
    if present.str.match(UK_DATE).all():
        return pd.to_datetime(text, format="%d/%m/%Y", errors="coerce")
    examples = present[~present.str.match(ISO_DATE)].head(3).tolist()
    raise ValueError(f"Dates must all be YYYY-MM-DD or all DD/MM/YYYY in one file; found e.g. {examples}")


def load_constraint_breakdown(folder: Path) -> pd.DataFrame:
    """Combine all yearly D1 files into one daily table.

    Parameters
    ----------
    folder : Path
        The ``constraint_breakdown`` folder of a snapshot.

    Returns
    -------
    pd.DataFrame
        Columns ``date``, ``thermal_volume_signed`` (MWh), ``thermal_cost`` (GBP)
        and every original column in snake_case. Duplicate dates keep the row
        from the most recent file.

    Raises
    ------
    FileNotFoundError
        If the folder holds no CSV files.
    KeyError
        If the date, thermal volume or thermal cost column cannot be found.
    ValueError
        If a file mixes date formats or every file is empty.
    """
    files = csv_files(folder)
    frames = []
    for f in files:
        df = pd.read_csv(f, encoding="utf-8-sig", thousands=",")
        df.columns = [snake(c) for c in df.columns]
        if df.empty:
            log.warning("D1: %s has no rows", f.name)
            continue
        date_col = find_column(list(df.columns), "date")
        df["date"] = parse_dates(df[date_col]).dt.normalize()  # one date format per file
        df["source_file"] = f.name
        frames.append(df)
    if not frames:
        raise ValueError(f"All constraint breakdown files in {folder} are empty")
    df = pd.concat(frames, ignore_index=True)
    cols = list(df.columns)
    vol_col = find_column(cols, "thermal", "volume")
    cost_col = find_column(cols, "thermal", "cost")
    bad = int(df["date"].isna().sum())
    if bad:
        log.warning("D1: %d rows with unreadable dates dropped", bad)
        df = df.dropna(subset=["date"])
    df["thermal_volume_signed"] = pd.to_numeric(df[vol_col], errors="coerce")
    df["thermal_cost"] = pd.to_numeric(df[cost_col], errors="coerce")
    before = len(df)
    df = df.sort_values(["date", "source_file"]).drop_duplicates("date", keep="last")
    removed = before - len(df)
    if removed:
        log.warning("D1: %d duplicate dates removed (kept latest file)", removed)
    log.info(
        "D1: %d days from %s to %s (%d files)", len(df), df["date"].min().date(), df["date"].max().date(), len(files)
    )
    out = df.reset_index(drop=True)
    out.attrs["raw_duplicates"] = removed
    return out


def load_generation_mix(folder: Path) -> pd.DataFrame:
    """Load the half-hourly generation mix with DATETIME as UTC timestamps.

    Parameters
    ----------
    folder : Path
        The ``generation_mix`` folder of a snapshot. Every CSV in it is read.

    Returns
    -------
    pd.DataFrame
        One row per half-hour, sorted, with a UTC ``DATETIME`` column.
        Repeated timestamps keep the last row.

    Raises
    ------
    FileNotFoundError
        If the folder holds no CSV files.
    KeyError
        If a file has no DATETIME column.
    """
    frames = []
    for f in csv_files(folder):
        df = pd.read_csv(f, encoding="utf-8-sig", thousands=",")
        if "DATETIME" not in df.columns:
            raise KeyError(f"DATETIME column missing in {f.name}")
        frames.append(df)
    df = pd.concat(frames, ignore_index=True)
    df["DATETIME"] = pd.to_datetime(df["DATETIME"], utc=True, format="mixed")
    before = len(df)
    df = df.sort_values("DATETIME").drop_duplicates("DATETIME", keep="last")
    removed = before - len(df)
    log.info("D2: %d half-hours from %s to %s", len(df), df["DATETIME"].min(), df["DATETIME"].max())
    out = df.reset_index(drop=True)
    out.attrs["raw_duplicates"] = removed
    return out


def load_day_ahead(folder: Path, sentinel: float = 99999) -> pd.DataFrame:
    """Load and clean the day-ahead constraint flows and limits.

    Cleaning: parse the timestamps (local GB time); remove rows that are exact
    copies (same group, time, limit and flow); keep both readings of the
    repeated hour when the clocks go back; set the ``sentinel`` "no limit"
    value and zero limits to missing; add ``utilisation`` = |flow| / limit.

    Parameters
    ----------
    folder : Path
        The ``day_ahead_flows`` folder of a snapshot. Every CSV in it is read.
    sentinel : float, optional
        Limit value that means "no limit" (99999 in NESO's files).

    Returns
    -------
    pd.DataFrame
        Columns ``group``, ``timestamp_local``, ``limit_mw``, ``flow_mw``,
        ``utilisation`` and ``date``.

    Raises
    ------
    FileNotFoundError
        If the folder holds no CSV files.
    KeyError
        If the group, time, limit or flow column cannot be found.
    """
    frames = []
    for f in csv_files(folder):
        df = pd.read_csv(f, encoding="utf-8-sig", thousands=",")
        df.columns = [snake(c) for c in df.columns]
        cols = list(df.columns)
        group_col = find_column(cols, "group") if any("group" in c for c in cols) else find_column(cols, "constraint")
        frames.append(
            pd.DataFrame(
                {
                    "group": df[group_col].astype(str).str.strip(),
                    "timestamp_local": pd.to_datetime(
                        df[find_column(cols, "date")].astype(str).str.strip(), format="mixed", errors="coerce"
                    ),
                    "limit_mw": pd.to_numeric(df[find_column(cols, "limit")], errors="coerce"),
                    "flow_mw": pd.to_numeric(df[find_column(cols, "flow")], errors="coerce"),
                }
            )
        )
    out = pd.concat(frames, ignore_index=True)
    n_nat = int(out["timestamp_local"].isna().sum())
    if n_nat:
        log.warning("D3: %d unreadable timestamps dropped", n_nat)
        out = out.dropna(subset=["timestamp_local"])
    before = len(out)
    out = out.drop_duplicates(keep="last")  # exact copies only
    removed = before - len(out)
    repeated = int(out.duplicated(["group", "timestamp_local"]).sum())
    log.info("D3: %d duplicate rows removed; %d repeated clock-change readings kept", removed, repeated)
    n_sent = int((out["limit_mw"] >= sentinel).sum())
    n_zero = int((out["limit_mw"] == 0).sum())
    out.loc[(out["limit_mw"] >= sentinel) | (out["limit_mw"] == 0), "limit_mw"] = np.nan
    log.info("D3: %d sentinel and %d zero limits set to missing", n_sent, n_zero)
    out["utilisation"] = out["flow_mw"].abs() / out["limit_mw"]
    out["date"] = out["timestamp_local"].dt.normalize()
    out = out.sort_values(["timestamp_local", "group"], kind="stable").reset_index(drop=True)
    out.attrs["raw_duplicates"] = removed
    return out
