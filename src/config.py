"""Load the project configuration and set up logging."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "config.yaml"
LOG_FORMAT = "%(asctime)s %(levelname)s %(name)s: %(message)s"


def load_config(path: Path = CONFIG_PATH) -> dict[str, Any]:
    """Read config.yaml and return it as a dictionary.

    Parameters
    ----------
    path : Path
        Location of the YAML file.

    Returns
    -------
    dict
        Parsed configuration.

    Raises
    ------
    FileNotFoundError
        If the config file does not exist.
    """
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")
    with path.open() as f:
        return yaml.safe_load(f)


def project_path(relative: str) -> Path:
    """Return an absolute path inside the project and create the folder if needed.

    Parameters
    ----------
    relative : str
        Path relative to the project root, e.g. ``"results"``.

    Returns
    -------
    Path
        The absolute folder path.
    """
    p = ROOT / relative
    p.mkdir(parents=True, exist_ok=True)
    return p


def setup_logging(level: int = logging.INFO) -> None:
    """Show log messages with time, level and source.

    Call this once at the start of a script or notebook (library modules only
    create loggers; they never configure logging themselves).

    Parameters
    ----------
    level : int, optional
        Lowest level to show (default INFO).
    """
    logging.basicConfig(level=level, format=LOG_FORMAT)


def get_logger(name: str) -> logging.Logger:
    """Return the logger for a module.

    Parameters
    ----------
    name : str
        Usually ``__name__``.

    Returns
    -------
    logging.Logger
        The module's logger. Messages appear once ``setup_logging`` has been called.
    """
    return logging.getLogger(name)
