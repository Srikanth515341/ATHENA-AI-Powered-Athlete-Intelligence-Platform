"""
Helper Utilities for ATHENA.

This module provides common helper functions for:

- JSON serialization
- Pickle persistence
- File operations
- Directory creation

Used by:
- ML Layer
- Explainability Layer
- Causality Layer
- Database Layer
- Agents
"""

import json
import pickle
from pathlib import Path
from typing import Any


def ensure_directory(
    path: str | Path
) -> Path:
    """
    Create directory if it does not exist.

    Parameters
    ----------
    path : str | Path

    Returns
    -------
    Path
    """

    directory = Path(path)

    directory.mkdir(
        parents=True,
        exist_ok=True
    )

    return directory


def save_json(
    data: dict,
    filepath: str | Path
) -> None:
    """
    Save dictionary as JSON file.

    Parameters
    ----------
    data : dict

    filepath : str | Path
    """

    filepath = Path(filepath)

    filepath.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(
        filepath,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            data,
            file,
            indent=4,
            ensure_ascii=False
        )


def load_json(
    filepath: str | Path
) -> dict:
    """
    Load JSON file.

    Parameters
    ----------
    filepath : str | Path

    Returns
    -------
    dict
    """

    with open(
        filepath,
        "r",
        encoding="utf-8"
    ) as file:

        return json.load(file)


def save_pickle(
    obj: Any,
    filepath: str | Path
) -> None:
    """
    Save Python object as pickle.

    Parameters
    ----------
    obj : Any

    filepath : str | Path
    """

    filepath = Path(filepath)

    filepath.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(
        filepath,
        "wb"
    ) as file:

        pickle.dump(
            obj,
            file
        )


def load_pickle(
    filepath: str | Path
) -> Any:
    """
    Load pickle object.

    Parameters
    ----------
    filepath : str | Path

    Returns
    -------
    Any
    """

    with open(
        filepath,
        "rb"
    ) as file:

        return pickle.load(
            file
        )


def file_exists(
    filepath: str | Path
) -> bool:
    """
    Check whether file exists.

    Parameters
    ----------
    filepath : str | Path

    Returns
    -------
    bool
    """

    return Path(
        filepath
    ).exists()


def write_text(
    filepath: str | Path,
    content: str
) -> None:
    """
    Write text file.

    Parameters
    ----------
    filepath : str | Path

    content : str
    """

    filepath = Path(filepath)

    filepath.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(
        filepath,
        "w",
        encoding="utf-8"
    ) as file:

        file.write(
            content
        )


def read_text(
    filepath: str | Path
) -> str:
    """
    Read text file.

    Parameters
    ----------
    filepath : str | Path

    Returns
    -------
    str
    """

    with open(
        filepath,
        "r",
        encoding="utf-8"
    ) as file:

        return file.read()


def object_to_dict(
    obj
) -> dict:
    """
    Convert object attributes
    into dictionary.

    Parameters
    ----------
    obj

    Returns
    -------
    dict
    """

    if hasattr(
        obj,
        "__dict__"
    ):
        return obj.__dict__

    return dict(obj)


def safe_float(
    value,
    default: float = 0.0
) -> float:
    """
    Safely convert value to float.

    Parameters
    ----------
    value

    default : float

    Returns
    -------
    float
    """

    try:
        return float(value)

    except (
        TypeError,
        ValueError
    ):
        return default


def safe_int(
    value,
    default: int = 0
) -> int:
    """
    Safely convert value to int.

    Parameters
    ----------
    value

    default : int

    Returns
    -------
    int
    """

    try:
        return int(value)

    except (
        TypeError,
        ValueError
    ):
        return default