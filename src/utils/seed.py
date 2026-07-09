"""
Random Seed Utility for ATHENA.

This module ensures reproducibility across:

- NumPy
- Python Random
- Machine Learning Models

Used by:
- Training Pipeline
- Experiments
- Benchmarking
"""

import os
import random

import numpy as np

from src.utils.logger import (
    get_logger
)


LOGGER = get_logger(__name__)


def set_seed(
    seed: int = 42
) -> None:
    """
    Set global random seed.

    Parameters
    ----------
    seed : int
        Random seed value.
    """

    random.seed(seed)

    np.random.seed(seed)

    os.environ[
        "PYTHONHASHSEED"
    ] = str(seed)

    LOGGER.info(
        "Random seed set to %s",
        seed
    )


def get_seed_info(
    seed: int = 42
) -> dict:
    """
    Return seed configuration.

    Parameters
    ----------
    seed : int

    Returns
    -------
    dict
    """

    return {
        "seed": seed,
        "numpy_seed": seed,
        "python_seed": seed,
        "hash_seed": seed
    }