"""
Logging Utility for ATHENA.

Provides centralized logging configuration
across the entire project.

Used by:
- Agents
- Pipelines
- Database Layer
- ML Layer
- Dashboard
"""

import logging
from pathlib import Path


LOG_DIRECTORY = Path("logs")

LOG_DIRECTORY.mkdir(
    parents=True,
    exist_ok=True
)


def get_logger(
    name: str
) -> logging.Logger:
    """
    Create and configure logger.

    Parameters
    ----------
    name : str

    Returns
    -------
    logging.Logger
    """

    logger = logging.getLogger(
        name
    )

    if logger.handlers:
        return logger

    logger.setLevel(
        logging.INFO
    )

    formatter = logging.Formatter(
        (
            "%(asctime)s | "
            "%(levelname)s | "
            "%(name)s | "
            "%(message)s"
        )
    )

    console_handler = (
        logging.StreamHandler()
    )

    console_handler.setFormatter(
        formatter
    )

    file_handler = (
        logging.FileHandler(
            LOG_DIRECTORY
            / "athena.log"
        )
    )

    file_handler.setFormatter(
        formatter
    )

    logger.addHandler(
        console_handler
    )

    logger.addHandler(
        file_handler
    )

    logger.propagate = False

    return logger


def configure_root_logger():
    """
    Configure root logger.
    """

    root_logger = (
        logging.getLogger()
    )

    if root_logger.handlers:
        return

    root_logger.setLevel(
        logging.INFO
    )

    formatter = logging.Formatter(
        (
            "%(asctime)s | "
            "%(levelname)s | "
            "%(name)s | "
            "%(message)s"
        )
    )

    console_handler = (
        logging.StreamHandler()
    )

    console_handler.setFormatter(
        formatter
    )

    root_logger.addHandler(
        console_handler
    )


LOGGER = get_logger(
    __name__
)