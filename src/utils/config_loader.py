"""
Configuration loader for ATHENA.

This module provides centralized access to YAML configuration files.

Supported configurations:
- config.yaml
- database.yaml
- model.yaml
- agent.yaml
- logging.yaml
"""

from pathlib import Path
from typing import Any, Dict

import yaml


class ConfigLoader:
    """
    Centralized configuration loader.

    Example
    -------
    config = ConfigLoader.load("config.yaml")
    """

    CONFIG_DIRECTORY = Path("configs")

    @classmethod
    def load(cls, filename: str) -> Dict[str, Any]:
        """
        Load a YAML configuration file.

        Parameters
        ----------
        filename : str
            Configuration filename.

        Returns
        -------
        Dict[str, Any]
            Configuration dictionary.

        Raises
        ------
        FileNotFoundError
            If configuration file does not exist.
        ValueError
            If configuration file is empty.
        """

        file_path = cls.CONFIG_DIRECTORY / filename

        if not file_path.exists():
            raise FileNotFoundError(
                f"Configuration file not found: {file_path}"
            )

        with open(file_path, "r", encoding="utf-8") as file:
            config = yaml.safe_load(file)

        if config is None:
            raise ValueError(
                f"Configuration file is empty: {file_path}"
            )

        return config

    @classmethod
    def load_general_config(cls) -> Dict[str, Any]:
        """
        Load application configuration.
        """

        return cls.load("config.yaml")

    @classmethod
    def load_database_config(cls) -> Dict[str, Any]:
        """
        Load database configuration.
        """

        return cls.load("database.yaml")

    @classmethod
    def load_model_config(cls) -> Dict[str, Any]:
        """
        Load machine learning configuration.
        """

        return cls.load("model.yaml")

    @classmethod
    def load_agent_config(cls) -> Dict[str, Any]:
        """
        Load agent configuration.
        """

        return cls.load("agent.yaml")

    @classmethod
    def load_logging_config(cls) -> Dict[str, Any]:
        """
        Load logging configuration.
        """

        return cls.load("logging.yaml")