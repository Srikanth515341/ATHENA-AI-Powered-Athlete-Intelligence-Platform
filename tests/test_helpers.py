"""
Tests for helper utilities.
"""

from pathlib import Path

from src.utils.helpers import (
    ensure_directory,
    file_exists,
    safe_float,
    safe_int
)


def test_safe_float():
    """
    Test float conversion.
    """

    assert safe_float("10.5") == 10.5
    assert safe_float("abc") == 0.0


def test_safe_int():
    """
    Test int conversion.
    """

    assert safe_int("10") == 10
    assert safe_int("abc") == 0


def test_ensure_directory(
    tmp_path
):
    """
    Test directory creation.
    """

    directory = (
        tmp_path
        / "sample_dir"
    )

    ensure_directory(
        directory
    )

    assert directory.exists()
    assert directory.is_dir()


def test_file_exists(
    tmp_path
):
    """
    Test file existence check.
    """

    file_path = (
        tmp_path
        / "sample.txt"
    )

    file_path.write_text(
        "ATHENA"
    )

    assert file_exists(
        file_path
    ) is True

    assert file_exists(
        tmp_path
        / "missing.txt"
    ) is False