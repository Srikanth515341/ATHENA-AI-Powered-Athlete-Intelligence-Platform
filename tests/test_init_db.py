"""
Tests for database initialization.
"""

from unittest.mock import MagicMock
from unittest.mock import patch

from src.database.init_db import (
    DatabaseInitializer
)


@patch(
    "src.database.init_db.database_connection"
)
def test_verify_connection_success(
    mock_connection
):
    """
    Test successful connection verification.
    """

    mock_connection.test_connection.return_value = True

    initializer = DatabaseInitializer()

    assert (
        initializer.verify_connection()
        is True
    )


@patch(
    "src.database.init_db.database_connection"
)
def test_verify_connection_failure(
    mock_connection
):
    """
    Test failed connection verification.
    """

    mock_connection.test_connection.return_value = False

    initializer = DatabaseInitializer()

    assert (
        initializer.verify_connection()
        is False
    )


@patch(
    "src.database.init_db.Base"
)
@patch(
    "src.database.init_db.database_connection"
)
def test_create_tables(
    mock_connection,
    mock_base
):
    """
    Test table creation.
    """

    mock_engine = MagicMock()

    mock_connection.get_engine.return_value = (
        mock_engine
    )

    initializer = DatabaseInitializer()

    initializer.create_tables()

    mock_base.metadata.create_all.assert_called_once()


@patch(
    "src.database.init_db.Base"
)
@patch(
    "src.database.init_db.database_connection"
)
def test_drop_tables(
    mock_connection,
    mock_base
):
    """
    Test table deletion.
    """

    mock_engine = MagicMock()

    mock_connection.get_engine.return_value = (
        mock_engine
    )

    initializer = DatabaseInitializer()

    initializer.drop_tables()

    mock_base.metadata.drop_all.assert_called_once()


@patch.object(
    DatabaseInitializer,
    "drop_tables"
)
@patch.object(
    DatabaseInitializer,
    "create_tables"
)
def test_recreate_database(
    mock_create,
    mock_drop
):
    """
    Test schema recreation.
    """

    initializer = DatabaseInitializer()

    initializer.recreate_database()

    mock_drop.assert_called_once()

    mock_create.assert_called_once()


@patch.object(
    DatabaseInitializer,
    "verify_connection"
)
@patch.object(
    DatabaseInitializer,
    "create_tables"
)
def test_initialize_success(
    mock_create_tables,
    mock_verify
):
    """
    Test successful initialization.
    """

    mock_verify.return_value = True

    initializer = DatabaseInitializer()

    initializer.initialize()

    mock_create_tables.assert_called_once()


@patch.object(
    DatabaseInitializer,
    "verify_connection"
)
def test_initialize_connection_error(
    mock_verify
):
    """
    Test initialization failure.
    """

    mock_verify.return_value = False

    initializer = DatabaseInitializer()

    try:

        initializer.initialize()

        assert False

    except ConnectionError:

        assert True


def test_initializer_creation():
    """
    Test initializer object creation.
    """

    initializer = (
        DatabaseInitializer()
    )

    assert initializer is not None