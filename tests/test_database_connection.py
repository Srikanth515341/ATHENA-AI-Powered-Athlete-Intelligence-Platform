"""
Tests for database connection layer.
"""

from unittest.mock import MagicMock
from unittest.mock import patch

from src.database.connection import (
    DatabaseConnection
)


@patch(
    "src.database.connection.create_engine"
)
def test_database_connection_initialization(
    mock_create_engine
):
    """
    Test database connection creation.
    """

    mock_engine = MagicMock()

    mock_create_engine.return_value = (
        mock_engine
    )

    connection = DatabaseConnection(
        database_url=(
            "postgresql://test:test@localhost/test"
        )
    )

    assert connection is not None

    assert (
        connection.database_url
        ==
        "postgresql://test:test@localhost/test"
    )


@patch(
    "src.database.connection.create_engine"
)
def test_get_engine(
    mock_create_engine
):
    """
    Test engine retrieval.
    """

    mock_engine = MagicMock()

    mock_create_engine.return_value = (
        mock_engine
    )

    connection = DatabaseConnection()

    assert (
        connection.get_engine()
        == mock_engine
    )


@patch(
    "src.database.connection.create_engine"
)
def test_create_session(
    mock_create_engine
):
    """
    Test session creation.
    """

    mock_engine = MagicMock()

    mock_create_engine.return_value = (
        mock_engine
    )

    connection = DatabaseConnection()

    session = (
        connection.create_session()
    )

    assert session is not None


@patch(
    "src.database.connection.create_engine"
)
def test_successful_connection(
    mock_create_engine
):
    """
    Test successful database connectivity.
    """

    mock_engine = MagicMock()

    mock_context = MagicMock()

    mock_engine.connect.return_value.__enter__.return_value = (
        mock_context
    )

    mock_create_engine.return_value = (
        mock_engine
    )

    connection = DatabaseConnection()

    assert (
        connection.test_connection()
        is True
    )


@patch(
    "src.database.connection.create_engine"
)
def test_failed_connection(
    mock_create_engine
):
    """
    Test failed database connectivity.
    """

    mock_engine = MagicMock()

    mock_engine.connect.side_effect = (
        Exception("Connection failed")
    )

    mock_create_engine.return_value = (
        mock_engine
    )

    connection = DatabaseConnection()

    assert (
        connection.test_connection()
        is False
    )


@patch(
    "src.database.connection.create_engine"
)
def test_session_scope_commit(
    mock_create_engine
):
    """
    Test session commit workflow.
    """

    mock_engine = MagicMock()

    mock_create_engine.return_value = (
        mock_engine
    )

    connection = DatabaseConnection()

    session = MagicMock()

    connection.create_session = (
        MagicMock(
            return_value=session
        )
    )

    with connection.session_scope():
        pass

    session.commit.assert_called_once()

    session.close.assert_called_once()


@patch(
    "src.database.connection.create_engine"
)
def test_session_scope_rollback(
    mock_create_engine
):
    """
    Test session rollback workflow.
    """

    mock_engine = MagicMock()

    mock_create_engine.return_value = (
        mock_engine
    )

    connection = DatabaseConnection()

    session = MagicMock()

    connection.create_session = (
        MagicMock(
            return_value=session
        )
    )

    try:

        with connection.session_scope():

            raise ValueError(
                "Test Error"
            )

    except ValueError:
        pass

    session.rollback.assert_called_once()

    session.close.assert_called_once()