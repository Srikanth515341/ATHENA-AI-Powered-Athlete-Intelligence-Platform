"""
Database Connection Module for ATHENA.

This module manages:

- PostgreSQL Connections
- SQLAlchemy Engine
- Session Management

Used by:
- Repository Layer
- Agents
- Dashboard
- Pipelines
"""

from contextlib import contextmanager

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from src.utils.logger import get_logger


LOGGER = get_logger(__name__)


class DatabaseConnection:
    """
    Database connection manager.
    """

    def __init__(
        self,
        database_url: str = (
            "postgresql+psycopg2://"
            "postgres:Srikanth%40123"
            "@localhost:5432/athena"
        )
    ):
        self.database_url = database_url

        self.engine = create_engine(
            self.database_url,
            pool_pre_ping=True,
            echo=False
        )

        self.session_factory = sessionmaker(
            autocommit=False,
            autoflush=False,
            bind=self.engine
        )

        LOGGER.info(
            "Database engine initialized"
        )

    def get_engine(self):
        """
        Return SQLAlchemy engine.

        Returns
        -------
        Engine
        """

        return self.engine

    def create_session(self):
        """
        Create new database session.

        Returns
        -------
        Session
        """

        return self.session_factory()

    @contextmanager
    def session_scope(self):
        """
        Transactional session scope.

        Yields
        ------
        Session
        """

        session = self.create_session()

        try:

            yield session

            session.commit()

        except Exception:

            session.rollback()

            LOGGER.exception(
                "Database transaction failed"
            )

            raise

        finally:

            session.close()

    def test_connection(
        self
    ) -> bool:
        """
        Test database connectivity.

        Returns
        -------
        bool
        """

        try:

            with self.engine.connect():
                pass

            LOGGER.info(
                "Database connection successful"
            )

            return True

        except Exception:

            LOGGER.exception(
                "Database connection failed"
            )

            return False


database_connection = DatabaseConnection()