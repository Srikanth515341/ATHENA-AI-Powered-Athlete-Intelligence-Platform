"""
Database Initialization Module for ATHENA.

This module is responsible for:

- Creating database tables
- Dropping database tables
- Recreating schema
- Verifying database connectivity

Used by:
- Initial Setup
- Development Environment
- Deployment
"""

from src.database.connection import (
    database_connection
)
from src.database.models import (
    Base
)
from src.utils.logger import (
    get_logger
)


LOGGER = get_logger(__name__)


class DatabaseInitializer:
    """
    Database initialization service.
    """

    def __init__(self):
        self.engine = (
            database_connection.get_engine()
        )

    def create_tables(
        self
    ) -> None:
        """
        Create all database tables.
        """

        Base.metadata.create_all(
            bind=self.engine
        )

        LOGGER.info(
            "Database tables created successfully"
        )

    def drop_tables(
        self
    ) -> None:
        """
        Drop all database tables.
        """

        Base.metadata.drop_all(
            bind=self.engine
        )

        LOGGER.warning(
            "Database tables dropped"
        )

    def recreate_database(
        self
    ) -> None:
        """
        Recreate entire database schema.
        """

        LOGGER.info(
            "Recreating database schema"
        )

        self.drop_tables()

        self.create_tables()

        LOGGER.info(
            "Database recreation completed"
        )

    def verify_connection(
        self
    ) -> bool:
        """
        Verify database connection.

        Returns
        -------
        bool
        """

        return (
            database_connection
            .test_connection()
        )

    def initialize(
        self
    ) -> None:
        """
        Complete initialization workflow.
        """

        LOGGER.info(
            "Initializing ATHENA database"
        )

        if not self.verify_connection():

            raise ConnectionError(
                "Unable to connect to PostgreSQL database."
            )

        self.create_tables()

        LOGGER.info(
            "Database initialization completed successfully"
        )


def initialize_database():
    """
    Convenience helper function.
    """

    initializer = (
        DatabaseInitializer()
    )

    initializer.initialize()


if __name__ == "__main__":

    initialize_database()