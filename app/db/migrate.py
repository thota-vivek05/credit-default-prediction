
"""
Database schema migration.

Adds model tracking and historical explanation
columns without deleting existing predictions.

Usage:
    python -m app.db.migrate
"""

from sqlalchemy import text

from app.db.database import engine, Base
from app.db.models import Prediction


MIGRATIONS = [
    """
    ALTER TABLE predictions
    ADD COLUMN IF NOT EXISTS model_id VARCHAR(64)
    """,

    """
    ALTER TABLE predictions
    ADD COLUMN IF NOT EXISTS model_name VARCHAR(32)
    """,

    """
    ALTER TABLE predictions
    ADD COLUMN IF NOT EXISTS model_version VARCHAR(16)
    """,

    """
    ALTER TABLE predictions
    ADD COLUMN IF NOT EXISTS is_calibrated BOOLEAN
    """,

    """
    ALTER TABLE predictions
    ADD COLUMN IF NOT EXISTS low_risk_threshold DOUBLE PRECISION
    """,

    """
    ALTER TABLE predictions
    ADD COLUMN IF NOT EXISTS medium_risk_threshold DOUBLE PRECISION
    """,

    """
    ALTER TABLE predictions
    ADD COLUMN IF NOT EXISTS shap_base_value DOUBLE PRECISION
    """,

    """
    ALTER TABLE predictions
    ADD COLUMN IF NOT EXISTS feature_values JSON
    """,

    """
    ALTER TABLE predictions
    ADD COLUMN IF NOT EXISTS shap_output_space VARCHAR(32)
    """,

    """
    CREATE INDEX IF NOT EXISTS idx_predictions_model_id
    ON predictions(model_id)
    """
]


def migrate():

    Base.metadata.create_all(bind=engine)

    with engine.begin() as connection:

        for statement in MIGRATIONS:

            connection.execute(text(statement))

            print(f"Executed: {statement.strip()}")

    print("\nDatabase migration completed successfully.")


if __name__ == "__main__":

    migrate()
