import os
from pathlib import Path

import psycopg
from psycopg.types.json import Jsonb

DSN = os.getenv("DATABASE_URL", "postgresql://ml@db:5432/ml")


def ensure_schema():
    # PostgreSQL's container only runs init scripts on an empty data volume.
    schema = Path(__file__).resolve().parents[1] / "initdb" / "init.sql"
    with psycopg.connect(DSN, connect_timeout=3) as conn:
        conn.execute(schema.read_text(encoding="utf-8"))


def check_connection():
    with psycopg.connect(DSN, connect_timeout=3) as conn:
        conn.execute("SELECT 1").fetchone()


def save_prediction(features, result):
    with psycopg.connect(DSN, connect_timeout=3) as conn:
        row = conn.execute(
            "INSERT INTO predictions (input, output) VALUES (%s, %s) RETURNING id",
            (Jsonb(features), Jsonb(result)),
        ).fetchone()
    # The connection context commits before a successful response is returned.
    return row[0]


def save_feedback(prediction_id: int, true_label: int):
    with psycopg.connect(DSN, connect_timeout=3) as conn:
        row = conn.execute(
            """
            UPDATE predictions
               SET feedback_at = CASE WHEN true_label IS DISTINCT FROM %s
                                      THEN now() ELSE feedback_at END,
                   true_label = %s
             WHERE id = %s
             RETURNING (output->>'class_id')::integer
            """,
            (true_label, true_label, prediction_id),
        ).fetchone()
    return row[0] if row is not None else None
