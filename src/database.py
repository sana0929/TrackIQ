"""PostgreSQL persistence with parameterized queries."""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone

from src.config import get_settings
from src.exceptions import DatabaseUnavailableError
from src.models import AnalysisResult, CaseEvaluation, IncidentRecord

logger = logging.getLogger(__name__)

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS incidents (
    id TEXT PRIMARY KEY,
    title TEXT NOT NULL,
    service TEXT NOT NULL,
    error_message TEXT NOT NULL,
    description TEXT NOT NULL,
    cpu_usage DOUBLE PRECISION,
    memory_usage DOUBLE PRECISION,
    traffic_level TEXT,
    database_connections DOUBLE PRECISION,
    recent_deployment BOOLEAN,
    response_time DOUBLE PRECISION,
    logs TEXT,
    symptoms JSONB,
    resolution TEXT,
    recommended_check TEXT,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS diagnoses (
    id BIGSERIAL PRIMARY KEY,
    error_message TEXT,
    service TEXT,
    predicted_root_cause TEXT NOT NULL,
    confidence DOUBLE PRECISION NOT NULL,
    reasoning TEXT,
    supporting_evidence JSONB,
    alternative_causes JSONB,
    next_action TEXT,
    retrieved_incidents JSONB,
    latency JSONB,
    demo_mode BOOLEAN NOT NULL DEFAULT FALSE,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS evaluation_results (
    id BIGSERIAL PRIMARY KEY,
    case_id TEXT NOT NULL,
    expected_root_cause TEXT NOT NULL,
    predicted_root_cause TEXT NOT NULL,
    correct BOOLEAN NOT NULL,
    retrieval_hit BOOLEAN NOT NULL,
    evidence_supported BOOLEAN NOT NULL,
    failure_category TEXT,
    retrieved_ids JSONB,
    latency JSONB,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
"""


def _connect(database_url: str | None = None):
    try:
        import psycopg
    except ImportError as exc:
        raise DatabaseUnavailableError("psycopg is not installed") from exc
    url = database_url or get_settings().database_url
    try:
        return psycopg.connect(url)
    except Exception as exc:  # noqa: BLE001 - surface driver errors as a domain error
        raise DatabaseUnavailableError(
            f"PostgreSQL is unavailable ({exc}). Check DATABASE_URL and that the server is running."
        ) from exc


def setup_schema(database_url: str | None = None) -> None:
    with _connect(database_url) as conn:
        conn.execute(SCHEMA_SQL)
        conn.commit()


def upsert_incidents(incidents: list[IncidentRecord], database_url: str | None = None) -> None:
    sql = """
        INSERT INTO incidents (
            id, title, service, error_message, description, cpu_usage, memory_usage,
            traffic_level, database_connections, recent_deployment, response_time,
            logs, symptoms, resolution, recommended_check, created_at
        ) VALUES (
            %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s::jsonb, %s, %s, %s
        )
        ON CONFLICT (id) DO UPDATE SET
            title = EXCLUDED.title,
            service = EXCLUDED.service,
            error_message = EXCLUDED.error_message,
            description = EXCLUDED.description,
            cpu_usage = EXCLUDED.cpu_usage,
            memory_usage = EXCLUDED.memory_usage,
            traffic_level = EXCLUDED.traffic_level,
            database_connections = EXCLUDED.database_connections,
            recent_deployment = EXCLUDED.recent_deployment,
            response_time = EXCLUDED.response_time,
            logs = EXCLUDED.logs,
            symptoms = EXCLUDED.symptoms,
            resolution = EXCLUDED.resolution,
            recommended_check = EXCLUDED.recommended_check
    """
    now = datetime.now(timezone.utc)
    with _connect(database_url) as conn:
        for incident in incidents:
            conn.execute(
                sql,
                (
                    incident.id,
                    incident.title,
                    incident.service,
                    incident.error_message,
                    incident.description,
                    incident.cpu_usage,
                    incident.memory_usage,
                    incident.traffic_level,
                    incident.database_connections,
                    incident.recent_deployment,
                    incident.response_time,
                    incident.logs,
                    json.dumps(incident.symptoms),
                    incident.resolution,
                    incident.recommended_check,
                    now,
                ),
            )
        conn.commit()


def insert_diagnosis(
    request_service: str,
    request_error: str,
    result: AnalysisResult,
    database_url: str | None = None,
) -> None:
    sql = """
        INSERT INTO diagnoses (
            error_message, service, predicted_root_cause, confidence, reasoning,
            supporting_evidence, alternative_causes, next_action, retrieved_incidents,
            latency, demo_mode, created_at
        ) VALUES (%s, %s, %s, %s, %s, %s::jsonb, %s::jsonb, %s, %s::jsonb, %s::jsonb, %s, %s)
    """
    with _connect(database_url) as conn:
        conn.execute(
            sql,
            (
                request_error,
                request_service,
                result.root_cause,
                result.confidence,
                result.reasoning,
                json.dumps(result.supporting_evidence),
                json.dumps(result.alternative_causes),
                result.next_action,
                json.dumps([item.model_dump() for item in result.retrieved_incidents]),
                json.dumps(result.latency.model_dump()),
                result.demo_mode,
                datetime.now(timezone.utc),
            ),
        )
        conn.commit()


def insert_evaluation(row: CaseEvaluation, database_url: str | None = None) -> None:
    sql = """
        INSERT INTO evaluation_results (
            case_id, expected_root_cause, predicted_root_cause, correct, retrieval_hit,
            evidence_supported, failure_category, retrieved_ids, latency, created_at
        ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s::jsonb, %s::jsonb, %s)
    """
    with _connect(database_url) as conn:
        conn.execute(
            sql,
            (
                row.case_id,
                row.expected_root_cause,
                row.predicted_root_cause,
                row.correct,
                row.retrieval_hit,
                row.evidence_supported,
                row.failure_category,
                json.dumps(row.retrieved_ids),
                json.dumps(row.latency.model_dump()),
                datetime.now(timezone.utc),
            ),
        )
        conn.commit()


def fetch_evaluation_summary(database_url: str | None = None) -> dict:
    sql = """
        SELECT
            COUNT(*) AS n,
            AVG(correct::int) AS accuracy,
            AVG(retrieval_hit::int) AS retrieval_hit_rate,
            AVG(evidence_supported::int) AS evidence_support_rate,
            AVG((latency->>'retrieval_ms')::double precision) AS avg_retrieval_ms,
            AVG((latency->>'total_ms')::double precision) AS avg_total_ms
        FROM evaluation_results
    """
    categories_sql = """
        SELECT failure_category, COUNT(*) AS n
        FROM evaluation_results
        WHERE failure_category IS NOT NULL
        GROUP BY failure_category
        ORDER BY n DESC
    """
    with _connect(database_url) as conn:
        summary = conn.execute(sql).fetchone()
        categories = conn.execute(categories_sql).fetchall()
    n = int(summary[0] or 0)
    return {
        "cases": n,
        "root_cause_accuracy": float(summary[1] or 0.0) if n else None,
        "retrieval_hit_rate": float(summary[2] or 0.0) if n else None,
        "evidence_support_rate": float(summary[3] or 0.0) if n else None,
        "average_retrieval_latency_ms": float(summary[4] or 0.0) if n else None,
        "average_total_latency_ms": float(summary[5] or 0.0) if n else None,
        "failure_count": sum(int(row[1]) for row in categories),
        "failure_categories": {str(row[0]): int(row[1]) for row in categories},
        "note": "No evaluation rows stored yet. Run python scripts/run_evaluation.py."
        if n == 0
        else None,
    }


def ping_database(database_url: str | None = None) -> bool:
    try:
        with _connect(database_url) as conn:
            conn.execute("SELECT 1")
        return True
    except DatabaseUnavailableError:
        logger.warning("PostgreSQL ping failed", exc_info=True)
        return False
