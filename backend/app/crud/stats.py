import re

from sqlalchemy import text
from sqlmodel import Session

StatValue = str | int | float | None
StatRow = dict[str, StatValue]


LLM_CALLS = """
    SELECT
        o.name AS organization,
        p.name AS project,
        COUNT(*) FILTER (WHERE l.inserted_at >= now() - INTERVAL '24 hours')  AS calls_24h,
        COUNT(*) AS calls_7d
    FROM llm_call l
    INNER JOIN organization o ON l.organization_id = o.id
    INNER JOIN project p ON l.project_id = p.id
    WHERE l.inserted_at >= now() - INTERVAL '168 hours'
      AND l.deleted_at IS NULL
    GROUP BY o.name, p.name
    ORDER BY calls_7d DESC
"""

LLM_TOKENS = """
    SELECT
        o.name AS organization,
        p.name AS project,
        l.model AS model,
        COALESCE(SUM((l.usage->>'total_tokens')::INTEGER)
            FILTER (WHERE l.inserted_at >= now() - INTERVAL '24 hours'), 0) AS tokens_24h,
        COALESCE(SUM((l.usage->>'total_tokens')::INTEGER), 0) AS tokens_7d
    FROM llm_call l
    INNER JOIN organization o ON l.organization_id = o.id
    INNER JOIN project p ON l.project_id = p.id
    WHERE l.inserted_at >= now() - INTERVAL '168 hours'
      AND l.deleted_at IS NULL
    GROUP BY o.name, p.name, l.model
    ORDER BY tokens_7d DESC
"""

LLM_MODALITY = """
    SELECT
        o.name AS organization,
        p.name AS project,
        CASE
            WHEN l.input_type = 'text'  AND l.output_type = 'text'  THEN 'TEXT'
            WHEN l.input_type = 'audio' AND l.output_type = 'text'  THEN 'STT'
            WHEN l.input_type = 'text'  AND l.output_type = 'audio' THEN 'TTS'
            ELSE 'OTHER'
        END AS modality,
        COUNT(*) FILTER (WHERE l.inserted_at >= now() - INTERVAL '24 hours')  AS calls_24h,
        COUNT(*) AS calls_7d
    FROM llm_call l
    INNER JOIN organization o ON l.organization_id = o.id
    INNER JOIN project p ON l.project_id = p.id
    WHERE l.inserted_at >= now() - INTERVAL '168 hours'
      AND l.deleted_at IS NULL
    GROUP BY o.name, p.name, modality
    ORDER BY o.name, p.name, modality
"""

JOBS = """
    SELECT
        o.name AS organization,
        p.name AS project,
        j.job_type AS job_type,
        COUNT(*) FILTER (WHERE j.inserted_at >= now() - INTERVAL '24 hours')  AS jobs_24h,
        COUNT(*) AS jobs_7d
    FROM job j
    INNER JOIN project p ON j.project_id = p.id
    INNER JOIN organization o ON p.organization_id = o.id
    WHERE j.inserted_at >= now() - INTERVAL '168 hours'
    GROUP BY o.name, p.name, j.job_type
    ORDER BY o.name, p.name, j.job_type
"""

WEBHOOK_SUMMARY = """
    SELECT
        COUNT(*) FILTER (WHERE status <> 'REJECTED')                      AS sent,
        COUNT(*) FILTER (WHERE status = 'REJECTED')                       AS rejected,
        COUNT(*) FILTER (WHERE status = 'FAILED')                         AS failed,
        ROUND(
            100.0 * COUNT(*) FILTER (WHERE status = 'DELIVERED' AND attempt_count = 1)
            / NULLIF(COUNT(*) FILTER (WHERE status <> 'REJECTED'), 0), 1
        )::FLOAT AS first_attempt_success_pct,
        ROUND(
            100.0 * COUNT(*) FILTER (WHERE status = 'DELIVERED')
            / NULLIF(COUNT(*) FILTER (WHERE status <> 'REJECTED'), 0), 1
        )::FLOAT AS eventual_success_pct,
        ROUND(
            COALESCE(SUM(attempt_count - 1) FILTER (WHERE status <> 'REJECTED'), 0)::NUMERIC
            / NULLIF(COUNT(*) FILTER (WHERE status <> 'REJECTED'), 0), 1
        )::FLOAT AS retry_rate,
        ROUND(
            (percentile_cont(0.95) WITHIN GROUP (ORDER BY latency)
                FILTER (WHERE status = 'DELIVERED' AND attempt_count = 1))::NUMERIC, 1
        )::FLOAT AS p95_latency_ms,
        COUNT(*) FILTER (
            WHERE status = 'DELIVERED' AND attempt_count = 1 AND latency > 3000
        ) AS slow_over_3s
    FROM webhook_log
    WHERE inserted_at >= now() - INTERVAL '24 hours'
"""


WEBHOOK_FAILURES = """
    SELECT
        o.name AS organization,
        p.name AS project,
        COUNT(*) FILTER (WHERE w.status = 'FAILED') AS failed_24h
    FROM webhook_log w
    LEFT JOIN organization o ON w.organization_id = o.id
    LEFT JOIN project p ON w.project_id = p.id
    WHERE w.inserted_at >= now() - INTERVAL '24 hours'
    GROUP BY o.name, p.name
    HAVING COUNT(*) FILTER (WHERE w.status = 'FAILED') > 0
    ORDER BY failed_24h DESC
"""


WEBHOOK_FAILING_ENDPOINTS = """
    SELECT
        split_part(split_part(url, '?', 1), '#', 1) AS endpoint,
        COUNT(*) FILTER (WHERE status = 'FAILED') AS failures_24h,
        (array_agg(status_code ORDER BY inserted_at DESC)
            FILTER (WHERE status = 'FAILED'))[1] AS last_status_code,
        to_char(
            MIN(inserted_at) FILTER (WHERE status = 'FAILED'), 'YYYY-MM-DD HH24:MI'
        ) AS failing_since
    FROM webhook_log
    WHERE inserted_at >= now() - INTERVAL '24 hours'
    GROUP BY endpoint
    HAVING COUNT(*) FILTER (WHERE status = 'FAILED') > 5
    ORDER BY failures_24h DESC
"""

WEBHOOK_RETRY_RATE_BY_ENDPOINT = """
    SELECT
        split_part(split_part(url, '?', 1), '#', 1) AS endpoint,
        COUNT(*) AS sent_24h,
        ROUND(SUM(attempt_count - 1)::NUMERIC / NULLIF(COUNT(*), 0), 1)::FLOAT AS retry_rate
    FROM webhook_log
    WHERE inserted_at >= now() - INTERVAL '24 hours'
      AND status <> 'REJECTED'
    GROUP BY endpoint
    HAVING COUNT(*) >= 10
    ORDER BY retry_rate DESC
    LIMIT 10
"""

# Posted as a separate Discord message from the rest of the daily digest.
WEBHOOK_SECTION_TITLES = {
    "Webhook Summary",
    "Webhook Failures",
    "Failing Endpoints",
    "Webhook Retry Rate by Endpoint",
}

_SIMPLE_COUNT = """
    SELECT
        o.name AS organization,
        p.name AS project,
        COUNT(*) FILTER (WHERE t.inserted_at >= now() - INTERVAL '24 hours')  AS count_24h,
        COUNT(*) AS count_7d
    FROM {table} t
    INNER JOIN organization o ON t.organization_id = o.id
    INNER JOIN project p ON t.project_id = p.id
    WHERE t.inserted_at >= now() - INTERVAL '168 hours'
    GROUP BY o.name, p.name
    ORDER BY count_7d DESC
"""

SIMPLE_COUNT_TABLES = {
    "Evaluation Runs": "evaluation_run",
    "STT Results": "stt_result",
    "TTS Results": "tts_result",
    "Assessments": "assessment",
}

_IDENTIFIER = re.compile(r"^[a-z_][a-z0-9_]*$")


def _simple_count_sql(table: str) -> str:
    if not _IDENTIFIER.match(table):
        raise ValueError(f"unsafe table identifier: {table!r}")
    return _SIMPLE_COUNT.format(table=table)


def _rows(session: Session, sql: str) -> list[StatRow]:
    result = session.connection().execute(text(sql))
    return [dict(row) for row in result.mappings().all()]


def get_daily_stats(*, session: Session) -> dict[str, list[StatRow]]:
    stats: dict[str, list[StatRow]] = {
        "LLM Calls": _rows(session, LLM_CALLS),
        "LLM Tokens": _rows(session, LLM_TOKENS),
        "LLM Modality": _rows(session, LLM_MODALITY),
        "Jobs by Type": _rows(session, JOBS),
        "Webhook Summary": _rows(session, WEBHOOK_SUMMARY),
        "Webhook Failures": _rows(session, WEBHOOK_FAILURES),
        "Failing Endpoints": _rows(session, WEBHOOK_FAILING_ENDPOINTS),
        "Webhook Retry Rate by Endpoint": _rows(
            session, WEBHOOK_RETRY_RATE_BY_ENDPOINT
        ),
    }
    for label, table in SIMPLE_COUNT_TABLES.items():
        stats[label] = _rows(session, _simple_count_sql(table))
    return stats
