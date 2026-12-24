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


# Never expose a callback URL verbatim: credentials in userinfo (user:pass@) or a token
# embedded in the path (the norm for real webhook providers, e.g. Discord/Slack hook
# URLs) must not reach the Discord stats channel. validate_callback_url (app/utils.py)
# checks scheme/hostname/IP only, so a URL with either would otherwise pass straight
# through split_part. url_no_secrets strips scheme, userinfo, query, and fragment,
# leaving only host+path to hash — two URLs differing only in credentials still group
# as the same endpoint, since the hash never sees the credentials at all. Userinfo ends
# at the LAST '@' before the path (as urlparse/urllib3 read it), so a password may hold '@'.
_WEBHOOK_LOG_WITH_SAFE_ENDPOINT = r"""
    SELECT
        *,
        regexp_replace(
            split_part(split_part(url, '?', 1), '#', 1),
            '^[a-zA-Z][a-zA-Z0-9+.-]*://(?:[^/]*@)?', ''
        ) AS url_no_secrets
    FROM webhook_log
    WHERE inserted_at >= now() - INTERVAL '24 hours'
"""
_ENDPOINT_COL = (
    "split_part(url_no_secrets, '/', 1) || '/' || substr(md5(url_no_secrets), 1, 8)"
)

WEBHOOK_FAILING_ENDPOINTS = f"""
    WITH log AS ({_WEBHOOK_LOG_WITH_SAFE_ENDPOINT})
    SELECT
        {_ENDPOINT_COL} AS endpoint,
        COUNT(*) FILTER (WHERE status = 'FAILED') AS failures_24h,
        (array_agg(status_code ORDER BY inserted_at DESC)
            FILTER (WHERE status = 'FAILED'))[1] AS last_status_code,
        to_char(
            MIN(inserted_at) FILTER (WHERE status = 'FAILED'), 'YYYY-MM-DD HH24:MI'
        ) AS failing_since
    FROM log
    GROUP BY endpoint
    HAVING COUNT(*) FILTER (WHERE status = 'FAILED') > 5
    ORDER BY failures_24h DESC
"""

WEBHOOK_RETRY_RATE_BY_ENDPOINT = f"""
    WITH log AS ({_WEBHOOK_LOG_WITH_SAFE_ENDPOINT})
    SELECT
        {_ENDPOINT_COL} AS endpoint,
        COUNT(*) AS sent_24h,
        ROUND(SUM(attempt_count - 1)::NUMERIC / NULLIF(COUNT(*), 0), 1)::FLOAT AS retry_rate
    FROM log
    WHERE status <> 'REJECTED'
    GROUP BY endpoint
    HAVING COUNT(*) >= 10
    ORDER BY retry_rate DESC
    LIMIT 10
"""

# Single source of truth for the four webhook section titles: used both as the dict
# keys below and as the set the cron route checks to split them into their own Discord
# message. A title changed in only one place would silently misroute that section.
WEBHOOK_SUMMARY_TITLE = "Webhook Summary"
WEBHOOK_FAILURES_TITLE = "Webhook Failures"
WEBHOOK_FAILING_ENDPOINTS_TITLE = "Failing Endpoints"
WEBHOOK_RETRY_RATE_TITLE = "Webhook Retry Rate by Endpoint"

WEBHOOK_SECTION_TITLES = {
    WEBHOOK_SUMMARY_TITLE,
    WEBHOOK_FAILURES_TITLE,
    WEBHOOK_FAILING_ENDPOINTS_TITLE,
    WEBHOOK_RETRY_RATE_TITLE,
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
        WEBHOOK_SUMMARY_TITLE: _rows(session, WEBHOOK_SUMMARY),
        WEBHOOK_FAILURES_TITLE: _rows(session, WEBHOOK_FAILURES),
        WEBHOOK_FAILING_ENDPOINTS_TITLE: _rows(session, WEBHOOK_FAILING_ENDPOINTS),
        WEBHOOK_RETRY_RATE_TITLE: _rows(session, WEBHOOK_RETRY_RATE_BY_ENDPOINT),
    }
    for label, table in SIMPLE_COUNT_TABLES.items():
        stats[label] = _rows(session, _simple_count_sql(table))
    return stats
