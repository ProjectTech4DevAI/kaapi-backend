from datetime import date, datetime
from unittest.mock import MagicMock, patch

import requests

from app.services import stats as stats_mod
from app.services.stats import format_sections, post_to_discord


def _sample_stats() -> dict:
    return {
        "LLM Calls": [
            {
                "organization": "Acme",
                "project": "Alpha",
                "calls_24h": 3,
                "calls_7d": 15,
            },
        ],
        "STT Results": [],
    }


def test_format_sections_groups_by_leading_columns_with_bold_heading():
    fields = format_sections(_sample_stats())
    llm_field = next(f for f in fields if f["name"] == "LLM Calls")
    value = llm_field["value"]
    assert "**Acme**\n```ansi\n" in value  # bold heading outside the code block
    assert "project  Last 24hrs  Last 7 days  vs avg" in value
    assert "Alpha             3           15" in value
    assert value.count("```") == 4  # top summary block + the per-org block


def test_format_sections_colors_vs_avg_green_up_red_down():
    stats = {
        "LLM Calls": [
            # 7d avg = 10/day; 24h=20 is above avg (green), 24h=2 is below (red)
            {"organization": "Acme", "project": "Up", "calls_24h": 20, "calls_7d": 70},
            {"organization": "Acme", "project": "Down", "calls_24h": 2, "calls_7d": 70},
        ],
    }
    value = format_sections(stats)[0]["value"]

    assert "\x1b[1;32m" in value  # green used somewhere
    assert "\x1b[1;31m" in value  # red used somewhere
    up_line = next(line for line in value.splitlines() if "Up" in line)
    down_line = next(line for line in value.splitlines() if "Down" in line)
    assert up_line.index("\x1b[1;32m") < up_line.index("▲")
    assert down_line.index("\x1b[1;31m") < down_line.index("▼")
    assert value.count("```ansi") == 2  # top summary + the one org block


def test_format_sections_top_summary_precedes_breakdown():
    value = format_sections(_sample_stats())[0]["value"]
    summary, _, rest = value.partition("\n\n")
    assert summary == (
        "```ansi\nLast 24hrs  Last 7 days  vs avg\n"
        "-------------------------------\n"
        "         3           15  \x1b[1;32m ▲ 40%\x1b[0m\n```"
    )
    assert rest.startswith("**Acme**")


def test_format_sections_flags_projects_well_below_their_daily_average():
    stats = {
        "LLM Calls": [
            # 7d avg = 100/day, 24h = 100 -> on pace, no flag
            {
                "organization": "Acme",
                "project": "Steady",
                "calls_24h": 100,
                "calls_7d": 700,
            },
            # 7d avg = 61/day, 24h = 2 -> well below avg, flagged
            {
                "organization": "Acme",
                "project": "Dropped",
                "calls_24h": 2,
                "calls_7d": 428,
            },
            # avg is below the low-volume floor, must not be flagged for noise
            {"organization": "Acme", "project": "Quiet", "calls_24h": 0, "calls_7d": 7},
        ],
    }
    fields = format_sections(stats)
    needs_a_look = next(f for f in fields if f["name"] == "Needs a look")
    assert needs_a_look["value"] == "🔴 Dropped: 2 calls, avg is 61/day"


def test_format_sections_groups_empty_sections_into_one_field():
    stats = {
        "LLM Calls": [
            {"organization": "Acme", "project": "Alpha", "calls_24h": 3, "calls_7d": 15}
        ],
        "Evaluation Runs": [],
        "STT Results": [],
        "TTS Results": [],
        "Assessments": [],
    }
    fields = format_sections(stats)
    assert [f["name"] for f in fields] == ["LLM Calls", "No activity this week"]
    inactive_field = fields[-1]
    assert inactive_field["value"] == (
        "• Evaluation Runs\n• STT Results\n• TTS Results\n• Assessments"
    )


def test_format_sections_renders_single_aggregate_row_vertically():
    stats = {
        "Webhook Summary": [
            {
                "sent": 6,
                "rejected": 0,
                "failed": 4,
                "first_attempt_success_pct": 33.3,
                "retry_rate": 2.0,
                "p95_latency_ms": None,
            }
        ],
    }
    value = format_sections(stats)[0]["value"]
    lines = value.strip("`\n").splitlines()
    # one line per column, no shared header row to collide on; blank lines group
    # counts / rates / latency so an 8-metric summary doesn't read as one wall of text
    assert lines == [
        "sent                                  6",
        "rejected                              0",
        "failed                                4",
        "",
        "first_attempt_success_pct             33.3",
        "average retries per delivery attempt  2.0 (each delivery averaged 2.0 retries in that window)",
        "",
        "p95_latency_ms                        —",
    ]


def test_format_sections_does_not_truncate_long_model_names():
    stats = {
        "LLM Tokens": [
            {
                "organization": "Org",
                "model": "gemini-3.1-flash-tts-preview",  # long, must stay whole
                "tokens_7d": 89271,
            },
        ],
    }
    value = format_sections(stats)[0]["value"]
    assert "gemini-3.1-flash-tts-preview" in value  # not clipped
    assert "89,271" in value  # thousands separator applied


def test_format_sections_renders_endpoint_rows_as_vertical_cards():
    stats = {
        "Webhook Retry Rate by Endpoint": [
            {"endpoint": "hooks.example.com/abc123", "sent_24h": 10, "retry_rate": 0.5},
        ],
        "Failing Endpoints": [
            {
                "endpoint": "bad.example.com/def456",
                "failures_24h": 6,
                "last_status_code": None,
                "failing_since": "2026-12-10 16:57",
            },
        ],
    }
    fields = format_sections(stats)

    retry_value = next(
        f for f in fields if f["name"] == "Webhook Retry Rate by Endpoint"
    )["value"]
    assert "**hooks.example.com/abc123**" in retry_value
    assert "avg retries / delivery" in retry_value  # FULL_COLUMN_LABELS override
    assert "0.5" in retry_value
    assert retry_value.count("```") == 2  # one card, no leftover table fence

    failing_value = next(f for f in fields if f["name"] == "Failing Endpoints")["value"]
    assert "**bad.example.com/def456**" in failing_value
    assert "last_status_code" in failing_value
    assert "—" in failing_value  # None status code renders as a dash, not "None"
    assert "2026-12-10 16:57" in failing_value  # string value, not thousands-separated


def test_webhook_summary_needs_a_look_requires_sent_rows():
    """An empty 24h window (sent=0) must not flag anything — there's nothing to flag."""
    stats = {
        "Webhook Summary": [
            {
                "sent": 0,
                "rejected": 0,
                "failed": 0,
                "first_attempt_success_pct": None,
                "eventual_success_pct": None,
                "retry_rate": None,
                "p95_latency_ms": None,
                "slow_over_3s": 0,
            }
        ],
    }
    fields = format_sections(stats)
    assert not any(f["name"] == "Needs a look" for f in fields)


def test_webhook_summary_flags_slow_deliveries():
    stats = {
        "Webhook Summary": [
            {
                "sent": 100,
                "rejected": 0,
                "failed": 0,
                "first_attempt_success_pct": 100.0,
                "eventual_success_pct": 100.0,
                "retry_rate": 0.0,
                "p95_latency_ms": 4000.0,
                "slow_over_3s": 7,
            }
        ],
    }
    fields = format_sections(stats)
    needs_a_look = next(f for f in fields if f["name"] == "Needs a look")
    assert "🟡 7 deliveries took longer than 3s" in needs_a_look["value"]


def test_llm_calls_flags_skips_rows_with_non_numeric_counts():
    """Defensive guard: a malformed row (missing/non-numeric calls_24h or calls_7d)
    must be skipped rather than crashing the whole digest."""
    stats = {
        "LLM Calls": [
            {
                "organization": "Acme",
                "project": "Bad",
                "calls_24h": None,
                "calls_7d": 70,
            },
            {"organization": "Acme", "project": "Good", "calls_24h": 2, "calls_7d": 70},
        ],
    }
    fields = format_sections(stats)
    needs_a_look = next(f for f in fields if f["name"] == "Needs a look")
    assert "Bad" not in needs_a_look["value"]
    assert "Good" in needs_a_look["value"]


def test_vs_avg_renders_dash_and_stays_uncolored_when_week_total_is_zero():
    stats = {
        "LLM Calls": [
            {"organization": "Acme", "project": "New", "calls_24h": 5, "calls_7d": 0},
        ],
    }
    value = format_sections(stats)[0]["value"]
    assert "—" in value
    # the dash must not be wrapped in an ANSI color code (neither up nor down)
    dash_line = next(line for line in value.splitlines() if "New" in line)
    assert "\x1b[" not in dash_line


def test_truncate_field_value_actually_truncates_long_tables():
    stats = {
        "LLM Calls": [
            {
                "organization": "Acme",
                "project": f"project-{i:03d}",
                "calls_24h": i,
                "calls_7d": i * 7,
            }
            for i in range(1, 60)  # enough rows to exceed the 1000-char field limit
        ],
    }
    value = format_sections(stats)[0]["value"]
    assert len(value) <= stats_mod.DISCORD_EMBED_FIELD_VALUE_LIMIT + len("\n…\n```")
    assert "…" in value


def test_post_to_discord_noop_when_webhook_unset():
    with patch.object(stats_mod.settings, "DISCORD_STATS_WEBHOOK_URL", None), patch(
        "app.services.stats.requests.post"
    ) as mock_post:
        post_to_discord([{"name": "X", "value": "y"}])
        mock_post.assert_not_called()


def test_post_to_discord_sets_title_description_and_border_color():
    posted: list[dict] = []

    def fake_post(url, json, timeout):
        posted.append(json["embeds"][0])
        return MagicMock()

    with patch.object(
        stats_mod.settings, "DISCORD_STATS_WEBHOOK_URL", "https://x/hook"
    ), patch("app.services.stats.requests.post", side_effect=fake_post):
        post_to_discord(
            [{"name": "LLM Calls", "value": "```\nx\n```"}],
            today=date(2026, 8, 10),
        )

    assert len(posted) == 1
    embed = posted[0]
    assert embed["title"] == "Date: 10 August 2026"
    assert embed["description"] == "Daily platform feature stats"
    assert embed["color"] == stats_mod.DISCORD_EMBED_BORDER_COLOR
    assert embed["fields"] == [{"name": "LLM Calls", "value": "```\nx\n```"}]


def test_post_to_discord_mentions_role_and_restricts_the_mention():
    posted_payloads: list[dict] = []

    def fake_post(url, json, timeout):
        posted_payloads.append(json)
        return MagicMock()

    with patch.object(
        stats_mod.settings, "DISCORD_STATS_WEBHOOK_URL", "https://x/hook"
    ), patch("app.services.stats.requests.post", side_effect=fake_post):
        post_to_discord(
            [{"name": "Webhook Summary", "value": "```\nx\n```"}],
            mention_role_id="1494714953519861770",
        )

    assert len(posted_payloads) == 1
    payload = posted_payloads[0]
    assert payload["content"] == "<@&1494714953519861770>"
    # Restricted to just this role — never lets the mention fall back to @everyone/@here.
    assert payload["allowed_mentions"] == {"roles": ["1494714953519861770"]}


def test_post_to_discord_omits_content_when_no_role_given():
    posted_payloads: list[dict] = []

    def fake_post(url, json, timeout):
        posted_payloads.append(json)
        return MagicMock()

    with patch.object(
        stats_mod.settings, "DISCORD_STATS_WEBHOOK_URL", "https://x/hook"
    ), patch("app.services.stats.requests.post", side_effect=fake_post):
        post_to_discord([{"name": "LLM Calls", "value": "```\nx\n```"}])

    assert "content" not in posted_payloads[0]
    assert "allowed_mentions" not in posted_payloads[0]


def test_post_to_discord_default_date_uses_ist():
    posted: list[dict] = []

    def fake_post(url, json, timeout):
        posted.append(json["embeds"][0])
        return MagicMock()

    with patch.object(
        stats_mod.settings, "DISCORD_STATS_WEBHOOK_URL", "https://x/hook"
    ), patch("app.services.stats.requests.post", side_effect=fake_post):
        post_to_discord([{"name": "X", "value": "y"}])

    expected = datetime.now(stats_mod.STATS_TIMEZONE).date()
    assert posted[0]["title"] == (
        f"Date: {expected.day} {expected.strftime('%B')} {expected.year}"
    )


def test_post_to_discord_sends_one_message_per_section():
    posted: list[dict] = []

    def fake_post(url, json, timeout):
        posted.append(json["embeds"][0])
        return MagicMock()

    fields = [{"name": f"Section {i}", "value": f"```\n{i}\n```"} for i in range(4)]
    with patch.object(
        stats_mod.settings, "DISCORD_STATS_WEBHOOK_URL", "https://x/hook"
    ), patch("app.services.stats.requests.post", side_effect=fake_post):
        post_to_discord(fields)

    assert len(posted) == 4  # one Discord message per section, not batched together
    for i, embed in enumerate(posted):
        assert embed["fields"] == [fields[i]]


def test_post_to_discord_swallows_request_exception():
    with patch.object(
        stats_mod.settings, "DISCORD_STATS_WEBHOOK_URL", "https://x/hook"
    ), patch(
        "app.services.stats.requests.post",
        side_effect=requests.ConnectionError("boom"),
    ):
        post_to_discord([{"name": "X", "value": "y"}])  # must not raise


def test_post_to_discord_swallows_non_success_status():
    response = MagicMock()
    response.raise_for_status.side_effect = requests.HTTPError("429 Too Many Requests")
    with patch.object(
        stats_mod.settings, "DISCORD_STATS_WEBHOOK_URL", "https://x/hook"
    ), patch("app.services.stats.requests.post", return_value=response):
        post_to_discord([{"name": "X", "value": "y"}])  # must not raise
    response.raise_for_status.assert_called_once()


def test_format_sections_truncates_long_needs_a_look_field():
    stats = {
        "LLM Calls": [
            {
                "organization": "Acme",
                "project": f"Dropped-project-{i}",
                "calls_24h": 0,
                "calls_7d": 700,
            }
            for i in range(60)
        ],
    }
    fields = format_sections(stats)
    needs_a_look = next(f for f in fields if f["name"] == "Needs a look")
    assert len(needs_a_look["value"]) <= stats_mod.DISCORD_EMBED_FIELD_VALUE_LIMIT


def test_post_to_discord_retries_once_after_rate_limit():
    limited = MagicMock(status_code=429, headers={"Retry-After": "0.5"})
    ok = MagicMock(status_code=204)
    with patch.object(
        stats_mod.settings, "DISCORD_STATS_WEBHOOK_URL", "https://x/hook"
    ), patch(
        "app.services.stats.requests.post", side_effect=[limited, ok]
    ) as mock_post, patch(
        "app.services.stats.time.sleep"
    ) as mock_sleep:
        post_to_discord([{"name": "X", "value": "y"}])
    assert mock_post.call_count == 2
    mock_sleep.assert_called_once_with(0.5)
    ok.raise_for_status.assert_called_once()
