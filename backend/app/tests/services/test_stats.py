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


def test_post_to_discord_splits_fields_across_embeds_under_size_limit():
    posted: list[dict] = []

    def fake_post(url, json, timeout):
        posted.append(json["embeds"][0])
        return MagicMock()

    big_fields = [{"name": f"Section {i}", "value": "x" * 2000} for i in range(4)]
    with patch.object(
        stats_mod.settings, "DISCORD_STATS_WEBHOOK_URL", "https://x/hook"
    ), patch("app.services.stats.requests.post", side_effect=fake_post):
        post_to_discord(big_fields)

    assert len(posted) >= 2  # split into multiple embeds/messages
    for embed in posted:
        size = (
            len(embed["title"])
            + len(embed["description"])
            + sum(len(f["name"]) + len(f["value"]) for f in embed["fields"])
        )
        assert size <= stats_mod.DISCORD_EMBED_TOTAL_TEXT_LIMIT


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
