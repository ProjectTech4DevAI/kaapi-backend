from datetime import date, datetime
from unittest.mock import MagicMock, patch

import requests

from app.services import stats as stats_mod
from app.services.stats import StatsCard, format_sections, post_to_discord


def _llm_calls(*rows: tuple[str, str, int, int]) -> dict:
    return {
        "LLM Calls": [
            {"organization": o, "project": p, "calls_24h": d, "calls_7d": w}
            for o, p, d, w in rows
        ]
    }


def _field(card: StatsCard, name: str) -> dict:
    return next(f for f in card["fields"] if f["name"] == name)


def test_trend_card_matches_the_llm_calls_layout():
    [card] = format_sections(
        _llm_calls(
            ("SNEHA", "SNEHA", 263, 704),
            ("Nayi Disha", "Nayi Disha", 114, 984),
            ("Quest", "Quest Alliance", 12, 494),
        )
    )

    assert card["title"] == "LLM calls"
    assert card["footer"] == stats_mod.VS_AVG_FOOTER
    assert [f["name"] for f in card["fields"]] == [
        "Last 24 hrs",
        "Last 7 days",
        "vs daily avg",
        "By organisation",
        "Needs a look",
    ]
    tiles = card["fields"][:3]
    assert all(f["inline"] for f in tiles)
    assert [f["value"] for f in tiles] == ["**389**", "**2,182**", "**▲ 25%**"]
    assert "inline" not in _field(card, "By organisation")

    assert _field(card, "By organisation")["value"] == (
        "```\n"
        "Org         24h     7d  vs avg\n"
        "──────────────────────────────\n"
        "SNEHA       263    704  ▲ 162%\n"
        "Nayi Disha  114    984  ▼  19%\n"
        "Quest        12    494  ▼  83%\n"
        "──────────────────────────────\n"
        "Total       389  2,182  ▲  25%\n"
        "```"
    )


def test_trend_card_sums_projects_into_their_organisation():
    [card] = format_sections(
        _llm_calls(
            ("Acme", "Alpha", 3, 14), ("Acme", "Beta", 4, 14), ("Zeta", "Z", 1, 7)
        )
    )
    table = _field(card, "By organisation")["value"]
    assert "Acme     7  28   ▲ 75%" in table
    assert "Alpha" not in table and "Beta" not in table


def test_trend_card_breaks_down_by_the_non_location_column():
    stats = {
        "LLM Tokens": [
            {
                "organization": "A",
                "project": "x",
                "model": "gemini-3.1-flash-tts-preview",  # long, must stay whole
                "tokens_24h": 1200,
                "tokens_7d": 89271,
            },
            {
                "organization": "B",
                "project": "y",
                "model": "gemini-3.1-flash-tts-preview",
                "tokens_24h": 300,
                "tokens_7d": 900,
            },
        ],
    }
    [card] = format_sections(stats)
    table = _field(card, "By model")["value"]
    assert table.startswith("```\nModel ")
    assert "gemini-3.1-flash-tts-preview  1,500  90,171" in table
    assert "Total" not in table  # a single breakdown row needs no total


def test_trend_card_job_type_breakdown_uses_readable_labels():
    stats = {
        "Jobs by Type": [
            {
                "organization": "A",
                "project": "x",
                "job_type": "LLM_API",
                "jobs_24h": 1,
                "jobs_7d": 7,
            }
        ]
    }
    [card] = format_sections(stats)
    assert card["title"] == "Jobs by type"
    assert _field(card, "By job type")["value"].startswith("```\nJob type ")


def test_vs_avg_renders_dash_when_week_total_is_zero():
    [card] = format_sections(_llm_calls(("Acme", "New", 5, 0)))
    assert _field(card, "vs daily avg")["value"] == "**—**"
    new_line = next(
        line
        for line in _field(card, "By organisation")["value"].splitlines()
        if "Acme" in line
    )
    assert new_line.endswith("—")
    assert "\x1b[" not in new_line


def test_trend_table_has_no_ansi_color_codes():
    [card] = format_sections(_llm_calls(("A", "a", 20, 70), ("B", "b", 2, 70)))
    table = _field(card, "By organisation")["value"]
    assert table.startswith("```\n")
    assert "\x1b[" not in table


def test_needs_a_look_tiers_and_orders_worst_first():
    [card] = format_sections(
        _llm_calls(
            ("Acme", "Steady", 100, 700),  # on pace, not flagged
            ("Acme", "Half", 20, 280),  # 50% of 40/day -> amber
            ("Acme", "Dropped", 2, 428),  # 3% of 61/day -> red
            ("Acme", "Quiet", 0, 7),  # below the low-volume floor
        )
    )
    assert _field(card, "Needs a look")["value"] == (
        "🔴 Dropped: 2 calls, avg is 61/day\n🟠 Half: 20 calls, avg is 40/day"
    )


def test_llm_calls_flags_skip_rows_with_non_numeric_counts():
    rows = [
        {"organization": "Acme", "project": "Bad", "calls_24h": None, "calls_7d": 70},
        {"organization": "Acme", "project": "Good", "calls_24h": 2, "calls_7d": 70},
    ]
    assert stats_mod._llm_calls_flags(rows) == ["🔴 Good: 2 calls, avg is 10/day"]


def test_format_sections_truncates_long_needs_a_look_field():
    [card] = format_sections(
        _llm_calls(*[("Acme", f"Dropped-project-{i}", 0, 700) for i in range(60)])
    )
    value = _field(card, "Needs a look")["value"]
    assert len(value) <= stats_mod.DISCORD_EMBED_FIELD_VALUE_LIMIT


def test_truncate_field_value_actually_truncates_long_tables():
    [card] = format_sections(
        _llm_calls(*[(f"org-{i:03d}", "p", i, i * 7) for i in range(1, 60)])
    )
    value = _field(card, "By organisation")["value"]
    assert len(value) <= stats_mod.DISCORD_EMBED_FIELD_VALUE_LIMIT + len("\n…\n```")
    assert "…" in value
    assert value.endswith("```")


def test_format_sections_lists_empty_sections_in_one_card():
    stats = {
        **_llm_calls(("Acme", "Alpha", 3, 15)),
        "Evaluation Runs": [],
        "STT Results": [],
    }
    cards = format_sections(stats)
    assert [c["title"] for c in cards] == ["LLM calls", "No activity this week"]
    assert cards[-1]["fields"][0]["value"] == "• Evaluation Runs\n• STT Results"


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
    [card] = format_sections(stats)
    assert card["title"] == "Webhook summary"
    assert "footer" not in card
    lines = _field(card, "Last 24 hrs")["value"].strip("`\n").splitlines()
    assert lines == [
        "sent                          6",
        "rejected                      0",
        "failed                        4",
        "",
        "first_attempt_success_pct     33.3",
        "average retries per delivery  2.0 (each delivery averaged 2.0 retries in that window)",
        "",
        "p95_latency_ms                —",
    ]


def test_format_sections_groups_webhook_failures_under_bold_org_heading():
    stats = {
        "Webhook Failures": [
            {"organization": "Acme", "project": "x", "failed_24h": 3},
            {"organization": "Acme", "project": "z", "failed_24h": 1},
        ]
    }
    [card] = format_sections(stats)
    value = _field(card, "Last 24 hrs")["value"]
    assert value.startswith("**Acme**\n```\n")
    assert "Total             4" in value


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
    retry_card, failing_card = format_sections(stats)

    assert retry_card["title"] == "Webhook retry rate by endpoint"
    retry_value = _field(retry_card, "Last 24 hrs")["value"]
    assert "**hooks.example.com/abc123**" in retry_value
    assert "avg retries / delivery" in retry_value
    assert retry_value.count("```") == 2

    failing_value = _field(failing_card, "Last 24 hrs")["value"]
    assert "**bad.example.com/def456**" in failing_value
    assert "—" in failing_value  # None status code renders as a dash, not "None"
    assert "2026-12-10 16:57" in failing_value


def test_webhook_summary_needs_a_look_requires_sent_rows():
    stats = {
        "Webhook Summary": [
            {
                "sent": 0,
                "rejected": 0,
                "failed": 0,
                "first_attempt_success_pct": None,
                "retry_rate": None,
                "slow_over_3s": 0,
            }
        ],
    }
    [card] = format_sections(stats)
    assert not any(f["name"] == "Needs a look" for f in card["fields"])


def test_webhook_summary_flags_slow_deliveries():
    stats = {
        "Webhook Summary": [
            {
                "sent": 100,
                "rejected": 0,
                "failed": 0,
                "first_attempt_success_pct": 100.0,
                "retry_rate": 0.0,
                "slow_over_3s": 7,
            }
        ],
    }
    [card] = format_sections(stats)
    assert "🟡 7 deliveries took longer than 3s" in _field(card, "Needs a look")["value"]


# --- post_to_discord ---

_CARD: StatsCard = {
    "title": "LLM calls",
    "fields": [{"name": "Last 24 hrs", "value": "**1**", "inline": True}],
    "footer": "card footer",
}


def _capture_posts() -> tuple[list[dict], MagicMock]:
    posted: list[dict] = []

    def fake_post(url, json, timeout):
        posted.append(json)
        return MagicMock(status_code=204)

    return posted, MagicMock(side_effect=fake_post)


def _post_with(cards: list[StatsCard], **kwargs) -> list[dict]:
    posted, fake = _capture_posts()
    with patch.object(
        stats_mod.settings, "DISCORD_STATS_WEBHOOK_URL", "https://x/hook"
    ), patch("app.services.stats.requests.post", fake):
        post_to_discord(cards, **kwargs)
    return posted


def test_post_to_discord_noop_when_webhook_unset():
    with patch.object(stats_mod.settings, "DISCORD_STATS_WEBHOOK_URL", None), patch(
        "app.services.stats.requests.post"
    ) as mock_post:
        post_to_discord([_CARD])
        mock_post.assert_not_called()


def test_post_to_discord_builds_the_embed():
    [payload] = _post_with([_CARD], today=date(2026, 12, 10))

    assert payload["username"] == "Stats"
    [embed] = payload["embeds"]
    assert embed == {
        "title": "LLM calls · Thu, 10 Dec 2026",
        "description": "Daily platform feature stats",
        "color": stats_mod.DISCORD_EMBED_BORDER_COLOR,
        "fields": _CARD["fields"],
        "footer": {"text": "card footer"},
    }


def test_post_to_discord_uses_post_footer_only_for_cards_without_one():
    bare: StatsCard = {"title": "Webhook summary", "fields": []}
    with_footer, without_footer = _post_with([_CARD, bare], footer="post footer")
    assert with_footer["embeds"][0]["footer"] == {"text": "card footer"}
    assert without_footer["embeds"][0]["footer"] == {"text": "post footer"}


def test_post_to_discord_omits_footer_when_none_given():
    bare: StatsCard = {"title": "Webhook summary", "fields": []}
    [payload] = _post_with([bare])
    assert "footer" not in payload["embeds"][0]


def test_post_to_discord_pings_role_in_its_own_message_first():
    mention, card = _post_with([_CARD], mention_role_id="1494714953519861770")

    assert mention["content"] == "<@&1494714953519861770>"
    assert mention["allowed_mentions"] == {"roles": ["1494714953519861770"]}
    assert "embeds" not in mention
    assert "content" not in card
    assert "allowed_mentions" not in card


def test_post_to_discord_omits_mention_when_no_role_given():
    [payload] = _post_with([_CARD])
    assert "content" not in payload


def test_post_to_discord_default_date_uses_ist():
    [payload] = _post_with([_CARD])
    expected = datetime.now(stats_mod.STATS_TIMEZONE).date()
    assert payload["embeds"][0]["title"] == (
        f"LLM calls · {expected.strftime('%a')}, {expected.day} "
        f"{expected.strftime('%b')} {expected.year}"
    )


def test_post_to_discord_sends_one_message_per_card():
    cards: list[StatsCard] = [
        {"title": f"Section {i}", "fields": [{"name": "n", "value": str(i)}]}
        for i in range(4)
    ]
    posted = _post_with(cards)
    assert [p["embeds"][0]["fields"] for p in posted] == [c["fields"] for c in cards]


def test_post_to_discord_swallows_request_exception():
    with patch.object(
        stats_mod.settings, "DISCORD_STATS_WEBHOOK_URL", "https://x/hook"
    ), patch(
        "app.services.stats.requests.post",
        side_effect=requests.ConnectionError("boom"),
    ):
        post_to_discord([_CARD])  # must not raise


def test_post_to_discord_swallows_non_success_status():
    response = MagicMock(status_code=500)
    response.raise_for_status.side_effect = requests.HTTPError("500")
    with patch.object(
        stats_mod.settings, "DISCORD_STATS_WEBHOOK_URL", "https://x/hook"
    ), patch("app.services.stats.requests.post", return_value=response):
        post_to_discord([_CARD])  # must not raise
    response.raise_for_status.assert_called_once()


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
        post_to_discord([_CARD])
    assert mock_post.call_count == 2
    mock_sleep.assert_called_once_with(0.5)
    ok.raise_for_status.assert_called_once()


def test_inactive_webhook_sections_use_the_24h_window():
    stats = {"Evaluation Runs": [], "Failing Endpoints": [], "Webhook Failures": []}
    weekly, daily = format_sections(stats)
    assert weekly["title"] == "No activity this week"
    assert weekly["fields"][0]["value"] == "• Evaluation Runs"
    assert daily["title"] == "No activity in the last 24 hrs"
    assert daily["fields"][0] == {
        "name": "No rows in the last 24 hrs",
        "value": "• Failing Endpoints\n• Webhook Failures",
    }
