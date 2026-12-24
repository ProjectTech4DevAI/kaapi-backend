import logging
import time
from datetime import date, datetime
from http import HTTPStatus
from typing import NotRequired, TypedDict
from zoneinfo import ZoneInfo

import requests

from app.core.config import settings
from app.crud.stats import (
    WEBHOOK_SECTION_TITLES,
    WEBHOOK_SUMMARY_TITLE,
    StatRow,
    StatValue,
)

logger = logging.getLogger(__name__)

DISCORD_EMBED_FIELD_VALUE_LIMIT = (
    1000  # Discord caps a single field value at 1024 chars.
)
DISCORD_EMBED_BORDER_COLOR = 0x3B82F6  # Blue left-border accent on the Discord embed.
# Discord allows ~5 webhook posts per 2s and the digest posts one message per section,
# so a 429 is expected; cap the wait so a bad Retry-After cannot stall the cron.
DISCORD_MAX_RETRY_AFTER_SECONDS = 10.0
COLUMN_LABELS = {"24h": "Last 24hrs", "7d": "Last 7 days"}
# Stats report date must match the cron's Asia/Kolkata schedule, not server-local time.
STATS_TIMEZONE = ZoneInfo("Asia/Kolkata")


class EmbedField(TypedDict):
    name: str
    value: str
    inline: NotRequired[bool]


class StatsCard(TypedDict):
    """One Discord message: a section's display title, its fields and an optional footer."""

    title: str
    fields: list[EmbedField]
    footer: NotRequired[str]


class DiscordEmbed(TypedDict):
    title: str
    description: str
    color: int
    fields: list[EmbedField]
    footer: NotRequired[dict[str, str]]


STATS_SENDER_NAME = "Stats"
VS_AVG_FOOTER = "vs avg = last 24 hrs compared with the 7-day daily average"
# Webhook queries look back 24 hours; every other section looks back 7 days.
NO_ACTIVITY_CARDS = {
    False: ("No activity this week", "No rows in the last 7 days"),
    True: ("No activity in the last 24 hrs", "No rows in the last 24 hrs"),
}
TABLE_RULE_CHAR = "─"
ORGANIZATION_COLUMN = "organization"
# Columns that say where a row comes from rather than what it measures. A trend card
# breaks down by the remaining text column (model, modality, job type) if there is one.
LOCATION_COLUMNS = {ORGANIZATION_COLUMN, "project"}
BREAKDOWN_FIELD_LABELS = {ORGANIZATION_COLUMN: "organisation", "job_type": "job type"}
BREAKDOWN_HEADER_LABELS = {ORGANIZATION_COLUMN: "Org", "job_type": "Job type"}
# Sections without a 24h/7d pair are the webhook delivery sections, all over 24h.
WINDOW_FIELD_NAME = "Last 24 hrs"


# Full-column overrides checked before the generic "_24h"/"_7d" suffix stripping below,
# for columns whose raw SQL name isn't self-explanatory in a Discord table/list.
FULL_COLUMN_LABELS = {"retry_rate": "avg retries / delivery"}
VERTICAL_LABELS = {"retry_rate": "average retries per delivery"}


def _column_label(column: str) -> str:
    if column in FULL_COLUMN_LABELS:
        return FULL_COLUMN_LABELS[column]
    suffix = column.rsplit("_", 1)[-1]
    return COLUMN_LABELS.get(suffix, column)


# Groups a vertical summary's metrics into counts / rates / latency blocks, blank-line
# separated, so e.g. "Webhook Summary" doesn't read as one undifferentiated list.
_VERTICAL_GROUPS = (
    lambda c: c.endswith("_pct") or c == "retry_rate",
    lambda c: c.endswith("_ms") or c.startswith("slow_"),
)


def _vertical_group(column: str) -> int:
    for group, matches in enumerate(_VERTICAL_GROUPS, start=1):
        if matches(column):
            return group
    return 0


# Thresholds for the "Needs a look" callout under the Webhook Summary card.
# 🔴 marks a figure bad enough to investigate now; 🟡 marks one worth watching.
WEBHOOK_FIRST_ATTEMPT_SUCCESS_BAD_PCT = 50
WEBHOOK_FAILED_SHARE_BAD = 0.3
WEBHOOK_RETRY_RATE_WATCH = 1.0


def _webhook_summary_flags(row: StatRow) -> list[str]:
    """Bullet lines for a Webhook Summary row, flagging figures worth a look."""
    flags: list[str] = []
    sent = row.get("sent")
    if not sent:
        return flags

    pct = row.get("first_attempt_success_pct")
    if pct is not None and pct < WEBHOOK_FIRST_ATTEMPT_SUCCESS_BAD_PCT:
        flags.append(f"🔴 First-attempt success is low: {pct}%")

    failed = row.get("failed")
    if failed and failed / sent >= WEBHOOK_FAILED_SHARE_BAD:
        flags.append(f"🔴 {failed} of {sent} deliveries failed this window")

    slow = row.get("slow_over_3s")
    if slow:
        flags.append(f"🟡 {slow} deliveries took longer than 3s")

    retry_rate = row.get("retry_rate")
    if retry_rate is not None and retry_rate >= WEBHOOK_RETRY_RATE_WATCH:
        flags.append(f"🟡 Deliveries average {retry_rate} retries each")

    return flags


# A project running well below its own 7-day daily average is worth flagging even
# when every other number looks fine; low-volume projects are excluded so a project
# doing 1 call/day doesn't get flagged for doing 0 one day.
LLM_CALLS_MIN_AVG_DAILY = 5
LLM_CALLS_UNDERPERFORM_RATIO = 0.5
# 🔴 at or below this share of the daily average, 🟠 up to LLM_CALLS_UNDERPERFORM_RATIO.
LLM_CALLS_SEVERE_RATIO = 0.25
DAYS_IN_WEEK = 7


def _llm_calls_flags(rows: list[StatRow]) -> list[str]:
    """Bullet lines for LLM Calls rows running well below their own daily average, worst first."""
    flagged: list[tuple[float, str]] = []
    for row in rows:
        calls_24h, calls_7d = row.get("calls_24h"), row.get("calls_7d")
        if not isinstance(calls_24h, (int, float)) or not isinstance(
            calls_7d, (int, float)
        ):
            continue
        avg_daily = calls_7d / DAYS_IN_WEEK
        if avg_daily < LLM_CALLS_MIN_AVG_DAILY:
            continue
        ratio = calls_24h / avg_daily
        if ratio > LLM_CALLS_UNDERPERFORM_RATIO:
            continue
        dot = "🔴" if ratio <= LLM_CALLS_SEVERE_RATIO else "🟠"
        label = row.get("project") or row.get("organization")
        flagged.append(
            (ratio, f"{dot} {label}: {calls_24h:,} calls, avg is {avg_daily:,.0f}/day")
        )
    return [line for _, line in sorted(flagged, key=lambda f: f[0])]


def _24h_7d_pair(numeric_cols: list[str]) -> tuple[str, str] | None:
    """The first `<base>_24h` / `<base>_7d` column pair found, if any."""
    bases: dict[str, dict[str, str]] = {}
    for c in numeric_cols:
        if c.endswith("_24h"):
            bases.setdefault(c[: -len("_24h")], {})["24h"] = c
        elif c.endswith("_7d"):
            bases.setdefault(c[: -len("_7d")], {})["7d"] = c
    for pair in bases.values():
        if "24h" in pair and "7d" in pair:
            return pair["24h"], pair["7d"]
    return None


def _vs_avg_parts(day_value: float, week_value: float) -> tuple[str, str] | None:
    """Arrow and percent for today vs. the 7-day daily average, or None with no history."""
    avg_daily = week_value / DAYS_IN_WEEK
    if avg_daily <= 0:
        return None
    pct = round(100 * (day_value - avg_daily) / avg_daily)
    return ("▲" if pct >= 0 else "▼", f"{abs(pct)}%")


def _vs_avg_str(day_value: float, week_value: float) -> str:
    """e.g. '▲ 25%'."""
    parts = _vs_avg_parts(day_value, week_value)
    return f"{parts[0]} {parts[1]}" if parts else "—"


def _sentence_case(title: str) -> str:
    """'LLM Calls' -> 'LLM calls': acronyms keep their case, the first word is kept."""
    first, *rest = title.split()
    return " ".join([first] + [w if w.isupper() else w.lower() for w in rest])


def _truncate_field_value(value: str) -> str:
    if len(value) <= DISCORD_EMBED_FIELD_VALUE_LIMIT:
        return value
    cutoff = DISCORD_EMBED_FIELD_VALUE_LIMIT - len("\n…\n```")
    truncated = value[:cutoff]
    return (
        f"{truncated}\n…\n```" if truncated.count("```") % 2 == 1 else f"{truncated}\n…"
    )


def _breakdown_table(
    header: str, rows: list[tuple[str, int, int]], total: tuple[int, int]
) -> str:
    """Code-block table: one row per breakdown value, then a Total row under a rule."""
    parts = [_vs_avg_parts(day, week) for _, day, week in rows]
    parts.append(_vs_avg_parts(*total))
    # The arrow stays in a fixed column and the percent right-aligns after it.
    pct_width = max((len(p[1]) for p in parts if p), default=0)

    def vs_avg(day: int, week: int) -> str:
        p = _vs_avg_parts(day, week)
        return f"{p[0]} {p[1].rjust(pct_width)}" if p else "—"

    head = (header, "24h", "7d", "vs avg")
    body = [
        (name, f"{day:,}", f"{week:,}", vs_avg(day, week)) for name, day, week in rows
    ]
    total_row = ("Total", f"{total[0]:,}", f"{total[1]:,}", vs_avg(*total))
    show_total = len(rows) > 1
    every_row = [head, *body, *([total_row] if show_total else [])]
    widths = [max(len(r[i]) for r in every_row) for i in range(len(head))]

    def line(cells: tuple[str, ...]) -> str:
        aligned = [cells[0].ljust(widths[0])] + [
            cells[i].rjust(widths[i]) for i in range(1, len(cells))
        ]
        return "  ".join(aligned).rstrip()

    rule = TABLE_RULE_CHAR * len(line(head))
    lines = [line(head), rule, *(line(r) for r in body)]
    if show_total:
        lines += [rule, line(total_row)]
    return "```\n" + "\n".join(lines) + "\n```"


def _trend_card(
    title: str,
    rows: list[StatRow],
    day_col: str,
    week_col: str,
    text_cols: list[str],
) -> StatsCard:
    """Headline tiles, a breakdown table and any flags for a section with 24h/7d counts."""
    breakdown_col = next(
        (c for c in reversed(text_cols) if c not in LOCATION_COLUMNS),
        ORGANIZATION_COLUMN if ORGANIZATION_COLUMN in text_cols else text_cols[0],
    )
    totals: dict[str, list[int]] = {}
    for row in rows:
        value = row[breakdown_col]
        key = "—" if value is None else str(value)
        day_week = totals.setdefault(key, [0, 0])
        # Both columns passed the numeric check in format_sections; counts are whole.
        day_week[0] += int(row[day_col])
        day_week[1] += int(row[week_col])
    breakdown = sorted(
        ((name, day, week) for name, (day, week) in totals.items()),
        key=lambda r: (-r[1], -r[2], r[0]),
    )
    grand_day = sum(day for _, day, _ in breakdown)
    grand_week = sum(week for _, _, week in breakdown)

    header = BREAKDOWN_HEADER_LABELS.get(
        breakdown_col, breakdown_col.replace("_", " ").capitalize()
    )
    label = BREAKDOWN_FIELD_LABELS.get(breakdown_col, breakdown_col.replace("_", " "))
    fields: list[EmbedField] = [
        {"name": "Last 24 hrs", "value": f"**{grand_day:,}**", "inline": True},
        {"name": "Last 7 days", "value": f"**{grand_week:,}**", "inline": True},
        {
            "name": "vs daily avg",
            "value": f"**{_vs_avg_str(grand_day, grand_week)}**",
            "inline": True,
        },
        {
            "name": f"By {label}",
            "value": _truncate_field_value(
                _breakdown_table(header, breakdown, (grand_day, grand_week))
            ),
        },
    ]
    if title == "LLM Calls":
        flags = _llm_calls_flags(rows)
        if flags:
            fields.append(
                {
                    "name": "Needs a look",
                    "value": _truncate_field_value("\n".join(flags)),
                }
            )
    return {"title": _sentence_case(title), "fields": fields, "footer": VS_AVG_FOOTER}


def _vertical_card_value(row: StatRow) -> str:
    """A single aggregate row as a key/value list, metrics grouped by kind."""
    labels = {c: VERTICAL_LABELS.get(c, c) for c in row}
    label_width = max(len(label) for label in labels.values())

    def cell(column: str) -> str:
        value = row[column]
        if value is None:
            return "—"
        if column == "retry_rate":
            return (
                f"{value:,} (each delivery averaged {value:,} retries in that window)"
            )
        return f"{value:,}"

    lines: list[str] = []
    prev_group = _vertical_group(next(iter(row)))
    for c in row:
        group = _vertical_group(c)
        if group != prev_group:
            lines.append("")
        lines.append(f"{labels[c].ljust(label_width)}  {cell(c)}")
        prev_group = group
    return "```\n" + "\n".join(lines) + "\n```"


def _endpoint_cards_value(rows: list[StatRow], columns: list[str]) -> str:
    """One small vertical card per endpoint: a fixed-width table misaligns on long URLs."""
    other_cols = [c for c in columns if c != "endpoint"]
    label_width = max(len(_column_label(c)) for c in other_cols)

    def cell(c: str, row: StatRow) -> str:
        value = row[c]
        if value is None:
            return "—"
        return f"{value:,}" if isinstance(value, (int, float)) else str(value)

    blocks = []
    for row in rows:
        lines = [
            f"{_column_label(c).ljust(label_width)}  {cell(c, row)}" for c in other_cols
        ]
        blocks.append(f"**{row['endpoint']}**\n```\n" + "\n".join(lines) + "\n```")
    return "\n\n".join(blocks)


def _grouped_table_value(
    rows: list[StatRow], text_cols: list[str], numeric_cols: list[str]
) -> str:
    """Rows grouped under a bold heading per leading text column, last text column as rows."""
    group_cols = text_cols[:-1]
    row_col = text_cols[-1] if text_cols else None
    table_cols = ([row_col] if row_col else []) + numeric_cols
    headers = {c: _column_label(c) for c in table_cols}

    def cell(column: str, row: StatRow) -> str:
        value = row[column]
        return f"{value:,}" if column in numeric_cols else str(value)

    groups: dict[tuple[StatValue, ...], list[StatRow]] = {}
    for row in rows:
        groups.setdefault(tuple(row[c] for c in group_cols), []).append(row)

    blocks = []
    for key, group_rows in groups.items():
        widths = {
            c: max(len(headers[c]), max(len(cell(c, r)) for r in group_rows))
            for c in table_cols
        }

        def align(text: str, column: str) -> str:
            width = widths[column]
            return text.rjust(width) if column in numeric_cols else text.ljust(width)

        header_line = "  ".join(align(headers[c], c) for c in table_cols).rstrip()
        rule = TABLE_RULE_CHAR * len(header_line)
        lines = [header_line, rule]
        for row in group_rows:
            lines.append("  ".join(align(cell(c, row), c) for c in table_cols).rstrip())
        if row_col and len(group_rows) > 1:
            total_cells = [
                align("Total", c)
                if c == row_col
                else align(f"{sum(r[c] for r in group_rows):,}", c)
                for c in table_cols
            ]
            lines += [rule, "  ".join(total_cells).rstrip()]

        block = "```\n" + "\n".join(lines) + "\n```"
        if group_cols:
            block = f"**{' / '.join(str(k) for k in key)}**\n{block}"
        blocks.append(block)
    return "\n\n".join(blocks)


def format_sections(stats: dict[str, list[StatRow]]) -> list[StatsCard]:
    """Build one Discord card per stat section, plus one listing the empty sections."""
    cards: list[StatsCard] = []
    inactive_titles: list[str] = []
    for title, rows in stats.items():
        if not rows:
            inactive_titles.append(title)
            continue

        columns = list(rows[0].keys())
        numeric_cols = [
            c for c in columns if all(isinstance(row[c], (int, float)) for row in rows)
        ]
        text_cols = [c for c in columns if c not in numeric_cols]
        day_week_pair = _24h_7d_pair(numeric_cols)

        if day_week_pair and text_cols:
            cards.append(_trend_card(title, rows, *day_week_pair, text_cols))
            continue

        # A single aggregate row has no column to group by. Checked on string values,
        # not the numeric/text split, since that split treats a NULL metric as text.
        if len(rows) == 1 and not any(isinstance(v, str) for v in rows[0].values()):
            value = _vertical_card_value(rows[0])
        # Checked by membership, not position: a NULL column (e.g. last_status_code on
        # a timeout) drops out of numeric_cols and would displace "endpoint".
        elif "endpoint" in text_cols:
            value = _endpoint_cards_value(rows, columns)
        else:
            value = _grouped_table_value(rows, text_cols, numeric_cols)

        fields: list[EmbedField] = [
            {"name": WINDOW_FIELD_NAME, "value": _truncate_field_value(value)}
        ]
        if title == WEBHOOK_SUMMARY_TITLE:
            flags = _webhook_summary_flags(rows[0])
            if flags:
                fields.append(
                    {
                        "name": "Needs a look",
                        "value": _truncate_field_value("\n".join(flags)),
                    }
                )
        cards.append({"title": _sentence_case(title), "fields": fields})

    for is_webhook, (card_title, field_name) in NO_ACTIVITY_CARDS.items():
        titles = [
            t for t in inactive_titles if (t in WEBHOOK_SECTION_TITLES) == is_webhook
        ]
        if titles:
            bullets = "\n".join(f"• {t}" for t in titles)
            cards.append(
                {
                    "title": card_title,
                    "fields": [{"name": field_name, "value": bullets}],
                }
            )
    return cards


def _date_label(stat_date: date) -> str:
    """e.g. 'Thu, 10 Dec 2026'. Avoids strftime's platform-specific '%-d'."""
    return (
        f"{stat_date.strftime('%a')}, {stat_date.day} "
        f"{stat_date.strftime('%b')} {stat_date.year}"
    )


def post_to_discord(
    cards: list[StatsCard],
    *,
    today: date | None = None,
    description: str = "Daily platform feature stats",
    footer: str | None = None,
    mention_role_id: str | None = None,
) -> None:
    """Post each card as its own Discord message; `footer` applies to cards without one."""
    url = settings.DISCORD_STATS_WEBHOOK_URL
    if not url:
        return

    date_label = _date_label(today or datetime.now(STATS_TIMEZONE).date())
    # The role ping goes in its own message so it doesn't sit on top of the first card.
    if mention_role_id:
        _post(
            str(url),
            {
                "username": STATS_SENDER_NAME,
                "content": f"<@&{mention_role_id}>",
                # Without allowed_mentions the ping is silent; never allow @everyone/@here.
                "allowed_mentions": {"roles": [mention_role_id]},
            },
        )

    for card in cards:
        embed: DiscordEmbed = {
            "title": f"{card['title']} · {date_label}",
            "description": description,
            "color": DISCORD_EMBED_BORDER_COLOR,
            "fields": card["fields"],
        }
        card_footer = card.get("footer") or footer
        if card_footer:
            embed["footer"] = {"text": card_footer}
        _post(str(url), {"username": STATS_SENDER_NAME, "embeds": [embed]})


def _post(url: str, payload: dict[str, object]) -> None:
    try:
        response = requests.post(url, json=payload, timeout=5)
        if response.status_code == HTTPStatus.TOO_MANY_REQUESTS:
            retry_after = float(response.headers.get("Retry-After", 1))
            time.sleep(min(retry_after, DISCORD_MAX_RETRY_AFTER_SECONDS))
            response = requests.post(url, json=payload, timeout=5)
        response.raise_for_status()
    except (requests.RequestException, ValueError) as e:
        # ValueError covers a non-numeric Retry-After. Log only the exception
        # type — the message can contain the webhook URL.
        logger.warning(f"[_post] Webhook post failed: {type(e).__name__}")
