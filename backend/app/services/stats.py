import logging
import time
from datetime import date, datetime
from http import HTTPStatus
from typing import TypedDict
from zoneinfo import ZoneInfo

import requests

from app.core.config import settings
from app.crud.stats import WEBHOOK_SUMMARY_TITLE, StatRow, StatValue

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


class DiscordEmbed(TypedDict):
    title: str
    description: str
    color: int
    fields: list[EmbedField]
    footer: dict[str, str]


# Full-column overrides checked before the generic "_24h"/"_7d" suffix stripping below,
# for columns whose raw SQL name isn't self-explanatory in a Discord table/list.
FULL_COLUMN_LABELS = {"retry_rate": "avg retries / delivery"}
VERTICAL_LABELS = {"retry_rate": "average retries per delivery attempt"}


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
DAYS_IN_WEEK = 7


def _llm_calls_flags(rows: list[StatRow]) -> list[str]:
    """Bullet lines for LLM Calls rows running well below their own daily average."""
    flags: list[str] = []
    for row in rows:
        calls_24h, calls_7d = row.get("calls_24h"), row.get("calls_7d")
        if not isinstance(calls_24h, (int, float)) or not isinstance(
            calls_7d, (int, float)
        ):
            continue
        avg_daily = calls_7d / DAYS_IN_WEEK
        if avg_daily < LLM_CALLS_MIN_AVG_DAILY:
            continue
        if calls_24h <= avg_daily * LLM_CALLS_UNDERPERFORM_RATIO:
            label = row.get("project") or row.get("organization")
            flags.append(f"🔴 {label}: {calls_24h} calls, avg is {avg_daily:.0f}/day")
    return flags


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


def _vs_avg_str(day_value: float, week_value: float) -> str:
    """e.g. '▲ 25%' — today vs. the 7-day daily average, screenshot-style."""
    avg_daily = week_value / DAYS_IN_WEEK
    if avg_daily <= 0:
        return "—"
    pct = round(100 * (day_value - avg_daily) / avg_daily)
    arrow = "▲" if pct >= 0 else "▼"
    return f"{arrow} {abs(pct)}%"


# Discord renders ANSI color codes inside a ```ansi fence (undocumented but widely
# relied on). Bold variants (1;3x) read far more clearly than plain 3x on Discord's
# dark theme. Applied only to the already-aligned vs-avg cell text, never to the
# surrounding whitespace padding or any other column — the escape codes are
# zero-width, so they don't affect column alignment.
_ANSI_GREEN = "[1;32m"
_ANSI_RED = "[1;31m"
_ANSI_RESET = "[0m"


def _colorize_vs_avg(aligned_text: str) -> str:
    if "▲" in aligned_text:
        return f"{_ANSI_GREEN}{aligned_text}{_ANSI_RESET}"
    if "▼" in aligned_text:
        return f"{_ANSI_RED}{aligned_text}{_ANSI_RESET}"
    return aligned_text


def _truncate_field_value(value: str) -> str:
    if len(value) <= DISCORD_EMBED_FIELD_VALUE_LIMIT:
        return value
    cutoff = DISCORD_EMBED_FIELD_VALUE_LIMIT - len("\n…\n```")
    truncated = value[:cutoff]
    return (
        f"{truncated}\n…\n```" if truncated.count("```") % 2 == 1 else f"{truncated}\n…"
    )


def format_sections(stats: dict[str, list[StatRow]]) -> list[EmbedField]:
    """Build one Discord embed field per stat section (name = title, value = table)."""
    fields: list[EmbedField] = []
    inactive_titles: list[str] = []
    for title, rows in stats.items():
        if not rows:
            inactive_titles.append(title)
            continue

        # A single aggregate row has no column to group by, so render it as a vertical
        # key: value list instead of a one-row table. Checked on string values, not the
        # numeric/text split below, since that split would treat a NULL metric as text.
        if len(rows) == 1 and not any(isinstance(v, str) for v in rows[0].values()):
            row = rows[0]
            labels = {c: VERTICAL_LABELS.get(c, c) for c in row}
            label_width = max(len(label) for label in labels.values())

            def cell(column: str, row: StatRow = row) -> str:
                value = row[column]
                if value is None:
                    return "—"
                if column == "retry_rate":
                    return f"{value:,} (each delivery averaged {value:,} retries in that window)"
                return f"{value:,}"

            lines: list[str] = []
            prev_group = _vertical_group(next(iter(row)))
            for c in row:
                group = _vertical_group(c)
                if group != prev_group:
                    lines.append("")
                lines.append(f"{labels[c].ljust(label_width)}  {cell(c)}")
                prev_group = group

            fields.append({"name": title, "value": f"```\n{chr(10).join(lines)}\n```"})

            flags = (
                _webhook_summary_flags(row) if title == WEBHOOK_SUMMARY_TITLE else []
            )
            if flags:
                fields.append(
                    {
                        "name": "Needs a look",
                        "value": _truncate_field_value("\n".join(flags)),
                    }
                )
            continue

        columns = list(rows[0].keys())
        numeric_cols = [
            c for c in columns if all(isinstance(row[c], (int, float)) for row in rows)
        ]
        text_cols = [c for c in columns if c not in numeric_cols]

        # Repeating org/project on every row is what pushed rows past Discord's
        # embed width and wrapped the trailing columns. Instead, group rows by
        # every text column but the last one and print that group once as a
        # bold heading (bold only works outside the code block), leaving just
        # the varying column + metrics — short enough to fit — in the table.
        # "endpoint" values are long and vary wildly in length (bare host vs.
        # host + opaque hash), so a fixed-width horizontal table misaligns badly.
        # Checked by membership, not position: a column that happens to hold a NULL
        # (e.g. last_status_code on a timeout) drops out of numeric_cols and would
        # otherwise displace "endpoint" from being the last — and thus detected —
        # text column. Render each endpoint as its own small vertical card instead,
        # like the single-aggregate-row branch above.
        if "endpoint" in text_cols:
            other_cols = [c for c in columns if c != "endpoint"]
            label_width = max(len(_column_label(c)) for c in other_cols)

            def endpoint_cell(c: str, row: StatRow) -> str:
                value = row[c]
                if value is None:
                    return "—"
                return f"{value:,}" if isinstance(value, (int, float)) else str(value)

            blocks = []
            for row in rows:
                lines = [
                    f"{_column_label(c).ljust(label_width)}  {endpoint_cell(c, row)}"
                    for c in other_cols
                ]
                block = f"```\n{chr(10).join(lines)}\n```"
                blocks.append(f"**{row['endpoint']}**\n{block}")
            fields.append(
                {"name": title, "value": _truncate_field_value("\n\n".join(blocks))}
            )
            continue

        group_cols = text_cols[:-1]
        row_col = text_cols[-1] if text_cols else None
        day_week_pair = _24h_7d_pair(numeric_cols)
        vs_avg_col = "vs avg" if (day_week_pair and row_col) else None
        table_cols = (
            ([row_col] if row_col else [])
            + numeric_cols
            + ([vs_avg_col] if vs_avg_col else [])
        )
        headers = {c: _column_label(c) for c in table_cols}
        if vs_avg_col:
            headers[vs_avg_col] = vs_avg_col

        def cell(column: str, row: StatRow) -> str:
            if column == vs_avg_col:
                day_col, week_col = day_week_pair
                return _vs_avg_str(row[day_col], row[week_col])
            value = row[column]
            return f"{value:,}" if column in numeric_cols else str(value)

        def render_line(cell_cols: list[tuple[str, str]]) -> str:
            return "  ".join(
                _colorize_vs_avg(text) if c == vs_avg_col else text
                for c, text in cell_cols
            ).rstrip()

        groups: dict[tuple[StatValue, ...], list[StatRow]] = {}
        for row in rows:
            groups.setdefault(tuple(row[c] for c in group_cols), []).append(row)

        blocks = []
        for key, group_rows in groups.items():
            # Column width is driven by the widest value, uncapped, so long
            # names (e.g. model ids) are never truncated.
            widths = {
                c: max(len(headers[c]), max(len(cell(c, r)) for r in group_rows))
                for c in table_cols
            }

            def align(text: str, column: str) -> str:
                width = widths[column]
                right = column in numeric_cols or column == vs_avg_col
                return text.rjust(width) if right else text.ljust(width)

            header_line = "  ".join(align(headers[c], c) for c in table_cols).rstrip()
            lines = [header_line, "-" * len(header_line)]
            for row in group_rows:
                lines.append(
                    render_line([(c, align(cell(c, row), c)) for c in table_cols])
                )

            if row_col and len(group_rows) > 1:
                totals = {c: sum(r[c] for r in group_rows) for c in numeric_cols}
                total_cells = []
                for c in table_cols:
                    if c == row_col:
                        total_cells.append((c, align("Total", c)))
                    elif c == vs_avg_col:
                        day_col, week_col = day_week_pair
                        total_cells.append(
                            (
                                c,
                                align(
                                    _vs_avg_str(totals[day_col], totals[week_col]), c
                                ),
                            )
                        )
                    else:
                        total_cells.append((c, align(f"{totals[c]:,}", c)))
                lines.append("-" * len(header_line))
                lines.append(render_line(total_cells))

            table = "\n".join(lines)
            fence = "ansi" if vs_avg_col else ""
            block = f"```{fence}\n{table}\n```"
            if group_cols:
                block = f"**{' / '.join(str(k) for k in key)}**\n{block}"
            blocks.append(block)

        # A top-of-field grand total across every group, screenshot-style, shown
        # before the per-group breakdown below (useful once there's more than one
        # group to summarize across).
        summary_block = None
        if vs_avg_col:
            day_col, week_col = day_week_pair
            grand_day = sum(r[day_col] for r in rows)
            grand_week = sum(r[week_col] for r in rows)
            summary_cols = [day_col, week_col, vs_avg_col]
            summary_text = {
                day_col: f"{grand_day:,}",
                week_col: f"{grand_week:,}",
                vs_avg_col: _vs_avg_str(grand_day, grand_week),
            }
            summary_widths = {
                c: max(len(headers[c]), len(summary_text[c])) for c in summary_cols
            }
            summary_header = "  ".join(
                headers[c].rjust(summary_widths[c]) for c in summary_cols
            ).rstrip()
            summary_row = render_line(
                [(c, summary_text[c].rjust(summary_widths[c])) for c in summary_cols]
            )
            summary_table = "\n".join(
                [summary_header, "-" * len(summary_header), summary_row]
            )
            summary_block = f"```ansi\n{summary_table}\n```"

        # Blank line between blocks, not just "\n": otherwise each org's closing
        # ``` butts straight into the next org's bold heading with no breathing room.
        all_blocks = ([summary_block] if summary_block else []) + blocks
        fields.append(
            {"name": title, "value": _truncate_field_value("\n\n".join(all_blocks))}
        )

        if title == "LLM Calls":
            flags = _llm_calls_flags(rows)
            if flags:
                fields.append(
                    {
                        "name": "Needs a look",
                        "value": _truncate_field_value("\n".join(flags)),
                    }
                )

    if inactive_titles:
        bullets = "\n".join(f"• {t}" for t in inactive_titles)
        fields.append({"name": "No activity this week", "value": bullets})
    return fields


def post_to_discord(
    fields: list[EmbedField],
    *,
    today: date | None = None,
    description: str = "Daily platform feature stats",
    footer: str | None = None,
    mention_role_id: str | None = None,
) -> None:
    url = settings.DISCORD_STATS_WEBHOOK_URL
    if not url:
        return

    stat_date = today or datetime.now(STATS_TIMEZONE).date()
    # Avoid strftime's platform-specific no-leading-zero flag ("%-d" / "%#d").
    title = f"Date: {stat_date.day} {stat_date.strftime('%B')} {stat_date.year}"
    # Mention the role once per post, on its first message only — repeating it on
    # every section's message would be spammy.
    pending_mention = mention_role_id

    # One section (LLM Calls, LLM Modality, Evaluation Runs, ...) per Discord message —
    # batching them into a shared embed made each one cramped and hard to scan.
    for field in fields:
        embed = _new_embed(title, description, footer)
        embed["fields"].append(field)
        _post(str(url), embed, mention_role_id=pending_mention)
        pending_mention = None


def _new_embed(title: str, description: str, footer: str | None = None) -> DiscordEmbed:
    return {
        "title": title,
        "description": description,
        "color": DISCORD_EMBED_BORDER_COLOR,
        "fields": [],
        "footer": {"text": footer} if footer else {},
    }


def _post(url: str, embed: DiscordEmbed, *, mention_role_id: str | None = None) -> None:
    # Discord's embed schema requires "text" whenever "footer" is present at all,
    # so an unset footer must be dropped rather than sent as {}.
    payload_embed: dict = dict(embed)
    if not payload_embed["footer"]:
        del payload_embed["footer"]
    payload: dict = {"embeds": [payload_embed]}
    if mention_role_id:
        payload["content"] = f"<@&{mention_role_id}>"
        # A role mention in plain message content pings silently unless the role
        # is explicitly allowed — restrict to just this role, never @everyone/@here.
        payload["allowed_mentions"] = {"roles": [mention_role_id]}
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
