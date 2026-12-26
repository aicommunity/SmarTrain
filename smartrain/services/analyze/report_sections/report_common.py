"""Report markdown section builders."""

from __future__ import annotations

from smartrain.core.runtime.logging_config import get_logger
from smartrain.services.analyze.report_markdown_formatting import (
    _center_close,
    _center_open,
    _justify_block,
)

logger = get_logger(__name__)


def _normalize_takeaway_line(line: str) -> str:
    s = str(line or "").strip()
    if s.startswith("- "):
        return s[2:].strip()
    return s


def _append_takeaway_bullets(lines: list[str], bullets: list[str]) -> None:
    if not bullets:
        return
    for b in bullets:
        lines.append(b)
    lines.append("")


def append_table_source(
    lines: list[str],
    *,
    source_rel: str | None,
    is_ru: bool,
) -> None:
    if source_rel:
        lines.append("")
        lines.append((("_Источник данных:_ " if is_ru else "_Data source:_ ") + f"`{source_rel}`"))


def append_table_takeaways(lines: list[str], takeaways: list[str]) -> None:
    if not takeaways:
        return
    for item in takeaways:
        norm = _normalize_takeaway_line(item)
        if norm:
            lines.extend(_justify_block(norm))


def finalize_centered_table(lines: list[str], *, takeaways: list[str]) -> None:
    lines.extend(_center_close())
    append_table_takeaways(lines, takeaways)


def append_table_footer(
    lines: list[str],
    *,
    source_rel: str | None,
    takeaways: list[str],
    is_ru: bool,
) -> None:
    """Append source inside centered block; call finalize_centered_table() to close and emit takeaways."""
    append_table_source(lines, source_rel=source_rel, is_ru=is_ru)
def append_numbered_table_title(lines: list[str], table_no: int, title: str, is_ru: bool) -> None:
    label = "Таблица" if is_ru else "Table"
    lines.append(f"**{label} {table_no}. {title}**")
    lines.append("")


def emit_centered_table_block(
    lines: list[str],
    *,
    table_no: int,
    title: str,
    preamble_lines: list[str],
    table_body_lines: list[str],
    source_rel: str | None,
    takeaways: list[str],
    is_ru: bool,
) -> None:
    lines.extend(_center_open())
    lines.append("")
    append_numbered_table_title(lines, table_no, title, is_ru)
    if preamble_lines:
        lines.extend(preamble_lines)
    lines.extend(table_body_lines)
    append_table_source(lines, source_rel=source_rel, is_ru=is_ru)
    finalize_centered_table(lines, takeaways=takeaways)
