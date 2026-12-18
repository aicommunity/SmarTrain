"""Learn lesson markup: glossary, callouts and collapsible blocks.

Lessons are Markdown with a few extensions that the browser helper renders natively:

* ``[[term_id]]`` or ``[[term_id|text]]`` — a glossary term with a tooltip;
* ``> [!TIP] Title`` (also NOTE, WARNING, EXAMPLE, MISTAKE) — a highlighted callout;
* ``::: details Title`` … ``:::`` — a collapsible "go deeper" block.

``to_standard_markdown`` converts these extensions into plain Markdown/HTML so the offline
documentation builder (Python-Markdown with ``md_in_html``) renders the same lessons.
"""

from __future__ import annotations

import html
import re
import sys
from typing import Any, Mapping

if sys.version_info >= (3, 11):
    import tomllib
else:  # pragma: no cover - Python 3.10
    import tomli as tomllib

# "\|" is accepted so a term can sit inside a GFM table cell: [[id\|text]].
GLOSSARY_RE = re.compile(r"\[\[([a-z0-9_]+)(?:\\?\|([^\]]+))?\]\]")
CALLOUT_RE = re.compile(r"^>\s*\[!(ACTION|NOTE|TIP|WARNING|EXAMPLE|MISTAKE)\]\s*(.*)$")
DETAILS_OPEN_RE = re.compile(r"^:::\s*details\s+(.+?)\s*$")
DETAILS_CLOSE_RE = re.compile(r"^:::\s*$")
IMAGE_LINE_RE = re.compile(r"^!\[([^\]]*)\]\(([^)\s]+)(?:\s+\"[^\"]*\")?\)\s*$")

CALLOUT_LABELS = {
    "NOTE": "Важно",
    "ACTION": "Ваш ход",
    "TIP": "Совет",
    "WARNING": "Внимание",
    "EXAMPLE": "Пример",
    "MISTAKE": "Типичная ошибка",
}


def parse_glossary(text: str) -> dict[str, dict[str, str]]:
    """Parse ``glossary.toml`` into ``{id: {"term": ..., "definition": ...}}``."""
    raw = tomllib.loads(text)
    terms: dict[str, dict[str, str]] = {}
    for item in raw.get("terms") or []:
        if not isinstance(item, dict):
            raise ValueError("glossary entry must be a table")
        ident = str(item.get("id") or "")
        if not re.fullmatch(r"[a-z0-9_]+", ident):
            raise ValueError(f"invalid glossary id {ident!r}")
        if ident in terms:
            raise ValueError(f"duplicate glossary id {ident}")
        term = str(item.get("term") or "").strip()
        definition = str(item.get("definition") or "").strip()
        if not term or not definition:
            raise ValueError(f"glossary term {ident} needs term and definition")
        terms[ident] = {"term": term, "definition": definition}
    return terms


def glossary_refs(markdown: str) -> list[str]:
    """Return glossary ids referenced by ``[[id]]`` markup, in order of appearance."""
    return [match.group(1) for match in GLOSSARY_RE.finditer(_strip_code(markdown))]


def image_refs(markdown: str) -> list[tuple[str, str]]:
    """Return ``(alt, path)`` for every Markdown image outside fenced code."""
    return [(alt, path) for alt, path in re.findall(r"!\[([^\]]*)\]\(([^)\s]+)", _strip_code(markdown))]


def prose_length(markdown: str) -> int:
    """Count characters of explanatory text: no code blocks, images or markup noise."""
    text = _strip_code(markdown)
    text = re.sub(r"!\[[^\]]*\]\([^)]*\)", "", text)
    text = GLOSSARY_RE.sub(lambda m: m.group(2) or m.group(1), text)
    text = re.sub(r"[#>*`|:\-]", "", text)
    return len(re.sub(r"\s+", " ", text).strip())


def _strip_code(markdown: str) -> str:
    return re.sub(r"(?ms)^```.*?^```\s*$", "", markdown)


def to_standard_markdown(markdown: str, glossary: Mapping[str, Mapping[str, Any]] | None = None) -> str:
    """Convert Learn extensions into Markdown that Python-Markdown (+md_in_html) renders."""
    glossary = glossary or {}
    out: list[str] = []
    lines = markdown.splitlines()
    index = 0
    in_fence = False
    while index < len(lines):
        line = lines[index]
        if line.startswith("```"):
            in_fence = not in_fence
            out.append(line)
            index += 1
            continue
        if in_fence:
            out.append(line)
            index += 1
            continue
        callout = CALLOUT_RE.match(line)
        if callout:
            kind, title = callout.groups()
            label = CALLOUT_LABELS[kind]
            if kind == "ACTION":
                title = title.partition(" ")[2]
            heading = _glossary_inline(f"**{label}.** {title}".rstrip(), glossary)
            out.append(f"> {heading}")
            index += 1
            if index < len(lines) and lines[index].startswith(">"):
                out.append(">")
            while index < len(lines) and lines[index].startswith(">"):
                out.append(_glossary_inline(lines[index], glossary))
                index += 1
            continue
        details = DETAILS_OPEN_RE.match(line)
        if details:
            out.append(f'<details markdown="1"><summary>{html.escape(details.group(1))}</summary>')
            out.append("")
            index += 1
            continue
        if DETAILS_CLOSE_RE.match(line):
            out.append("")
            out.append("</details>")
            index += 1
            continue
        out.append(_glossary_inline(line, glossary))
        index += 1
    return "\n".join(out) + ("\n" if markdown.endswith("\n") else "")


def _glossary_inline(line: str, glossary: Mapping[str, Mapping[str, Any]]) -> str:
    def replace(match: re.Match[str]) -> str:
        ident, text = match.group(1), match.group(2)
        entry = glossary.get(ident) or {}
        label = text or str(entry.get("term") or ident)
        definition = str(entry.get("definition") or "")
        if not definition:
            return label
        return f'<abbr title="{html.escape(definition, quote=True)}">{html.escape(label)}</abbr>'

    return GLOSSARY_RE.sub(replace, line)
