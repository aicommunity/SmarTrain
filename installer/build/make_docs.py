"""Build the offline Russian HTML manual and user/course PDFs from docs.toml."""

from __future__ import annotations

import argparse
import hashlib
import html
import json
import os
import posixpath
import re
import shutil
import subprocess
import sys
import tempfile
from html.parser import HTMLParser
from pathlib import Path, PurePosixPath
from urllib.parse import unquote

import markdown

try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10
    import tomli as tomllib

from common import ROOT, safe_relative, say

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from smartrain.services.learn.lesson_markup import parse_glossary, to_standard_markdown  # noqa: E402

COURSE_ROOT = ROOT / "smartrain" / "courses"
DOCS_MANIFEST = ROOT / "installer" / "docs.toml"
COURSE_IMAGE_ROOT = COURSE_ROOT / "illustrations"
MEDIA_SUFFIXES = {".svg", ".png", ".jpg", ".jpeg", ".webp", ".gif"}

CSS = r"""
:root { color-scheme: light; --ink:#1d2939; --muted:#667085; --line:#d8e0e8; --blue:#1769aa; --surface:#fff; --soft:#f4f7fa; }
* { box-sizing:border-box; }
body { font:16px/1.62 "Segoe UI", Arial, sans-serif; max-width:1000px; margin:0 auto; padding:24px; color:var(--ink); background:var(--surface); }
nav { border-bottom:1px solid var(--line); padding:0 0 14px; margin-bottom:22px; display:flex; flex-wrap:wrap; gap:10px 18px; font-size:14px; }
nav a, a { color:var(--blue); } h1,h2,h3 { line-height:1.25; } h1 { font-size:2rem; border-bottom:2px solid #65a2d4; padding-bottom:.4em; }
img { max-width:100%; height:auto; display:block; margin:18px auto; }
pre { overflow:auto; white-space:pre-wrap; overflow-wrap:anywhere; background:#172a3a; color:#f5f8fb; padding:16px; border-radius:8px; }
code { font: .92em Consolas,"Cascadia Mono",monospace; } :not(pre)>code { background:var(--soft); border-radius:4px; padding:2px 5px; }
table { width:100%; border-collapse:collapse; margin:18px 0; font-size:.94em; } th,td { border:1px solid var(--line); padding:8px 10px; text-align:left; vertical-align:top; overflow-wrap:break-word; } th { background:var(--soft); }
/* Respect word widths in printed tables. On a phone scroll the table within the page. */
@media screen and (max-width:760px) { table { display:block; overflow-x:auto; } }
blockquote { border-left:4px solid #83aeca; background:var(--soft); padding:8px 16px; margin:16px 0; }
details { border:1px solid var(--line); border-radius:8px; padding:8px 16px; margin:16px 0; } summary { cursor:pointer; font-weight:600; }
abbr[title] { text-decoration:underline dotted; cursor:help; }
#search { width:min(440px,100%); padding:9px 12px; border:1px solid var(--line); border-radius:8px; font:inherit; }
#search-results { position:relative; z-index:2; background:white; } #search-results a { display:block; padding:4px 8px; }
.hint { border:1px solid #e6ca82; background:#fff8df; border-radius:8px; padding:12px 16px; }
.book-cover { padding:70px 20px; min-height:70vh; display:flex; flex-direction:column; justify-content:center; }
@page { size:A4; margin:17mm 16mm 18mm; }
@media print { body { max-width:none; padding:0; font-size:10.5pt; } nav,.search-panel { display:none !important; } h1,h2,h3 { break-after:avoid; } pre,table,img,blockquote,.quiz-question { break-inside:avoid; } details:not([open]) > :not(summary) { display:block !important; } a { color:inherit; text-decoration:none; } .chapter { break-before:page; } .book-cover { break-after:page; min-height:250mm; } }
"""

PAGE = """<!doctype html><html lang="ru"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title}</title><style>{css}</style></head><body><nav>{nav}</nav><div class="search-panel"><label for="search">Поиск по руководству</label><br><input id="search" type="search" placeholder="Введите тему или команду"><div id="search-results"></div></div>
<main>{body}</main><script src="{search_script}"></script><script>{search_js}</script></body></html>"""

LINK_RE = re.compile(r"(!?\[[^\]]*\])\(([^)\s]+)(\s+['\"][^)]*['\"])?\)")
MERMAID_RE = re.compile(r"```mermaid\s*\n(.*?)\n```", re.DOTALL | re.IGNORECASE)
_DIRECTORY_INDEX_CACHE: dict[tuple[str, str], str] = {}


def load_docs_manifest() -> dict:
    data = tomllib.loads(DOCS_MANIFEST.read_text(encoding="utf-8"))
    if data.get("schema_version") != 1:
        raise ValueError("unsupported docs.toml schema_version")
    return data


def load_course_units() -> list[dict]:
    units = []
    for name in ("catalog.toml", "labs.toml"):
        path = COURSE_ROOT / name
        if not path.is_file():
            continue
        units.extend(tomllib.loads(path.read_text(encoding="utf-8" )).get("units", []))
    return units


def load_course_checks() -> dict[str, dict]:
    raw = tomllib.loads((COURSE_ROOT / "checks.toml").read_text(encoding="utf-8"))
    return {str(item["id"]): item for item in raw.get("checks", []) if isinstance(item, dict) and item.get("id")}


def _markdown_cell(value) -> str:
    return str(value).replace("|", "\\|").replace("\r", " ").replace("\n", " ").strip()


def _offline_quiz_markdown(source_rel: str) -> str:
    """Append quiz prompts and stimuli, deliberately omitting every answer key."""
    source_path = PurePosixPath(source_rel)
    units = [unit for unit in load_course_units()
             if PurePosixPath("smartrain/courses") / unit.get("source", "") == source_path]
    if not units:
        return ""
    unit = units[0]
    project = unit.get("project") or {}
    check_id = unit.get("task") if project.get("interaction") == "quiz" else unit.get("self_check")
    check = load_course_checks().get(str(check_id or ""))
    if not check or check.get("kind") != "quiz" or not check.get("questions"):
        return ""

    out = ["## Вопросы для самопроверки", "", "В печатной версии приведены задания и варианты без ключей правильных ответов.", ""]
    stimuli = {str(item.get("id")): item for item in check.get("stimuli") or [] if isinstance(item, dict)}
    used_stimuli: set[str] = set()
    for question in check["questions"]:
        stimulus_id = str(question.get("stimulus_id") or "")
        if not stimulus_id or stimulus_id in used_stimuli or stimulus_id not in stimuli:
            continue
        used_stimuli.add(stimulus_id)
        stimulus = stimuli[stimulus_id]
        out.extend([f"### Материал: {_markdown_cell(stimulus.get('alt') or stimulus_id)}", ""])
        image = str(stimulus.get("image") or "").replace("\\", "/")
        image_path = PurePosixPath(image)
        if (image_path.parts[:1] == ("illustrations",)
                and not image_path.is_absolute() and ".." not in image_path.parts):
            source_asset = COURSE_ROOT.joinpath(*image_path.parts).resolve()
            if source_asset.is_file() and COURSE_IMAGE_ROOT.resolve() in source_asset.parents:
                href = posixpath.relpath((PurePosixPath("smartrain/courses") / image_path).as_posix(), source_path.parent.as_posix())
                out.extend([f"![{_markdown_cell(stimulus.get('alt') or stimulus_id)}]({href})", ""])
        table = stimulus.get("table")
        if isinstance(table, dict) and table.get("columns"):
            columns = [_markdown_cell(value) for value in table["columns"]]
            out.extend([f"**{_markdown_cell(table.get('caption') or 'Таблица')}**", "",
                        "| " + " | ".join(columns) + " |",
                        "| " + " | ".join("---" for _ in columns) + " |"])
            for row in table.get("rows") or []:
                values = [_markdown_cell(value) for value in row]
                values.extend("" for _ in range(max(0, len(columns) - len(values))))
                out.append("| " + " | ".join(values[:len(columns)]) + " |")
            out.append("")

    for index, question in enumerate(check["questions"], 1):
        out.extend(['<div class="quiz-question" markdown="1">',
                    f"### {index}. {_markdown_cell(question.get('prompt') or '')}", ""])
        for option in question.get("options") or []:
            out.append(f"- [ ] {_markdown_cell(option.get('text') or '')}")
        out.extend(["", "</div>", ""])
    return "\n".join(out)


def _output_for_doc(source_rel: str) -> str:
    if source_rel == "docs/index.md":
        return "en/index.html"
    if source_rel in {"README.md", "docs/README.md"}:
        return "overview.html"
    if source_rel == "docs/ru/index.md":
        return "index.html"
    doc_path = PurePosixPath(source_rel)
    if doc_path.parts[:2] == ("docs", "ru"):
        suffix = doc_path.relative_to("docs/ru")
        return (PurePosixPath("guide") / suffix).with_suffix(".html").as_posix()
    if doc_path.parts and doc_path.parts[0] == "docs":
        return (PurePosixPath("legacy") / doc_path.relative_to("docs")).with_suffix(".html").as_posix()
    raise ValueError(f"unsupported documentation source path: {source_rel}")


def build_source_map(manifest: dict) -> tuple[dict[str, str], list[dict]]:
    # Keep the canonical cross-links from the Russian landing page available in
    # the offline site. These supplemental pages are deliberately excluded from
    # the printed books unless they are listed in docs.toml.
    mapping: dict[str, str] = {
        "README.md": _output_for_doc("README.md"),
    }
    # Include the complete documentation tree in HTML so canonical pages can
    # keep working links to English and legacy compatibility pages. The PDF
    # books remain intentionally curated by docs.toml below.
    for path in sorted((ROOT / "docs").rglob("*.md")):
        if "__pycache__" in path.parts:
            continue
        source_rel = path.relative_to(ROOT).as_posix()
        mapping[source_rel] = _output_for_doc(source_rel)
    if not (ROOT / "README.md").is_file():
        raise FileNotFoundError("supplementary offline page is missing: README.md")
    for key in ("user_guide_pages", "learn_pages"):
        for item in manifest[key]:
            relative = safe_relative(item).as_posix()
            path = ROOT / relative
            if not path.is_file():
                raise FileNotFoundError(f"docs.toml points to missing page: {relative}")
            mapping[relative] = _output_for_doc(relative)
    units = load_course_units()
    for index, unit in enumerate(units, 1):
        source_rel = safe_relative("smartrain/courses/" + unit["source"]).as_posix()
        if not (ROOT / source_rel).is_file():
            raise FileNotFoundError(f"course catalog points to missing lesson: {source_rel}")
        mapping[source_rel] = f"learn/lessons/{index:02d}-{unit['id']}.html"
    return mapping, units


def _plain_html(value: str) -> str:
    class Text(HTMLParser):
        def __init__(self):
            super().__init__()
            self.parts: list[str] = []
        def handle_data(self, data: str) -> None:
            self.parts.append(data)
    parser = Text()
    parser.feed(value)
    return " ".join(" ".join(parser.parts).split())


def _validate_output_links(out_dir: Path, *, pdfs_built: bool) -> None:
    class Links(HTMLParser):
        def __init__(self) -> None:
            super().__init__()
            self.values: list[str] = []

        def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
            for name, value in attrs:
                if name.casefold() in {"href", "src"} and value:
                    self.values.append(value)

    root = out_dir.resolve()
    for page in sorted(out_dir.rglob("*.html")):
        if "_print" in page.relative_to(out_dir).parts:
            continue
        parser = Links()
        parser.feed(page.read_text(encoding="utf-8"))
        for value in parser.values:
            if value.startswith(("#", "//")) or re.match(r"^[a-zA-Z][a-zA-Z0-9+.-]*:", value):
                continue
            path_text = unquote(value.split("#", 1)[0].split("?", 1)[0])
            if not path_text:
                target = page
            else:
                target = (page.parent / path_text).resolve()
            if not pdfs_built and target.suffix.casefold() == ".pdf":
                continue
            if root not in target.parents and target != root:
                raise ValueError(f"offline HTML link escapes output directory: {page.relative_to(out_dir)} -> {value}")
            if not target.is_file():
                raise FileNotFoundError(f"broken generated HTML link: {page.relative_to(out_dir)} -> {value}")


def _normalize_book_text(value: str) -> str:
    # PDF text extraction omits inline Markdown delimiters such as backticks.
    return " ".join(re.sub(r"`|\*{1,2}|~~", "", value).split())


def _validate_books(manifest: dict, pages: list[tuple[str, str, str, str, str]], out_dir: Path) -> dict:
    try:
        from pypdf import PdfReader
    except ImportError as exc:
        raise RuntimeError("Для проверки готовых PDF добавьте pypdf в build-окружение.") from exc

    books = manifest["books"]
    by_source = {source: title for source, title, *_ in pages}
    collections = {
        "user_guide": manifest["user_guide_pages"],
        "learn": manifest["learn_pages"] + [source for source, *_ in pages if source.startswith("smartrain/courses/")],
    }
    report: dict[str, dict] = {}
    for key, sources in collections.items():
        pdf_name = books["user_guide_pdf" if key == "user_guide" else "learn_pdf"]
        pdf_path = out_dir / "pdf" / pdf_name
        if not pdf_path.is_file() or pdf_path.stat().st_size < 4096:
            raise FileNotFoundError(f"PDF не создан или слишком мал: {pdf_path}")
        reader = PdfReader(str(pdf_path))
        if len(reader.pages) < 2:
            raise ValueError(f"PDF выглядит неполным: {pdf_path}")
        for page in reader.pages:
            for annotation in page.get("/Annots", []):
                action = annotation.get_object().get("/A")
                if action and str(action.get("/URI", "")).startswith("file:"):
                    raise ValueError(f"PDF contains a nonportable build-machine link: {pdf_name}")
        text = " ".join((page.extract_text() or "") for page in reader.pages)
        normalized = _normalize_book_text(text)
        required_titles = [by_source[source] for source in sources if source in by_source]
        missing_titles = [title for title in required_titles if _normalize_book_text(title) not in normalized]
        if missing_titles:
            raise ValueError(f"В {pdf_name} отсутствуют разделы: {missing_titles}")
        if "\ufffd" in text:
            raise ValueError(f"В {pdf_name} обнаружены повреждённые символы.")
        report[pdf_name] = {"pages": len(reader.pages), "bytes": pdf_path.stat().st_size,
                            "sections": len(required_titles), "text_characters": len(normalized)}
    return report


def _relative_href(page_rel: str, target_rel: str) -> str:
    return posixpath.relpath(target_rel, posixpath.dirname(page_rel) or ".")


def _resolve_source(source_rel: str, target: str) -> str | None:
    path_text = unquote(target.split("#", 1)[0].split("?", 1)[0])
    if not path_text:
        return source_rel
    source_parent = PurePosixPath(source_rel).parent
    parts: list[str] = []
    for part in (source_parent / path_text).parts:
        if part in {"", "."}:
            continue
        if part == "..":
            if not parts:
                return None
            parts.pop()
        else:
            parts.append(part)
    return "/".join(parts)


def _copy_asset(source_rel: str, source_path: Path, out_dir: Path) -> str:
    relative = "assets/source/" + source_rel
    dest = out_dir / relative
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source_path, dest)
    return relative


def _copy_directory_index(source_rel: str, source_path: Path, out_dir: Path) -> str:
    """Turn a repository-relative directory link into a small offline file index."""
    cache_key = (str(out_dir.resolve()), source_rel)
    cached = _DIRECTORY_INDEX_CACHE.get(cache_key)
    if cached:
        return cached
    output_rel = "assets/tree/" + source_rel.strip("/") + "/index.html"
    output_path = out_dir / output_rel
    output_path.parent.mkdir(parents=True, exist_ok=True)
    allowed = {".md", ".py", ".toml", ".yaml", ".yml", ".json", ".txt", ".cs", ".xml"}
    links: list[str] = []
    for current, directories, filenames in os.walk(source_path):
        directories[:] = sorted(name for name in directories
                                if name not in {".git", "__pycache__", ".cache", "node_modules", "dist", "build"})
        for filename in sorted(filenames):
            path = Path(current) / filename
            if path.suffix.casefold() not in allowed:
                continue
            resolved = path.resolve()
            if ROOT.resolve() not in resolved.parents or resolved.stat().st_size > 2 * 1024 * 1024:
                continue
            relative = path.relative_to(ROOT).as_posix()
            asset_rel = _copy_asset(relative, resolved, out_dir)
            href = _relative_href(output_rel, asset_rel)
            label = html.escape(path.relative_to(source_path).as_posix())
            links.append(f'<li><a href="{html.escape(href, quote=True)}">{label}</a></li>')
    body = "".join(links) or "<li>В каталоге нет подходящих файлов.</li>"
    output_path.write_text(
        '<!doctype html><html lang="ru"><meta charset="utf-8"><title>Файлы проекта</title>'
        '<style>body{font:16px/1.5 Segoe UI,Arial,sans-serif;max-width:900px;margin:2rem auto;padding:0 1rem}'
        'a{color:#1769aa}li{margin:.35rem 0}</style><h1>Файлы проекта</h1><ul>' + body + '</ul></html>',
        encoding="utf-8",
    )
    _DIRECTORY_INDEX_CACHE[cache_key] = output_rel
    return output_rel


def _render_mermaid(text: str, output_rel: str, out_dir: Path, mmdc: str | None) -> str:
    matches = list(MERMAID_RE.finditer(text))
    if not matches:
        return text
    if not mmdc:
        raise RuntimeError("В документации есть Mermaid-схемы; установите mermaid-cli (mmdc) на машине сборки.")
    for match in reversed(matches):
        source = match.group(1).strip()
        digest = hashlib.sha256(source.encode("utf-8")).hexdigest()[:20]
        asset_rel = f"assets/mermaid/{digest}.svg"
        target = out_dir / asset_rel
        target.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="smartrain-mermaid-") as temp_dir:
            source_file = Path(temp_dir) / "diagram.mmd"
            source_file.write_text(source, encoding="utf-8")
            mmdc_path = Path(mmdc)
            command = [mmdc, "-i", str(source_file), "-o", str(target), "-b", "transparent"]
            if mmdc_path.suffix.casefold() in {".cmd", ".bat"}:
                node = shutil.which("node")
                cli = mmdc_path.parent.parent / "@mermaid-js" / "mermaid-cli" / "src" / "cli.js"
                if not node or not cli.is_file():
                    raise RuntimeError("Не найден Node.js или mermaid-cli/src/cli.js для построения схем.")
                command = [node, str(cli), "-i", str(source_file), "-o", str(target), "-b", "transparent"]
            completed = subprocess.run(command,
                                       capture_output=True, text=True)
            if completed.returncode != 0:
                raise RuntimeError(f"Mermaid-схема не собралась ({output_rel}): {completed.stderr.strip()}")
        image_href = _relative_href(output_rel, asset_rel)
        text = text[:match.start()] + f"![Схема]({image_href})" + text[match.end():]
    return text


def rewrite_links(text: str, source_rel: str, output_rel: str, mapping: dict[str, str], out_dir: Path) -> str:
    def replace(match: re.Match[str]) -> str:
        label, target, title = match.group(1), match.group(2), match.group(3) or ""
        if re.match(r"^[a-zA-Z][a-zA-Z0-9+.-]*:", target) or target.startswith("//"):
            return match.group(0)
        image = label.startswith("!")
        source_target = _resolve_source(source_rel, target)
        # A few Russian docs retained a link to ../README.md relative to
        # docs/ru when the README moved to the repository root.
        if source_target == "docs/README.md":
            source_target = "README.md"
        anchor = "#" + target.split("#", 1)[1] if "#" in target else ""
        if image:
            candidate = (ROOT / source_target) if source_target else None
            if candidate is None or not candidate.is_file():
                shared = COURSE_IMAGE_ROOT / PurePosixPath(target.split("#", 1)[0]).name
                if shared.is_file():
                    source_target = shared.relative_to(ROOT).as_posix()
                    candidate = shared
            if candidate is None or not candidate.is_file() or candidate.suffix.lower() not in MEDIA_SUFFIXES:
                raise FileNotFoundError(f"missing documentation image in {source_rel}: {target}")
            asset_rel = _copy_asset(source_target, candidate, out_dir)
            href = _relative_href(output_rel, asset_rel)
            return f"{label}({href}{title})"
        if source_target in mapping:
            href = _relative_href(output_rel, mapping[source_target]) + anchor
            return f"{label}({href}{title})"
        candidate = (ROOT / source_target).resolve() if source_target else None
        if candidate is not None and candidate.is_file() and ROOT.resolve() in candidate.parents:
            asset_rel = _copy_asset(source_target, candidate, out_dir)
            href = _relative_href(output_rel, asset_rel) + anchor
            return f"{label}({href}{title})"
        if candidate is not None and candidate.is_dir() and ROOT.resolve() in candidate.parents:
            index_rel = _copy_directory_index(source_target, candidate, out_dir)
            href = _relative_href(output_rel, index_rel) + anchor
            return f"{label}({href}{title})"
        raise FileNotFoundError(f"broken local documentation link in {source_rel}: {target}")

    return LINK_RE.sub(replace, text)


def _nav(page_rel: str, mapping: dict[str, str]) -> str:
    root = _relative_href(page_rel, "index.html")
    learn = mapping.get("docs/ru/learn/first-run.md", "guide/learn/first-run.html")
    return (f'<a href="{root}">Главная</a>'
            f'<a href="{_relative_href(page_rel, "pdf/SmarTrain-User-Guide-ru.pdf")}">Руководство PDF</a>'
            f'<a href="{_relative_href(page_rel, "pdf/SmarTrain-Learn-ru.pdf")}">Курс PDF</a>'
            f'<a href="{_relative_href(page_rel, learn)}">Первый запуск Learn</a>')


def _course_glossary() -> dict:
    path = COURSE_ROOT / "glossary.toml"
    return parse_glossary(path.read_text(encoding="utf-8")) if path.is_file() else {}


def _markdown_html(source_text: str) -> str:
    return markdown.markdown(source_text, extensions=["tables", "fenced_code", "toc", "sane_lists", "md_in_html"],
                             extension_configs={"toc": {"slugify": slugify}})


def slugify(value: str, separator: str = "-") -> str:
    value = value.strip().lower()
    value = re.sub(r"[^\w\- ]", "", value)
    return value.replace(" ", separator)


def _render_page(source_rel: str, output_rel: str, mapping: dict[str, str], out_dir: Path,
                 mmdc: str | None) -> tuple[str, str, str]:
    source_text = (ROOT / source_rel).read_text(encoding="utf-8")
    if source_rel.startswith("smartrain/courses/"):
        source_text += "\n\n" + _offline_quiz_markdown(source_rel)
        source_text = to_standard_markdown(source_text, _course_glossary())
    source_text = rewrite_links(source_text, source_rel, output_rel, mapping, out_dir)
    source_text = _render_mermaid(source_text, output_rel, out_dir, mmdc)
    body = _markdown_html(source_text)
    heading = re.search(r"(?m)^#\s+(.+?)\s*$", source_text)
    title = heading.group(1).strip() if heading else "SmarTrain"
    depth = len(PurePosixPath(output_rel).parent.parts)
    script = "../" * depth + "search-index.js"
    search_js = ("const q=document.getElementById('search');const box=document.getElementById('search-results');"
                 "q.addEventListener('input',()=>{const v=q.value.trim().toLowerCase();box.replaceChildren();if(v.length<2)return;"
                 "for(const x of (window.SMARTRAIN_SEARCH||[]).filter(x=>x.text.toLowerCase().includes(v)).slice(0,8)){"
                 "const a=document.createElement('a');a.href='" + "../" * depth + "'+x.href;a.textContent=x.title;box.append(a)}});")
    page = PAGE.format(title=html.escape(title), css=CSS, nav=_nav(output_rel, mapping), body=body,
                       search_script=script, search_js=search_js)
    dest = out_dir / output_rel
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(page, encoding="utf-8")
    return title, body, _plain_html(body)


def _build_search(out_dir: Path, entries: list[dict]) -> None:
    (out_dir / "search-index.js").write_text(
        "window.SMARTRAIN_SEARCH=" + json.dumps(entries, ensure_ascii=False, separators=(",", ":")) + ";\n",
        encoding="utf-8")


def _book_chapter(title: str, body: str) -> str:
    # Markdown pages already carry their own H1. Adding a separate book-level
    # H1 duplicated every chapter title in the printed PDFs.
    heading = "" if re.search(r"<h1(?:\s|>)", body, re.IGNORECASE) else f"<h1>{html.escape(title)}</h1>"
    return f'<section class="chapter">{heading}{body}</section>'


def _expand_details_for_print(body: str) -> str:
    """Keep the interactive HTML collapsed while opening all details in PDF source."""
    return re.sub(r"<details(?![^>]*\bopen\b)([^>]*)>", r"<details\1 open>", body, flags=re.IGNORECASE)


def _print_body(body: str, output_rel: str, out_dir: Path,
                chapters: dict[str, tuple[str, set[str]]]) -> str:
    """Embed images but keep PDF navigation independent of the build directory."""
    chapter_id, _ = chapters[output_rel]
    body = re.sub(r'id="([^"]+)"', lambda m: f'id="{chapter_id}--{m[1]}"', body)

    def rewrite(match):
        attr, url = match.group(1), html.unescape(match.group(2))
        if re.match(r"^[a-zA-Z][a-zA-Z0-9+.-]*:", url) or url.startswith("//"):
            return match.group(0) if not url.startswith("file:") else ""
        path_text, _, fragment = url.partition("#")
        target = posixpath.normpath(posixpath.join(posixpath.dirname(output_rel), unquote(path_text))) if path_text else output_rel
        if attr == "src":
            path = (out_dir / target).resolve()
            if out_dir.resolve() not in path.parents or not path.is_file():
                raise FileNotFoundError(f"Missing print image: {url}")
            return f'src="{path.as_uri()}"'
        if target not in chapters:
            # This PDF is a standalone book. Other local pages remain in the HTML
            # guide; a file:// build path would be a broken PDF link after install.
            return f'data-html-reference="{html.escape(url, quote=True)}"'
        target_id, anchors = chapters[target]
        anchor = unquote(fragment)
        suffix = "--" + anchor if anchor in anchors else ""
        return f'href="#{target_id}{suffix}"'

    return re.sub(r'(src|href)="([^"]+)"', rewrite, body)


def _build_books(manifest: dict, pages: list[tuple[str, str, str, str, str]], out_dir: Path, *, skip_pdf: bool) -> None:
    books_dir = out_dir / "_print"
    books_dir.mkdir(parents=True, exist_ok=True)
    books = manifest["books"]
    collections = {
        "user_guide": manifest["user_guide_pages"],
        "learn": manifest["learn_pages"] + [source for source, *_ in pages if source.startswith("smartrain/courses/")],
    }
    for key, sources in collections.items():
        by_source = {source: (title, body, output_rel) for source, title, body, _plain, output_rel in pages}
        chapters = [by_source[source] for source in sources if source in by_source]
        if key == "learn" and not chapters:
            raise RuntimeError("Не найдено страниц учебного курса для PDF")
        title_key = "user_guide_title" if key == "user_guide" else "learn_title"
        pdf_key = "user_guide_pdf" if key == "user_guide" else "learn_pdf"
        cover = f'<section class="book-cover"><h1>{html.escape(books[title_key])}</h1><p>SmarTrain · {len(chapters)} разделов</p></section>'
        cover = cover.replace("</section>", "<p>Переходы к главам работают внутри книги. Дополнительные материалы доступны в локальном HTML-руководстве.</p></section>")
        parts = [cover]
        targets = {rel: ("chapter-" + hashlib.sha256(rel.encode()).hexdigest()[:12],
                         set(re.findall(r'id="([^"]+)"', body))) for _, body, rel in chapters}
        for chapter_title, body, output_rel in chapters:
            body_abs = _expand_details_for_print(_print_body(body, output_rel, out_dir, targets))
            chapter = _book_chapter(chapter_title, body_abs).replace('<section class="chapter">',
                f'<section class="chapter" id="{targets[output_rel][0]}">', 1)
            parts.append(chapter)
        print_html = books_dir / ("user-guide.html" if key == "user_guide" else "learn.html")
        print_html.write_text(f'<!doctype html><html lang="ru"><meta charset="utf-8"><style>{CSS}</style><body>' +
                              "".join(parts) + "</body></html>", encoding="utf-8")
        if skip_pdf:
            continue
        try:
            from playwright.sync_api import sync_playwright
        except ImportError as exc:
            raise RuntimeError("Для PDF установите Playwright в build-окружение (installer/build/requirements.txt)") from exc
        destination = out_dir / "pdf" / books[pdf_key]
        destination.parent.mkdir(parents=True, exist_ok=True)
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch(headless=True)
            page = browser.new_page()
            page.goto(print_html.resolve().as_uri(), wait_until="load")
            page.pdf(path=str(destination), format="A4", print_background=True, prefer_css_page_size=True,
                     display_header_footer=True,
                     header_template='<div style="font:8px Segoe UI,sans-serif;width:100%;text-align:center"></div>',
                     footer_template='<div style="font:8px Segoe UI,sans-serif;width:100%;text-align:center"><span class="pageNumber"></span></div>',
                     margin={"top": "17mm", "right": "16mm", "bottom": "18mm", "left": "16mm"})
            browser.close()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out_dir", type=Path)
    parser.add_argument("--skip-pdf", action="store_true", help="Build HTML only (developer preview)")
    parser.add_argument("--mermaid-cli", default=os.environ.get("MERMAID_CLI") or shutil.which("mmdc"))
    args = parser.parse_args(argv)
    manifest = load_docs_manifest()
    mapping, _ = build_source_map(manifest)
    shutil.rmtree(args.out_dir, ignore_errors=True)
    for key in [key for key in _DIRECTORY_INDEX_CACHE if key[0] == str(args.out_dir.resolve())]:
        _DIRECTORY_INDEX_CACHE.pop(key, None)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    search: list[dict] = []
    rendered: list[tuple[str, str, str, str, str]] = []
    for source_rel, output_rel in mapping.items():
        title, body, plain = _render_page(source_rel, output_rel, mapping, args.out_dir, args.mermaid_cli)
        rendered.append((source_rel, title, body, plain, output_rel))
        search.append({"title": title, "text": plain, "href": output_rel})
    _build_search(args.out_dir, search)
    _build_books(manifest, rendered, args.out_dir, skip_pdf=args.skip_pdf)
    _validate_output_links(args.out_dir, pdfs_built=not args.skip_pdf)
    pdf_report = {} if args.skip_pdf else _validate_books(manifest, rendered, args.out_dir)
    (args.out_dir / "BUILD-INFO.txt").write_text(
        f"SmarTrain offline docs\nPages: {len(rendered)}\nCourse units: {sum(s.startswith('smartrain/courses/') for s, *_ in rendered)}\n",
        encoding="utf-8")
    if pdf_report:
        (args.out_dir / "PDF-INFO.json").write_text(
            json.dumps(pdf_report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    say(f"Офлайн-документация: {len(rendered)} страниц, {sum(s.startswith('smartrain/courses/') for s, *_ in rendered)} уроков -> {args.out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
