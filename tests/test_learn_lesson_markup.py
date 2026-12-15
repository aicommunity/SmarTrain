from __future__ import annotations

import pytest

from smartrain.services.learn import catalog
from smartrain.services.learn.checking import _evaluate_quiz, _evaluate_static
from smartrain.services.learn.lesson_markup import (
    glossary_refs,
    image_refs,
    parse_glossary,
    prose_length,
    to_standard_markdown,
)

GLOSSARY = {"loss": {"term": "Функция потерь", "definition": "Число \"ошибки\" <модели>"}}


def test_glossary_markup_becomes_abbr_with_escaped_definition() -> None:
    out = to_standard_markdown("Считаем [[loss|потери]] и [[loss]].", GLOSSARY)
    assert '<abbr title="Число &quot;ошибки&quot; &lt;модели&gt;">потери</abbr>' in out
    assert ">Функция потерь</abbr>" in out


def test_unknown_glossary_term_degrades_to_plain_text() -> None:
    assert to_standard_markdown("[[nope|слово]]", {}) == "слово"


def test_callout_becomes_blockquote_with_label_and_separate_title() -> None:
    out = to_standard_markdown("> [!TIP] Проверьте пути\n> Текст про [[loss]].\n", GLOSSARY)
    lines = out.splitlines()
    assert lines[0] == "> **Совет.** Проверьте пути"
    assert lines[1] == ">"
    assert "<abbr" in lines[2]


def test_details_block_becomes_html_details_for_md_in_html() -> None:
    out = to_standard_markdown("::: details Глубже\nТекст\n:::\n")
    assert '<details markdown="1"><summary>Глубже</summary>' in out
    assert out.rstrip().endswith("</details>")


def test_code_fences_are_left_untouched() -> None:
    source = "```python\nx = '[[loss]]'\n> [!TIP] not a callout\n```\n"
    assert to_standard_markdown(source, GLOSSARY) == source
    assert glossary_refs(source) == []


def test_refs_images_and_prose_length_ignore_code() -> None:
    source = "# T\n\nТекст [[loss]].\n\n![Схема](illustrations/a.svg)\n\n```\n" + "x" * 500 + "\n```\n"
    assert glossary_refs(source) == ["loss"]
    assert image_refs(source) == [("Схема", "illustrations/a.svg")]
    assert prose_length(source) < 40


@pytest.mark.parametrize("text", [
    '[[terms]]\nid = "Bad Id"\nterm = "x"\ndefinition = "y"\n',
    '[[terms]]\nid = "a"\nterm = ""\ndefinition = "y"\n',
    '[[terms]]\nid = "a"\nterm = "x"\ndefinition = "y"\n[[terms]]\nid = "a"\nterm = "x"\ndefinition = "y"\n',
])
def test_parse_glossary_rejects_invalid_entries(text: str) -> None:
    with pytest.raises(ValueError):
        parse_glossary(text)


def test_course_glossary_and_catalog_are_valid() -> None:
    catalog.clear_catalog_cache()
    assert catalog.load_glossary()
    assert catalog.validate_catalog_integrity() == []


def test_lesson_problems_report_unknown_terms_alt_text_and_missing_sections() -> None:
    unit = {"id": "demo", "category": "foundations"}
    lesson = "# Demo\n\n## Зачем это нужно\n\n[[missing_term]]\n\n![](illustrations/neural_network_flow.svg)\n"
    problems = catalog._lesson_problems(unit, lesson, {}, {}, {})
    assert any("unknown glossary term [[missing_term]]" in item for item in problems)
    assert any("needs alt text" in item for item in problems)
    assert any("missing section Практика" in item for item in problems)
    assert any("missing section Подсказки" in item for item in problems)


def test_quality_gates_require_volume_illustrations_and_quiz_options(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(catalog, "QUALITY_GATES_ENABLED", True)
    unit = {"id": "demo", "category": "foundations", "task": "q", "hints": ["h"]}
    lesson = ("# Demo\n\n## Зачем это нужно\n\nКоротко.\n\n## Практика\n\n## Ожидаемый результат\n\n"
              "## Типичные ошибки\n\n![Схема](illustrations/neural_network_flow.svg)\n")
    checks = {"q": {"kind": "quiz", "questions": [{"id": "a", "options": [{"id": "x"}, {"id": "y"}]}]}}
    problems = catalog._lesson_problems(unit, lesson, {}, checks, {})
    assert any("lesson prose is" in item for item in problems)
    assert any("distinct illustrations" in item for item in problems)
    assert any("needs at least 3 options" in item for item in problems)


def test_new_static_check_kinds(tmp_path) -> None:
    (tmp_path / "data.yaml").write_text("path: .\nnames:\n  0: helmet\n  1: vest\n", encoding="utf-8")
    (tmp_path / "label.txt").write_text("0 0.5 0.5 0.2 0.3\n", encoding="utf-8")
    (tmp_path / "runs" / "a").mkdir(parents=True)
    (tmp_path / "runs" / "b").mkdir(parents=True)
    report = {"stdout": "IOU=0.42\nBOXES conf=0.25 count=3\n"}
    ok, _ = _evaluate_static({"kind": "yaml_path_equals", "path": "data.yaml", "yaml_path": "names.1",
                              "expected": "vest"}, tmp_path, report)
    assert ok
    ok, _ = _evaluate_static({"kind": "text_file_matches", "path": "label.txt",
                              "pattern": r"^0 0\.5 0\.5 0\.2 0\.3$"}, tmp_path, report)
    assert ok
    ok, _ = _evaluate_static({"kind": "files_count_gte", "pattern": "runs/*", "minimum": 2}, tmp_path, report)
    assert ok
    ok, detail = _evaluate_static({"kind": "stdout_number_between", "prefix": "IOU=", "minimum": 0.4,
                                   "maximum": 0.45}, tmp_path, report)
    assert ok, detail
    ok, _ = _evaluate_static({"kind": "stdout_number_between", "prefix": "IOU=", "minimum": 0.5}, tmp_path, report)
    assert not ok
    ok, _ = _evaluate_static({"kind": "stdout_matches", "pattern": r"count=\d+"}, tmp_path, report)
    assert ok


def test_quiz_diagnostics_include_reason_for_selected_option() -> None:
    check = {"questions": [{"id": "q", "prompt": "?", "correct": "a", "explanation": "Потому что.",
                            "options": [{"id": "a", "text": "A"}, {"id": "b", "text": "B", "why": "B путает этапы."}]}]}
    ok, diagnostics = _evaluate_quiz(check, {"q": "b"})
    assert not ok
    assert "selected_why" not in diagnostics[0] and diagnostics[0]["hint"]
