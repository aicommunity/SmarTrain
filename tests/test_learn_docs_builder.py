from __future__ import annotations

import sys
from pathlib import Path, PurePosixPath

BUILD_DIR = Path(__file__).resolve().parents[1] / "installer" / "build"
sys.path.insert(0, str(BUILD_DIR))
import make_docs  # noqa: E402


def test_offline_intro_quizzes_include_all_questions_and_visuals_without_keys() -> None:
    assert "details:not([open]) > :not(summary)" in make_docs.CSS
    assert ".quiz-question { break-inside:avoid; }" in make_docs.CSS
    units = {unit["id"]: unit for unit in make_docs.load_course_units()}
    for ident in ("ml_01_neural_networks", "ml_01b_training", "ml_02_vision_tasks", "yolo_01_overview"):
        unit = units[ident]
        source = (PurePosixPath("smartrain/courses") / unit["source"]).as_posix()
        check = make_docs.load_course_checks()[unit["task"]]
        rendered = make_docs._offline_quiz_markdown(source)

        assert rendered.count("- [ ] ") == 6 * 4
        assert rendered.count('<div class="quiz-question" markdown="1">') == 6
        assert rendered.count("### ") == 6 + len({q.get("stimulus_id") for q in check["questions"] if q.get("stimulus_id")})
        assert "correct =" not in rendered
        assert "explanation =" not in rendered
        assert "why =" not in rendered
        assert "Правильный ответ" not in rendered
        assert all(option["text"] in rendered for question in check["questions"] for option in question["options"])


def test_offline_print_version_includes_practical_self_checks_without_answers() -> None:
    unit = next(unit for unit in make_docs.load_course_units() if unit["id"] == "st_02_scan")
    source = (PurePosixPath("smartrain/courses") / unit["source"]).as_posix()
    rendered = make_docs._offline_quiz_markdown(source)
    assert rendered.count("- [ ] ") == 4 * 4
    assert "ключей правильных ответов" in rendered
    assert "source_ref" in rendered
    assert "correct =" not in rendered


def test_print_source_opens_deep_dive_blocks_without_changing_interactive_pages() -> None:
    body = '<details><summary>Глубже</summary><p>Пояснение</p></details><details open><summary>Уже открыто</summary></details>'
    expanded = make_docs._expand_details_for_print(body)
    assert expanded.count("<details") == 2
    assert expanded.count(" open>") == 2
    assert "<p>Пояснение</p>" in expanded


def test_mermaid_output_survives_link_rewriting_and_missing_images_fail(tmp_path, monkeypatch):
    from types import SimpleNamespace

    import pytest

    monkeypatch.setattr(make_docs, "ROOT", tmp_path)
    source = tmp_path / "guide.md"
    source.write_text("# Guide\n\n```mermaid\ngraph LR\n A --> B\n```\n", encoding="utf-8")
    out = tmp_path / "out"

    def render(argv, **kwargs):
        target = Path(argv[argv.index("-o") + 1])
        target.write_text('<svg xmlns="http://www.w3.org/2000/svg"><text>diagram</text></svg>')
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(make_docs.subprocess, "run", render)
    _, body, _ = make_docs._render_page("guide.md", "guide/index.html", {}, out, "mmdc")
    assert '<img alt="Схема" src="../assets/mermaid/' in body
    assert list((out / "assets/mermaid").glob("*.svg"))
    source.write_text("# Guide\n\n![missing](missing.png)", encoding="utf-8")
    with pytest.raises(FileNotFoundError, match="missing documentation image"):
        make_docs._render_page("guide.md", "guide/index.html", {}, out, "mmdc")


def test_print_links_use_internal_destinations_and_never_build_paths(tmp_path):
    body = '<h1 id="top">Guide</h1><a href="second.html#metric">Next</a><a href="#top">Top</a><a href="extra.html">Extra</a><img src="plot.svg">'
    (tmp_path / "plot.svg").write_text("<svg/>")
    chapters = {"index.html": ("first", {"top"}), "second.html": ("second", {"metric"})}
    rendered = make_docs._print_body(body, "index.html", tmp_path, chapters)
    assert 'id="first--top"' in rendered
    assert 'href="#second--metric"' in rendered
    assert 'href="#first--top"' in rendered
    assert 'data-html-reference="extra.html"' in rendered
    assert 'href="file:' not in rendered
    assert 'src="file:' in rendered
