from __future__ import annotations

import re
import sys
import zipfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
BUILD = ROOT / "installer" / "build"
sys.path.insert(0, str(BUILD))

import common  # noqa: E402
import make_docs  # noqa: E402
import make_notices  # noqa: E402
import make_payload  # noqa: E402
import version  # noqa: E402

import build as installer_build  # noqa: E402


def test_installer_version_matches_smartrain_package_metadata() -> None:
    assert version.version_string(ROOT) == "0.0.8"
    assert version.numeric("1.2.3rc1") == "1.2.3.0"


def test_generated_csharp_version_contains_version_and_dirty_build(tmp_path: Path) -> None:
    target = tmp_path / "Version.g.cs"
    version.write_cs(target, "1.2.3", "g0123456789ab-dirty")
    text = target.read_text(encoding="utf-8")
    assert "AssemblyVersion(\"1.2.3.0\")" in text
    assert 'namespace SmarTrain.Setup' in text
    assert 'public const string BuildId = "g0123456789ab-dirty";' in text


@pytest.mark.parametrize("bad", ["", "..\\payload", "/absolute/path", r"C:\Windows\file", "folder/../secret"])
def test_manifest_paths_reject_absolute_and_traversal_values(bad: str) -> None:
    with pytest.raises(ValueError):
        common.safe_relative(bad)


def test_manifest_path_normalizes_windows_separators() -> None:
    assert common.safe_relative(r"wheels\torch-2.8.whl") == Path("wheels") / "torch-2.8.whl"


def test_wheel_verification_requires_course_and_learn_ui_resources(tmp_path: Path) -> None:
    wheel = tmp_path / "smartrain-test.whl"
    with zipfile.ZipFile(wheel, "w") as archive:
        for resource in installer_build._WHEEL_RESOURCES:
            archive.writestr(resource, "")
    installer_build.verify_wheel(wheel)

    incomplete = tmp_path / "smartrain-incomplete.whl"
    with zipfile.ZipFile(incomplete, "w") as archive:
        for resource in installer_build._WHEEL_RESOURCES - {"smartrain/learn_ui/index.html"}:
            archive.writestr(resource, "")
    with pytest.raises(SystemExit):
        installer_build.verify_wheel(incomplete)


def test_offline_docs_include_english_legacy_and_all_course_pages() -> None:
    mapping, units = make_docs.build_source_map(make_docs.load_docs_manifest())
    assert mapping["README.md"] == "overview.html"
    assert mapping["docs/index.md"] == "en/index.html"
    assert mapping["docs/ru/index.md"] == "index.html"
    assert len([source for source in mapping if source.startswith("smartrain/courses/")]) == 17
    assert len(units) == 17


def test_printed_book_chapter_does_not_duplicate_markdown_h1() -> None:
    chapter = make_docs._book_chapter("Нейросети и техническое зрение",
                                      '<h1 id="neuro">Нейросети и техническое зрение</h1><p>Теория</p>')
    assert len(re.findall(r"<h1(?:\s|>)", chapter, re.IGNORECASE)) == 1
    assert chapter.startswith('<section class="chapter"><h1 id="neuro">')


def test_printed_book_adds_heading_when_markdown_page_has_none() -> None:
    chapter = make_docs._book_chapter("Раздел", "<p>Текст</p>")
    assert len(re.findall(r"<h1(?:\s|>)", chapter, re.IGNORECASE)) == 1
    assert "<h1>Раздел</h1>" in chapter


def test_pdf_section_validation_ignores_inline_markdown_delimiters() -> None:
    assert make_docs._normalize_book_text(
        "Данные и версия: `training_metadata.json`"
    ) == "Данные и версия: training_metadata.json"


def test_russian_index_english_link_is_mapped(tmp_path: Path) -> None:
    mapping, _ = make_docs.build_source_map(make_docs.load_docs_manifest())
    text = "[documentation in English](../index.md)"
    rewritten = make_docs.rewrite_links(text, "docs/ru/index.md", "index.html", mapping, tmp_path)
    assert "en/index.html" in rewritten


def test_full_payload_parts_are_bounded_and_reassemble_by_hash(tmp_path: Path) -> None:
    source = tmp_path / "large-artifact.bin"
    content = bytes(range(251)) * 17
    source.write_bytes(content)
    parts = make_payload._split_file(source, tmp_path / "bundle", "artifact", 128)
    assert len(parts) == 34
    assert max(part["size"] for part in parts) <= 128
    recovered = b"".join((tmp_path / "bundle" / "parts" / part["file"]).read_bytes() for part in parts)
    assert recovered == content
    assert sum(part["size"] for part in parts) == len(content)


def test_peak_space_estimate_accounts_for_cache_and_staging_wheelhouse() -> None:
    source = (BUILD / "make_payload.py").read_text(encoding="utf-8")
    assert '"peak_temporary_bytes_estimate": 2 * download_bytes + installed_bytes' in source


def test_payload_records_longest_extracted_wheel_path(tmp_path: Path) -> None:
    wheel = tmp_path / "sample.whl"
    longest = "pkg/" + "/".join(["deep"] * 8) + "/" + "x" * 80 + ".py"
    with zipfile.ZipFile(wheel, "w") as archive:
        archive.writestr("pkg/__init__.py", "")
        archive.writestr(longest, "")

    assert make_payload._max_wheel_member_path([wheel]) == len(longest.replace("/", "\\"))


def test_notice_builder_packages_project_and_wheel_licenses(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    wheelhouse = tmp_path / "wheelhouse" / "cpu"
    wheelhouse.mkdir(parents=True)
    license_path = "sample-1.0.dist-info/licenses/LICENSE"
    with zipfile.ZipFile(wheelhouse / "sample-1.0-py3-none-any.whl", "w") as archive:
        archive.writestr(license_path, "Sample permissive license\n")
    (tmp_path / "THIRD_PARTY_NOTICES.md").write_text("Project notice\n", encoding="utf-8")
    (tmp_path / "AGPL-3.0-Ultralytics.txt").write_text("AGPL text\n", encoding="utf-8")
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "index.html").write_text("<html><nav></nav></html>", encoding="utf-8")
    monkeypatch.setattr(make_notices, "WHEELHOUSE", tmp_path / "wheelhouse")
    monkeypatch.setattr(make_notices, "NOTICE_SOURCE", tmp_path / "THIRD_PARTY_NOTICES.md")
    monkeypatch.setattr(make_notices, "ULTRALYTICS_LICENSE", tmp_path / "AGPL-3.0-Ultralytics.txt")

    result = make_notices.build_notices(docs, profiles=("cpu",))

    assert result["license_files"] == 1
    assert (docs / "notices" / "THIRD_PARTY_NOTICES.md").read_text(encoding="utf-8") == "Project notice\n"
    assert (docs / "notices" / "AGPL-3.0-Ultralytics.txt").is_file()
    assert "sample-1.0-py3-none-any.whl" in (docs / "notices" / "index.html").read_text(encoding="utf-8")
    assert "notices/index.html" in (docs / "index.html").read_text(encoding="utf-8")


def test_build_dry_run_works_without_stale_package_check(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(installer_build, "load_manifest", lambda: {"release": {}})
    monkeypatch.setattr(installer_build, "artifacts", lambda manifest: [])
    monkeypatch.setattr(installer_build.lock_profiles, "verify_wheelhouse", lambda profile: [])

    assert installer_build.main(["--dry-run"]) == 0
