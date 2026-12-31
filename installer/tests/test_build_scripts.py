from __future__ import annotations

import importlib
import json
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

# Resolve the installer script from BUILD whether or not a wheel build has
# created a top-level build/ directory in this checkout.
installer_build = importlib.import_module("build")


def test_installer_version_matches_smartrain_package_metadata() -> None:
    assert version.version_string(ROOT) == common.tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]["version"]
    assert version.numeric("1.2.3rc1") == "1.2.3.0"


@pytest.mark.parametrize("profile", ["cpu", "cuda"])
def test_installer_profiles_leave_clearml_optional(profile: str) -> None:
    source = (ROOT / "installer" / "locks" / f"win-x64-cp313-{profile}.in").read_text(encoding="utf-8")
    lock = (ROOT / "installer" / "locks" / f"win-x64-cp313-{profile}.lock").read_text(encoding="utf-8")

    assert not any(line.strip().casefold().startswith("clearml") for line in source.splitlines())
    assert not any(line.strip().casefold().startswith("clearml==") for line in lock.splitlines())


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
    assert len([source for source in mapping if source.startswith("smartrain/courses/")]) == 24
    assert len(units) == 24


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


def test_lite_embedded_bundle_includes_prerequisite_even_with_upstream_url(tmp_path: Path) -> None:
    embedded = tmp_path / "embedded.bin"
    embedded.write_bytes(b"embedded fallback")
    downloadable = tmp_path / "download.whl"
    downloadable.write_bytes(b"download from upstream")
    redist = tmp_path / "vc_redist.x64.exe"
    redist.write_bytes(b"pinned prerequisite")
    artifacts = {
        "redist-id": {
            "id": "redist-id", "file": redist.name, "kind": "prerequisite",
            "sources": ["https://example.test/vc_redist.x64.exe"], "source_path": redist,
        },
        "embedded-id": {
            "id": "embedded-id", "file": "docs.zip", "sources": [], "source_path": embedded,
        },
        "download-id": {
            "id": "download-id", "file": "sample.whl", "sources": ["https://example.test/sample.whl"],
            "source_path": downloadable,
        },
    }

    bundle, entries = make_payload._zip_lite_embedded(artifacts, tmp_path / "lite-payload.zip")

    assert bundle is not None
    assert entries == {"embedded-id": "embedded-id/docs.zip", "redist-id": "redist-id/vc_redist.x64.exe"}
    with zipfile.ZipFile(bundle) as archive:
        assert archive.namelist() == ["embedded-id/docs.zip", "redist-id/vc_redist.x64.exe"]
        assert archive.read("redist-id/vc_redist.x64.exe") == b"pinned prerequisite"
        assert archive.read("embedded-id/docs.zip") == b"embedded fallback"


def test_lite_only_payload_skips_full_parts_and_has_no_unavailable_artifact(monkeypatch: pytest.MonkeyPatch,
                                                                            tmp_path: Path) -> None:
    installer = tmp_path / "installer"
    build_dir = installer / "build"
    build_dir.mkdir(parents=True)
    (build_dir / "runtime_validation.py").write_text("# validation\n", encoding="utf-8")
    locks = installer / "locks"
    locks.mkdir()
    for profile in ("cpu", "cuda"):
        (locks / f"win-x64-cp313-{profile}.lock").write_text("lock\n", encoding="utf-8")

    cache = tmp_path / "cache"
    (cache / "artifacts").mkdir(parents=True)
    common_items = []
    for key, file, kind in (("python", "python.tar.gz", "python"),
                            ("model", "yolo11n.pt", "model"),
                            ("vcredist", "vc_redist.exe", "prerequisite")):
        source = cache / "artifacts" / file
        source.write_bytes((key + " data").encode("ascii"))
        common_items.append({"id": key, "file": file, "kind": kind, "size": source.stat().st_size,
                             "sha256": make_payload.sha256(source), "url": f"https://example.test/{file}"})

    wheelhouse = cache / "wheelhouse"
    for profile in ("cpu", "cuda"):
        folder = wheelhouse / profile
        folder.mkdir(parents=True)
        wheel = folder / f"dependency-{profile}-1.0-py3-none-any.whl"
        with zipfile.ZipFile(wheel, "w") as archive:
            archive.writestr("dependency.py", "VALUE = 1\n")
        (folder / "wheel-urls.json").write_text(
            json.dumps({wheel.name: f"https://example.test/{wheel.name}"}), encoding="utf-8")

    project_wheel = tmp_path / "smartrain.whl"
    project_wheel.write_bytes(b"local project wheel")
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "index.html").write_text("<h1>Docs</h1>", encoding="utf-8")
    monkeypatch.setattr(make_payload, "INSTALLER", installer)
    monkeypatch.setattr(make_payload, "LOCKS", locks)
    monkeypatch.setattr(make_payload, "CACHE", cache)
    monkeypatch.setattr(make_payload, "WHEELHOUSE", wheelhouse)
    monkeypatch.setattr(make_payload, "common_artifacts", lambda _manifest: common_items)
    monkeypatch.setattr(make_payload, "_expanded_size", lambda path: Path(path).stat().st_size)
    monkeypatch.setattr(make_payload, "load_manifest", lambda: {
        "release": {"page": "https://example.test/releases", "mirror_base": "https://example.test/releases/0.0.8",
                    "part_limit_bytes": 128},
        "product": {"architecture": "win-x64", "python_version": "3.13.18", "python_abi": "cp313"},
        "model_yolo11n": {"name": "yolo11n.pt", "version": "test"},
    })

    def unexpected_full_split(*_args, **_kwargs):
        raise AssertionError("Lite-only payload generation must not create Full sidecar parts")

    monkeypatch.setattr(make_payload, "_split_file", unexpected_full_split)
    result = make_payload.build_payloads("0.0.8", project_wheel, docs, tmp_path / "out", include_full=False)

    lite_path = tmp_path / "out" / "payload-lite.json"
    lite = json.loads(lite_path.read_text(encoding="utf-8"))
    assert not (tmp_path / "out" / "payload-full.json").exists()
    assert result["parts"] == []
    assert all(not artifact["mirror_parts"] for artifact in lite["artifacts"])
    assert all(artifact["sources"] or artifact.get("embedded_bundle") for artifact in lite["artifacts"])
    assert (tmp_path / "out" / "sizes.json").exists()
    assert json.loads((tmp_path / "out" / "sizes.json").read_text(encoding="utf-8"))["full_payload_built"] is False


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

    assert installer_build.main(["--dry-run", "--lite-only"]) == 0


def test_source_stamp_detects_untracked_and_dirty_changes(tmp_path, monkeypatch):
    import subprocess

    def git(*args):
        subprocess.run(["git", *args], cwd=tmp_path, check=True, capture_output=True)

    git("init", "-q")
    source = tmp_path / "source.py"
    source.write_text("first")
    git("add", ".")
    git("-c", "user.name=Installer Test", "-c", "user.email=test@example.invalid", "commit", "-qm", "fixture")
    monkeypatch.setattr(installer_build, "ROOT", tmp_path)
    original = installer_build.source_stamp()
    source.write_text("second")
    changed = installer_build.source_stamp()
    assert changed != original
    (tmp_path / "new.py").write_text("new source")
    assert installer_build.source_stamp() != changed


def test_release_wheel_rejects_wrong_version_and_bad_record(tmp_path, monkeypatch):
    wheel = tmp_path / "smartrain-1.0-py3-none-any.whl"
    monkeypatch.setattr(installer_build, "_WHEEL_RESOURCES", set())
    with zipfile.ZipFile(wheel, "w") as archive:
        archive.writestr("smartrain-1.0.dist-info/METADATA", "Name: smartrain\nVersion: 1.0\n")
        archive.writestr("smartrain-1.0.dist-info/RECORD",
                         "smartrain-1.0.dist-info/METADATA,sha256=bad,4\nsmartrain-1.0.dist-info/RECORD,,\n")
    for requested in ("1.1", "1.0"):
        with pytest.raises(SystemExit):
            installer_build.release_wheel(wheel, requested)


def test_packaged_third_party_notices_matches_root() -> None:
    root_text = (ROOT / "THIRD_PARTY_NOTICES.md").read_text(encoding="utf-8").replace("\r\n", "\n")
    pkg_text = (ROOT / "smartrain" / "THIRD_PARTY_NOTICES.md").read_text(encoding="utf-8").replace("\r\n", "\n")
    assert pkg_text == root_text
    assert "NPU-BOLT" in pkg_text and "AGPL-3.0" in pkg_text
