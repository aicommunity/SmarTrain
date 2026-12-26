"""Build checked Full/Lite manifests and <=512 MiB sidecar parts."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import tarfile
import zipfile
from pathlib import Path

import version as version_mod
from common import CACHE, INSTALLER, fail, load_manifest, safe_relative, say, sha256
from common import artifacts as common_artifacts

LOCKS = INSTALLER / "locks"
WHEELHOUSE = CACHE / "wheelhouse"
DEFAULT_PART_LIMIT = 512 * 1024 * 1024
MAX_LITE_EMBEDDED_BYTES = 64 * 1024 * 1024


def _file_info(path: Path) -> tuple[int, str]:
    return path.stat().st_size, sha256(path)


def _expanded_size(path: Path) -> int:
    suffixes = "".join(path.suffixes).casefold()
    if suffixes.endswith(".whl") or suffixes.endswith(".zip"):
        with zipfile.ZipFile(path) as archive:
            return sum(item.file_size for item in archive.infolist() if not item.is_dir())
    if suffixes.endswith(".tar.gz") or suffixes.endswith(".tgz"):
        with tarfile.open(path, "r:gz") as archive:
            return sum(item.size for item in archive.getmembers() if item.isfile())
    return path.stat().st_size


def _max_wheel_member_path(wheels: list[Path]) -> int:
    """Return the longest extracted path in a profile wheelhouse.

    The value is used by Setup to catch Windows MAX_PATH failures before pip
    starts writing deeply nested package files (notably PyTorch and ONNX).
    """
    longest = 0
    for wheel in wheels:
        with zipfile.ZipFile(wheel) as archive:
            for item in archive.infolist():
                if not item.is_dir():
                    longest = max(longest, len(item.filename.replace("/", "\\")))
    return longest


def _zip_tree(source: Path, destination: Path) -> Path:
    destination.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(destination, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        for path in sorted(source.rglob("*")):
            if not path.is_file() or "__pycache__" in path.parts or path.suffix in {".pyc", ".pyo"}:
                continue
            if "_print" in path.relative_to(source).parts:
                continue
            relative = path.relative_to(source).as_posix()
            safe_relative(relative)
            archive.write(path, relative)
    return destination


def _zip_runtime_tools(destination: Path) -> Path:
    destination.parent.mkdir(parents=True, exist_ok=True)
    files = [INSTALLER / "build" / "runtime_validation.py"]
    files.extend(LOCKS / f"win-x64-cp313-{profile}.lock" for profile in ("cpu", "cuda"))
    with zipfile.ZipFile(destination, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        for source in files:
            if not source.is_file():
                raise FileNotFoundError(f"runtime validation input is missing: {source}")
            archive.write(source, source.name)
    return destination


def _zip_lite_embedded(artifact_sources: dict[str, dict], destination: Path) -> tuple[Path | None, dict[str, str]]:
    """Bundle local Lite artifacts and the pinned VC prerequisite, even with an upstream URL."""
    items = sorted(
        (item for item in artifact_sources.values() if not item["sources"] or item.get("kind") == "prerequisite"),
        key=lambda item: item["id"],
    )
    if not items:
        return None, {}

    destination.parent.mkdir(parents=True, exist_ok=True)
    entries: dict[str, str] = {}
    with zipfile.ZipFile(destination, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        for item in items:
            source = Path(item["source_path"])
            entry = f"{item['id']}/{Path(item['file']).name}"
            safe_relative(entry)
            archive.write(source, entry)
            entries[item["id"]] = entry

    size = destination.stat().st_size
    if size > MAX_LITE_EMBEDDED_BYTES:
        raise ValueError(
            f"Lite embedded bundle is too large ({size} bytes, limit {MAX_LITE_EMBEDDED_BYTES}); "
            "add stable upstream URLs or split the Lite delivery."
        )
    return destination, entries


def _artifact_id(file: str, digest: str) -> str:
    # Hash based IDs deduplicate shared CPU/CUDA wheels without trusting filenames.
    safe = "".join(ch.lower() if ch.isalnum() else "-" for ch in Path(file).stem).strip("-")
    return f"{safe[:52]}-{digest[:12]}"


def _release_url(base: str, file: str) -> str:
    from urllib.parse import quote
    return base.rstrip("/") + "/" + quote(Path(file).name)


def _wheel_sources(profile: str) -> dict[str, str]:
    metadata_file = WHEELHOUSE / profile / "wheel-urls.json"
    if not metadata_file.is_file():
        raise FileNotFoundError(f"Не найдены проверенные wheel URL для профиля {profile}: {metadata_file}")
    value = json.loads(metadata_file.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Некорректный wheel-urls.json: {metadata_file}")
    return {str(name): str(url) for name, url in value.items()}


def _split_file(source: Path, out_dir: Path, artifact_id: str, limit: int) -> list[dict]:
    """Split one artifact into checked parts, streaming bytes without loading it into memory."""
    if limit <= 0 or limit > DEFAULT_PART_LIMIT:
        raise ValueError("Full part limit must be between 1 byte and 512 MiB")
    parts_dir = out_dir / "parts"
    parts_dir.mkdir(parents=True, exist_ok=True)
    parts: list[dict] = []
    with source.open("rb") as stream:
        index = 1
        while True:
            name = f"{artifact_id}-part{index:04d}.bin"
            temporary = parts_dir / (name + ".tmp")
            digest = hashlib.sha256()
            size = 0
            with temporary.open("wb") as destination:
                while size < limit:
                    chunk = stream.read(min(1024 * 1024, limit - size))
                    if not chunk:
                        break
                    destination.write(chunk)
                    digest.update(chunk)
                    size += len(chunk)
            if size == 0:
                temporary.unlink(missing_ok=True)
                break
            final = parts_dir / name
            temporary.replace(final)
            parts.append({"file": name, "size": size, "sha256": digest.hexdigest()})
            index += 1
    if not parts and source.stat().st_size == 0:
        raise ValueError(f"empty payload artifact is not allowed: {source}")
    if sum(int(item["size"]) for item in parts) != source.stat().st_size:
        raise IOError(f"part sizes do not match {source}")
    return parts


def _verified_source(path: Path, expected_size: int | None = None, expected_sha: str | None = None) -> tuple[int, str]:
    size, digest = _file_info(path)
    if expected_size is not None and size != int(expected_size):
        raise ValueError(f"{path.name}: size {size}, expected {expected_size}")
    if expected_sha and digest.lower() != str(expected_sha).lower():
        raise ValueError(f"{path.name}: SHA-256 {digest}, expected {expected_sha}")
    return size, digest


def build_payloads(version: str, wheel: Path, docs_dir: Path, out_dir: Path, *, include_full: bool = True) -> dict:
    """Build both payload manifest variants and Full sidecar parts.

    All large files stay on disk. Full parts are generated streamingly and the
    manifests contain hashes for both logical artifacts and every part.
    """
    manifest = load_manifest()
    release = manifest["release"]
    mirror_base = release["mirror_base"].format(version=version)
    part_limit = int(release.get("part_limit_bytes", DEFAULT_PART_LIMIT))
    if part_limit > DEFAULT_PART_LIMIT:
        raise ValueError("payload.toml part_limit_bytes cannot exceed 512 MiB")
    out_dir.mkdir(parents=True, exist_ok=True)
    parts_dir = out_dir / "parts"
    if parts_dir.exists():
        shutil.rmtree(parts_dir)

    generated = out_dir / "artifacts"
    generated.mkdir(parents=True, exist_ok=True)
    docs_archive = _zip_tree(docs_dir, generated / "docs.zip")
    tools_archive = _zip_runtime_tools(generated / "runtime-validation.zip")

    artifact_sources: dict[str, dict] = {}

    def add_artifact(file: str, source: Path, *, kind: str, profile: str,
                     urls: list[str], expected_size: int | None = None,
                     expected_sha: str | None = None) -> str:
        safe_relative(file)
        size, digest = _verified_source(source, expected_size, expected_sha)
        artifact_id = _artifact_id(file, digest)
        existing = artifact_sources.get(artifact_id)
        if existing:
            if existing["file"] != file or existing["sha256"] != digest or existing["size"] != size:
                raise ValueError(f"artifact ID collision for {file}")
            if profile not in existing["profiles"]:
                existing["profiles"].append(profile)
            for url in urls:
                if url and url not in existing["sources"]:
                    existing["sources"].append(url)
            return artifact_id
        artifact_sources[artifact_id] = {
            "id": artifact_id, "kind": kind, "file": file, "size": size,
            "sha256": digest, "profiles": [profile], "sources": list(dict.fromkeys(url for url in urls if url)),
            "source_path": source,
        }
        return artifact_id

    common_ids: list[str] = []
    for item in common_artifacts(manifest):
        source = CACHE / "artifacts" / item["file"]
        urls = list(item.get("urls", []))
        if item.get("url"):
            urls.insert(0, item["url"])
        common_ids.append(add_artifact(item["file"], source, kind=item["kind"], profile="common",
                                       urls=urls, expected_size=item["size"], expected_sha=item["sha256"]))

    wheel_id = add_artifact(wheel.name, wheel, kind="wheel", profile="common", urls=[])
    docs_id = add_artifact("docs.zip", docs_archive, kind="documentation", profile="common", urls=[])
    tools_id = add_artifact("runtime-validation.zip", tools_archive, kind="runtime-tools", profile="common", urls=[])
    common_ids.extend([wheel_id, docs_id, tools_id])

    profile_entries: dict[str, dict] = {}
    locks: dict[str, dict] = {}
    for profile in ("cpu", "cuda"):
        lock_path = LOCKS / f"win-x64-cp313-{profile}.lock"
        if not lock_path.is_file():
            raise FileNotFoundError(f"Нет зафиксированного lock {lock_path}")
        lock_hash = sha256(lock_path)
        locks[profile] = {"file": lock_path.name, "sha256": lock_hash}
        url_map = _wheel_sources(profile)
        folder = WHEELHOUSE / profile
        wheel_files = sorted(folder.glob("*.whl"), key=lambda path: path.name.casefold())
        if not wheel_files:
            raise FileNotFoundError(f"Wheelhouse профиля {profile} пуст: {folder}")
        profile_ids: list[str] = []
        for path in wheel_files:
            urls = []
            official = url_map.get(path.name)
            if official and not official.startswith("release:"):
                urls.append(official)
            profile_ids.append(add_artifact(path.name, path, kind="wheel", profile=profile, urls=urls))
        artifact_ids = list(dict.fromkeys(common_ids + profile_ids))
        by_id = {key: value for key, value in artifact_sources.items()}
        download_bytes = sum(int(by_id[key]["size"]) for key in artifact_ids)
        installed_bytes = sum(_expanded_size(by_id[key]["source_path"]) for key in artifact_ids)
        profile_entries[profile] = {
            "lock": locks[profile], "artifact_ids": profile_ids,
            "common_artifact_ids": list(common_ids),
            "download_bytes": download_bytes,
            "installed_bytes_estimate": installed_bytes,
            # The cache and the install staging wheelhouse coexist while pip runs;
            # include both copies of compressed payload plus the expanded runtime.
            "peak_temporary_bytes_estimate": 2 * download_bytes + installed_bytes,
            "wheel_count": len(wheel_files),
            "max_wheel_member_path_chars": _max_wheel_member_path(wheel_files),
        }

    lite_embedded_path, lite_embedded_entries = _zip_lite_embedded(
        artifact_sources, generated / "lite-payload.zip"
    )

    build_id = version_mod.git_build_id()
    try:
        commit = build_id[1:].split("-", 1)[0]
    except Exception:
        commit = "unknown"
    base = {
        "schema_version": 1,
        "product": "SmarTrain",
        "version": version,
        "build_id": build_id,
        "commit": commit,
        "dirty": build_id.endswith("-dirty"),
        "manifest_protocol": 1,
        "architecture": manifest["product"]["architecture"],
        "python": {"version": manifest["product"]["python_version"],
                   "abi": manifest["product"]["python_abi"],
                   "architecture": manifest["product"]["architecture"]},
        "model": {"name": manifest["model_yolo11n"]["name"],
                  "version": manifest["model_yolo11n"]["version"],
                  "artifact_id": next(key for key in common_ids if artifact_sources[key]["kind"] == "model")},
        "prerequisites": {"vcredist": next(key for key in common_ids if artifact_sources[key]["kind"] == "prerequisite")},
        "documentation": {"artifact_id": docs_id, "books": [
            "SmarTrain-User-Guide-ru.pdf", "SmarTrain-Learn-ru.pdf"]},
        "runtime_validation": {"artifact_id": tools_id, "script": "runtime_validation.py"},
        "profiles": profile_entries,
        "artifacts": [
            {key: value for key, value in item.items() if key != "source_path"}
            for item in sorted(artifact_sources.values(), key=lambda value: value["id"])
        ],
        "release": {"page": release["page"], "mirror_base": mirror_base},
        "sizes": {"full_payload_bytes": sum(int(item["size"]) for item in artifact_sources.values()),
                  "max_part_bytes": part_limit},
    }

    full_parts: dict[str, list[dict]] = {}
    if include_full:
        for artifact_id, item in artifact_sources.items():
            parts = _split_file(item["source_path"], out_dir, artifact_id, part_limit)
            for part in parts:
                part_path = parts_dir / part["file"]
                if part_path.stat().st_size > part_limit:
                    raise ValueError(f"Full part exceeds configured maximum: {part_path.name}")
            full_parts[artifact_id] = parts
            item["mirror_parts"] = [dict(part, url=_release_url(mirror_base, part["file"])) for part in parts]

    if include_full:
        full_manifest = dict(base)
        full_manifest["distribution_type"] = "full"
        full_manifest["artifacts"] = [dict(item, full_parts=full_parts[item["id"]],
                                           mirror_parts=artifact_sources[item["id"]]["mirror_parts"])
                                        for item in base["artifacts"]]
    lite_manifest = dict(base)
    lite_manifest["distribution_type"] = "lite"
    lite_manifest["artifacts"] = []
    for item in base["artifacts"]:
        lite_item = dict(item, mirror_parts=[])
        embedded_entry = lite_embedded_entries.get(item["id"])
        if embedded_entry:
            lite_item["embedded_bundle"] = "lite-payload.zip"
            lite_item["embedded_entry"] = embedded_entry
        lite_manifest["artifacts"].append(lite_item)

    manifests = [("payload-lite.json", lite_manifest)]
    if include_full:
        manifests.insert(0, ("payload-full.json", full_manifest))
    for filename, value in manifests:
        path = out_dir / filename
        path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (out_dir / "sizes.json").write_text(json.dumps({
        "version": version, "profiles": profile_entries, "full_payload_bytes": base["sizes"]["full_payload_bytes"],
        "parts": sum(len(parts) for parts in full_parts.values()), "part_limit_bytes": part_limit,
        "full_payload_built": include_full,
        "lite_embedded_bytes": lite_embedded_path.stat().st_size if lite_embedded_path else 0,
        "lite_embedded_artifact_count": len(lite_embedded_entries),
    }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    variant_text = "Full/Lite" if include_full else "Lite-only"
    say(f"Манифест {variant_text}: {len(artifact_sources)} артефактов, "
        f"{sum(len(parts) for parts in full_parts.values())} частей Full (максимум 512 МиБ)")
    for profile, item in profile_entries.items():
        say(f"  {profile.upper()}: загрузка {item['download_bytes'] / 2**30:.2f} ГиБ, "
            f"runtime около {item['installed_bytes_estimate'] / 2**30:.2f} ГиБ, "
            f"временное место около {item['peak_temporary_bytes_estimate'] / 2**30:.2f} ГиБ")
    say(f"  Lite: один EXE, встроенный резерв {len(lite_embedded_entries)} файлов "
        f"({lite_embedded_path.stat().st_size if lite_embedded_path else 0} байт); "
        "остальные зависимости загружаются напрямую по SHA-256-проверяемым URL")
    return {"full": full_manifest if include_full else None, "lite": lite_manifest, "sizes": profile_entries,
            "files": {key: value["source_path"] for key, value in artifact_sources.items()},
            "lite_embedded": lite_embedded_path,
            "lite_embedded_artifacts": sorted(lite_embedded_entries),
            "parts": [parts_dir / part["file"] for parts in full_parts.values() for part in parts]}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("version")
    parser.add_argument("wheel", type=Path)
    parser.add_argument("docs_dir", type=Path)
    parser.add_argument("out_dir", type=Path)
    args = parser.parse_args(argv)
    try:
        build_payloads(args.version, args.wheel, args.docs_dir, args.out_dir)
    except Exception as exc:  # noqa: BLE001 - command line build must present concrete failure
        fail(str(exc))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
