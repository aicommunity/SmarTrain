"""Собрать установщики SmarTrain одной командой.

    python installer/build/build.py [--msbuild ПУТЬ] [--skip-fetch]

Шаги: версия (git describe) -> колесо smartrain -> артефакты из payload.toml (с проверкой SHA-256)
-> документация в HTML -> значок -> launcher.exe -> Lite-установщик с проверяемым встроенным резервом.
По умолчанию также собираются Full-установщик и его части; --lite-only отключает эту часть сборки.

Результат в installer/dist/ (не в git), при --lite-only:
    SmarTrainSetup-<версия>-x64-lite.exe    один EXE; зависимости скачиваются напрямую
    SHA256SUMS.txt                          только SHA-256 Lite EXE

Нужны: Python 3.10+ с пакетом markdown (installer/build/requirements.txt), git и MSBuild
(Visual Studio 2022 или Build Tools) с .NET Framework 4.7.2.
"""

import argparse
import base64
import csv
import glob
import hashlib
import io
import json
import os
import shutil
import subprocess
import sys
import zipfile
from email.parser import BytesParser
from pathlib import Path

import fetch
import lock_profiles
import make_docs
import make_icon
import make_notices
import make_payload
import version as version_mod
from common import DIST, INSTALLER, ROOT, WORK, artifacts, fail, load_manifest, say, sha256, tomllib

WINDOWS = INSTALLER / "windows"
_PACKAGE_DATA_DIRS = (
    ROOT / "smartrain" / "courses",
    ROOT / "smartrain" / "learn_ui",
)
_WHEEL_RESOURCES = {
    path.relative_to(ROOT).as_posix()
    for data_dir in _PACKAGE_DATA_DIRS
    for path in data_dir.rglob("*")
    if path.is_file() and "__pycache__" not in path.parts and path.suffix not in {".pyc", ".pyo"}
}


def find_msbuild(explicit=None):
    if explicit:
        return explicit
    found = shutil.which("msbuild")
    if found:
        return found
    vswhere = Path(os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)"),
                   "Microsoft Visual Studio", "Installer", "vswhere.exe")
    if vswhere.exists():
        r = subprocess.run([str(vswhere), "-latest", "-products", "*", "-requires",
                            "Microsoft.Component.MSBuild", "-find", r"MSBuild\**\Bin\MSBuild.exe"],
                           capture_output=True, text=True)
        lines = [x for x in r.stdout.splitlines() if x.strip()]
        if lines:
            return lines[0]
    for pattern in (r"C:\Program Files\Microsoft Visual Studio\*\*\MSBuild\Current\Bin\MSBuild.exe",
                    r"C:\Program Files (x86)\Microsoft Visual Studio\*\*\MSBuild\Current\Bin\MSBuild.exe"):
        hits = sorted(glob.glob(pattern))
        if hits:
            return hits[-1]
    fail("MSBuild не найден. Установите Visual Studio 2022 или Build Tools, либо укажите --msbuild.")


def run(cmd, **kw):
    say("> " + " ".join(str(c) for c in cmd))
    env = dict(os.environ, PYTHONIOENCODING="utf-8")
    for v in ("PYTHONHOME", "PYTHONPATH"):
        env.pop(v, None)
    r = subprocess.run([str(c) for c in cmd], env=env, **kw)
    if r.returncode != 0:
        fail(f"команда завершилась с кодом {r.returncode}")


def msbuild(msb, project, target=None, **props):
    args = [msb, str(project), "-nologo", "-v:minimal", "-p:Configuration=Release",
            f"-p:PythonExe={sys.executable}"]
    if target:
        args.append("-t:" + target)
    args += [f"-p:{k}={v}" for k, v in props.items()]
    run(args)


def build_wheel():
    out = WORK / "wheel"
    shutil.rmtree(out, ignore_errors=True)
    run([sys.executable, "-m", "pip", "wheel", str(ROOT), "--no-deps", "--no-build-isolation",
         "-q", "-w", str(out)])
    wheels = list(out.glob("smartrain-*.whl"))
    if len(wheels) != 1:
        fail("не удалось собрать колесо smartrain")
    verify_wheel(wheels[0])
    return wheels[0]


def verify_wheel(wheel):
    """Не дать собрать установщик, если учебный помощник выпал из wheel."""
    try:
        with zipfile.ZipFile(wheel) as archive:
            contents = set(archive.namelist())
    except (OSError, zipfile.BadZipFile) as e:
        fail(f"колесо smartrain не читается: {e}")
    missing = sorted(_WHEEL_RESOURCES - contents)
    if missing:
        fail("в колесе smartrain отсутствуют учебные файлы: " + ", ".join(missing))
    cache_files = sorted(name for name in contents
                         if "__pycache__" in name.split("/") or name.endswith((".pyc", ".pyo")))
    if cache_files:
        fail("в колесе smartrain не должны находиться кэши Python: " + ", ".join(cache_files))


def release_wheel(wheel: Path, version: str) -> dict:
    """Check a prebuilt PyPI wheel before embedding the exact bytes into Lite."""
    if wheel.name != f"smartrain-{version}-py3-none-any.whl":
        fail("Wheel filename does not match the release")
    verify_wheel(wheel)
    with zipfile.ZipFile(wheel) as archive:
        prefix = f"smartrain-{version}.dist-info/"
        record = prefix + "RECORD"
        files = set(archive.namelist())
        if len(files) != len(archive.namelist()) or {prefix + "METADATA", record} - files:
            fail("Invalid or missing dist-info")
        metadata = BytesParser().parsebytes(archive.read(prefix + "METADATA"))
        if metadata["Name"].lower() != "smartrain" or metadata["Version"] != version:
            fail("Wheel metadata mismatch")
        rows = list(csv.reader(io.StringIO(archive.read(record).decode("utf-8"))))
        if {row[0] for row in rows} != files or len(rows) != len(files):
            fail("Incomplete wheel RECORD")
        for name, checksum, size in rows:
            if name == record:
                continue
            data = archive.read(name)
            digest = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=").decode()
            if checksum != "sha256=" + digest or str(len(data)) != size:
                fail(f"RECORD mismatch: {name}")
        for source in (ROOT / "smartrain").rglob("*.py"):
            name = source.relative_to(ROOT).as_posix()
            if name not in files or archive.read(name).replace(b"\r\n", b"\n") != source.read_bytes().replace(b"\r\n", b"\n"):
                fail(f"Stale Python module: {name}")
        for name in _WHEEL_RESOURCES:
            if archive.read(name) != (ROOT / name).read_bytes():
                fail(f"Stale course resource: {name}")
        def entries(filename, key):
            return tomllib.loads(archive.read(f"smartrain/courses/{filename}.toml").decode())[key]

        units = entries("catalog", "units") + entries("labs", "units")
        checks = entries("checks", "checks")
        if len({unit["id"] for unit in units}) != len(units):
            fail("Duplicate course unit IDs")
        return {"units": len(units), "checks": len(checks)}


def make_mirror(part_files, out_dir):
    """Release mirror contains the same SHA-checked parts that Full installs offline."""
    mirror = out_dir / "mirror"
    shutil.rmtree(mirror, ignore_errors=True)
    mirror.mkdir(parents=True)
    for source in part_files:
        target = mirror / source.name
        if target.exists() and sha256(target) != sha256(source):
            raise ValueError(f"duplicate release part name with different content: {source.name}")
        shutil.copy2(source, target)
    return mirror


def dry_run(version, manifest, *, lite_only=False):
    say(f"План Windows x64 SmarTrain {version} ({version_mod.git_build_id()})")
    common_bytes = 0
    for item in artifacts(manifest):
        common_bytes += int(item["size"])
        say(f"  общий файл: {item['file']} — {int(item['size']) / 2**20:.1f} МиБ")
    say(f"  общие внешние файлы: {common_bytes / 2**30:.2f} ГиБ")
    complete = True
    for profile in ("cpu", "cuda"):
        try:
            wheels = lock_profiles.verify_wheelhouse(profile)
            total = sum(path.stat().st_size for path in wheels)
            say(f"  {profile.upper()}: {len(wheels)} wheel, {total / 2**30:.2f} ГиБ, lock проверен")
        except Exception as exc:  # noqa: BLE001
            complete = False
            say(f"  {profile.upper()}: профиль ещё не готов ({exc})")
    if lite_only:
        say("  будет собран один Lite EXE; Full-пакет и части не создаются.")
    else:
        say("  установка Full содержит оба wheelhouse; Lite скачивает только выбранный профиль.")
    return 0 if complete else 3


def source_stamp():
    """Detect source changes while wheel, documentation and EXE are being built."""
    digest = hashlib.sha256()
    for arguments in (["rev-parse", "HEAD"], ["diff", "--binary", "HEAD"]):
        digest.update(subprocess.check_output(["git", *arguments], cwd=ROOT))
    untracked = subprocess.check_output(["git", "ls-files", "--others", "--exclude-standard", "-z"], cwd=ROOT)
    for relative in sorted(filter(None, untracked.decode("utf-8").split("\0"))):
        digest.update(relative.encode("utf-8"))
        path = ROOT / relative
        if path.is_file():
            digest.update(bytes.fromhex(sha256(path)))
    return digest.hexdigest()


def main(argv=None):
    p = argparse.ArgumentParser(description="Сборка установщиков SmarTrain")
    p.add_argument("--msbuild")
    p.add_argument("--wheel", type=Path, help="Готовый wheel релиза из каталога с sdist")
    p.add_argument("--out-dir", type=Path, help="новый пустой каталог кандидата внутри installer/.cache")
    p.add_argument("--skip-fetch", action="store_true", help="не проверять сеть, если всё уже в кэше")
    p.add_argument("--dry-run", action="store_true", help="показать размеры и готовность профилей без сборки")
    p.add_argument("--lite-only", action="store_true",
                   help="собрать только однофайловый Lite и не создавать Full-части")
    p.add_argument("--refresh-lock", choices=("cpu", "cuda", "all"),
                   help="явно пересобрать lock/wheelhouse выбранного профиля")
    args = p.parse_args(argv)

    dist = args.out_dir.resolve() if args.out_dir else DIST
    if args.out_dir:
        cache_root = (INSTALLER / ".cache").resolve()
        if cache_root not in dist.parents or args.out_dir.is_symlink():
            fail("Candidate output must stay inside installer/.cache")
        if dist.exists() and any(dist.iterdir()):
            fail(f"Candidate output is not empty: {dist}")
    initial_source = source_stamp()
    build_id = version_mod.git_build_id()
    version = version_mod.version_string()
    say(f"Версия: {version} ({version_mod.numeric(version)})")
    manifest = load_manifest()
    if args.dry_run:
        return dry_run(version, manifest, lite_only=args.lite_only)
    if args.refresh_lock:
        profiles = ("cpu", "cuda") if args.refresh_lock == "all" else (args.refresh_lock,)
        for profile in profiles:
            lock_profiles.refresh_profile(profile)
    msb = find_msbuild(args.msbuild)
    WORK.mkdir(parents=True, exist_ok=True)

    # Fail before fetching large model/runtime files or launching MSBuild if a
    # profile lacks a complete and hash-verified Windows wheelhouse.
    for profile in ("cpu", "cuda"):
        lock_profiles.verify_wheelhouse(profile)

    wheel = args.wheel.resolve() if args.wheel else build_wheel()
    wheel_hash = sha256(wheel)
    course = release_wheel(wheel, version) if args.wheel else None
    sdist = wheel.with_name(f"smartrain-{version}.tar.gz")
    say(f"Колесо: {wheel.name}")
    fetch.main(["--skip-fetch"] if args.skip_fetch else [])
    docs = WORK / "docs"
    shutil.rmtree(docs, ignore_errors=True)
    mermaid = INSTALLER / "build" / "node_modules" / ".bin" / "mmdc.cmd"
    if not mermaid.is_file():
        mermaid_text = shutil.which("mmdc")
        if not mermaid_text:
            fail("Не найден mermaid-cli. В installer/build выполните npm ci.")
        mermaid = Path(mermaid_text)
    make_docs.main([str(docs), "--mermaid-cli", str(mermaid)])
    notice_report = make_notices.build_notices(docs)
    icon = WORK / "app.ico"
    make_icon.main([str(icon)])

    msbuild(msb, WINDOWS / "Launcher" / "Launcher.csproj", IconFile=icon)
    launcher = WINDOWS / "Launcher" / "bin" / "Release" / "launcher.exe"

    rel = manifest["release"]
    # dist is an output-only directory. Clear it only after resolving and
    # verifying its exact target so stale sidecar parts cannot leak into a new
    # Full bundle and a junction cannot redirect cleanup elsewhere.
    resolved_dist = dist.resolve()
    if not args.out_dir and (resolved_dist.name.casefold() != "dist" or resolved_dist.parent != INSTALLER.resolve() or dist.is_symlink()):
        fail(f"Refusing to clean unexpected installer output directory: {resolved_dist}")
    if hasattr(dist, "is_junction") and dist.is_junction():
        fail(f"Refusing to clean junction installer output directory: {resolved_dist}")
    if not args.out_dir and dist.exists():
        try:
            shutil.rmtree(dist)
        except OSError as exc:
            fail(f"Cannot clean installer output directory (close running Setup instances first): {exc}")
    dist.mkdir(parents=True, exist_ok=True)
    full_name = rel["full_installer"].format(version=version)
    lite_name = rel["lite_installer"].format(version=version)
    setup_exe = WINDOWS / "Setup" / "bin" / "Release" / "SmarTrainSetup.exe"

    if source_stamp() != initial_source:
        fail("Source tree changed during build; rerun from a stable checkout")
    payloads = make_payload.build_payloads(version, wheel, docs, WORK, include_full=not args.lite_only)
    with zipfile.ZipFile(payloads["lite_embedded"]) as archive:
        members = [name for name in archive.namelist() if name.endswith("/" + wheel.name)]
        if len(members) != 1 or hashlib.sha256(archive.read(members[0])).hexdigest() != wheel_hash:
            fail("Lite payload wheel hash mismatch")
    # Full embeds a small manifest; checked files remain in sidecar parts.
    full = None
    if not args.lite_only:
        msbuild(msb, WINDOWS / "Setup" / "Setup.csproj", target="Rebuild",
                PayloadManifest=WORK / "payload-full.json", ProbePy=INSTALLER / "build" / "probe.py",
                LauncherExe=launcher, IconFile=icon)
        full = dist / full_name
        shutil.copy(setup_exe, full)
    msbuild(msb, WINDOWS / "Setup" / "Setup.csproj", target="Rebuild",
            PayloadManifest=WORK / "payload-lite.json", ProbePy=INSTALLER / "build" / "probe.py",
            LauncherExe=launcher, IconFile=icon, LiteEmbeddedPayload=payloads["lite_embedded"])
    lite = dist / lite_name
    shutil.copy(setup_exe, lite)

    # Full carries all checked sidecar parts; Lite is a single network installer.
    mirror = None
    if not args.lite_only:
        for part in payloads["parts"]:
            shutil.copy2(part, dist / part.name)
        mirror = make_mirror(payloads["parts"], dist)
    installer_files = [lite] if full is None else [full, lite]
    sums = [(sha256(f), f.name) for f in installer_files]
    if mirror is not None:
        sums += [(sha256(f), "mirror/" + f.name) for f in sorted(mirror.iterdir())]
    (dist / "SHA256SUMS.txt").write_text("".join(f"{h}  {n}\n" for h, n in sums), encoding="utf-8")

    if source_stamp() != initial_source:
        fail("Source tree changed during compilation; candidate is not valid")
    report = {
        "source_sha256": initial_source,
        "candidate": bool(args.out_dir),
        "wheel": {"filename": wheel.name, "sha256": wheel_hash,
                  "source": "release" if args.wheel else "checkout"},
        "sdist": {"filename": sdist.name, "sha256": sha256(sdist)} if args.wheel and sdist.is_file() else None,
        "course": course,
        "locks": {lock.name: sha256(lock) for lock in sorted((INSTALLER / "locks").glob("*.lock"))},
        "runtime_validator_sha256": sha256(INSTALLER / "build/runtime_validation.py"),
        "documentation": {name: sha256(docs / "pdf" / name) for name in
                          ("SmarTrain-User-Guide-ru.pdf", "SmarTrain-Learn-ru.pdf")},
        "product": "SmarTrain", "version": version, "build_id": build_id,
        "commit": build_id.removeprefix("g").removesuffix("-dirty"),
        "dirty": build_id.endswith("-dirty"), "architecture": "win-x64",
        "distribution_type": "lite-only" if full is None else "full-and-lite",
        "profiles": payloads["sizes"],
        "lite_embedded_bytes": payloads["lite_embedded"].stat().st_size if payloads["lite_embedded"] else 0,
        "lite_embedded_artifacts": payloads["lite_embedded_artifacts"],
        "notices": notice_report,
        "full_parts": len(payloads["parts"]),
        "files": [{"name": f.name, "bytes": f.stat().st_size, "sha256": sha256(f)} for f in installer_files],
    }
    (dist / "build-report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    say("")
    say("Готово:")
    for f in installer_files:
        say(f"  {f.relative_to(ROOT)}  {f.stat().st_size / 1e6:.1f} МБ")
    if mirror is not None:
        say(f"  {mirror.relative_to(ROOT)}  ({len(list(mirror.iterdir()))} файлов)")
    say(f"  {(dist / 'SHA256SUMS.txt').relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
