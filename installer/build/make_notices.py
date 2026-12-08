"""Collect third-party notices and wheel-distributed licenses into offline docs."""

from __future__ import annotations

import hashlib
import html
import json
import re
import shutil
import zipfile
from pathlib import Path

from common import INSTALLER, ROOT, safe_relative

WHEELHOUSE = INSTALLER / ".cache" / "wheelhouse"
NOTICE_SOURCE = ROOT / "THIRD_PARTY_NOTICES.md"
ULTRALYTICS_LICENSE = INSTALLER / "notices" / "AGPL-3.0-Ultralytics.txt"


def _license_paths(names: list[str]) -> list[str]:
    result = []
    for name in names:
        if name.endswith("/"):
            continue
        parts = name.split("/")
        if ".dist-info" not in name:
            continue
        license_dir = next((i for i, part in enumerate(parts) if part.endswith(".dist-info")), -1)
        if license_dir < 0:
            continue
        leaf = parts[-1].casefold()
        in_license_dir = "licenses" in [part.casefold() for part in parts[license_dir + 1:-1]]
        named_license = leaf.startswith(("license", "copying", "notice", "copyright"))
        if in_license_dir or named_license:
            result.append(name)
    return result


def _safe_package(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9._+-]+", "_", value)


def build_notices(docs_dir: Path, profiles: tuple[str, ...] = ("cpu", "cuda")) -> dict:
    if not NOTICE_SOURCE.is_file():
        raise FileNotFoundError(NOTICE_SOURCE)
    if not ULTRALYTICS_LICENSE.is_file():
        raise FileNotFoundError(ULTRALYTICS_LICENSE)
    target = docs_dir / "notices"
    shutil.rmtree(target, ignore_errors=True)
    licenses_dir = target / "licenses"
    licenses_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(NOTICE_SOURCE, target / "THIRD_PARTY_NOTICES.md")
    shutil.copy2(ULTRALYTICS_LICENSE, target / "AGPL-3.0-Ultralytics.txt")

    entries = []
    for profile in profiles:
        wheelhouse = WHEELHOUSE / profile
        if not wheelhouse.is_dir():
            raise FileNotFoundError(f"wheelhouse {profile} is missing: {wheelhouse}")
        for wheel in sorted(wheelhouse.glob("*.whl"), key=lambda path: path.name.casefold()):
            with zipfile.ZipFile(wheel) as archive:
                names = _license_paths(archive.namelist())
                for name in names:
                    safe_relative(name)
                    relative = Path("licenses") / profile / _safe_package(wheel.stem) / Path(*name.split("/"))
                    safe_relative(relative.as_posix())
                    destination = target / relative
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    payload = archive.read(name)
                    destination.write_bytes(payload)
                    entries.append({"profile": profile, "wheel": wheel.name,
                                    "file": relative.as_posix(), "sha256": hashlib.sha256(payload).hexdigest(),
                                    "bytes": len(payload)})

    (target / "licenses.json").write_text(json.dumps({"schema_version": 1, "licenses": entries},
        ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    links = "\n".join(
        f'<li><a href="{html.escape(entry["file"], quote=True)}">{html.escape(entry["wheel"])} — {html.escape(Path(entry["file"]).name)}</a></li>'
        for entry in entries)
    (target / "index.html").write_text(
        "<!doctype html><html lang=\"ru\"><meta charset=\"utf-8\"><meta name=\"viewport\" content=\"width=device-width\">"
        "<title>Лицензии SmarTrain</title><style>body{font:16px/1.55 Segoe UI,Arial,sans-serif;max-width:900px;margin:36px auto;padding:0 20px;color:#213247}"
        "a{color:#1769aa}li{margin:5px 0}</style><body><h1>Сторонние лицензии SmarTrain</h1>"
        "<p><a href=\"../index.html\">К документации</a> · <a href=\"THIRD_PARTY_NOTICES.md\">Общие уведомления</a> · "
        "<a href=\"AGPL-3.0-Ultralytics.txt\">GNU AGPL-3.0 (Ultralytics)</a></p>"
        "<p>Лицензионные файлы извлечены из закреплённых wheel-файлов CPU и CUDA комплектов.</p>"
        "<ul>" + links + "</ul></body></html>\n", encoding="utf-8")
    landing = docs_dir / "index.html"
    if landing.is_file():
        text = landing.read_text(encoding="utf-8")
        marker = "<a class=\"notice-link\" href=\"notices/index.html\">Сторонние лицензии</a>"
        if marker not in text:
            text = text.replace("</nav>", "</nav>\n" + marker, 1)
            landing.write_text(text, encoding="utf-8")
    return {"license_files": len(entries), "profiles": list(profiles),
            "ultralytics_license": "notices/AGPL-3.0-Ultralytics.txt"}


def main(argv=None):
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("docs_dir", type=Path)
    args = parser.parse_args(argv)
    print(json.dumps(build_notices(args.docs_dir), ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
