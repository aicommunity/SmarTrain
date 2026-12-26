"""Fetch exact runtime/model/prerequisite files and verify their declared sizes and hashes."""

from __future__ import annotations

import argparse
import os
import shutil
import sys
import time
import urllib.request
from pathlib import Path

from common import ARTIFACT_CACHE, artifacts, fail, load_manifest, say, sha256


def fetch(item: dict, *, allow_network: bool = True) -> Path:
    ARTIFACT_CACHE.mkdir(parents=True, exist_ok=True)
    path = ARTIFACT_CACHE / item["file"]
    if path.is_file() and path.stat().st_size == int(item["size"]) and sha256(path) == item["sha256"]:
        say(f"  проверен  {item['file']}")
        return path
    if not allow_network:
        raise FileNotFoundError(f"Нет проверенного файла {path}; уберите --skip-fetch или восстановите кэш")
    last_error = None
    for attempt in range(1, 4):
        tmp = path.with_suffix(path.suffix + ".part")
        try:
            say(f"  загрузка  {item['file']} (попытка {attempt}/3)")
            request = urllib.request.Request(item["url"], headers={"User-Agent": "SmarTrain-Windows-Installer-Build"})
            with urllib.request.urlopen(request, timeout=120) as response, tmp.open("wb") as stream:
                shutil.copyfileobj(response, stream, 1024 * 1024)
            if tmp.stat().st_size != int(item["size"]):
                raise ValueError(f"размер {tmp.stat().st_size}, ожидался {item['size']}")
            digest = sha256(tmp)
            if digest.lower() != item["sha256"].lower():
                raise ValueError(f"SHA-256 {digest}, ожидался {item['sha256']}")
            os.replace(tmp, path)
            return path
        except Exception as exc:  # noqa: BLE001
            last_error = exc
            try:
                tmp.unlink(missing_ok=True)
            except OSError:
                pass
            if attempt < 3:
                time.sleep(attempt)
    raise RuntimeError(f"Не удалось получить {item['file']}: {last_error}") from last_error


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skip-fetch", action="store_true", help="Проверить кэш, не обращаться к сети")
    args = parser.parse_args(argv)
    try:
        for item in artifacts(load_manifest()):
            fetch(item, allow_network=not args.skip_fetch)
    except Exception as exc:  # noqa: BLE001
        fail(str(exc))
    return 0


if __name__ == "__main__":
    sys.exit(main())
