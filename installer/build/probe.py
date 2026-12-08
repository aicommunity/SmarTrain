"""Проверка Python для установщика SmarTrain.

Запускается установщиком как `python -E -s probe.py` и печатает одну строку JSON:
версия, разрядность, есть ли venv/ensurepip/tkinter/pip, стоит ли pygame. Без зависимостей,
работает и на старых версиях Python (тогда установщик просто отметит их как неподходящие).
"""

import json
import os
import platform
import struct
import sys
import sysconfig


def has_module(name):
    try:
        __import__(name)
        return True
    except Exception:  # noqa: BLE001 — любая ошибка = модуля нет
        return False


def dist_version(name):
    try:
        from importlib import metadata
        return metadata.version(name)
    except Exception:  # noqa: BLE001
        return None


def writable(path):
    try:
        return bool(path) and os.access(path, os.W_OK)
    except Exception:  # noqa: BLE001
        return False


def main():
    purelib = sysconfig.get_paths().get("purelib")
    info = {
        "executable": sys.executable,
        "version": "%d.%d.%d" % sys.version_info[:3],
        "tag": "cp%d%d" % sys.version_info[:2],
        "implementation": platform.python_implementation(),
        "bits": struct.calcsize("P") * 8,
        "machine": platform.machine(),
        "prefix": sys.prefix,
        "base_prefix": getattr(sys, "base_prefix", sys.prefix),
        "is_venv": getattr(sys, "base_prefix", sys.prefix) != sys.prefix,
        "conda": os.path.isdir(os.path.join(sys.prefix, "conda-meta")),
        "store": "WindowsApps" in sys.executable,
        "venv": has_module("venv"),
        "ensurepip": has_module("ensurepip"),
        "tkinter": has_module("tkinter"),
        "pip": dist_version("pip"),
        "pygame": dist_version("pygame"),
        "pygame_ce": dist_version("pygame-ce"),
        "smartrain": dist_version("smartrain"),
        "site_writable": writable(purelib),
    }
    sys.stdout.write(json.dumps(info))
    sys.stdout.write("\n")


if __name__ == "__main__":
    main()
