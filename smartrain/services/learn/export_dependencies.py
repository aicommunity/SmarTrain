"""ONNX dependency diagnostics for CLI, old projects and new starters."""

import importlib
import os


def export_dependencies() -> dict:
    report = {}
    for name in ("onnx", "onnxruntime"):
        try:
            module = importlib.import_module(name)
            report[name] = {"available": True, "version": getattr(module, "__version__", "unknown")}
        except Exception as exc:
            missing = isinstance(exc, ModuleNotFoundError) and exc.name == name
            report[name] = {"available": False, "version": None,
                            "reason": "missing" if missing else "import_failed", "error": str(exc)}
    return report


def export_advice() -> str:
    if os.environ.get("SMARTRAIN_RUNTIME_MANIFEST"):
        return "Запустите установщик SmarTrain и выберите «Починить»."
    return 'В окружении Learn выполните python -m pip install "smartrain[learn-export]"'


def require_export() -> None:
    for name, result in export_dependencies().items():
        if not result["available"]:
            reason = "Отсутствует пакет" if result["reason"] == "missing" else "Ошибка загрузки"
            raise RuntimeError(f"{reason} {name}. {export_advice()} ({result['error']})")
