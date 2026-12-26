"""Validate one installed SmarTrain CPU/CUDA runtime and emit a JSON report."""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import os
import platform
import struct
import sys
import tempfile
import time
import traceback
from importlib import metadata
from pathlib import Path


def _lock_versions(path: Path) -> dict[str, str]:
    versions: dict[str, str] = {}
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        requirement = line.partition(" --hash=")[0]
        name, sep, version = requirement.partition("==")
        if not sep:
            raise ValueError(f"unsupported lock entry: {raw}")
        versions[name.replace("_", "-").lower()] = version
    return versions


def validate_course_catalog(course_root: Path) -> str:
    """Validate the installed course manifests without pinning a lesson count.

    The course is versioned independently from the installer, so adding a lesson
    must not make an otherwise valid runtime impossible to install.
    """
    import tomllib

    manifests = (course_root / "catalog.toml", course_root / "labs.toml")
    ids: list[str] = []
    for manifest in manifests:
        if not manifest.is_file():
            raise FileNotFoundError(f"Learn course manifest is missing: {manifest.name}")
        value = tomllib.loads(manifest.read_text(encoding="utf-8"))
        units = value.get("units")
        if not isinstance(units, list):
            raise ValueError(f"{manifest.name} must contain a units array")
        for index, unit in enumerate(units):
            if not isinstance(unit, dict):
                raise ValueError(f"{manifest.name} units[{index}] must be a table")
            unit_id = unit.get("id")
            if not isinstance(unit_id, str) or not unit_id.strip():
                raise ValueError(f"{manifest.name} units[{index}] is missing a non-empty id")
            ids.append(unit_id)

    if not ids:
        raise ValueError("Learn course catalog contains no units")
    duplicates = sorted({unit_id for unit_id in ids if ids.count(unit_id) > 1})
    if duplicates:
        raise ValueError(f"duplicate Learn unit ids: {', '.join(duplicates)}")
    return f"{len(ids)} lesson manifests parsed"


def validate_required_imports() -> str:
    """Check the core CPU/CUDA runtime without optional ClearML integration."""
    import albumentations  # noqa: F401
    import cv2
    import onnx  # noqa: F401
    import onnxruntime as ort
    import sahi  # noqa: F401
    import torch
    import torchvision
    import ultralytics

    return (f"torch={torch.__version__}; torchvision={torchvision.__version__}; "
            f"ultralytics={ultralytics.__version__}; cv2={cv2.__version__}; "
            f"onnxruntime={ort.__version__}")


def validate(profile: str, lock_path: Path, manifest_path: Path, course_root: Path | None) -> dict:
    checks: list[dict] = []

    def check(name: str, operation) -> None:
        started = time.monotonic()
        try:
            detail = operation()
            checks.append({"name": name, "ok": True, "detail": detail,
                           "duration_seconds": round(time.monotonic() - started, 3)})
        except Exception as exc:  # noqa: BLE001 - every runtime failure belongs in the JSON report
            checks.append({"name": name, "ok": False, "detail": f"{type(exc).__name__}: {exc}",
                           "traceback": traceback.format_exc(limit=8),
                           "duration_seconds": round(time.monotonic() - started, 3)})

    check("python", lambda: _validate_python())

    def runtime_manifest() -> str:
        value = json.loads(manifest_path.read_text(encoding="utf-8"))
        if not isinstance(value, dict):
            raise ValueError("runtime manifest root must be an object")
        configured = str(value.get("compute_profile") or "").casefold()
        if configured != profile:
            raise RuntimeError(f"runtime manifest profile is {configured!r}, expected {profile!r}")
        if not value.get("runtime_root"):
            raise ValueError("runtime manifest is missing runtime_root")
        return f"profile={configured}; root={value['runtime_root']}"

    check("runtime_manifest", runtime_manifest)

    def product_version() -> str:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        expected_version = manifest.get("product_version")
        actual = metadata.version("smartrain")
        if actual != expected_version:
            raise RuntimeError(f"SmarTrain {actual}, expected {expected_version}")
        from smartrain.services.learn.catalog import validate_catalog_integrity
        problems = validate_catalog_integrity()
        if problems:
            raise RuntimeError("; ".join(problems))
        return actual

    check("product_version_and_resources", product_version)

    if course_root is None:
        try:
            import smartrain
            course_root = Path(smartrain.__file__).resolve().parent / "courses"
        except Exception as exc:  # noqa: BLE001
            course_root = Path(".")
            checks.append({"name": "course_package", "ok": False,
                           "detail": f"{type(exc).__name__}: {exc}"})
    try:
        expected = _lock_versions(lock_path)
    except Exception as exc:  # noqa: BLE001
        expected = {}
        checks.append({"name": "lock", "ok": False, "detail": f"{type(exc).__name__}: {exc}"})

    def versions() -> dict[str, str]:
        actual = {}
        mismatches = []
        for package, version in expected.items():
            try:
                actual[package] = metadata.version(package)
            except metadata.PackageNotFoundError:
                mismatches.append(f"{package}: missing, expected {version}")
                continue
            if actual[package] != version:
                mismatches.append(f"{package}: {actual[package]}, expected {version}")
        if mismatches:
            raise RuntimeError("; ".join(mismatches))
        return actual

    check("locked_package_versions", versions)

    check("required_imports", validate_required_imports)

    def tensor_ops() -> str:
        import torch

        if torch.tensor([2, 3]).sum().item() != 5:
            raise RuntimeError("CPU tensor result mismatch")
        return "CPU tensor sum passed"

    check("cpu_tensor", tensor_ops)

    def nms_ops() -> str:
        import torch
        import torchvision

        kept = torchvision.ops.nms(torch.tensor([[0., 0., 1., 1.], [0., 0., 1., 1.]]),
                                   torch.tensor([0.9, 0.8]), 0.5)
        if kept.tolist() != [0]:
            raise RuntimeError(f"unexpected torchvision NMS result: {kept.tolist()}")
        return "torchvision.ops.nms passed"

    check("torchvision_nms", nms_ops)

    if profile == "cuda":
        def cuda_ops() -> str:
            import torch

            if not torch.cuda.is_available() or torch.cuda.device_count() < 1:
                raise RuntimeError("PyTorch reports no CUDA device")
            device = torch.device("cuda:0")
            capability = torch.cuda.get_device_capability(device)
            value = torch.randn((1, 3, 32, 32), device=device)
            weight = torch.randn((8, 3, 3, 3), device=device)
            result = torch.nn.functional.conv2d(value, weight, padding=1)
            torch.cuda.synchronize(device)
            if result.shape != (1, 8, 32, 32) or not torch.isfinite(result).all().item():
                raise RuntimeError("CUDA convolution returned invalid output")
            return f"{torch.cuda.get_device_name(device)}; capability={capability}; convolution passed"

        check("cuda_tensor_and_convolution", cuda_ops)

    def course_catalog() -> str:
        return validate_course_catalog(course_root)

    check("course_catalog", course_catalog)

    def pandoc() -> str:
        import pypandoc

        executable = Path(pypandoc.get_pandoc_path())
        if not executable.is_file() and executable.with_suffix(".exe").is_file():
            executable = executable.with_suffix(".exe")
        if not executable.is_file():
            raise FileNotFoundError(f"bundled pandoc is missing: {executable}")
        return str(executable)

    check("bundled_pandoc", pandoc)

    def model_predict() -> str:
        import numpy as np
        from ultralytics import YOLO

        from smartrain.core.training.managed_model_resolver import configure_managed_runtime, resolve_managed_model

        os.environ["YOLO_AUTOINSTALL"] = "False"
        configure_managed_runtime()
        model_path = resolve_managed_model("yolo11n.pt")
        if not model_path or not Path(model_path).is_file():
            raise FileNotFoundError("registered yolo11n.pt checkpoint is unavailable")
        device = "cuda:0" if profile == "cuda" else "cpu"
        results = YOLO(model_path).predict(source=np.zeros((160, 160, 3), dtype=np.uint8),
                                           imgsz=160, device=device, save=False, verbose=False)
        if len(results) != 1:
            raise RuntimeError(f"expected one prediction result, got {len(results)}")
        return f"{Path(model_path).name}; device={device}; prediction passed"

    check("bundled_model_predict", model_predict)
    ok = bool(checks) and all(item.get("ok") for item in checks)
    return {"schema_version": 1, "ok": ok, "status": "passed" if ok else "failed",
            "profile": profile, "python": sys.version.split()[0], "platform": platform.platform(),
            "checks": checks}


def _validate_python() -> str:
    if sys.version_info[:2] != (3, 13):
        raise RuntimeError(f"expected CPython 3.13, got {sys.version.split()[0]}")
    if sys.platform != "win32" or platform.python_implementation() != "CPython" or struct.calcsize("P") * 8 != 64:
        raise RuntimeError("expected 64-bit CPython")
    return f"{sys.version.split()[0]} x64 CPython"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=("cpu", "cuda"), required=True)
    parser.add_argument("--lock", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--course-root", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    os.environ["SMARTRAIN_RUNTIME_MANIFEST"] = str(args.manifest.resolve())
    captured_out = io.StringIO()
    captured_err = io.StringIO()
    # Installer processes inherit the launching user's environment. Never let a custom
    # YOLO_CONFIG_DIR point validation at their existing Ultralytics settings.
    previous_config_dir = os.environ.get("YOLO_CONFIG_DIR")
    previous_autoinstall = os.environ.get("YOLO_AUTOINSTALL")
    with tempfile.TemporaryDirectory(prefix="smartrain-ultralytics-validation-") as config_dir:
        os.environ["YOLO_CONFIG_DIR"] = config_dir
        os.environ["YOLO_AUTOINSTALL"] = "False"
        try:
            with contextlib.redirect_stdout(captured_out), contextlib.redirect_stderr(captured_err):
                report = validate(args.profile, args.lock, args.manifest, args.course_root)
        finally:
            if previous_config_dir is None:
                os.environ.pop("YOLO_CONFIG_DIR", None)
            else:
                os.environ["YOLO_CONFIG_DIR"] = previous_config_dir
            if previous_autoinstall is None:
                os.environ.pop("YOLO_AUTOINSTALL", None)
            else:
                os.environ["YOLO_AUTOINSTALL"] = previous_autoinstall
    report["captured_output"] = (captured_out.getvalue() + captured_err.getvalue())[-16000:]
    serialized = json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        temporary = args.output.with_suffix(args.output.suffix + ".tmp")
        temporary.write_text(serialized, encoding="utf-8")
        os.replace(temporary, args.output)
    sys.stdout.write(serialized)
    sys.stdout.flush()
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
