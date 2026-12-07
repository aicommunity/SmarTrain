"""Declarative learn checks."""

from __future__ import annotations

import importlib.util
import json
import re
import sys
from pathlib import Path
from typing import Any

import yaml

from smartrain.services.learn.catalog import load_checks
from smartrain.services.learn.device_policy import resolve_learn_device, should_skip_cuda_check
from smartrain.services.learn.runner import cleanup_dir, copy_project, run_command, run_python_script

# exit semantics: 0 ok, 1 fail, 2 error, 3 timeout, 4 skipped
STATUS_OK = 0
STATUS_FAIL = 1
STATUS_ERROR = 2
STATUS_TIMEOUT = 3
STATUS_SKIPPED = 4


def _glob_exists(root: Path, pattern: str) -> bool:
    direct = root / pattern
    if direct.exists():
        return True
    return any(root.glob(pattern))


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _json_path_get(data: Any, dotted: str) -> Any:
    cur = data
    for part in dotted.split("."):
        if isinstance(cur, dict) and part in cur:
            cur = cur[part]
        else:
            raise KeyError(dotted)
    return cur


def _dataset_valid(root: Path, dataset_rel: str) -> tuple[bool, str]:
    ds = root / dataset_rel
    if not ds.is_dir():
        return False, f"dataset missing: {dataset_rel}"
    yaml_path = ds / "data.yaml"
    if not yaml_path.is_file():
        return False, "data.yaml missing"
    pairs = 0
    for split in ("train", "val", "test"):
        images = ds / split / "images"
        labels = ds / split / "labels"
        if not images.is_dir() or not labels.is_dir():
            continue
        for img in list(images.glob("*.jpg")) + list(images.glob("*.png")):
            label = labels / (img.stem + ".txt")
            if label.is_file():
                pairs += 1
    if pairs <= 0:
        return False, "no image/label pairs"
    return True, f"pairs={pairs}"


def _evaluate_static(check: dict[str, Any], project: Path, report: dict[str, Any]) -> tuple[bool, str]:
    kind = check["kind"]
    if kind == "file_exists":
        rel = str(check.get("path") or "")
        ok = (project / rel).is_file()
        return ok, "file present" if ok else f"missing {rel}"
    if kind == "path_glob":
        pattern = str(check.get("pattern") or "")
        ok = _glob_exists(project, pattern)
        return ok, "glob matched" if ok else f"no match for {pattern}"
    if kind == "yaml_key_equals":
        rel = str(check.get("path") or "data.yaml")
        key = str(check.get("key") or "")
        expected = check.get("expected")
        data = yaml.safe_load((project / rel).read_text(encoding="utf-8")) or {}
        actual = data.get(key) if isinstance(data, dict) else None
        # names may be list
        ok = actual == expected
        return ok, f"{key}={actual!r}"
    if kind == "json_path_exists":
        rel = str(check.get("path") or "")
        dotted = str(check.get("json_path") or "")
        data = _read_json(project / rel)
        try:
            _json_path_get(data, dotted)
            return True, f"found {dotted}"
        except KeyError:
            return False, f"missing {dotted}"
    if kind == "json_path_equals":
        rel = str(check.get("path") or "")
        dotted = str(check.get("json_path") or "")
        expected = check.get("expected")
        data = _read_json(project / rel)
        try:
            actual = _json_path_get(data, dotted)
        except KeyError:
            return False, f"missing {dotted}"
        ok = actual == expected
        return ok, f"{dotted}={actual!r}"
    if kind == "dataset_valid":
        return _dataset_valid(project, str(check.get("dataset") or "dataset"))
    if kind == "stdout_contains":
        expected = str(check.get("expected") or "")
        text = report.get("stdout") or ""
        ok = expected in text
        return ok, "stdout matched" if ok else f"stdout missing {expected!r}"
    if kind == "stdout_equals":
        expected = str(check.get("expected") or "")
        text = (report.get("stdout") or "").strip()
        ok = text == expected.strip()
        return ok, "stdout equals" if ok else "stdout mismatch"
    if kind == "project_review":
        readme = project / str(check.get("readme") or "README.md")
        if not readme.is_file():
            return False, "README.md missing"
        min_chars = int(check.get("min_readme_chars") or 40)
        if len(readme.read_text(encoding="utf-8").strip()) < min_chars:
            return False, "README too short"
        for pattern in check.get("expect_files") or []:
            if not _glob_exists(project, str(pattern)):
                return False, f"missing artifact {pattern}"
        return True, "project review ok"
    return False, f"unsupported static kind {kind}"


def _run_function_returns(check: dict[str, Any], project: Path) -> tuple[bool, str, dict[str, Any]]:
    script = project / str(check.get("script") or "main.py")
    func_name = str(check.get("function") or "")
    expected = check.get("expected")
    args = list(check.get("args") or [])
    spec = importlib.util.spec_from_file_location("learn_check_mod", script)
    if spec is None or spec.loader is None:
        return False, "cannot load script", {}
    mod = importlib.util.module_from_spec(spec)
    sys.modules["learn_check_mod"] = mod
    try:
        spec.loader.exec_module(mod)
        fn = getattr(mod, func_name)
        actual = fn(*args)
    except Exception as exc:  # noqa: BLE001
        return False, f"function error: {exc}", {}
    finally:
        sys.modules.pop("learn_check_mod", None)
    ok = actual == expected
    return ok, f"{func_name}()={actual!r}", {"return_value": actual}


def _expect_files_ok(project: Path, patterns: list[Any]) -> tuple[bool, str]:
    for pattern in patterns:
        if not _glob_exists(project, str(pattern)):
            return False, f"missing {pattern}"
    return True, "artifacts ok"


def check_task(
    task_id: str,
    project_dir: Path | str,
    *,
    device: str | None = None,
    timeout_sec: float | None = None,
    record_workdir: bool = False,
) -> dict[str, Any]:
    checks = load_checks()
    if task_id not in checks:
        return {
            "task_id": task_id,
            "status": STATUS_ERROR,
            "ok": False,
            "skipped": False,
            "detail": f"unknown task {task_id}",
            "device": None,
        }
    check = checks[task_id]
    resolved = resolve_learn_device(device, check=check)
    skip, skip_reason = should_skip_cuda_check(check, resolved)
    if skip:
        return {
            "task_id": task_id,
            "status": STATUS_SKIPPED,
            "ok": True,
            "skipped": True,
            "detail": skip_reason,
            "device": resolved,
            "success": check.get("success"),
        }

    project = Path(project_dir).resolve()
    kind = check["kind"]
    timeout = float(timeout_sec if timeout_sec is not None else check.get("timeout_sec") or 120)
    work = copy_project(project)
    report: dict[str, Any] = {"stdout": "", "stderr": "", "exit_code": None}
    try:
        env_extra = {
            "SMART_TRAIN_LEARN_DEVICE": resolved,
            "SMART_TRAIN_WORKSPACE": str(work),
            "SMART_TRAIN_FORCE_NON_INTERACTIVE": "1",
        }

        if kind in {
            "file_exists",
            "path_glob",
            "yaml_key_equals",
            "json_path_exists",
            "json_path_equals",
            "dataset_valid",
            "project_review",
        }:
            ok, detail = _evaluate_static(check, work, report)
            status = STATUS_OK if ok else STATUS_FAIL
            return _result(task_id, check, resolved, status, ok, detail, report, work if record_workdir else None)

        if kind == "function_returns":
            ok, detail, extra = _run_function_returns(check, work)
            report.update(extra)
            status = STATUS_OK if ok else STATUS_FAIL
            return _result(task_id, check, resolved, status, ok, detail, report, None)

        if kind in {"stdout_contains", "stdout_equals"}:
            script = work / str(check.get("script") or "main.py")
            run = run_python_script(script, cwd=work, timeout_sec=timeout, env_extra=env_extra)
            report.update(run)
            if run.get("timeout"):
                return _result(task_id, check, resolved, STATUS_TIMEOUT, False, run["error"], report, None)
            ok, detail = _evaluate_static(check, work, report)
            status = STATUS_OK if ok else STATUS_FAIL
            return _result(task_id, check, resolved, status, ok, detail, report, None)

        if kind in {"cli_exit_code", "cli_stdout_contains"}:
            argv = [str(x) for x in (check.get("argv") or [])]
            if not argv:
                return _result(task_id, check, resolved, STATUS_ERROR, False, "argv missing", report, None)
            cmd = [sys.executable, "-m", "smartrain", *argv]
            run = run_command(cmd, cwd=work, timeout_sec=timeout, env_extra=env_extra)
            report.update(run)
            if run.get("timeout"):
                return _result(task_id, check, resolved, STATUS_TIMEOUT, False, run["error"], report, None)
            if kind == "cli_exit_code":
                expected = int(check.get("expected_exit") or 0)
                ok = int(run.get("exit_code") or 0) == expected
                detail = f"exit={run.get('exit_code')}"
            else:
                needle = str(check.get("expected") or "")
                ok = needle in (run.get("stdout") or "") or needle in (run.get("stderr") or "")
                detail = "stdout matched" if ok else f"missing {needle!r}"
            # optional artifacts after CLI
            if ok and check.get("expect_files"):
                ok2, detail2 = _expect_files_ok(work, list(check.get("expect_files") or []))
                ok = ok and ok2
                detail = detail2 if not ok2 else detail
            # copy artifacts back for subsequent local inspection? not required
            status = STATUS_OK if ok else STATUS_FAIL
            # Persist CLI side effects into original project for smartrain units
            if ok and check.get("sync_back"):
                _sync_back(work, project)
            return _result(task_id, check, resolved, status, ok, detail, report, None)

        if kind in {"script_and_artifacts", "metrics_threshold"}:
            script_name = str(check.get("script") or "train.py")
            script = work / script_name
            if not script.is_file():
                return _result(task_id, check, resolved, STATUS_FAIL, False, f"missing {script_name}", report, None)
            extra_args = [str(x) for x in (check.get("script_args") or [])]
            run = run_python_script(
                script,
                cwd=work,
                timeout_sec=timeout,
                env_extra=env_extra,
                extra_args=extra_args,
            )
            report.update(run)
            if run.get("timeout"):
                return _result(task_id, check, resolved, STATUS_TIMEOUT, False, run["error"], report, None)
            if not run.get("ok"):
                detail = (run.get("stderr") or run.get("stdout") or "script failed")[-500:]
                return _result(task_id, check, resolved, STATUS_FAIL, False, detail, report, None)
            ok, detail = _expect_files_ok(work, list(check.get("expect_files") or []))
            if ok and kind == "metrics_threshold":
                # Soft: if metrics file exists, try mAP >= min_map (default 0)
                metrics_glob = str(check.get("metrics_glob") or "runs/**/results.csv")
                min_map = float(check.get("min_map") or 0.0)
                matched = list(work.glob(metrics_glob))
                if matched and min_map > 0:
                    # best-effort parse last row map50
                    text = matched[0].read_text(encoding="utf-8", errors="replace")
                    ok_map = True
                    if "map50" in text.lower() or "mAP50" in text:
                        nums = re.findall(r"([0-9]*\.?[0-9]+)", text.splitlines()[-1])
                        if nums:
                            try:
                                ok_map = float(nums[0]) >= min_map
                            except ValueError:
                                ok_map = True
                    ok = ok and ok_map
                    detail = "metrics ok" if ok else "metrics below threshold"
            if ok:
                _sync_back(work, project)
            status = STATUS_OK if ok else STATUS_FAIL
            return _result(task_id, check, resolved, status, ok, detail, report, None)

        return _result(task_id, check, resolved, STATUS_ERROR, False, f"unknown kind {kind}", report, None)
    finally:
        cleanup_dir(work)


def _sync_back(work: Path, project: Path) -> None:
    import shutil

    for item in work.iterdir():
        dest = project / item.name
        if item.is_dir():
            if dest.exists():
                shutil.rmtree(dest, ignore_errors=True)
            shutil.copytree(item, dest)
        else:
            shutil.copy2(item, dest)


def _result(
    task_id: str,
    check: dict[str, Any],
    device: str,
    status: int,
    ok: bool,
    detail: str,
    report: dict[str, Any],
    workdir: Path | None,
) -> dict[str, Any]:
    out = {
        "task_id": task_id,
        "kind": check.get("kind"),
        "status": status,
        "ok": bool(ok) and status == STATUS_OK,
        "skipped": status == STATUS_SKIPPED,
        "detail": detail,
        "device": device,
        "success": check.get("success") if status == STATUS_OK else None,
        "stdout_tail": (report.get("stdout") or "")[-1000:],
        "stderr_tail": (report.get("stderr") or "")[-1000:],
        "exit_code": report.get("exit_code"),
    }
    if workdir is not None:
        out["workdir"] = str(workdir)
    return out
