"""One local CPU acceptance pass, with explicit receipts and no remote execution."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import runpy
import shutil
import sys
import uuid
from pathlib import Path

from smartrain.core.training.managed_model_resolver import PINNED_MODELS
from smartrain.services.learn.catalog import load_catalog, load_checks
from smartrain.services.learn.checking import _evaluate_static
from smartrain.services.learn.jobs import JobManager
from smartrain.services.learn.run_session import RunSession
from smartrain.services.learn.runner import copy_project, run_command
from smartrain.services.learn.workspace import LearningWorkspace

PILOT = runpy.run_path(str(Path(__file__).resolve().parents[2] / "scripts/learn/pilot_cpu.py"))


def edit(workspace, unit_id, relative, transform):
    code = workspace.read_code(unit_id, "operator", relative)
    changed = transform(code["content"])
    if changed == code["content"]:
        raise ValueError(f"{unit_id}: no change in {relative}")
    workspace.save_code(unit_id, changed, code["sha256"], "operator", relative)


def run_job(manager, kind, unit_id, output):
    return PILOT["run"](manager, unit_id, kind, output)


def transfer_edit(workspace, unit_id):
    relative = PILOT["transfer_target"](unit_id, workspace.get_unit(unit_id))
    edit(workspace, unit_id, relative, lambda content: PILOT["transfer_solution"](unit_id, content))


def contract_refuses(check, project, report):
    conditions = check.get("conditions") or [check]
    if check["kind"] == "cli_workspace_layout":
        conditions = [dict(check, kind="workspace_layout_contract")]
    for condition in conditions:
        try:
            ok, reason = _evaluate_static(condition, project, report)
        except FileNotFoundError:
            return True
        if reason.startswith("unsupported static kind") or report.get("validation_status"):
            raise RuntimeError(reason)
        if not ok:
            return True
    return False


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--only", nargs="*")
    parser.add_argument("--experiment", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.root.exists() and any(args.root.iterdir()):
        parser.error("--root must be an empty test directory")
    args.root.mkdir(parents=True, exist_ok=True)
    os.environ.update(SMART_TRAIN_LEARN_ROOT=str(args.root.resolve()), SMART_TRAIN_LEARN_DEVICE="cpu",
                      SMART_TRAIN_FORCE_NON_INTERACTIVE="1", YOLO_AUTOINSTALL="False")
    model = args.model.resolve()
    if hashlib.sha256(model.read_bytes()).hexdigest() != PINNED_MODELS["yolo11n.pt"]["sha256"]:
        raise ValueError("base checkpoint SHA-256 mismatch")
    cache = args.root / ".smartrain-learn/assets/models"
    cache.mkdir(parents=True, exist_ok=True)
    shutil.copy2(model, cache / "yolo11n.pt")
    workspace = LearningWorkspace(args.root)
    manager = JobManager(workspace, RunSession())
    _, units = load_catalog()
    checks = load_checks()
    if args.only and set(args.only) - {uid for uid, u in units.items() if u["project"]["interaction"] == "code"}:
        parser.error("--only must contain practical unit IDs")
    if args.only and args.experiment and "ult_02_train" not in args.only:
        parser.error("--experiment requires ult_02_train in --only")
    results = []
    skipped = []
    verified = set()
    for unit_id, unit in units.items():
        if args.only and unit_id not in args.only:
            skipped.append(dict(unit_id=unit_id, reason="not_selected"))
            continue
        try:
            root = workspace.create_project(unit_id, "operator")
            quiz = unit["task"] if unit["project"]["interaction"] == "quiz" else unit.get("self_check")
            if quiz:
                answers = {q["id"]: q["correct"] for q in checks[quiz]["questions"]}
                if unit.get("self_check"):
                    prior = workspace.unit_view(unit_id, "operator")["requirements"]
                    mark = workspace.self_check(unit_id, "operator", answers)
                    if not mark["ok"] or prior != workspace.unit_view(unit_id, "operator")["requirements"]:
                        raise AssertionError("Self-check failed or changed practice marks")
                else:
                    mark = workspace.run_check(unit_id=unit_id, track="operator", answers=answers)
                    if not mark["ok"] or len(mark["diagnostics"]) != 6:
                        raise AssertionError("Introductory quiz failed")
                    results.append(dict(unit_id=unit_id, quiz=True))
                verified.add(quiz)
                if unit["project"]["interaction"] == "quiz":
                    continue
            if unit_id in PILOT["APPLIED"]["IDS"]:
                results.append(PILOT["APPLIED"]["practice"](workspace, manager, unit_id, args.out,
                                                            PILOT["run"], factor="epochs" if unit_id == "own_02_compare" else "conf"))
                verified.add(unit["task"])
                continue
            if unit_id == "ult_01_dataset":
                edit(workspace, unit_id, "dataset/data.yaml", lambda content: content.replace("path: REPLACE_ME", "path: .").replace("val: broken/images", "val: val/images"))
            if unit_id == "project_capstone":
                PILOT["project"](workspace, manager, args.out)
                record = {"unit_id": unit_id, "project": workspace.unit_view(unit_id)["project_runs"]}
            else:
                if unit.get("programming"):
                    edit(workspace, unit_id, "solution.py", lambda _: PILOT["FIXTURES"]["SOLUTIONS"][unit_id])
                if unit_id == "st_05_analyze":
                    run_job(manager, "run", unit_id, args.out)
                run_job(manager, "check", unit_id, args.out)
                record = {"unit_id": unit_id, "practice": True}
            if unit.get("transfer_task"):
                check = checks[unit["transfer_task"]]
                PILOT["run"](manager, unit_id, "check", args.out, reject=True)
                source = root / PILOT["transfer_target"](unit_id, unit)
                before = source.read_bytes()
                try:
                    # YOLO labels have no comment syntax. A trailing space
                    # leaves the same helmet rows without touching data.yaml.
                    source.write_bytes(before.rstrip() + b" \n" if unit_id == "ult_01_dataset"
                                       else before + b"\n# harmless acceptance comment\n")
                    PILOT["run"](manager, unit_id, "check", args.out, reject=True)
                finally:
                    source.write_bytes(before)
                scratch = args.root / ".scratch" / uuid.uuid4().hex[:8]
                manifest = unit["project"]
                copied = copy_project(root, scratch, project_dirname="p", clean_paths=manifest.get("check_clean_paths", []),
                                      include_patterns=[*manifest.get("editable_files", []), *manifest.get("support_files", []),
                                                        *manifest.get("input_patterns", [])])
                empty = run_command([sys.executable, "-c", "pass"], cwd=copied, timeout_sec=10)
                assert empty["ok"] and contract_refuses(check, copied, {"stdout": ""}), "old outputs passed without execution"
                shutil.rmtree(scratch)
                transfer_edit(workspace, unit_id)
                transfer = run_job(manager, "check", unit_id, args.out)
                assert workspace.unit_view(unit_id)["mastered"]
                edit_kind = "whitespace_only" if unit_id == "ult_01_dataset" else "comment_only"
                record.update(transfer=True, negative_contracts=["unchanged_practice", edit_kind, "old_outputs_noop"],
                              result_id=transfer["job_id"])
            verified.add(unit["task"])
            if unit.get("transfer_task"):
                verified.add(unit["transfer_task"])
            results.append(record)
        except Exception as exc:
            results.append({"unit_id": unit_id, "error": f"{type(exc).__name__}: {exc}"})
            print(unit_id, "ERROR", str(exc), flush=True)
    remaining = sorted(set(checks) - verified)
    if not args.only and remaining:
        results.append({"error": f"Missing checks: {remaining}"})
    (args.out / "cpu-matrix.json").write_text(json.dumps({"root": str(args.root), "results": results,
        "verified_checks": sorted(verified), "skipped": skipped,
        "negative_scope": "two transfer checks and a no-op on a clean copy"}, ensure_ascii=False, indent=2), encoding="utf-8")
    if args.experiment and not any("error" in result for result in results):
        experiment = run_job(manager, "experiment", "ult_02_train", args.out)
        (args.out / "cpu-experiment.json").write_text(json.dumps(experiment, ensure_ascii=False, indent=2), encoding="utf-8")
    if any("error" in result for result in results):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
