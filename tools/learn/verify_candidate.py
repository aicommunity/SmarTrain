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

import yaml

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
    edits = {
        "ult_05_export": ("export.py", "default=64", "default=96"),
        "st_03_merge": ("setup_and_merge.py", 'CLASSES = "helmet,vest"', 'CLASSES = "vest"'),
        "st_04_train_cli": ("setup_and_train.py", "default=64", "default=96"),
        "st_06_test_registry": ("setup_and_test.py", "PROMOTE_TO_REGISTRY = False", "PROMOTE_TO_REGISTRY = True"),
    }
    if unit_id in PILOT["EDITS"]:
        relative = workspace.get_unit(unit_id)["project"]["run"]["target"]
        edits[unit_id] = (relative, *PILOT["EDITS"][unit_id])
    if unit_id in edits:
        relative, old, new = edits[unit_id]
        edit(workspace, unit_id, relative, lambda content: content.replace(old, new))
    elif unit_id == "ult_01_dataset":
        edit(workspace, unit_id, "dataset/test/labels/test_8.txt", lambda content: content + "1 0.7421875 0.61328125 0.171875 0.1953125\n")
    elif unit_id == "st_01_workspace":
        edit(workspace, unit_id, "README.md", lambda content: content.replace("source: REPLACE_ME", "source: raw_data")
             .replace("working_data: REPLACE_ME", "working_data: datasets").replace("results: REPLACE_ME", "results: runs"))
    else:
        raise ValueError(f"no explicit transfer solution for {unit_id}")


def contract_refuses(check, project, report):
    conditions = check.get("conditions") or [check]
    try:
        return any(not _evaluate_static(condition, project, report)[0] for condition in conditions)
    except (OSError, ValueError, TypeError, yaml.YAMLError):
        return True  # Missing or malformed evidence is a refusal, never a successful grade.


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
    results = []
    for unit_id, unit in units.items():
        if unit["project"]["interaction"] != "code" or args.only and unit_id not in args.only:
            continue
        root = workspace.create_project(unit_id, "operator")
        try:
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
                practice = run_job(manager, "check", unit_id, args.out)
                record = {"unit_id": unit_id, "practice": True}
            if unit.get("transfer_task"):
                project = Path(practice["result"]["result_path"])
                context = {"stdout": practice.get("log", ""), "learn_execution": {
                    **practice["execution_profile"], "device": "cpu"}}
                check = checks[unit["transfer_task"]]
                assert contract_refuses(check, project, context), "untouched practice passed transfer"
                source = next(project.glob("*.py"), project / "README.md")
                before = source.read_bytes()
                try:
                    source.write_bytes(before + b"\n# harmless acceptance comment\n")
                    assert contract_refuses(check, project, context), "comment-only edit passed transfer"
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
                record.update(transfer=True, negative_contracts=["unchanged_practice", "comment_only", "old_outputs_noop"],
                              result_id=transfer["job_id"])
            results.append(record)
        except Exception as exc:
            results.append({"unit_id": unit_id, "error": f"{type(exc).__name__}: {exc}"})
            print(unit_id, "ERROR", str(exc), flush=True)
        (args.out / "cpu-matrix.json").write_text(json.dumps({"root": str(args.root), "results": results,
            "negative_scope": "contracts on actual practice artifacts; no repeated ML training for negative cases"},
            ensure_ascii=False, indent=2), encoding="utf-8")
    if args.experiment and not any("error" in result for result in results):
        experiment = run_job(manager, "experiment", "ult_02_train", args.out)
        (args.out / "cpu-experiment.json").write_text(json.dumps(experiment, ensure_ascii=False, indent=2), encoding="utf-8")
    if any("error" in result for result in results):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
