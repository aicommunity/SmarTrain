"""Migrate local evidence once, without starting old code or modifying lesson files."""
from __future__ import annotations

import re

from . import credits
from .practice_data import read
from .safe_paths import is_link_or_junction

# Published programme, independent of the current order and the menu.
# Each tuple holds the exercise, practice and (when present) transfer version.
EDITION_14 = {
    "ml_01_neural_networks": (5, 2, None),
    "ml_01b_training": (4, 3, None),
    "ml_02_vision_tasks": (6, 2, None),
    "yolo_01_overview": (6, 2, None),
    "ult_01_dataset": (5, 2, 4),
    "ult_02_train": (7, 6, 6),
    "ult_03_val": (8, 6, 6),
    "ult_04_predict": (9, 7, 7),
    "ult_05_export": (6, 5, 5),
    "st_01_workspace": (2, 1, 2),
    "st_02_scan": (6, 3, 3),
    "st_03_merge": (5, 1, 2),
    "st_04_train_cli": (7, 5, 5),
    "st_05_analyze": (7, 6, 6),
    "st_06_test_registry": (6, 5, 5),
    "lab_01_prep": (4, 3, 3),
    "lab_02_knobs": (8, 6, 6),
    "project_capstone": (7, 6, None),
}
EDITION_13 = {**EDITION_14, **{uid: (v, c, c) for uid, (v, c) in credits.LEGACY.items()},
              credits.PROJECT: (6, 5, None)}
QUIZ_EDITIONS = {"ml_01_neural_networks": 2, "ml_01b_training": 2, "ml_02_vision_tasks": 3,
                 "yolo_01_overview": 2}


def _historical(workspace, data, track, edition):
    mastered = set(data["tracks"][track]["mastered"])
    confirmed = []
    for uid, (version, practice, transfer) in edition.items():
        key = f"{track}:{uid}"
        receipt = data["verified_files"].get(key, {})
        attempt = receipt.get("attempt_id")
        # A final receipt proves the recorded completion under the old rules.
        # It never creates a practice receipt for the active solution.
        unit = workspace.units[uid]
        if (uid in mastered and attempt and any(a.get("id") == attempt for a in data["attempts"].get(key, []))
                and receipt.get("result_id") and receipt.get("input_fingerprint")
                and receipt.get("unit_version") == version
                and receipt.get("task_id") == unit["transfer_task" if transfer else "task"]
                and (not transfer or receipt.get("phase") == "transfer")
                and receipt.get("check_version") == (transfer or practice)
                and receipt.get("editorial_version", 1) == QUIZ_EDITIONS.get(uid, 1)):
            confirmed.append(uid)
        elif uid in mastered and transfer:
            # A later practice in another attempt may have overwritten the
            # single route-level receipt in either published release.
            for record in data["attempts"].get(key, []):
                ident = record["id"]
                proof = data["requirements"].get(ident, {}).get("transfer", {})
                if (proof.get("unit_version") == version and proof.get("version") == transfer
                        and proof.get("job_id") and proof.get("source_attempt") == ident):
                    confirmed.append(uid)
                    break
    return confirmed


def _import_pair(workspace, data, folder):
    job = read(folder, "job.json")
    uid, track, attempt = job["unit_id"], job["track"], job["attempt_id"]
    key = f"{track}:{uid}"
    if uid not in EDITION_14 or track not in data["tracks"]:
        return
    version, practice, transfer = EDITION_14[uid]
    if not transfer or job.get("kind") == "code":
        return
    phase = job["phase"]
    job_id = job["job_id"]
    unit = workspace.units[uid]
    if (phase not in credits.PHASES or not attempt
            or not any(a.get("id") == attempt for a in data["attempts"].get(key, []))
            or not re.fullmatch("[a-f0-9]{32}", job_id) or not job_id.startswith(folder.name)
            or job["unit_version"] != version
            or job["task_id"] != unit["task" if phase == "practice" else "transfer_task"]
            or job["check_version"] != (practice if phase == "practice" else transfer)):
        return
    if data.get("reset_at") or (workspace.state_dir / "jobs" / (job_id + ".json")).exists():
        meta = read(workspace.state_dir, f"jobs/{job_id}.json")
        if (meta["created_at"] <= data.get("reset_at", 0) or meta["state"] != "passed"
                or meta["kind"] != "check" or meta["attempt_id"] != attempt):
            return
    report = read(folder, "p/learn-result.json")
    for field in ("job_id", "track", "unit_id", "attempt_id", "check_version", "task_id", "phase"):
        if job[field] != report[field]:
            return
    if (report["exercise_version"] != version or not job["input_fingerprint"]
            or report["inputs"]["source_fingerprint"] != job["input_fingerprint"]):
        return
    for state in (job, report["observations"]):
        if not state["ok"] or state["status"] != 0 or state["skipped"] or state["stale"] or state["exit_code"] != 0:
            return
    entry = dict(source="archive", source_attempt=attempt, job_id=job_id, unit_version=version,
                 version=job["check_version"], fingerprint=job["input_fingerprint"],
                 date=(folder / "job.json").stat().st_mtime)
    if phase == "practice" and uid not in credits.LEGACY:
        entry["practice_inputs"] = workspace._practice_inputs(folder / "p", unit)
    if uid in credits.LEGACY:
        # Direct 0.0.14 CLI checks sometimes predate registration of the
        # attempt, leaving a valid snapshot but no first practice receipt.
        # Never turn such a snapshot into a separate code assessment.
        existing = data["requirements"].get(attempt, {})
        if not existing.get("code") or phase in existing:
            return
    evidence = data["requirements"].setdefault(attempt, {})
    old = evidence.get(phase)
    if not old or old.get("source") == entry["source"] and old["date"] < entry["date"]:
        evidence[phase] = entry


def upgrade_programme(workspace, data):
    results = workspace.state_dir / "results"
    if results.is_dir() and not is_link_or_junction(results):
        for folder in results.iterdir():
            if not re.fullmatch(r"[a-f0-9]{8,32}", folder.name) or is_link_or_junction(folder):
                continue
            try:
                _import_pair(workspace, data, folder)
            except (OSError, KeyError, TypeError, ValueError, AttributeError):
                # Missing or corrupt snapshots cannot supply credit.
                continue
    history = data.setdefault("programme_history", {})
    for track, state in data["tracks"].items():
        if not state["completed"] and not state["mastered"]:
            continue
        current = _historical(workspace, data, track, EDITION_14)
        earlier = _historical(workspace, data, track, EDITION_13)
        if len(earlier) == len(current):
            version, confirmed = "0.0.13–0.0.14", current
        else:
            version, confirmed = ("0.0.13", earlier) if len(earlier) > len(current) else ("0.0.14", current)
        missing = [uid for uid in EDITION_14 if uid not in confirmed]
        history[track] = dict(version=version, total=len(EDITION_14), confirmed=confirmed,
                              complete=not missing, unconfirmed=missing)
    data["programme_revision"] = 2
