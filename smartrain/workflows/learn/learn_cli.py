"""CLI for smartrain learn."""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import sys
from pathlib import Path

from smartrain.cli_entrypoints.support.cli_argparse import CliArgumentParser
from smartrain.services.learn import LEARN_NO_BROWSER_ENV
from smartrain.services.learn.demo_dataset import seed_demo_into_workspace
from smartrain.services.learn.jobs import WorkspaceJobLease
from smartrain.services.learn.workspace import LearningError, LearningWorkspace, resolve_learn_root


def _add_common(sp: argparse.ArgumentParser) -> None:
    # Absent options on the subparser must not overwrite those supplied before it.
    sp.add_argument("--root", default=argparse.SUPPRESS, help="Learn root directory (or SMART_TRAIN_LEARN_ROOT)")
    sp.add_argument("--json", action="store_true", default=argparse.SUPPRESS, help="JSON output where applicable")


def build_arg_parser() -> argparse.ArgumentParser:
    p = CliArgumentParser(prog="smartrain learn", description="Offline SmarTrain learning course")
    _add_common(p)
    p.set_defaults(root=None, json=False)
    sub = p.add_subparsers(dest="cmd")

    list_p = sub.add_parser("list", help="List units for current track")
    _add_common(list_p)
    show = sub.add_parser("show", help="Show unit details")
    _add_common(show)
    show.add_argument("unit_id")
    start = sub.add_parser("start", help="Create/open unit project")
    _add_common(start)
    start.add_argument("unit_id")
    check = sub.add_parser("check", help="Run practice/transfer check")
    _add_common(check)
    check.add_argument("task_id", nargs="?", default=None)
    check.add_argument("--device", default=None, help="cpu|0|cuda:0|auto")
    check.add_argument("--answers", default=None, help="JSON file mapping question IDs to option IDs")
    for action in ("upgrade", "probe", "run"):
        action_p = sub.add_parser(action, help={"upgrade": "Перезачёт прежних этапов",
                                  "probe": "Быстрая проверка функций", "run": "Запуск программы"}[action])
        _add_common(action_p)
        action_p.add_argument("unit_id")
        if action == "upgrade":
            action_p.add_argument("--apply", action="store_true", help="Создать обновлённую попытку")
        if action == "run":
            action_p.add_argument("--mode", choices=["full", "analyze"])
            action_p.add_argument("--source-job")
            action_p.add_argument("--device", default="cpu")
    hint = sub.add_parser("hint", help="Reveal next hint for current unit")
    _add_common(hint)
    track = sub.add_parser("track", help="Select a saved progress profile (operator or engineer). Both use the same course.")
    _add_common(track)
    track.add_argument("name", choices=["operator", "engineer"])
    seed = sub.add_parser("seed-demo", help="Seed demo dataset into a workspace")
    _add_common(seed)
    seed.add_argument("--workspace", default=None)
    seed.add_argument("--force", action="store_true")
    path_p = sub.add_parser("path", help="Print learn root")
    _add_common(path_p)
    doctor = sub.add_parser("doctor", help="Environment and catalog doctor")
    _add_common(doctor)
    doctor.add_argument("--prefetch", action="store_true", help="Download pinned course models into the Learn cache")
    demo = sub.add_parser("demo", help="Run a fixed, non-assessed course demonstration")
    _add_common(demo)
    demo.add_argument("demo_id", choices=["yolo_info"])
    status = sub.add_parser("status", help="Progress status")
    _add_common(status)
    pilot = sub.add_parser("pilot", help="Pilot journal: on|off|status|export|report")
    _add_common(pilot)
    pilot.add_argument("action", choices=["on", "off", "status", "export", "report"])
    pilot.add_argument("files", nargs="*", help="report: exported journals, one file per learner")
    pilot.add_argument("--out", default=None, help="export: where to write the journal copy")
    pilot.add_argument("--idle-cap", type=float, default=20.0,
                       help="report: longest pause between events counted as time on a lesson, minutes")
    ui = sub.add_parser("ui", help="Start local learning helper UI")
    _add_common(ui)
    ui.add_argument("--port", type=int, default=8765, help="Local HTTP port for the helper UI")
    ui.add_argument("--no-browser", action="store_true", help="Do not open the browser automatically")
    ui.add_argument("--bind", default="127.0.0.1", help="Local access only (127.0.0.1 or localhost)")
    ui.add_argument("--launcher-ready", action="store_true",
                    help="Print a single machine-readable readiness line for the Windows launcher")
    return p


def _print(data, as_json: bool) -> None:
    if as_json:
        print(json.dumps(data, ensure_ascii=False, indent=2))
    elif isinstance(data, dict):
        for key, value in data.items():
            print(f"{key}: {value}")
    else:
        print(data)


def _pilot(ws: LearningWorkspace, args: argparse.Namespace, as_json: bool) -> None:
    from smartrain.services.learn.activity import pilot_report

    if args.action in {"on", "off"}:
        _print(ws.set_activity_enabled(args.action == "on"), as_json)
        return
    journal = ws.activity_journal
    if args.action == "status":
        _print({"activity_enabled": bool(ws.load_progress().get("activity_enabled")),
                "journal": str(journal.path), "events": journal.count()}, as_json)
        return
    if args.action == "export":
        rows = journal.export()
        out = Path(args.out or "learn-pilot-activity.jsonl")
        out.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
        _print({"exported_events": len(rows), "file": str(out)}, as_json)
        return
    learners = []
    for name in args.files or [str(journal.path)]:
        rows = []
        for line in Path(name).read_text(encoding="utf-8").splitlines():
            if line.strip():
                rows.append(json.loads(line))
        learners.append(rows)
    catalog = {unit["id"]: unit for unit in ws.list_units()}
    report = pilot_report(learners, catalog, idle_cap_seconds=max(1.0, float(args.idle_cap)) * 60)
    if as_json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return
    print(f"Учеников: {report['learners']}; пауза между событиями учитывается не дольше {report['idle_cap_minutes']} мин.")
    print("Для расчёта длительности нужны три полных наблюдения на одном типе устройства.")
    print(f"{'урок':24s} {'устр.':5s} {'n':>2s} {'учтено':>6s} {'всего':>6s} {'актив.':>6s} {'ожид.':>6s} {'каталог':>7s} {'предл.':>6s}")
    for row in report["lessons"]:
        print(f"{row['unit_id']:24s} {row['device']:5s} {row['learners']:>2d} {row['eligible_learners']:>6d} {row['median_minutes']:>6.1f} "
              f"{row['median_active_minutes']:>6.1f} {row['median_wait_minutes']:>6.1f} "
              f"{str(row['catalog_minutes'] or '—'):>7s} {str(row['suggested_minutes'] or '—'):>6s}")


def main(argv: list[str] | None = None) -> None:
    argv = list(sys.argv[1:] if argv is None else argv)
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    readiness_stream = None
    if args.cmd == "ui" and bool(args.launcher_ready):
        # CLI workspace coordination may emit informational messages. Reserve stdout for the launcher protocol.
        readiness_stream = sys.__stdout__
        sys.stdout = sys.stderr
    root = resolve_learn_root(getattr(args, "root", None))
    ws = LearningWorkspace(root)
    as_json = bool(args.json)
    cmd = args.cmd

    try:
        if cmd is None or cmd == "status":
            # Stage 2: bare `learn` with TTY opens UI unless disabled
            if cmd is None and sys.stdin.isatty() and not as_json:
                no_browser_env = (os.environ.get(LEARN_NO_BROWSER_ENV) or "").strip().lower() in {
                    "1",
                    "true",
                    "yes",
                    "on",
                }
                if not no_browser_env:
                    from smartrain.services.learn.http_service import start_learning_ui

                    start_learning_ui(ws, port=8765, open_browser=True, bind="127.0.0.1")
                    return
            _print(ws.status(), as_json)
            return
        if cmd == "upgrade":
            progress = ws.load_progress()
            track = progress["track"]
            attempt = progress["active_attempts"].get(f"{track}:{args.unit_id}")
            plan = ws.upgrade(args.unit_id, track, attempt)
            if args.apply:
                plan = ws.upgrade(args.unit_id, track, attempt, preview=False, expected=plan["plan"])
            _print(plan, as_json)
            return
        if cmd in ("run", "probe"):
            import time

            from smartrain.services.learn.jobs import JobManager
            from smartrain.services.learn.run_session import RunSession
            manager = JobManager(ws, RunSession(ws.state_dir / "inspector.json"))
            job = manager.start(cmd, args.unit_id, ws.load_progress()["track"],
                                project_mode=getattr(args, "mode", None), device=getattr(args, "device", "cpu"),
                                source_job_id=getattr(args, "source_job", None))
            try:
                while job["state"] in ("running", "queued"):
                    time.sleep(0.25)
                    job = manager.get(job["job_id"])
            except KeyboardInterrupt:
                manager.cancel(job["job_id"])
                raise
            detail = f"{job['job_id']} {job['detail']}"
            if ws.get_unit(args.unit_id)["category"] in {"real", "independent"} and job.get("log"):
                detail += "\n" + job["log"].strip().splitlines()[-1]
            _print(job if as_json else detail, as_json)
            if job["state"] != "passed":
                raise SystemExit(1)
            return
        if cmd == "list":
            units = ws.list_units()
            if as_json:
                print(json.dumps(units, ensure_ascii=False, indent=2))
            else:
                for unit in units:
                    flags = []
                    if unit["needs_recheck"]:
                        flags.append("needs_recheck")
                    elif unit["mastered"]:
                        flags.append("mastered")
                    elif unit["completed"]:
                        flags.append("completed")
                    mark = f" [{', '.join(flags)}]" if flags else ""
                    print(f"{unit['id']:24s} {unit['title']}{mark}")
            return
        if cmd == "show":
            _print(ws.unit_view(args.unit_id), as_json)
            return
        if cmd == "start":
            folder = ws.create_project(args.unit_id)
            ws.record_activity("unit_opened", track=ws.load_progress()["track"], unit_id=args.unit_id)
            view = ws.unit_view(args.unit_id)
            payload = {"project": str(folder), "unit": view}
            if as_json:
                print(json.dumps(payload, ensure_ascii=False, indent=2))
            else:
                print(f"Project: {folder}")
                print(f"Task: {view.get('task_id')}")
                if view.get("assignment"):
                    print(view["assignment"][:500])
            return
        if cmd == "check":
            answers = None
            if args.answers:
                try:
                    answers = json.loads(Path(args.answers).read_text(encoding="utf-8"))
                except (OSError, json.JSONDecodeError) as exc:
                    raise LearningError(f"Не удалось прочитать файл ответов: {exc}") from exc
                if not isinstance(answers, dict):
                    raise LearningError("Файл --answers должен содержать объект JSON question_id → option_id")
            progress = ws.load_progress()
            current_unit = progress["tracks"][progress["track"]].get("current_unit")
            current_view = ws.unit_view(current_unit) if current_unit else None
            if current_view and current_view.get("interaction") == "quiz" and answers is None:
                questions = current_view.get("quiz_questions") or []
                sample = {question["id"]: (question.get("options") or [{"id": "a"}])[0]["id"]
                          for question in questions}
                payload = {"status": "answers_required", "unit_id": current_unit,
                           "questions": questions, "example": sample}
                _print(payload, as_json)
                if not as_json:
                    print("Сохраните выбранные варианты в JSON и передайте их через --answers <file.json>.")
                raise SystemExit(2)
            with WorkspaceJobLease(ws, "cli-check"):
                result = ws.run_check(args.task_id, device=args.device, answers=answers)
            if as_json:
                print(json.dumps(result, ensure_ascii=False, indent=2))
            else:
                print(f"learn.device={result.get('device')}")
                print(f"task={result.get('task_id')} status={result.get('status')} ok={result.get('ok')}")
                print(result.get("detail"))
                if result.get("success"):
                    print(result["success"])
                if result.get("stderr_tail"):
                    print(result["stderr_tail"][-400:])
            raise SystemExit(0 if result.get("ok") or result.get("skipped") else 1)
        if cmd == "hint":
            _print(ws.reveal_hint(), as_json)
            return
        if cmd == "track":
            _print(ws.set_track(args.name), as_json)
            return
        if cmd == "seed-demo":
            target = Path(args.workspace).resolve() if args.workspace else Path.cwd()
            path = seed_demo_into_workspace(target, force=bool(args.force))
            _print({"seeded": str(path)}, as_json)
            return
        if cmd == "path":
            _print({"root": str(root)}, as_json)
            return
        if cmd == "pilot":
            _pilot(ws, args, as_json)
            return
        if cmd == "doctor":
            # Ultralytics may announce settings creation on a fresh machine.
            # Keep those messages visible without mixing them into the JSON.
            with contextlib.redirect_stdout(sys.stderr) if as_json else contextlib.nullcontext():
                doc = ws.doctor(prefetch=bool(args.prefetch))
            _print(doc, as_json)
            raise SystemExit(0 if doc.get("ok") else 2)
        if cmd == "demo":
            unit = ws.get_unit("yolo_01_overview")
            if args.demo_id not in (unit.get("demos") or []):
                raise LearningError("Демонстрация не зарегистрирована в каталоге курса")
            status = {item["id"]: item for item in ws.available_demos(unit)}.get(args.demo_id, {})
            if not status.get("ready"):
                raise LearningError(status.get("message", "Модель демонстрации не подготовлена"))
            from smartrain.services.learn.demo_worker import run_demo_process

            try:
                report = run_demo_process(args.demo_id, root)
            except RuntimeError as exc:
                raise LearningError(str(exc)) from exc
            if as_json:
                print(json.dumps(report, ensure_ascii=False, indent=2))
            else:
                print(f"Модель: {report['model']} · задача: {report['task']}")
                print(f"Классов: {report['class_count']} · слоёв: {report['layers']} · параметров: {report['parameters']}")
                print(f"Источник: {report['source']['version']} · лицензия {report['source']['license']}")
                print("Классы: " + ", ".join(report["names"].values()))
            return
        if cmd == "ui":
            from smartrain.services.learn.http_service import start_learning_ui

            open_browser = not bool(args.no_browser)
            if (os.environ.get(LEARN_NO_BROWSER_ENV) or "").strip().lower() in {"1", "true", "yes", "on"}:
                open_browser = False
            try:
                start_learning_ui(ws, port=int(args.port), open_browser=open_browser, bind=str(args.bind),
                                  launcher_ready=bool(args.launcher_ready), readiness_stream=readiness_stream)
            finally:
                if readiness_stream is not None:
                    sys.stdout = readiness_stream
            return
        parser.print_help()
    except LearningError as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        raise SystemExit(2) from exc


if __name__ == "__main__":
    main()
