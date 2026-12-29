"""Asynchronous run/check job coordinator for a single learn workspace.

The local job and process UX follows VirtualComputer's learning flow; see
THIRD_PARTY_NOTICES.md for source attribution and license.
"""

from __future__ import annotations

import json
import re
import shutil
import sys
import tempfile
import threading
import time
import uuid
from pathlib import Path
from typing import Any, BinaryIO

from smartrain.services.learn import LEARN_DEVICE_ENV, LEARN_PROFILE_ENV, LEARN_ROOT_ENV
from smartrain.services.learn.device_policy import resolve_learn_device
from smartrain.services.learn.diagnostics import finish_run, public_job, response_env
from smartrain.services.learn.execution_profile import execution_profile, profile_id_for_device
from smartrain.services.learn.job_metrics import collect_metric_summaries, compare_metric_summaries
from smartrain.services.learn.result_layout import RESULT_PROJECT_DIRNAME, new_result_dir
from smartrain.services.learn.run_session import RunSession
from smartrain.services.learn.safe_paths import has_link_component, is_link_or_junction, manifest_glob
from smartrain.services.learn.workspace import LearningError, LearningWorkspace


class WorkspaceJobLease:
    """Cross-process exclusive lock for actions that execute learner projects."""

    def __init__(self, workspace: LearningWorkspace, job_id: str = "cli-check") -> None:
        self.path = (workspace.replay_parent or workspace).state_dir / "active-job.lock"
        self.job_id = job_id
        self._handle: BinaryIO | None = None

    def acquire(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        handle = self.path.open("a+b")
        try:
            if self.path.stat().st_size == 0:
                handle.write(b"\0")
                handle.flush()
            handle.seek(0)
            if sys.platform == "win32":
                import msvcrt

                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except (OSError, ImportError) as exc:
            handle.close()
            raise LearningError("В этом учебном проекте уже выполняется запуск или проверка", code="job_busy", status=409) from exc
        self._handle = handle

    def release(self) -> None:
        handle, self._handle = self._handle, None
        if handle is None:
            return
        try:
            handle.seek(0)
            if sys.platform == "win32":
                import msvcrt

                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                import fcntl

                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
        except (OSError, ImportError):
            pass
        finally:
            handle.close()

    def __enter__(self) -> "WorkspaceJobLease":
        self.acquire()
        return self

    def __exit__(self, _exc_type, _exc, _traceback) -> None:
        self.release()


class JobManager:
    def __init__(self, workspace: LearningWorkspace, run_session: RunSession) -> None:
        self.workspace = workspace
        self.run_session = run_session
        self._lock = threading.RLock()
        self._jobs: dict[str, dict[str, Any]] = {}
        self._cancel: dict[str, threading.Event] = {}
        self._leases: dict[str, WorkspaceJobLease] = {}
        self._log_flush_at: dict[str, float] = {}
        self._summary_ids: set[str] = set()
        self._active: str | None = None
        self._dir = workspace.state_dir / "jobs"
        self._dir.mkdir(parents=True, exist_ok=True)
        self._index = self._dir / "index"
        self._index.mkdir(exist_ok=True)
        for path in self._dir.glob("*.json"):
            try:
                index_path = self._index / path.name
                previous = json.loads((index_path if index_path.is_file() else path).read_text(encoding="utf-8"))
                if not isinstance(previous, dict):
                    continue
                previous["job_id"] = path.stem
                if previous.get("state") in {"queued", "running"}:
                    recovery_lease = WorkspaceJobLease(workspace, "recover")
                    try:
                        recovery_lease.acquire()
                    except LearningError:
                        self._jobs[str(previous["job_id"])] = previous
                        continue
                    recovery_lease.release()
                    previous["state"] = "error"
                    previous["detail"] = "Сервис перезапустился во время задания. Запустите действие ещё раз."
                    previous["finished_at"] = time.time()
                    self._write(previous)
                self._jobs[str(previous["job_id"])] = self._brief(previous)
                self._summary_ids.add(str(previous["job_id"]))
                if not index_path.is_file():
                    self._write_index(previous)
            except (OSError, ValueError):
                continue

    def _cpu_baseline(self, track: str):
        """Find the most recent usable short training, independently of probes and downloads."""
        from .credits import digest
        from .practice_data import read
        progress = self.workspace.load_progress()
        uid = "ult_02_train"
        attempt = progress["active_attempts"].get(f"{track}:{uid}")
        if not attempt:
            return None
        unit = self.workspace.get_unit(uid)
        expected = execution_profile(device="cpu", profile="cpu_train")
        results = self.workspace.state_dir / "results"
        with self._lock:
            candidates = sorted((j for j in self._jobs.values() if j.get("unit_id") == uid
                                 and j.get("track") == track and j.get("attempt_id") == attempt
                                 and j.get("kind") in {"run", "check"} and j.get("state") == "passed"),
                                key=lambda j: j.get("created_at", 0), reverse=True)
        for job in candidates:
            result = job.get("result") or {}
            profile = job.get("execution_profile") or {}
            if (job.get("created_at", 0) <= progress.get("reset_at", 0)
                    or job.get("artifacts_removed_at") or job.get("device") != "cpu"
                    or job.get("unit_version") != unit["version"] or result.get("stale")
                    or result.get("skipped") or result.get("ok") is False
                    or profile.get("id") != expected["id"]
                    or profile.get("profile_version") != expected["profile_version"]):
                continue
            try:
                root = Path(result["result_path"])
                job_id = job["job_id"]
                if (root.parent.parent != results or root.name != RESULT_PROJECT_DIRNAME
                        or root.parent.name not in {job_id[:n] for n in (8, 12, 16, 32)}
                        or has_link_component(self.workspace.root, root)):
                    continue
                run = root / "runs/detect/learn_train"
                path = run / "weights/best.pt"
                if (not path.is_file() or has_link_component(root, path) or not path.stat().st_size):
                    continue
                proof = read(root, "runs/detect/learn_train/training-source.json")
                params = proof["signature"]["parameters"]
                if (proof["signature"]["profile_version"] != expected["profile_version"]
                        or params["device"] != "cpu" or params["imgsz"] not in (64, 96)
                        or any(params[k] != expected[k] for k in ("epochs", "batch", "seed"))
                        or proof["files"]["weights/best.pt"] != digest(path)):
                    continue
                return path, dict(job_id=job_id, attempt_id=attempt, kind=job["kind"], imgsz=params["imgsz"],
                                  epochs=params["epochs"], sha256=proof["files"]["weights/best.pt"])
            except (OSError, ValueError, KeyError, TypeError):
                continue
        return None

    def experiment_baseline(self, track: str) -> dict[str, Any] | None:
        selected = self._cpu_baseline(track)
        return selected[1] if selected else None

    def start(self, kind: str, unit_id: str, track: str, *, task_id: str | None = None,
              device: str | None = None, answers: dict[str, Any] | None = None,
              demo_id: str | None = None, model_name: str | None = None, force_retrain: bool = False,
              project_mode: str | None = None, source_job_id: str | None = None,
              baseline_sha256: str | None = None) -> dict[str, Any]:
        from .credits import LEGACY, PROJECT
        if kind == "probe" and unit_id not in LEGACY:
            raise LearningError("В этом уроке нет быстрой проверки.")
        if kind == "run" and unit_id == PROJECT:
            project_mode = project_mode or "full"
            if project_mode not in ("full", "analyze") or (project_mode == "full" and source_job_id):
                raise LearningError("Проверьте режим итогового проекта.")
        elif project_mode is not None or (source_job_id is not None and kind != "experiment"):
            raise LearningError("Режим предназначен для запуска итогового проекта.")
        if kind not in {"run", "check", "demo", "prepare", "experiment", "probe"}:
            raise LearningError("Тип задания должен быть run, check или demo")
        unit = self.workspace.get_unit(unit_id)
        if track not in unit["tracks"]:
            raise LearningError(f"Урок {unit_id} отсутствует в маршруте {track}")
        if not isinstance(force_retrain, bool) or (force_retrain and (kind != "run" or not unit.get("requires_models"))):
            raise LearningError("Повторное обучение доступно только при запуске учебной модели")
        if kind == "check" and unit["project"]["interaction"] == "quiz":
            self.workspace.require_answers(self.workspace.checks[unit["task"]], answers)
        if kind == "experiment" and unit_id != "ult_02_train":
            raise LearningError("CPU-эксперимент доступен в уроке обучения")
        if kind == "prepare" and model_name not in (unit.get("requires_models") or []):
            raise LearningError("Модель не зарегистрирована для этого урока")
        if kind == "demo":
            if not isinstance(demo_id, str) or demo_id not in (unit.get("demos") or []):
                raise LearningError("Для этого урока не зарегистрирована такая демонстрация")
            if unit_id != "yolo_01_overview" or demo_id != "yolo_info":
                raise LearningError("Эта демонстрация недоступна для выбранного урока")
            available = {item["id"]: item for item in self.workspace.available_demos(unit)}
            if not available.get(demo_id, {}).get("ready"):
                raise LearningError(available.get(demo_id, {}).get(
                    "message", "Сначала подготовьте закреплённую модель командой learn doctor --prefetch"
                ))
        # A quiz only compares answers. Do not make the learner wait while PyTorch loads.
        quiz = kind == "check" and unit["project"]["interaction"] == "quiz"
        try:
            device = resolve_learn_device("cpu" if quiz or kind in {"demo", "prepare", "experiment"} else device)
            profile = execution_profile(device=device, profile="cpu_experiment" if kind == "experiment" else profile_id_for_device(device, unit_id))
            if unit.get("category") in {"real", "independent"}:
                profile = {"id": profile["id"], "dataset_profile": unit["category"], "device": device,
                           "start": "yolo11n.pt" if unit.get("requires_models") else None}
        except (RuntimeError, ValueError) as exc:
            raise LearningError(f"Не удалось выбрать профиль вычислений: {exc}") from exc
        with self._lock:
            if self._active is not None:
                active = self._jobs.get(self._active)
                if active and active.get("state") in {"queued", "running"}:
                    raise LearningError(f"Уже выполняется задание {self._active}; дождитесь завершения или остановите его", code="job_busy", status=409)
            job_id = uuid.uuid4().hex
            lease = WorkspaceJobLease(self.workspace, job_id)
            lease.acquire()
            try:
                if self.workspace.replay_parent and self.workspace.replay:
                    from .replays import resolve
                    resolve(self.workspace.replay_parent, self.workspace.replay["replay_id"])
                baseline_path = None
                baseline_job_id = None
                if kind == "experiment":
                    with self.workspace.lock:
                        selected = self._cpu_baseline(track)
                        if not selected:
                            raise LearningError("Сначала выполните короткое обучение на CPU в текущей попытке. "
                                                "Для сравнения нужны сохранённые веса best.pt.",
                                                code="baseline_required", status=409)
                        baseline_path, baseline = selected
                        baseline_job_id = baseline["job_id"]
                        if ((source_job_id is not None and source_job_id != baseline_job_id)
                                or (baseline_sha256 is not None and baseline_sha256 != baseline["sha256"])):
                            raise LearningError("Источник весов изменился. Откройте урок заново.", status=409)
                        source_job_id = baseline_job_id
                        attempt = self.workspace._new_attempt_locked(
                            unit_id, track, None, None,
                            experiment={"execution_profile": profile, "input_job_ids": [baseline_job_id]})
                    project_path = Path(attempt["path"])
                else:
                    project_path = self.workspace.create_project(unit_id, track)
                if (kind not in {"prepare", "probe"} and unit.get("requires_models")
                        and unit["category"] not in {"real", "independent"}):
                    from smartrain.services.learn.demo_dataset import DatasetProfileMismatch, _check_existing_profile
                    candidates = [project_path / "dataset", *(project_path / "raw_data").glob("*")]
                    try:
                        for dataset in candidates:
                            _check_existing_profile(dataset, str(profile["id"]))
                    except DatasetProfileMismatch as exc:
                        raise LearningError(str(exc), code="dataset_profile_mismatch", status=409) from exc
                if self.workspace.replay and kind != "prepare":
                    from .replay_inputs import verify_prepared
                    if force_retrain:
                        raise LearningError("Повторное обучение изменит исходные данные сравнения.")
                    verify_prepared(project_path, unit, str(profile["id"]))
                context = self.workspace.unit_view(unit_id, track)
                progress = self.workspace.load_progress()
                attempt_id = (attempt["attempt_id"] if kind == "experiment" else
                              progress["active_attempts"].get(f"{track}:{unit_id}"))
                if context.get("requirements", {}).get("upgrade") and kind != "prepare":
                    raise LearningError("Откройте обновлённое задание в новой попытке.", status=409)
                # Re-seeding also serializes data.yaml, changing its bytes and invalidating
                # the checkpoint even when the data has not changed. Keep existing inputs intact.
                if unit_id == PROJECT and project_mode == "full" and not (project_path / "dataset").exists():
                    from .demo_dataset import seed_demo_into_project
                    seed_demo_into_project(project_path, profile=profile["id"])
                fingerprint = self.workspace._source_fingerprint(project_path, unit)
                data_fingerprint = self.workspace._data_fingerprint(project_path, unit)
                if project_mode == "analyze":
                    from .capstone import source
                    try:
                        source(self.workspace, attempt_id, source_job_id, data_fingerprint)
                    except (ValueError, OSError) as exc:
                        raise LearningError(str(exc), status=409) from exc
                    baseline_job_id = source_job_id
                if kind == "probe":
                    argv = ["probe", "solution.py"]
                elif kind == "run":
                    argv = self.workspace.run_argv(unit_id, track)
                elif kind == "experiment":
                    argv = [sys.executable, "-m", "smartrain.services.learn.experiment_worker", "--baseline", str(baseline_path)]
                elif kind == "prepare":
                    argv = ["prepare", str(model_name)]
                elif kind == "demo":
                    from smartrain.services.learn.demo_worker import worker_argv

                    argv = worker_argv(str(demo_id))
                else:
                    expected = context.get("task_id")
                    if not expected or task_id not in {None, expected}:
                        raise LearningError("Проверка не соответствует текущему этапу урока")
                    task_id = expected
                    argv = None
                job: dict[str, Any] = {
                    **({"replay_id": self.workspace.replay["replay_id"]} if self.workspace.replay else {}),
                    "job_id": job_id, "kind": kind, "unit_id": unit_id, "track": track,
                    "attempt_id": attempt_id, "phase": "demo" if kind == "demo" else context["phase"],
                    "project_mode": project_mode, "source_job_id": source_job_id,
                    "project_path": str(project_path), "input_fingerprint": fingerprint,
                    "data_fingerprint": data_fingerprint, "unit_version": unit.get("version", 1),
                    "command": list(argv) if argv is not None else ["check", str(task_id)],
                    "device": device,
                    "execution_profile": profile, "force_retrain": force_retrain,
                    "input_job_ids": [baseline_job_id] if baseline_job_id else [], "model_name": model_name, "task_id": task_id, "demo_id": demo_id if kind == "demo" else None,
                    "state": "queued", "created_at": time.time(),
                    "started_at": None, "finished_at": None, "exit_code": None,
                    "log": "", "log_truncated": False, "detail": "Задание добавлено в очередь.",
                    "result": None,
                }
                self._jobs[job_id] = job
                self._cancel[job_id] = threading.Event()
                self._leases[job_id] = lease
                self._active = job_id
                self._write(job)
            except Exception:
                lease.release()
                raise
        thread = threading.Thread(target=self._execute, args=(job_id, argv, device, answers),
                                  daemon=True, name=f"learn-job-{job_id[:8]}")
        try:
            thread.start()
        except RuntimeError as exc:
            with self._lock:
                self._jobs[job_id]["state"] = "error"
                self._jobs[job_id]["detail"] = f"Не удалось начать задание: {exc}"
                self._jobs[job_id]["finished_at"] = time.time()
                self._write(self._jobs[job_id])
                self._leases.pop(job_id).release()
                self._active = None
            raise LearningError(f"Не удалось начать задание: {exc}") from exc
        return self.get(job_id)

    def _execute(self, job_id: str, argv: list[str] | None, device: str | None,
                 answers: dict[str, Any] | None) -> None:
        channel = None
        with self._lock:
            job = self._jobs[job_id]
            job["state"] = "running"
            job["started_at"] = time.time()
            job["detail"] = "Выполняется"
            self._write(job)
        try:
            if self._cancel[job_id].is_set():
                with self._lock:
                    current = self._jobs[job_id]
                    current["state"] = "cancelled"
                    current["detail"] = "Задание отменено до запуска."
                    current["result"] = {"ok": False, "status": 4, "skipped": True,
                                          "cancelled": True, "detail": current["detail"]}
                    current["finished_at"] = time.time()
                    self._write(current)
                return
            if job["kind"] == "prepare":
                prepared = self.workspace.prepare_model(
                    job["model_name"], cancel_event=self._cancel[job_id],
                    progress_callback=lambda done, total: self._append_check_output(
                        job_id, f"Подготовка модели: {done}/{total} байт\n"),
                )
                with self._lock:
                    current = self._jobs[job_id]
                    current.update(state="passed", finished_at=time.time(), exit_code=0,
                                   detail="Модель подготовлена и проверена по SHA-256.",
                                   result={"ok": True, "model": prepared, "detail": "Модель подготовлена."})
                    self._write(current)
            elif job["kind"] in {"run", "demo", "experiment"} and not job.get("project_mode"):
                folder = Path(job["project_path"])
                if argv and argv[1:3] == ["-m", "smartrain.services.learn.applied_worker"]:
                    channel = tempfile.TemporaryDirectory(prefix="learn-feedback-", ignore_cleanup_errors=True)
                self.run_session.start_argv(
                    argv or [],
                    folder,
                    env_extra={
                        LEARN_DEVICE_ENV: device or "cpu",
                        LEARN_PROFILE_ENV: str(job.get("execution_profile", {}).get("id") or "cpu"),
                        LEARN_ROOT_ENV: str(self.workspace.root),
                        "SMART_TRAIN_FORCE_RETRAIN": "1" if job.get("force_retrain") else "0",
                        "SMART_TRAIN_LEARN_SOURCE": f"{job['unit_id']} / {job['attempt_id']} / {job_id[:8]}",
                        **(response_env(channel.name, job) if channel else {}),
                    },
                    timeout_sec=float(self.workspace.project_manifest(job["unit_id"]).get("run", {}).get("timeout_sec", 1800)),
                )
                while True:
                    if self._cancel[job_id].is_set():
                        self.run_session.stop()
                    status = self.run_session.status()
                    with self._lock:
                        current = self._jobs[job_id]
                        current["log"] = status.get("log", "")
                        current["log_truncated"] = status.get("log_truncated", False)
                        current["exit_code"] = status.get("exit_code")
                        self._write(current)
                    if not status["running"]:
                        self._discard_training_copies(job)
                        state = "cancelled" if self._cancel[job_id].is_set() else (
                            "passed" if status["outcome"] == "success" else
                            "timeout" if status["outcome"] == "timeout" else
                            "error" if status["outcome"] == "error" and status.get("exit_code") is None else "failed")
                        if job["kind"] == "run":
                            state = finish_run(job, status, state, channel.name if channel else None)
                        result_path = None
                        if state == "passed" and job["kind"] in {"run", "experiment"}:
                            result_path = self._snapshot_artifacts(job_id, folder, job["unit_id"])
                            job["data_fingerprint"] = self.workspace._data_fingerprint(folder, self.workspace.get_unit(job["unit_id"]))
                            status["result_path"] = result_path
                        elif state == "passed" and job["kind"] == "demo":
                            from smartrain.services.learn.demo_worker import parse_report

                            report = parse_report(status.get("log", ""))
                            if not self._valid_demo_report(job.get("demo_id"), report):
                                state = "failed"
                                status["error"] = "Демонстрация завершилась без корректного отчёта модели."
                            else:
                                demo_result_dir = new_result_dir(self.workspace.state_dir / "results",
                                                                 job_id) / RESULT_PROJECT_DIRNAME
                                demo_result_dir.mkdir(parents=True, exist_ok=False)
                                (demo_result_dir / "demo_report.json").write_text(
                                    json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8",
                                )
                                status = {
                                    **status, "kind": "demo", "demo_id": job["demo_id"],
                                    "ok": True, "status": 0, "report": report,
                                    "result_path": str(demo_result_dir),
                                }
                        with self._lock:
                            current = self._jobs[job_id]
                            current["state"] = state
                            current["detail"] = (
                                "Сведения о готовой модели сохранены в результатах." if job["kind"] == "demo" and state == "passed"
                                else "Демонстрация остановлена. Прогресс урока не изменён." if job["kind"] == "demo" and state == "cancelled"
                                else f"Демонстрация не удалась: {status.get('error') or 'см. журнал'}" if job["kind"] == "demo"
                                else status["detail"] if status.get("detail")
                                else f"Запуск завершён, код {status.get('exit_code')}" if state != "cancelled"
                                else "Задание остановлено."
                            )
                            current["finished_at"] = time.time()
                            current["result"] = status
                            self._record_metric_summaries(current)
                            self._write(current)
                        break
                    time.sleep(0.25)
            else:
                if job["kind"] == "probe":
                    from .practice import probe_result
                    result = probe_result(job["unit_id"], Path(job["project_path"]), cancel_event=self._cancel[job_id])
                elif job.get("project_mode"):
                    from .capstone import execute
                    result = execute(self.workspace, job, self._cancel[job_id],
                                     lambda _, text: self._append_check_output(job_id, text))
                else:
                    result = self.workspace.run_check(
                        job["task_id"], track=job["track"], unit_id=job["unit_id"],
                        attempt_id=job.get("attempt_id"), phase=job["phase"],
                        expected_input_fingerprint=job.get("input_fingerprint"),
                        device=device, answers=answers, job_id=job_id, cancel_event=self._cancel[job_id],
                        output_callback=lambda _stream, chunk: self._append_check_output(job_id, chunk),
                    )
                if self._cancel[job_id].is_set():
                    result.update(ok=False, skipped=True, detail="Проверка отменена")
                if result.get("timeout"):
                    result.update(status=3, detail="Истекло время выполнения")
                state = ("cancelled" if result.get("skipped") and self._cancel[job_id].is_set()
                         else "skipped" if result.get("skipped")
                         else "passed" if result.get("ok") else "timeout" if result.get("status") == 3
                         else "error" if result.get("status") == 2 else "failed")
                with self._lock:
                    current = self._jobs[job_id]
                    current["state"] = state
                    current["detail"] = result.get("detail", "")
                    final_log = "\n".join(filter(None, [result.get("stdout_tail"), result.get("stderr_tail")]))
                    if not current.get("log"):
                        current["log"] = final_log or result.get("detail", "")
                    current["log_truncated"] = bool(current.get("log_truncated")) or result.get("log_truncated", False)
                    current["exit_code"] = result.get("exit_code")
                    current["result"] = result
                    current["finished_at"] = time.time()
                    self._record_metric_summaries(current)
                    self._write(current)
        except Exception as exc:  # noqa: BLE001 - async failures are visible job results
            with self._lock:
                current = self._jobs[job_id]
                current["state"] = "cancelled" if self._cancel[job_id].is_set() else "error"
                current["detail"] = f"{type(exc).__name__}: {exc}"
                current["finished_at"] = time.time()
                self._write(current)
        finally:
            if channel:
                channel.cleanup()
            with self._lock:
                if self._active == job_id:
                    self._active = None
                lease = self._leases.pop(job_id, None)
                if lease:
                    lease.release()
                finished = dict(self._jobs.get(job_id) or {})
            self._record_finished(finished)

    def _discard_training_copies(self, job: dict[str, Any]) -> None:
        """A stopped worker cannot remove its photo copies itself. The job still holds the lease here."""
        if self.workspace.get_unit(job["unit_id"])["category"] not in {"real", "independent"}:
            return
        from .applied_storage import discard_copies
        try:
            discard_copies(self.workspace)
        except (OSError, ValueError):
            pass  # The next training tries again. The job result is already known.

    def _record_finished(self, job: dict[str, Any]) -> None:
        """Pilot journal: how long the learner waited for this job (only if the teacher enabled it)."""
        started = job.get("started_at") or job.get("created_at")
        if not started or not job.get("finished_at"):
            return
        try:
            self.workspace.record_activity(
                "job_finished", track=job.get("track"), unit_id=job.get("unit_id"), kind=job.get("kind"),
                phase=job.get("phase"), device=str(job.get("device") or ""), state=job.get("state"),
                seconds=round(float(job["finished_at"]) - float(started), 1))
        except Exception:  # noqa: BLE001 - the journal must never break a job
            pass

    def get(self, job_id: str) -> dict[str, Any]:
        if not isinstance(job_id, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,128}", job_id):
            raise LearningError("Некорректный идентификатор задания")
        with self._lock:
            if job_id not in self._jobs:
                path = self._dir / f"{job_id}.json"
                try:
                    self._jobs[job_id] = json.loads(path.read_text(encoding="utf-8"))
                except (OSError, ValueError):
                    raise LearningError("Задание не найдено") from None
            if job_id in self._summary_ids:
                try:
                    return public_job(json.loads((self._dir / f"{job_id}.json").read_text(encoding="utf-8")))
                except (OSError, ValueError):
                    raise LearningError("Запись задания недоступна", code="job_unavailable") from None
            return public_job(dict(self._jobs[job_id]))

    def list_jobs(
        self,
        *,
        kind: str | None = None,
        unit_id: str | None = None,
        track: str | None = None,
        attempt_id: str | None = None,
        state: str | None = None,
        limit: int = 100,
        offset: int = 0,
    ) -> list[dict[str, Any]]:
        with self._lock:
            matches = []
            for job in self._jobs.values():
                if kind is not None and job.get("kind") != kind:
                    continue
                if unit_id is not None and job.get("unit_id") != unit_id:
                    continue
                if track is not None and job.get("track") != track:
                    continue
                if attempt_id is not None and job.get("attempt_id") != attempt_id:
                    continue
                if state is not None and job.get("state") != state:
                    continue
                matches.append(job)
            matches.sort(key=lambda job: job.get("created_at", 0), reverse=True)
            start = max(0, int(offset))
            return [public_job(self._brief(job)) for job in matches[start:start + max(1, min(int(limit), 500))]]

    def latest(
        self,
        *,
        kind: str | None = None,
        unit_id: str | None = None,
        track: str | None = None,
        attempt_id: str | None = None,
        state: str | None = None,
    ) -> dict[str, Any] | None:
        matches = self.list_jobs(kind=kind, unit_id=unit_id, track=track,
                                 attempt_id=attempt_id, state=state, limit=1)
        return matches[0] if matches else None

    def cancel(self, job_id: str) -> dict[str, Any]:
        with self._lock:
            if job_id not in self._jobs:
                self.get(job_id)
            job = self._jobs[job_id]
            if job.get("state") not in {"queued", "running"}:
                return dict(job)
            self._cancel.setdefault(job_id, threading.Event()).set()
        if job.get("kind") in {"run", "demo"}:
            self.run_session.stop()
        return self.get(job_id)

    def cancel_active(self) -> dict[str, Any]:
        with self._lock:
            job_id = self._active
        if not job_id:
            return self.run_session.stop()
        return self.cancel(job_id)

    def active_job(self) -> dict[str, Any] | None:
        with self._lock:
            job = self._jobs.get(self._active or "")
            if not job or job.get("state") not in {"queued", "running"}:
                return None
            return dict(job)

    def new_attempt(self, unit_id: str, track: str | None = None, rel: str | None = None,
                    content: str | None = None, *, editor: dict[str, Any] | None = None) -> dict[str, Any]:
        with self._lock:
            if self.active_job() is not None:
                raise LearningError("Нельзя создавать попытку, пока выполняется задание", code="job_busy", status=409)
            with WorkspaceJobLease(self.workspace, "attempt-creation"):
                if editor is not None:
                    from . import drafts
                    return drafts.change(self.workspace, editor, "branch")
                return self.workspace.new_attempt(unit_id, track, rel, content)

    def activate_attempt(self, unit_id: str, track: str, attempt_id: str) -> dict[str, Any]:
        with self._lock:
            if self.active_job() is not None:
                raise LearningError("Нельзя менять текущую попытку, пока выполняется задание")
            lease = WorkspaceJobLease(self.workspace, "attempt-activation")
            lease.acquire()
            try:
                return self.workspace.activate_attempt(unit_id, track, attempt_id)
            finally:
                lease.release()

    def input(self, job_id: str, value: str) -> dict[str, Any]:
        job = self.get(job_id)
        if job.get("kind") != "run" or job.get("state") != "running":
            raise LearningError("Задание не ожидает ввода")
        self.run_session.send_input(value)
        return self.get(job_id)

    @staticmethod
    def _brief(job: dict[str, Any]) -> dict[str, Any]:
        brief = {key: value for key, value in job.items() if key != "log"}
        # Full metadata can repeat the same large manifest for every CSV. Keep it
        # in the full receipt only; comparisons need metric values and provenance.
        if job.get("metric_summaries"):
            brief["metric_summaries"] = [{key: value for key, value in metric.items() if key != "parameters"}
                                         for metric in job["metric_summaries"]]
        return brief

    def _write_index(self, job: dict[str, Any]) -> None:
        target = self._index / f"{job['job_id']}.json"
        temp = target.with_suffix(".tmp")
        temp.write_text(json.dumps(self._brief(job), ensure_ascii=False), encoding="utf-8")
        temp.replace(target)

    def _write(self, job: dict[str, Any]) -> None:
        temp = self._dir / f".{job['job_id']}.tmp"
        target = self._dir / f"{job['job_id']}.json"
        temp.write_text(json.dumps(job, ensure_ascii=False, indent=2), encoding="utf-8")
        temp.replace(target)
        if job.get("state") not in {"queued", "running"}:
            self._write_index(job)
            self._jobs[job["job_id"]] = self._brief(job)
            self._summary_ids.add(job["job_id"])

    def _append_check_output(self, job_id: str, chunk: str) -> None:
        if not chunk:
            return
        with self._lock:
            current = self._jobs.get(job_id)
            if not current or current.get("state") not in {"queued", "running"}:
                return
            combined = str(current.get("log") or "") + chunk
            if len(combined) > 1_000_000:
                combined = combined[-1_000_000:]
                current["log_truncated"] = True
            current["log"] = combined
            now = time.monotonic()
            if now - self._log_flush_at.get(job_id, 0.0) >= 0.25:
                self._log_flush_at[job_id] = now
                self._write(current)

    def _record_metric_summaries(self, job: dict[str, Any]) -> None:
        result = job.get("result") or {}
        summaries = collect_metric_summaries(
            result.get("result_path"), self.workspace.state_dir / "results",
        ) if job.get("state") == "passed" and not result.get("stale") else []
        job["metric_summaries"] = summaries
        job["metrics_comparison"] = compare_metric_summaries(job, list(self._jobs.values()))

    @staticmethod
    def _valid_demo_report(demo_id: Any, report: Any) -> bool:
        if demo_id != "yolo_info" or not isinstance(report, dict):
            return False
        return (
            report.get("schema_version") == 1
            and report.get("demo_id") == demo_id
            and report.get("model") == "yolo11n.pt"
            and isinstance(report.get("task"), str) and bool(report["task"])
            and isinstance(report.get("class_count"), int) and report["class_count"] == 80
            and isinstance(report.get("names"), dict) and len(report["names"]) == 80
            and report.get("source_checkpoint") == "yolo11n.pt"
            and report.get("helmet_in_classes") is False
            and isinstance(report.get("layers"), int) and report["layers"] > 0
            and isinstance(report.get("parameters"), int) and report["parameters"] > 0
        )

    def _snapshot_artifacts(self, job_id: str, folder: Path, unit_id: str) -> str:
        destination = new_result_dir(self.workspace.state_dir / "results", job_id) / RESULT_PROJECT_DIRNAME
        destination.mkdir(parents=True, exist_ok=False)
        patterns = list(self.workspace.project_manifest(unit_id).get("artifact_patterns") or [])
        if self.workspace.get_unit(unit_id)["category"] in {"real", "independent"}:
            from .applied import seal_path
            from .applied_data import read
            seal = seal_path(self.workspace, folder)
            outputs = read(seal.parent, seal.name)["files"]
            preview = re.compile(r"preview/(?:A|B|control|new|train|val|empty|missing|duplicate|format)_(?:original|boxes)\.jpg")
            patterns = ["report.json", *(name for name in outputs if preview.fullmatch(name))]
            if unit_id == "own_03_defend":
                patterns.append("review.md")
        patterns.append("dataset/dataset_manifest.json")
        copied: set[str] = set()
        for pattern in patterns:
            for match in manifest_glob(folder, str(pattern)):
                if (is_link_or_junction(match) or has_link_component(folder, match)
                        or not (match.is_file() or match.is_dir())):
                    continue
                candidates = [match] if match.is_file() else list(match.rglob("*"))
                for source in candidates:
                    if (is_link_or_junction(source) or has_link_component(folder, source)
                            or not source.is_file()):
                        continue
                    relative = source.relative_to(folder).as_posix()
                    if relative in copied:
                        continue
                    target = destination / relative
                    target.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(source, target)
                    copied.add(relative)
        return str(destination)
