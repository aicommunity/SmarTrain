"""Where check copies live, and whether the Learn root leaves room for SmarTrain's deepest files.

Windows refuses paths longer than 259 characters unless LongPathsEnabled is set. A SmarTrain run inside a
lesson project writes its deepest file (``tests/test-ultralytics/perf_<weights>.json``) about 160
characters below the project folder, and run names are part of SmarTrain's documented layout. Learn
therefore keeps its own part of the path short: a check copy lives in ``results/<8 characters>/p``
rather than ``results/<job id>/project``, and a new attempt in ``attempts/NN`` rather than
``attempts/attempt-NN``. Jobs and attempts saved earlier keep their recorded absolute paths.
"""
from __future__ import annotations

import sys
from functools import lru_cache
from pathlib import Path
from typing import Any, Iterable

RESULT_PROJECT_DIRNAME = "p"
RESULT_ID_LENGTH = 8
REPLAY_ID_LENGTH = 8
REPLAY_RESULTS_DIRNAME = "o"
WINDOWS_PATH_LIMIT = 259

# Deepest file a lesson writes below its project folder: the SmarTrain test step of st_06,
# runs/learn_demo/<run name>/tests/test-ultralytics/perf_<weights stem>.json, for the image sizes
# (64, 96) and epochs (CPU 3, CUDA 20) the course uses. tests/test_learn_result_layout.py derives it
# from SmarTrain's own naming functions.
DEEPEST_PROJECT_PATH = 162
# The second and later attempts of a lesson live in work/<track>/<unit>/attempts/NN.
_ATTEMPT_SUFFIX = "/attempts/99"
_STATE_PREFIX = "/.smartrain-learn/results/"
_REPLAY_PREFIX = "/.smartrain-learn/r/"


def new_result_dir(results_root: Path, job_id: str) -> Path:
    """Return a fresh, short directory for one job's check copy (a prefix of the job id)."""
    results_root.mkdir(parents=True, exist_ok=True)
    for length in (RESULT_ID_LENGTH, 12, 16, len(job_id)):
        candidate = results_root / job_id[:length]
        if not candidate.exists():
            return candidate
    raise FileExistsError(f"result directory for job {job_id} already exists")


@lru_cache(maxsize=1)
def windows_long_paths_enabled() -> bool:
    if sys.platform != "win32":
        return True
    try:
        import winreg

        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"SYSTEM\CurrentControlSet\Control\FileSystem") as key:
            return bool(winreg.QueryValueEx(key, "LongPathsEnabled")[0])
    except OSError:
        return False


def path_budget(root: Path, unit_ids: Iterable[str], *, tracks: Iterable[str] = ("operator", "engineer"),
                long_paths: bool | None = None) -> dict[str, Any]:
    """Estimate the longest paths a lesson produces under ``root`` and say whether they fit."""
    root_text = str(Path(root))
    longest_unit = max((len(unit_id) for unit_id in unit_ids), default=0)
    longest_track = max((len(track) for track in tracks), default=0)
    check_path = len(root_text) + len(_STATE_PREFIX) + RESULT_ID_LENGTH + 1 + len(RESULT_PROJECT_DIRNAME) \
        + 1 + DEEPEST_PROJECT_PATH
    run_path = len(root_text) + len("/work/") + longest_track + 1 + longest_unit + len(_ATTEMPT_SUFFIX) \
        + 1 + DEEPEST_PROJECT_PATH
    replay_check_path = len(root_text) + len(_REPLAY_PREFIX) + REPLAY_ID_LENGTH + 1 \
        + len(REPLAY_RESULTS_DIRNAME) + 1 + RESULT_ID_LENGTH + 1 + len(RESULT_PROJECT_DIRNAME) \
        + 1 + DEEPEST_PROJECT_PATH
    enabled = windows_long_paths_enabled() if long_paths is None else long_paths
    longest = max(check_path, run_path, replay_check_path)
    ok = enabled or longest <= WINDOWS_PATH_LIMIT
    message = None
    if not ok:
        spare = longest - WINDOWS_PATH_LIMIT
        message = (
            f"Путь к учебной папке слишком длинный для Windows: в уроках SmarTrain файлы окажутся на "
            f"{spare} симв. глубже допустимого (предел {WINDOWS_PATH_LIMIT}), и проверка может не найти "
            "результаты теста. Выберите более короткую папку (переменная SMART_TRAIN_LEARN_ROOT, например "
            "C:\\SmarTrain-Learn) или попросите администратора включить длинные пути Windows "
            "(LongPathsEnabled)."
        )
    return {
        "limit": WINDOWS_PATH_LIMIT,
        "long_paths_enabled": enabled,
        "root_length": len(root_text),
        "longest_check_path": check_path,
        "longest_run_path": run_path,
        "longest_replay_check_path": replay_check_path,
        "max_root_length": WINDOWS_PATH_LIMIT - (longest - len(root_text)),
        "ok": ok,
        "message": message,
    }
