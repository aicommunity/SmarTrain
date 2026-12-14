"""Portable identity for training runs used by the Learn analysis and registry lessons."""

import hashlib
import json
from pathlib import Path

import yaml

from smartrain.services.learn.safe_paths import has_link_component


def prepare_dataset(dataset: Path) -> str:
    """Keep the CLI hash stable across copies and bind runs to actual input bytes."""
    path = dataset / "data.yaml"
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    if config.get("path") is not None:
        root = Path(config["path"])
        if (dataset / root).resolve() != dataset.resolve():
            raise ValueError("В data.yaml путь path должен указывать на папку learn_demo")
        del config["path"]
        path.write_text(yaml.safe_dump(config, allow_unicode=True, sort_keys=False), encoding="utf-8")
    digest = hashlib.sha256()
    for file in sorted(dataset.rglob("*")):
        if not file.is_file() or file.suffix in {".cache", ".tmp"} or file.name == "dataset_passport.json":
            continue
        if has_link_component(dataset, file):
            raise ValueError("Учебный набор содержит ссылку")
        digest.update(file.relative_to(dataset).as_posix().encode() + b"\0")
        digest.update(hashlib.sha256(file.read_bytes()).digest())
    return digest.hexdigest()


def training_identity(run: Path, dataset_id: str) -> dict:
    files = {}
    for path in sorted(run.rglob("*")):
        rel = path.relative_to(run)
        if "tests" in rel.parts or not path.is_file():
            continue
        if path.name in {"args.yaml", "results.csv"} or path.suffix == ".pt":
            if has_link_component(run, path):
                raise ValueError("В запуске обнаружена ссылка")
            files[rel.as_posix()] = hashlib.sha256(path.read_bytes()).hexdigest()
    return {"dataset_sha256": dataset_id, "training_files": files}


def remember_run(run: Path, dataset_id: str) -> None:
    (run / "learn-input.json").write_text(json.dumps(training_identity(run, dataset_id)), encoding="utf-8")


def matches_run(run: Path, dataset_id: str) -> bool:
    try:
        record = json.loads((run / "learn-input.json").read_text(encoding="utf-8"))
        return record == training_identity(run, dataset_id)
    except (OSError, ValueError):
        return False


def analysis_pair(source: Path, snapshot: Path) -> dict:
    """Read the learner's selection before the script runs, never its previous output CSV."""
    from smartrain.services.learn.course_contracts import _safe_project_file

    index = _safe_project_file(source, "analytics/comparison_runs.json")
    pair = json.loads(index.read_text(encoding="utf-8"))
    if not isinstance(pair, dict) or set(pair) != {"imgsz_64", "imgsz_96"}:
        raise ValueError("Ожидаются два запуска 64/96")
    dataset = _safe_project_file(snapshot, "raw_data/learn_demo")
    dataset_id = prepare_dataset(dataset)
    proof = {}
    for key, rel in pair.items():
        if not isinstance(rel, str) or not rel.startswith("runs/learn_demo/") or ".." in Path(rel).parts:
            raise ValueError("Укажите относительный путь к запуску learn_demo")
        run = _safe_project_file(snapshot, rel)
        if not matches_run(run, dataset_id):
            raise ValueError("Данные или веса изменились. Для версии 0.0.9 обновите учебный скрипт.")
        proof[key] = {"run_id": rel, "sha256": hashlib.sha256((run / "learn-input.json").read_bytes()).hexdigest()}
    return proof
