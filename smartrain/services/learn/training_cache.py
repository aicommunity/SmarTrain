"""Reuse only independently readable, content-addressed Learn training products.

Called in the supervised exercise process. Evaluation, prediction, analysis and
the service-owned exercise validations always run again.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import shutil
import tempfile
import time
from importlib.metadata import version
from pathlib import Path

import yaml

from smartrain.services.learn.execution_profile import PROFILE_VERSION
from smartrain.services.learn.safe_paths import has_link_component

_PRODUCTS = ("weights/best.pt", "results.csv", "args.yaml")


def _digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def dataset_digest(folder: Path) -> str:
    items = {}
    for path in sorted(folder.rglob("*")):
        if has_link_component(folder, path):
            raise ValueError("Учебный набор содержит ссылку")
        if not path.is_file() or path.suffix in {".cache", ".tmp"}:
            continue
        name = path.relative_to(folder).as_posix()
        if name == "data.yaml":
            cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
            if Path(cfg.pop("path", folder)).resolve() != folder.resolve():
                raise ValueError("Проверьте корневой каталог в data.yaml")
            items[name] = cfg
        else:
            items[name] = _digest(path)
    return hashlib.sha256(json.dumps(items, sort_keys=True).encode()).hexdigest()


def _verify(folder: Path, params: dict) -> dict[str, str]:
    from smartrain.services.learn.model_validation import _checkpoint

    if any(has_link_component(folder, folder / rel) for rel in _PRODUCTS):
        raise ValueError("Недопустимая ссылка в запуске")
    args = yaml.safe_load((folder / "args.yaml").read_text(encoding="utf-8"))
    for name in ("imgsz", "epochs", "seed", "batch", "device"):
        if str(args.get(name)) != str(params[name]):
            raise ValueError(f"В args.yaml изменился {name}")
    with (folder / "results.csv").open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != params["epochs"] or not all(
        math.isfinite(float(row["metrics/mAP50(B)"])) for row in rows
    ):
        raise ValueError("Неполная история обучения")
    _checkpoint({"weights": str(folder / "weights/best.pt"), "classes": ["helmet", "vest"]})
    return {rel: _digest(folder / rel) for rel in _PRODUCTS}


def train_or_reuse(train, **options) -> float:
    """Return original training time, never substitute cache access time."""
    root = os.environ.get("SMART_TRAIN_LEARN_ROOT")
    if options["device"] != "cpu":
        # Ultralytics may fetch an extra probe model for its CUDA AMP check.
        options.update(amp=False, workers=0)
    if not root or options["device"] != "cpu":
        start = time.perf_counter()
        train(**options)
        return time.perf_counter() - start
    import torch
    from ultralytics.utils import torch_utils

    # Tiny inputs spend more time on thread coordination than convolutions.
    torch_utils.NUM_THREADS = min(2, torch_utils.NUM_THREADS)
    torch.set_num_threads(torch_utils.NUM_THREADS)
    base = Path(root).resolve()
    target = Path(options["project"]) / options["name"]
    params = {k: v for k, v in options.items() if k not in {"project", "name", "data", "verbose", "exist_ok"}}
    signature = dict(parameters=params, dataset=dataset_digest(Path(options["data"]).parent),
                     initial=_digest(Path(train.__self__.ckpt_path)), profile_version=PROFILE_VERSION, threads=torch_utils.NUM_THREADS,
                     ultralytics=version("ultralytics"), torch=version("torch"))
    key = hashlib.sha256(json.dumps(signature, sort_keys=True).encode()).hexdigest()
    directory = base / ".smartrain-learn/assets/models/trained" / key
    if has_link_component(base, directory) or has_link_component(Path.cwd(), target):
        raise ValueError("Путь к модели содержит ссылку")
    manifest = directory / "verified.json"
    if manifest.is_file() and os.environ.get("SMART_TRAIN_FORCE_RETRAIN") != "1":
        try:
            proof = json.loads(manifest.read_text(encoding="utf-8"))
            if (proof["signature"] == signature and all(
                    _digest(directory / rel) == proof["files"][rel] for rel in _PRODUCTS)
                    and _verify(directory, params) == proof["files"]
                    and 0 < float(proof["seconds"]) < 86400):
                (target / "weights").mkdir(parents=True, exist_ok=True)
                for rel in _PRODUCTS:
                    if has_link_component(Path.cwd(), target / rel):
                        raise ValueError("Ссылка в каталоге результата")
                    shutil.copyfile(directory / rel, target / rel)
                # Rebase paths only in the working copy. The immutable cache retains
                # the exact original args and the receipt records their hash.
                args_file = target / "args.yaml"
                args = yaml.safe_load(args_file.read_text(encoding="utf-8"))
                # The starting checkpoint may have moved with a wheel upgrade. Its
                # content was matched above as part of the verified signature.
                args.update(model=str(train.__self__.ckpt_path), data=options["data"], project=options["project"],
                            name=target.name, save_dir=str(target))
                args_file.write_text(yaml.safe_dump(args, sort_keys=False, allow_unicode=True), encoding="utf-8")
                print(f"LEARN_REUSE_RUN={proof['source']} imgsz={params['imgsz']}", flush=True)
                proof["reused"] = True
                (target / "training-source.json").write_text(json.dumps(proof), encoding="utf-8")
                return float(proof["seconds"])
        except (ValueError, KeyError, TypeError, OSError, yaml.YAMLError, RuntimeError):
            print("Проверка кэша не пройдена. Запускаем обучение.", flush=True)
    start = time.perf_counter()
    train(**options)
    seconds = time.perf_counter() - start
    files = _verify(target, params)
    source = os.environ.get("SMART_TRAIN_LEARN_SOURCE", Path.cwd().name)
    record = dict(signature=signature, files=files, source=source, seconds=seconds, reused=False)
    directory.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=directory.parent) as temp:
        staging = Path(temp)
        (staging / "weights").mkdir()
        for rel in _PRODUCTS:
            shutil.copyfile(target / rel, staging / rel)
        (staging / "verified.json").write_text(json.dumps(record), encoding="utf-8")
        directory.mkdir(exist_ok=True)
        (directory / "weights").mkdir(exist_ok=True)
        for rel in (*_PRODUCTS, "verified.json"):
            if has_link_component(base, directory / rel):
                raise ValueError("Ссылка в кэше обучения")
            (staging / rel).replace(directory / rel)
    (target / "training-source.json").write_text(json.dumps(record), encoding="utf-8")
    print(f"LEARN_TRAINED={source} imgsz={params['imgsz']} seconds={seconds:.1f}", flush=True)
    return seconds
