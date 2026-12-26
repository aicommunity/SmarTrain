"""Run one student program in its own directory, observing actual model calls."""
from __future__ import annotations

import json
import os
import runpy
from pathlib import Path

from smartrain.services.learn.credits import digest


def main():
    import torch
    from ultralytics import YOLO

    torch.set_num_threads(2)
    root = Path.cwd()
    mode = os.environ["LEARN_MODE"]
    output = root / "runs/detect/capstone/weights/best.pt"
    target = output if mode == "full" else root / "inputs/best.pt"
    initial = Path(os.environ["LEARN_START"])
    train, val, predict = YOLO.train, YOLO.val, YOLO.predict
    events = {}

    def record():
        (root.parent / "calls.json").write_text(json.dumps(events), encoding="utf-8")

    def fit(model, *args, **kwargs):
        if mode != "full":
            raise ValueError("Отладка выполняется без обучения. Загрузите CHECKPOINT.")
        if "train" in events or Path(model.ckpt_path).resolve() != initial.resolve():
            raise ValueError("Обучите одну модель из START_WEIGHTS.")
        if os.environ["LEARN_DEVICE"] != "cpu":
            kwargs.update(amp=False, workers=0)
        result = train(model, *args, **kwargs)
        if not output.is_file() or output.is_symlink():
            raise ValueError("Сохраните веса в runs/detect/capstone/weights/best.pt")
        events["train"] = digest(output)
        record()
        return result

    def observe(method, name):
        def call(model, *args, **kwargs):
            if (not target.is_file() or Path(model.ckpt_path).resolve() != target.resolve()
                    or (mode == "full" and "train" not in events)):
                raise ValueError(f"{name}: загрузите веса текущего опыта из CHECKPOINT")
            result = method(model, *args, **kwargs)
            events[name] = digest(target)
            record()
            return result
        return call

    YOLO.train = fit
    YOLO.val = observe(val, "val")
    YOLO.predict = observe(predict, "predict")
    params = dict(MODE=mode, START_WEIGHTS=str(initial), CHECKPOINT=os.environ["LEARN_CHECKPOINT"],
                  DEVICE=os.environ["LEARN_DEVICE"], EPOCHS=int(os.environ["LEARN_EPOCHS"]),
                  BATCH=int(os.environ["LEARN_BATCH"]), SEED=int(os.environ["LEARN_SEED"]))
    runpy.run_path("train_capstone.py", run_name="__main__", init_globals=params)
    if mode == "full" and "train" not in events:
        raise ValueError("Полный режим требует вызова обучения.")
    if "val" not in events or "predict" not in events:
        raise ValueError("Выполните оценку на val и предсказания на test.")


if __name__ == "__main__":
    main()
