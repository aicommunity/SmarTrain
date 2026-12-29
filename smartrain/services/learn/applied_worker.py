"""Run one applied lesson in the existing cancellable Learn job."""
from __future__ import annotations

import os
import sys
from pathlib import Path

from . import LEARN_DEVICE_ENV
from .applied import (
    AUDIT,
    COMPARE,
    DATA,
    DEFEND,
    DIAGNOSE,
    PARENT,
    TRAIN,
    attach,
    dependency,
    explain,
    inputs,
    validated,
    verify,
)
from .applied_data import (
    IMAGES,
    atomic,
    audit,
    capture,
    digest,
    entries,
    fingerprint,
    inspect_image,
    personal,
    prose,
    read,
    require,
    safe,
    save,
)
from .applied_model import config, evaluate, illustrate, train
from .diagnostics import Issues, issue, publish
from .workspace import LearningWorkspace


def record_usage(ws, frames, track, selected=None):
    """Claim the entire control set before prediction. A renamed or relabelled copy stays seen."""
    keys, working = set(), set()
    for frame in frames:
        target = keys if frame["split"] == "test" else working
        target.add(frame["pixels"])
        if frame["split"] != "new":
            target.add(track + "/" + frame["group"])
    with ws.lock:
        index = safe(ws.state_dir, "applied/control.json")
        used = read(index.parent, index.name) if index.exists() else {}
        require(all(used.get(k) != "working" for k in keys),
                "Эти кадры уже использованы в train или val. Для контроля отложите новую серию.")
        if selected is not None:
            decision = fingerprint([selected["model"]["sha256"], selected["parameters"]])
            require(all(used.get(k, decision) == decision for k in keys),
                    "Контрольная съёмка уже раскрыта для другого решения. В уроке 22 отложите новую серию.")
            used.update({k: decision for k in keys})
        used.update({k: "working" for k in working})
        save(index, used)


def practice_case(version):
    """Two retained predictions compete for one object. Keep this independent of all model scores."""
    variant = int(version[:2], 16)
    truth = [[0, .1, .2, .3, .6], [0, .65, .2, .85, .6]]
    predictions = [[0, .1, .2, .3, .6, .99], [0, .15, .2, .35, .6, .96]]
    if variant & 1:
        truth.reverse()
    if variant & 2:
        predictions.reverse()
    return dict(truth=truth, predictions=predictions)


def new_frames(folder, frames):
    known = {f["pixels"] for f in frames}
    photos = []
    for path in entries(folder, "new", IMAGES).values():
        size, pixels, _ = inspect_image(path)
        personal(path, size, pixels)
        require(pixels not in known, f"{path.name}: для применения нужен новый снимок вне набора.")
        known.add(pixels)
        photos.append(dict(image=path, frame=path.stem, group="new", split="new", size=size,
                           sha256=digest(path), pixels=pixels, truth=[]))
    return photos


def trial_config(trial, params, ident):
    findings = []

    def problem(field, message):
        findings.append(issue("trial", "Гипотеза", message, f"Исправьте поле {field} в trial.json.",
                              file="trial.json", field=field))

    for field in ("hypothesis", "expected"):
        try:
            prose(trial, field)
        except ValueError as exc:
            problem(field, str(exc))
    if trial.get("metric") not in ("fn", "fp"):
        problem("metric", "Выберите в metric один основной вид ошибок: fn или fp.")
    factor = trial.get("factor")
    if factor not in (("conf",) if ident == DIAGNOSE else ("conf", "imgsz", "epochs")):
        problem("factor", "Проверьте factor. Для урока 21 доступен conf, для урока 23 также imgsz или epochs.")
    else:
        try:
            other = config({**params, factor: trial.get("value")})
            require(other != params, "Условие совпадает с исходным. Укажите новое значение value.")
        except ValueError as exc:
            problem("value", str(exc))
    if findings:
        raise Issues(findings)
    return other


def run(ws, track, ident, device):
    folder = ws.project_dir(ident, track)
    require(folder == Path.cwd().resolve(), "Откройте активную попытку перед запуском.")
    attempt = ws.load_progress()["active_attempts"][f"{track}:{ident}"]
    signature = inputs(ws, folder, ident, track)
    report = dict(unit=ident, attempt=attempt, device=device, names=["bolt_head", "bolt_nut"],
                  command=f"smartrain learn run {ident} --root \"{ws.root}\" --device {device}")
    if ident in PARENT:
        parent, parent_attempt, previous = dependency(ws, track, ident)
        report["parent"] = parent_attempt
    if ident == AUDIT:
        for frame in audit(folder):
            illustrate(folder, frame["frame"], frame["image"], frame["truth"], [])
        report["message"] = "Разметка и распределение серий проверены. Опишите правило перекрытий в answer.json."
    else:
        own = ident in (DATA, COMPARE, DEFEND)
        passport, frames = capture(ws.project_dir(DATA, track) if own else None)
        report.update(names=passport["names"], version=passport["version"], topic=passport["task"]["topic"])
        if ident in PARENT:
            require(previous["version"] == passport["version"], "Изменился набор. Повторите предыдущий урок.")
        if ident == DATA:
            save(safe(folder, "passport.json"), passport)
            report.update(passport="passport.json", splits=passport["splits"], similar_count=len(passport["similar"]),
                          similar=passport["similar"][:10], groups=list(passport["groups"].items())[:50])
            for split in ("train", "val"):
                example = next(f for f in frames if f["split"] == split and f["truth"])
                illustrate(folder, split, example["image"], example["truth"], [])
            report["message"] = "Проверьте паспорт и похожие пары. Заполните answer.json."
        else:
            report["matching"] = "Порог conf включён в параметры. NMS IoU 0.70. Пары одного класса по убыванию уверенности, максимум IoU ≥ 0.50."
            report["legend"] = "T — разметка, зелёный. P — прогноз, оранжевый. Номера с нуля. Класс, x1, y1, x2, y2 в долях кадра, затем уверенность для P."
            if ident == DEFEND:
                report.update({k: previous[k] for k in ("A", "B", "trial")})
                # Preserve raw validation facts alongside the independent series.
                for k in ("A", "B"):
                    rel = f"evidence/{k}.json"
                    atomic(safe(folder, rel), safe(parent, rel).read_bytes())
                choice = read(parent, "answer.json")["choice"]
                selected = previous[choice]
                unseen = new_frames(folder, frames)
                record_usage(ws, [*frames, *unseen], track, selected)
                report["practice_case"] = practice_case(passport["version"])
                report["selected"] = choice
                for key, split, items in (("control", "test", frames), ("new", "new", unseen)):
                    report[key] = evaluate(ws, folder, key, selected["model"], selected["parameters"],
                                           passport, items, split, device)
                report["message"] = "Ответьте по control.example, учебному примеру и сравнению на val. Проверьте ответ, чтобы открыть критерии."
            elif ident in (TRAIN, COMPARE, DIAGNOSE):
                if ident == DIAGNOSE:
                    params = previous["A"]["parameters"]
                    model = previous["A"]["model"]
                else:
                    task = read(folder, "task.json")
                    params = config(task, names=passport["names"] if ident == TRAIN else None)
                    if ident == COMPARE:
                        record_usage(ws, frames, track)
                    model = train(ws, attempt, passport, frames, params, device)
                if ident != TRAIN:
                    trial = read(folder, "trial.json")
                    basis = fingerprint([attempt, report.get("parent"), passport["version"], params, model["sha256"]])
                    record = safe(ws.state_dir, f"applied/baseline-{basis}.json")
                    if any(trial.values()):
                        require(record.is_file() and read(record.parent, record.name)["basis"] == basis,
                                "Сначала запустите A с пустым trial.json ({}), разберите результат и запишите гипотезу.")
                        other = trial_config(trial, params, ident)
                        if ident == DIAGNOSE and read(folder, "answer.json").get("choice"):
                            try:
                                compared = validated(ws, folder, ident, track, attempt)
                                ready = "B" in compared and compared["trial"] == trial
                            except (OSError, KeyError, ValueError):
                                ready = False
                            require(ready, "Сначала очистите choice, запустите B и изучите оба результата на val.")
                            verify(COMPARE, compared, read(folder, "answer.json"))
                        # Save the prediction before B starts, even if training is cancelled.
                        save(safe(ws.state_dir, f"applied/trials/{fingerprint([basis, trial])}.json"),
                             dict(basis=basis, trial=trial))
                report["A"] = evaluate(ws, folder, "A", model, params, passport, frames, "val", device)
                report["message"] = "Изучите A.example и отчёт по классам. Заполните answer.json."
                if ident != TRAIN:
                    report["message"] = "Изучите A. Запишите гипотезу в trial.json и повторите запуск."
                    if not any(trial.values()):
                        save(record, dict(basis=basis, totals=report["A"]["totals"]))
                    if any(trial.values()):
                        report["trial"] = trial
                        if trial["factor"] != "conf":
                            candidate = train(ws, attempt, passport, frames, other, device)
                            require(candidate["weights"] != model["weights"], "Нужен второй запуск обучения.")
                        else:
                            candidate = model
                        report["B"] = evaluate(ws, folder, "B", candidate, other, passport, frames, "val", device)
                        report["message"] = "Сравните B и A на val, запишите choice и reason в answer.json."
                        if ident == DIAGNOSE:
                            answer = read(folder, "answer.json")
                            if answer.get("choice"):
                                verify(COMPARE, report, answer)
                                choice = report["selected"] = answer["choice"]
                                chosen = report[choice]
                                token = fingerprint([chosen["model"]["sha256"], chosen["parameters"]])
                                lock = safe(ws.state_dir, "applied/course-" + fingerprint(attempt) + ".json")
                                if lock.exists():
                                    require(read(lock.parent, lock.name)["decision"] == token,
                                            "Для нового выбора откройте новую учебную попытку.")
                                save(lock, dict(decision=token))
                                history = safe(ws.state_dir, f"applied/seen-{track}-{passport['version']}.json")
                                if not history.exists():
                                    save(history, dict(attempt=attempt, decision=token))
                                report["repeat_control"] = read(history.parent, history.name)["attempt"] != attempt
                                report["control"] = evaluate(ws, folder, "control", chosen["model"], chosen["parameters"],
                                                             passport, frames, "test", device)
                                report["message"] = "Ответьте по control.example и разнице B − A на val."
                                if report["repeat_control"]:
                                    report["message"] += " Повторная учебная проверка на уже открытой серии."
                            else:
                                report["message"] += " Затем запустите контроль."
            else:
                raise ValueError("Неизвестный практикум.")
    require(signature == inputs(ws, folder, ident, track) and ws.project_dir(ident, track) == folder,
            "Входные файлы или попытка изменились во время работы. Повторите запуск.")
    attach(ws, folder, report, signature)
    print(report["message"], "Файл:", folder / "report.json")
    return report


def main():
    root, track, ident = sys.argv[1:]
    os.environ.update(YOLO_OFFLINE="true", YOLO_AUTOINSTALL="False", WANDB_MODE="disabled")
    attempt = None
    try:
        ws = LearningWorkspace(root)
        attempt = ws.load_progress()["active_attempts"][f"{track}:{ident}"]
        if ident not in (DATA, AUDIT) and os.environ.get(LEARN_DEVICE_ENV, "cpu") == "cpu":
            from .execution_profile import configure_cpu_threads
            configure_cpu_threads(default=1)
        report = run(ws, track, ident, os.environ.get(LEARN_DEVICE_ENV, "cpu"))
    except (ValueError, KeyError, OSError, TypeError, RuntimeError) as exc:
        items = explain(Path.cwd(), exc, "Запуск практикума")
        for item in items:
            print("Проверьте задание:", item["message"], item["hint"])
        publish(ident, attempt, items)
        raise SystemExit(1) from None
    publish(ident, report["attempt"], [])


if __name__ == "__main__":
    main()
