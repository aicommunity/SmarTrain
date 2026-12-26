"""Fixtures exclusively for isolated acceptance workspaces. No participant or student data."""
from __future__ import annotations

import shutil

from PIL import Image, ImageDraw

from smartrain.services.learn.applied import AUDIT, COMPARE, DATA, DEFEND, DIAGNOSE, TRAIN
from smartrain.services.learn.applied_data import REAL, exercises, read, save

IDS = [AUDIT, TRAIN, DIAGNOSE, DATA, COMPARE, DEFEND]


def photo(path, number, names, count=2):
    # Synthetic test doubles for photos. Never packaged in the course.
    img = Image.new("RGB", (192, 160), (46+number, 75+number, 132-number))
    draw = ImageDraw.Draw(img)
    rows = []
    for i in range(count):
        x, y = 12+(i % 4)*44+number % 10, 15+70*(i//4)
        cls = i % len(names)
        if cls:
            draw.ellipse((x, y, x+32, y+32), fill="#ddba43")
        else:
            draw.rectangle((x, y, x+32, y+32), fill="#edf6fa")
        rows.append(f"{cls} {(x+16)/192} {(y+16)/160} {32/192} {32/160}")
    img.save(path)
    return "\n".join(rows)


def source(folder, names=None, topic="tray"):
    names = names or ["nut", "bolt"]
    task = dict(topic=topic, user="Оператор проверяет комплект перед сборкой.", names=names,
                rule="Только видимые детали, тени исключаем.", miss_cost="Повторная сборка при недостаче.",
                false_alarm_cost="Задержка при ручной перепроверке.", own_photos=True)
    save(folder / "task.json", task)
    n = 0
    for part, count in (("train", 6), ("val", 3), ("test", 3)):
        for i in range(count):
            n += 1
            base = folder / "source" / part
            stem = f"серия-{part}__{i}"
            txt = photo(base / "images" / (stem+".png"), n*2, names, [8, 6, 0][i % 3])
            (base / "labels" / (stem+".txt")).write_text(txt, encoding="utf-8")


def fix(folder):
    cases, groups, split = exercises()
    for case, row in cases.items():
        shutil.copyfile(REAL / row["label"], folder / (case + ".txt"))
    save(folder / "task.json", dict(groups=groups, split=split))


def written(report):
    result = report["control"] if "control" in report else report["A"]
    example = result["example"]
    tp = len(example["pairs"])
    return dict(frame=example["frame"], tp=tp, fp=len(example["predictions"])-tp, fn=len(example["truth"])-tp,
                observation=f"На кадре {example['frame']} получено пар: {tp}.",
                cause="Возможное влияние бликов на мелких деталях.",
                limit="Одна площадка и небольшое число ракурсов.",
                next_step="Сравнить пропуски на новой съёмке с рассеянным светом.")


def practice(w, manager, uid, output, run, factor="conf", topic="tray"):
    folder = w.create_project(uid)
    if uid == AUDIT:
        fix(folder)
    if uid == DATA:
        source(folder, ["крышка"] if topic == "home" else None, topic=topic)
    if uid in (TRAIN, COMPARE):
        task = dict(imgsz=192, epochs=2, conf=0.08)
        if uid == TRAIN:
            task.update(names=["bolt_head", "bolt_nut"])
        save(folder / "task.json", task)
    if uid == DEFEND:
        photo(folder / "new/повтор.png", 45, ["крышка"] if topic == "home" else ["nut", "bolt"])
    if uid in (COMPARE, DIAGNOSE):
        save(folder / "trial.json", {})
    save(folder / "answer.json", {})
    run(manager, uid, "run", output)
    run(manager, uid, "check", output, reject=True)
    report = read(folder, "report.json")
    if uid == AUDIT:
        answer = dict(occlusion="Размечаю видимую часть каждого распознаваемого объекта.")
    if uid == DATA:
        answer = dict(train_images=6, val_images=3, test_images=3, reviewed_pairs=True,
                      limitation="Мало разных ракурсов, постановочный свет.")
    if uid == TRAIN:
        answer = dict(written(report), class_name="bolt_head", class_objects=9)
    if uid in (COMPARE, DIAGNOSE):
        trial = dict(factor=factor, value=0.35 if factor == "conf" else 3, metric="fp",
                     hypothesis="Слабые сигналы могут быть ложными срабатываниями.",
                     expected="Число ложных тревог должно снизиться.")
        save(folder / "trial.json", trial)
        run(manager, uid, "run", output)
        report = read(folder, "report.json")
        answer = dict(choice="A", reason="Пропуск детали дороже повторной проверки.")
        if uid == DIAGNOSE:
            for metric in ("fp", "fn"):
                answer["delta_"+metric] = report["B"]["totals"][metric] - report["A"]["totals"][metric]
            save(folder / "answer.json", answer)
            run(manager, uid, "run", output)
            report = read(folder, "report.json")
            answer.update(written(report))
    if uid == DEFEND:
        example = report["control"]["example"]
        action = ("accept" if example["accepted"] else "reject") if topic == "tray" else (
            "review" if example["counts"]["fp"] or example["counts"]["fn"] else "match")
        answer = dict(written(report), action=action,
                      selected="A", effect="threshold" if report["trial"]["factor"] == "conf" else "training",
                      self_review=dict(evidence=True, alternative=True, scope=True, experiment=True))
        if topic == "tray":
            answer.update(tray_4_4="accept", tray_5_3="reject")
        case = report["practice_case"]
        answer.update(spare_prediction=min(range(2), key=lambda i: case["predictions"][i][-1]),
                      missed_truth=max(range(2), key=lambda i: case["truth"][i][1]))
    if uid in (COMPARE, DIAGNOSE, DEFEND):
        for metric in ("fp", "fn"):
            answer["delta_"+metric] = report["B"]["totals"][metric] - report["A"]["totals"][metric]
    if uid == DEFEND:
        save(folder / "answer.json", dict(answer, tp=answer["tp"]+1))
        run(manager, uid, "check", output, reject=True)
        assert not (folder / "review.md").exists()
        save(folder / "answer.json", dict(answer, self_review={}))
        run(manager, uid, "check", output, reject=True)
        assert (folder / "review.md").is_file() and not w.unit_view(uid)["mastered"]
    save(folder / "answer.json", answer)
    run(manager, uid, "check", output)
    assert w.unit_view(uid)["mastered"]
    assert type(w)(w.root).unit_view(uid)["mastered"]
    return {"unit_id": uid, "practice": True, "negative": True, "attempt": report["attempt"]}
