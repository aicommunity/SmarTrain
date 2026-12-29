"""Receipts, dependencies and grading shared by Learn CLI and browser."""
from __future__ import annotations

import base64
import shutil
from functools import lru_cache

from .applied_data import (
    REAL,
    SYSTEM_FILES,
    atomic,
    audit,
    digest,
    fingerprint,
    pairs,
    prose,
    read,
    require,
    safe,
    save,
)
from .diagnostics import SUPPORT, Issues, failure, feedback, issue, locate
from .safe_paths import is_link_or_junction

AUDIT, TRAIN, DIAGNOSE = "real_01_audit", "real_02_train", "real_03_diagnose"
DATA, COMPARE, DEFEND = "own_01_data", "own_02_compare", "own_03_defend"
PARENT = {DIAGNOSE: TRAIN, COMPARE: DATA, DEFEND: COMPARE}
INPUTS = {AUDIT: ("samples",), DATA: ("source",), DEFEND: ("new",)}
RUBRIC = {
    "evidence": "Что именно видно на кадре? Сошлитесь на рамки и числа из отчёта.",
    "alternative": "Отделите наблюдение от причины. Какое другое объяснение возможно?",
    "scope": "Укажите, к каким сериям и условиям относится вывод.",
    "experiment": "Предложите одно изменение, способ измерения и новые независимые кадры.",
}


@lru_cache(maxsize=16384)
def _cached(path, size, modified, changed, inode):
    return digest(path)


def _file_id(path, fresh=False):
    if is_link_or_junction(path):
        return "link"
    if not path.is_file():
        return "missing"
    if fresh:
        return digest(path)
    st = path.stat()
    return _cached(path, st.st_size, st.st_mtime_ns, st.st_ctime_ns, st.st_ino)


def _files(path):
    if not path.is_dir() or is_link_or_junction(path):
        yield path
        return
    for item in path.iterdir():
        if item.name.lower() in SYSTEM_FILES and not is_link_or_junction(item) and item.is_file():
            continue
        yield from _files(item)


def inputs(ws, folder, ident, track, *, fresh=True):
    unit = ws.get_unit(ident)
    source = {p: _file_id(safe(folder, p), fresh) for p in unit["project"]["editable_files"]
              if p != "answer.json"}
    for sub in INPUTS.get(ident, ()):
        for path in _files(safe(folder, sub)):
            source[path.relative_to(folder).as_posix()] = _file_id(path, fresh)
    if ident in (TRAIN, AUDIT):
        source["manifest"] = _file_id(REAL / "manifest.json", fresh)
        if ident == TRAIN:
            source["course_files"] = {p.relative_to(REAL).as_posix(): _file_id(p, fresh)
                                      for part in ("train", "val", "test") for p in _files(REAL / part)}
            source["yaml"] = _file_id(REAL / "data.yaml", fresh)
    if ident in PARENT:
        prev = PARENT[ident]
        prev_dir = ws.project_dir(prev, track)
        progress = ws.load_progress()
        attempt = progress["active_attempts"].get(f"{track}:{prev}")
        receipt = progress.get("requirements", {}).get(attempt, {}).get("practice", {})
        source["parent"] = [attempt, current_signature(ws, prev_dir, prev, fresh=fresh),
                            receipt.get("fingerprint"), receipt.get("version")]
    return fingerprint([ident, unit["version"], source])


def seal_path(ws, folder):
    name = fingerprint(folder.relative_to(ws.root).as_posix())
    return safe(ws.state_dir, f"applied/{name}.json")


def current_signature(ws, folder, ident, *, fresh=False):
    """Include actual dependencies. Changing a written answer does not change the training key."""
    try:
        track = folder.relative_to(ws.root).parts[1]
        stamp = seal_path(ws, folder)
        fields = [inputs(ws, folder, ident, track, fresh=fresh),
                  _file_id(safe(folder, "answer.json"), fresh), _file_id(stamp, fresh)]
        if stamp.is_file():
            state = read(stamp.parent, stamp.name)
            for path in sorted(state["files"]):
                fields.append(_file_id(safe(folder, path), fresh))
            for path in sorted(state["weights"]):
                fields.append(_file_id(safe(ws.state_dir, path), fresh))
        return fingerprint(fields)
    except (ValueError, KeyError, TypeError, OSError, IndexError):
        return "invalid"


def dependency(ws, track, ident):
    prev = PARENT[ident]
    progress = ws.load_progress()
    key = f"{track}:{prev}"
    parent = ws.project_dir(prev, track)
    attempt = progress["active_attempts"].get(key)
    req = ws._requirements(ws.get_unit(prev), progress, key, track)
    require(not req["missing"] and req["earned"]["practice"]["fingerprint"] ==
            current_signature(ws, parent, prev, fresh=True),
            f"Сначала завершите «{ws.get_unit(prev)['title']}» ({prev}) в активной попытке.")
    return parent, attempt, read(parent, "report.json")


def attach(ws, folder, report, signature):
    paths = ["report.json"]
    models = {}
    if "passport" in report:
        paths.append("passport.json")
    for key in ("A", "B", "control", "new"):
        if key in report:
            item = report[key]
            paths.append(item["evidence"])
            model = item["model"]
            models[model["weights"]] = model["sha256"]
    previews = {AUDIT: ("missing", "duplicate", "format", "empty"), DATA: ("train", "val"),
                DEFEND: ("control", "new")}.get(report["unit"], [k for k in ("A", "B", "control") if k in report])
    paths.extend(f"preview/{key}_{suffix}.jpg" for key in previews for suffix in ("boxes", "original"))
    save(safe(folder, "report.json"), report)
    files = {p: digest(safe(folder, p)) for p in paths}
    save(seal_path(ws, folder), dict(signature=signature, attempt=report["attempt"], files=files, weights=models))


def validated(ws, folder, ident, track, attempt):
    path = seal_path(ws, folder)
    require(path.is_file(), "Сначала нажмите «Запустить» и изучите report.json.")
    stamp = read(path.parent, path.name)
    require(stamp["attempt"] == attempt and stamp["signature"] == inputs(ws, folder, ident, track),
            "Данные, настройки или предыдущая попытка изменились. Повторите запуск.")
    for root, mapping in ((folder, stamp["files"]), (ws.state_dir, stamp["weights"])):
        for rel, expected in mapping.items():
            require(_file_id(safe(root, rel), True) == expected, f"Изменён или потерян {rel}. Повторите запуск.")
    report = read(folder, "report.json")
    require(report["attempt"] == attempt and report["unit"] == ident, "Это результат другой попытки.")
    if ident in PARENT:
        dependency(ws, track, ident)
    return report


def verify(ident, report, answer, *, facts_only=False):
    findings = []

    def problem(field, hint):
        findings.append(issue("answer", "Ответ", f"Проверьте поле {field} в answer.json.",
                              hint, file="answer.json", field=field))

    def check(field, expected, hint):
        actual = answer.get(field)
        if type(actual) is not type(expected) or actual != expected:
            problem(field, hint)

    def text(*fields):
        for field in fields:
            try:
                prose(answer, field)
            except ValueError as exc:
                problem(field, str(exc))

    def finish():
        if findings:
            raise Issues(findings)

    if ident == AUDIT:
        text("occlusion")
        return finish()
    if ident == DATA:
        for part, info in report["splits"].items():
            check(part + "_images", info["images"], f"Сосчитайте кадры {part} с учётом пустых.")
        if report["similar_count"]:
            check("reviewed_pairs", True, "Разберите похожие пары в passport.json.")
        text("limitation")
        return finish()
    if ident in (COMPARE, DIAGNOSE, DEFEND):
        require("B" in report, "Заполните trial.json и запустите второй опыт.")
        for metric in ("fp", "fn"):
            check("delta_"+metric, report["B"]["totals"][metric] - report["A"]["totals"][metric],
                    "Из общего числа ошибок B на val вычтите число таких же ошибок A. Сохраните знак.")
        if ident != DEFEND:
            if answer.get("choice") not in ("A", "B"):
                problem("choice", "Укажите A или B по результатам валидации.")
            text("reason")
        if ident == COMPARE:
            return finish()
        if ident == DIAGNOSE:
            if report.get("selected") != answer.get("choice") or "control" not in report:
                if not any(item["field"] == "choice" for item in findings):
                    problem("choice", "После фиксации выбора запустите оценку на отдельной съёмке.")
                return finish()
        else:
            check("selected", report["selected"], "Сверьте с выбором в уроке 23.")
            effect = "threshold" if report["trial"]["factor"] == "conf" else "training"
            check("effect", effect, "Различайте настройку порога (threshold) и обучение (training).")
    result = report["A"] if ident == TRAIN else report["control"]
    example = result["example"]
    check("frame", example["frame"], "Используйте идентификатор example.frame выбранной части.")
    for metric, tip in (("tp", "Сосчитайте пары одного класса с IoU ≥ 0,50."),
                        ("fp", "Сколько предсказаний осталось без пары?"),
                        ("fn", "Сколько эталонных объектов осталось без пары?")):
        check(metric, example["counts"][metric], f"Для одного кадра example. {tip}")
    if ident == TRAIN:
        name = report["names"][0]
        check("class_name", name, "Какой класс имеет индекс 0?")
        check("class_objects", result["classes"][name]["objects"],
                "Сложите TP и FN этого класса по всем кадрам val.")
    if ident == DEFEND:
        case = report["practice_case"]
        matched = pairs(case["truth"], case["predictions"])
        for column, field, rows in ((0, "spare_prediction", "predictions"), (1, "missed_truth", "truth")):
            taken = {pair[column] for pair in matched}
            missing, = set(range(len(case[rows]))) - taken
            check(field, missing, "В учебном примере начните с самого уверенного прогноза. Нумерация с нуля.")
        if report["topic"] == "tray":
            check("tray_4_4", "accept", "Сопоставьте четыре болта и четыре гайки со спецификацией.")
            check("tray_5_3", "reject", "Проверьте оба класса, даже если суммарно деталей восемь.")
        decision = ("accept" if example["accepted"] else "reject") if "accepted" in example else (
            "review" if example["counts"]["fp"] or example["counts"]["fn"] else "match")
        check("action", decision, "Для tray считайте предсказанные детали каждого класса. "
                "Для остальных тем сверьте пары и обе ошибки.")
    text("observation", "cause", "limit", "next_step")
    finish()
    if ident == DEFEND and not facts_only:
        review = answer.get("self_review")
        require(isinstance(review, dict) and all(review.get(k) is True for k in RUBRIC),
                "Числа подтверждены. Сверьте текст с review.md и отметьте каждый критерий self_review.")


def review_marker(ws, report):
    return safe(ws.state_dir, f"applied/review-{fingerprint(report)}.json")


def release_review(ws, folder, report, answer):
    """Make criteria available after the first complete answer for this exact evaluation."""
    verify(DEFEND, report, answer, facts_only=True)
    review = "# Самопроверка после ответа\n\n" + "\n\n".join(f"- {k} — {v}" for k, v in RUBRIC.items())
    atomic(safe(folder, "review.md"), (review+"\n").encode())
    marker = review_marker(ws, report)
    if not marker.exists():
        save(marker, dict(attempt=report["attempt"]))
        raise ValueError("Факты подтверждены. Прочитайте review.md, сверьте ответ, отметьте self_review "
                         "и снова нажмите «Проверить».")


def explain(folder, exc, stage):
    if isinstance(exc, Issues):
        items = exc.items
    elif isinstance(exc, ValueError) and str(exc) and not isinstance(exc, UnicodeError):
        message = str(exc)
        name = next((p for p in ("task.json", "trial.json", "answer.json") if p in message), None)
        hint = ("Откройте файл и проверьте его формат и заполнение." if name else
                "Сверьте материалы активной попытки с заданием и порядком шагов урока.")
        items = [issue("input", stage, message, hint, **({"file": name} if name else {}))]
    else:
        items = [issue("applied_error", stage, f"Сбой на этапе «{stage}».", SUPPORT)]
    for file in {item["file"] for item in items if "file" in item}:
        try:
            path = safe(folder, file)
            if path.is_file() and path.stat().st_size <= 1024 * 1024:
                locate(items, file, path.read_bytes())
        except (OSError, ValueError):
            continue
    return items


def grade(ws, folder, ident, track, attempt, target):
    stage = "Проверка запуска"
    try:
        try:
            report = validated(ws, folder, ident, track, attempt)
        except ValueError:
            # A failed first run has no seal. Recheck only the local lesson 19 inputs
            # for feedback. No report, training, control evaluation or credit here.
            if (ident == AUDIT and ws.project_dir(ident, track) == folder
                    and ws.load_progress()["active_attempts"].get(f"{track}:{ident}") == attempt):
                audit(folder)
            raise
        stage = "Проверка ответа"
        answer = read(folder, "answer.json")
        if ident == DEFEND:
            release_review(ws, folder, report, answer)
        verify(ident, report, answer)
        target.mkdir(parents=True, exist_ok=True)
        for rel in ["report.json", *ws.project_manifest(ident)["editable_files"]]:
            shutil.copyfile(safe(folder, rel), target / rel)
        if ident == DEFEND:
            save(target / "defense.json", dict(attempt=attempt, version=report["version"], choice=report["selected"],
                                               facts_verified=True, review="self", criteria=RUBRIC, answers=answer))
        return dict(ok=True, status=0, exit_code=0, kind="applied", workdir=str(target), **feedback([]),
                    detail="Файлы и расчёты подтверждены. Авторство снимков и смысл текста оцениваете вы.")
    except (OSError, ValueError, KeyError, TypeError, IndexError) as exc:
        unchecked = ("Ответ по результатам запуска",) if stage == "Проверка запуска" else ()
        return dict(kind="applied", **failure(explain(folder, exc, stage), unchecked=unchecked))


def view(ws, query):
    """Only serve sealed, local previews of this attempt. Never accept a file path from the browser."""
    ident, track, attempt = (query[k] for k in ("id", "track", "attempt"))
    require(ident in (AUDIT, TRAIN, DIAGNOSE, DATA, COMPARE, DEFEND)
            and track in ("engineer", "operator")
            and ws.load_progress()["active_attempts"].get(f"{track}:{ident}") == attempt,
            "Откройте активную попытку практикума.")
    folder = ws.project_dir(ident, track, attempt)
    if ident in PARENT:
        parent = PARENT[ident]
        if not ws._assessment(ws.get_unit(parent), ws.load_progress(), track)["mastered"]:
            return dict(needed=parent, title=ws.get_unit(parent)["title"])
        parent_dir = ws.project_dir(parent, track)
        prior = read(parent_dir, "report.json")
        origin = dict(attempt=prior["attempt"], version=prior["version"])
        if ident == DEFEND:
            choice = read(parent_dir, "answer.json")["choice"]
            origin.update(variant=choice, parameters=prior[choice]["parameters"], sha256=prior[choice]["model"]["sha256"])
    else:
        origin = {}
    stamp = seal_path(ws, folder)
    if not stamp.exists():
        return {"origin": origin, "message": "После запуска здесь появятся результаты этой попытки."}
    receipt = read(stamp.parent, stamp.name)
    if (receipt["attempt"] != attempt or receipt["signature"] != inputs(ws, folder, ident, track, fresh=False)
            or any(_file_id(safe(place, rel)) != expected for place, values in
                   ((folder, receipt["files"]), (ws.state_dir, receipt["weights"])) for rel, expected in values.items())):
        return {"origin": origin, "message": "Материалы изменились. Выполните запуск заново."}
    if query.get("picture"):
        rel = f"preview/{query['picture']}.jpg"
        require(rel in receipt["files"], "Для этой попытки снимок недоступен.")
        file = safe(folder, rel)
        require(file.stat().st_size < 3_000_000, "Слишком большой файл предпросмотра.")
        return {"image": base64.b64encode(file.read_bytes()).decode("ascii")}
    if "offset" in query:
        require(ident == DATA, "Паспорт доступен в уроке 22.")
        rows = read(folder, "passport.json")["frames"]
        offset = int(query["offset"])
        require(0 <= offset < len(rows), "Выберите существующую страницу.")
        return dict(total=len(rows), rows=rows[offset:offset+25])
    report = read(folder, "report.json")
    show_review = ident == DEFEND and review_marker(ws, report).is_file()
    for key in ("A", "B", "control", "new"):
        if key in report:
            row = report[key]
            row["groups"] = dict(list(row.get("groups", {}).items())[:25])
    images = [p.split("/")[1][:-4] for p in receipt["files"] if p.startswith("preview/")]
    return dict(report=report, pictures=images, rubric=RUBRIC if show_review else {})
