"""Independent acceptance cases for the data, comparison and defense lessons."""
from __future__ import annotations

import runpy
import shutil
from pathlib import Path

import pytest
from PIL import Image

from smartrain.services.learn.applied import AUDIT, COMPARE, DATA, DEFEND, DIAGNOSE, TRAIN, verify, view
from smartrain.services.learn.applied_data import REAL, audit, capture, digest, labels, pairs, read, save
from smartrain.services.learn.applied_model import check_copy_space, copy_input, score, tray
from smartrain.services.learn.applied_worker import practice_case, record_usage, run, trial_config
from smartrain.services.learn.workspace import LearningWorkspace

pytestmark = pytest.mark.learn
FIX = runpy.run_path(str(Path(__file__).with_name("learn_applied_solutions.py")))


@pytest.fixture()
def own(tmp_path):
    ws = LearningWorkspace(tmp_path)
    folder = ws.create_project(DATA)
    FIX["source"](folder)
    return ws, folder


@pytest.mark.parametrize("line", ["-1 .5 .5 .5 .5", "0 0 .1 .1 .2", "0 0.1 0.5 inf .1", "0 .2 .2 NaN .2",
                                  "0 0.4 0.5 0 0.1", "1 .5 .5 .2 .2", "1, 2", "0 .9 .2 .4 .1"])
def test_bad_box(tmp_path, line):
    path = tmp_path / "test.txt"
    path.write_text(line, encoding="utf-8")
    with pytest.raises(ValueError):
        labels(path, 1)


def test_fix_photos_and_distribution(tmp_path):
    folder = LearningWorkspace(tmp_path).create_project(AUDIT)
    original = read(folder, "task.json")
    with pytest.raises(ValueError, match="split"):
        audit(folder)
    FIX["fix"](folder)
    assert len(audit(folder)) == 4
    assert sum(v != original["split"][k] for k, v in read(folder, "task.json")["split"].items()) == 1
    for name in ("missing", "duplicate", "format", "empty"):
        path = folder / (name+".txt")
        saved = path.read_bytes()
        path.write_text("0 0.1 0.1 0.1 0.1", encoding="utf-8")
        with pytest.raises(ValueError, match=name):
            audit(folder)
        path.write_bytes(saved)
    (folder / "empty.txt").unlink()
    with pytest.raises(ValueError, match="Отсутствует"):
        audit(folder)


def test_ungraded_attempt_navigation_skips_photo_hashes(own, monkeypatch):
    ws, _ = own
    data = ws.load_progress()
    monkeypatch.setattr(ws, "_source_fingerprint", lambda *_: pytest.fail("No receipts to validate"))
    assert ws._requirements(ws.get_unit(DATA), data, "operator:"+DATA, "operator")["missing"] == ["practice"]


def test_data_contract(own):
    _, folder = own
    passport, frames = capture(folder)
    assert passport["names"] == ["nut", "bolt"]
    assert passport["splits"]["val"] == {"images": 3, "objects": {"bolt": 7, "nut": 7}, "empty": 1}
    assert [f["split"] for f in frames].count("test") == 3
    a, b = frames[0]["image"], frames[-1]["image"]
    shutil.copyfile(a, b)
    with pytest.raises(ValueError, match="Дубликат"):
        capture(folder)
    shutil.copyfile(next((REAL / "train/images").glob("*.jpg")), b)
    with pytest.raises(ValueError, match="учебный"):
        capture(folder)


@pytest.mark.parametrize("part", ["train", "val", "test"])
@pytest.mark.parametrize("count", [6, 8])
def test_tray_needs_both_kinds_of_decision(own, part, count):
    _, folder = own
    for path in (folder / f"source/{part}/labels").glob("*.txt"):
        rows = (path.with_name(f"серия-{part}__{0 if count == 8 else 1}.txt")).read_bytes()
        path.write_bytes(rows)
    with pytest.raises(ValueError, match=f"{part}: нужны и полный"):
        capture(folder)


def test_one_class_without_test_objects(own):
    _, folder = own
    FIX["source"](folder, ["крышка"], "home")
    for f in (folder / "source/test/labels").glob("*.txt"):
        f.write_bytes(b"")
    assert capture(folder)[0]["splits"]["test"]["empty"] == 3
    for f in (folder / "source/val/labels").glob("*.txt"):
        f.write_bytes(b"")
    with pytest.raises(ValueError, match="крышка"):
        capture(folder)


def test_three_classes_and_whole_series_without_washer(own):
    _, folder = own
    FIX["source"](folder, ["гайка", "шайба", "болт"], "sort")
    for path in (folder / "source/test/labels").glob("*.txt"):
        lines = [row for row in path.read_text().splitlines() if not row.startswith("1 ")]
        path.write_text("\n".join(lines))
    passport, _ = capture(folder)
    assert passport["splits"]["test"]["objects"] == {"гайка": 5, "шайба": 0, "болт": 4}


def test_full_disk_and_interrupted_replace_keep_previous_data(own, monkeypatch):
    import errno
    from types import SimpleNamespace

    from smartrain.services.learn import applied_data

    ws, folder = own
    before, frames = capture(folder)
    monkeypatch.setattr(shutil, "disk_usage", lambda _: SimpleNamespace(free=0))
    with pytest.raises(ValueError, match="Недостаточно места"):
        check_copy_space(ws.state_dir, frames)
    task = read(folder, "task.json")

    def full(*_):
        raise OSError(errno.ENOSPC, "disk full")

    with monkeypatch.context() as m:
        m.setattr(applied_data.os, "replace", full)
        with pytest.raises(OSError):
            save(folder / "task.json", {})
    assert not list(folder.glob("*.tmp"))
    assert read(folder, "task.json") == task and capture(folder)[0] == before


def test_photo_resolution_and_long_series_name(own):
    from smartrain.services.learn.applied_data import inspect_image

    _, folder = own
    base = folder / "source/train"
    stem = "сборка-" * 10 + "__314"
    image = base / "images" / (stem + ".png")
    Image.new("RGB", (4096, 3072), "red").save(image)
    (base / "labels" / (stem + ".txt")).write_bytes(b"")
    assert any(f["size"] == [4096, 3072] for f in capture(folder)[1])
    Image.new("1", (8000, 6400)).save(image)
    with pytest.raises(ValueError, match="50 Мп"):
        inspect_image(image)


def test_repacked_photo_and_synthetic_demo_are_not_personal(own):
    from smartrain.services.learn.demo_dataset import render_scene

    _, folder = own
    image = folder / "source/train/images/серия-train__0.png"
    with Image.open(next((REAL / "train/images").glob("*.jpg"))) as photo:
        photo.save(image)
    with pytest.raises(ValueError, match="учебный"):
        capture(folder)
    scene, _ = render_scene(0, split="train")
    scene.save(image)
    with pytest.raises(ValueError, match="синтетический"):
        capture(folder)


def test_bom_is_removed_only_in_working_copy(tmp_path):
    label = tmp_path / "source.txt"
    label.write_text("0 .5 .5 .25 .25\n", encoding="utf-8-sig")
    old = digest(label)
    target = tmp_path / "copy/labels/001.txt"
    copy_input(label, target, old)
    assert digest(label) == old and target.read_text(encoding="utf-8").startswith("0 ")
    assert labels(label, 1) == labels(target, 1)


def test_optional_yaml_must_agree_with_inventory(own):
    _, folder = own
    p = folder/"source/data.yaml"
    definition = dict(train="train/images", val="val/images", test="test/images", names=["nut", "bolt"])
    save(p, definition)
    capture(folder)
    for bad in (dict(val="./train/images"), dict(names=["bolt", "nut"]), dict(nc=4)):
        save(p, dict(definition, **bad))
        with pytest.raises(ValueError, match="data.yaml"):
            capture(folder)


def test_leakage_and_missing_pairs(own):
    _, folder = own
    _, frames = capture(folder)
    for k in ("image", "label"):
        f = frames[-1][k]
        f.rename(f.with_name("серия-train__150"+f.suffix))
    with pytest.raises(ValueError, match="Съёмка"):
        capture(folder)
    (folder / "source/test/labels/серия-train__150.txt").unlink()
    with pytest.raises(ValueError, match="пары"):
        capture(folder)


def test_iou_boundaries():
    a, b = [0, 0, 0, 0.5, 1], [1, 0, 0, 0.5, 1]
    assert pairs([a], [[0, 0, 0, 1, 1, 0.3]]) == [[0, 0, 0.5]]
    assert not pairs([a], [b+[1]])
    assert pairs([a], [a+[0.01], a+[0.2]]) == [[1, 0, 1]]
    assert pairs([a], [a+[0.2], a+[0.2]]) == [[0, 0, 1]]


def test_tray_counts_and_duplicate():
    names = ["nut", "washer", "bolt"]
    correct = [[cls, i/8, 0, (i+1)/8, 1] for i, cls in enumerate([2]*4+[0]*4)]
    wrong = [[2, *correct[-1][1:]], *correct[:-1]]
    assert tray(correct, names) and not tray(wrong, names)
    assert not tray(correct+[[1]], names) and not tray([], names)
    records = [dict(truth=actual, predictions=[r+[.6] for r in output], group="A") for actual, output in (
        (correct, correct[:-1]+[correct[-2]]), (wrong, correct), (correct, []), ([], []))]
    result = score(records, names, "tray")
    assert records[0]["accepted"] and records[0]["counts"] == {"tp": 7, "fn": 1, "fp": 1, "objects": 8}
    assert result["tray"]["false_accept_rate"] == result["tray"]["false_reject_rate"] == .5
    assert result["classes"]["washer"]["recall"] is None
    empty = score(records[-1:], names, "tray")
    assert empty["tray"]["false_reject_rate"] is None and empty["totals"]["precision"] is None
    assert score(records[2:3], names, "home")["totals"]["recall"] == 0
    assert "tray" not in score(records, names, "home")


def test_audit_receipt_survives_reopen_but_not_changed_report(own, monkeypatch):
    w, folder = own
    monkeypatch.chdir(folder)
    run(w, "operator", DATA, "cpu")
    assert not w.run_check()["ok"]
    save(folder / "answer.json", dict(train_images=6, val_images=3, test_images=3, reviewed_pairs=True,
                                      limitation="Использован один фон и мало примеров."))
    assert w.run_check()["ok"]
    w = LearningWorkspace(w.root)
    first = w.load_progress()["active_attempts"]["operator:"+DATA]
    for metadata in ("Thumbs.db", "desktop.ini", ".DS_Store"):
        (folder / "source/train/images" / metadata).write_bytes(b"cache")
    assert w.unit_view(DATA)["mastered"]
    assert "needed" not in view(w, {"track": "operator", "id": DATA, "attempt": first})
    with pytest.raises(ValueError):
        view(w, {"track": "operator", "id": DATA, "attempt": first, "picture": "../task"})
    w.new_attempt(DATA)
    assert not w.unit_view(DATA)["mastered"]
    with pytest.raises(ValueError):
        view(w, {"track": "operator", "id": DATA, "attempt": first})
    w.activate_attempt(DATA, "operator", first)
    assert w.unit_view(DATA)["mastered"]
    report = folder/"report.json"
    old = report.read_bytes()
    report.write_bytes(old+b" ")
    assert not w.unit_view(DATA)["mastered"] and not w.run_check()["ok"]
    report.write_bytes(old)
    assert w.unit_view(DATA)["mastered"]
    (folder/"source/val/labels/серия-val__0.txt").write_bytes(b"")
    assert not w.unit_view(DATA)["mastered"]
    w.create_project(COMPARE)
    with pytest.raises(ValueError, match="завершите"):
        from smartrain.services.learn.applied import dependency
        dependency(w, "operator", COMPARE)


def test_one_real_change_and_negative_result():
    params = dict(conf=.2, epochs=3, imgsz=192)
    trial = dict(factor="conf", metric="fn", hypothesis="Слабая рамка соответствует блику.",
                 expected="Ожидаю уменьшения ложных тревог.", value=.2)
    with pytest.raises(ValueError, match="совпадает"):
        trial_config(trial, params, COMPARE)
    assert trial_config(dict(trial, value=.4), params, COMPARE)["conf"] == .4
    assert trial_config(dict(trial, factor="epochs", value=5), params, COMPARE)["epochs"] == 5
    with pytest.raises(ValueError):
        trial_config(dict(trial, factor="epochs", value=5), params, DIAGNOSE)
    for diff in (0, 2):
        report = {"A": {"totals": {"fp": 1, "fn": 1}}, "B": {"totals": {"fp": 1, "fn": 1+diff}}}
        answer = dict(choice="A", reason="Второй вариант не уменьшил число ошибок.", delta_fp=0, delta_fn=diff)
        verify(COMPARE, report, answer)
        with pytest.raises(ValueError, match="delta_fn"):
            verify(COMPARE, report, dict(answer, delta_fn=-1))


@pytest.mark.parametrize("variant", range(4))
def test_defense_includes_independent_pairing_even_with_no_detections(variant):
    case = practice_case(f"{variant:02x}")
    zero = dict(fp=0, fn=0, tp=0)
    report = dict(topic="home", selected="A", trial=dict(factor="conf"), practice_case=case,
                  A=dict(totals=zero), B=dict(totals=zero), control=dict(example=dict(frame="a", counts=zero)))
    answer = dict(selected="A", effect="threshold", action="match", frame="a", delta_fp=0, delta_fn=0,
                  tp=0, fp=0, fn=0, spare_prediction=0 if variant & 2 else 1, missed_truth=0 if variant & 1 else 1,
                  observation="Пустая сцена без детекций.", cause="Возможно, стол не загружен.",
                  limit="Нельзя оценить полноту на пустом столе.", next_step="Положить детали у края стола.",
                  self_review=dict(evidence=True, alternative=True, scope=True, experiment=True))
    verify(DEFEND, report, answer)
    for key in ("spare_prediction", "missed_truth"):
        with pytest.raises(ValueError, match=key):
            verify(DEFEND, report, {**answer, key: 1 - answer[key]})


def test_control_gate_rejects_relabelled_copy(own):
    ws, folder = own
    _, frames = capture(folder)
    choice = dict(model=dict(sha256="one"), parameters=dict(conf=.7))
    record_usage(ws, frames, "data", choice)
    record_usage(LearningWorkspace(ws.root), frames, "data", choice)
    with pytest.raises(ValueError, match="train или val"):
        record_usage(LearningWorkspace(ws.root), [dict(frames[0], split="test", pixels="adjacent")], "data")
    frames[-1]["truth"] = []
    for change in (dict(choice, parameters=dict(conf=.71)), dict(choice, model=dict(sha256="two"))):
        with pytest.raises(ValueError, match="раскрыта"):
            record_usage(ws, frames, "another", change)
    frames[0]["split"] = "test"
    with pytest.raises(ValueError, match="train или val"):
        record_usage(ws, frames, "another", choice)


def test_large_read_only_input_last_frame_and_paging(own, monkeypatch):
    ws, folder = own
    inputs = folder / "source/train"
    # More than 2000 files with distinct decoded pixels. The last label is initially invalid.
    for i in range(1000):
        image = inputs / "images" / f"дополнение__{i:04d}.png"
        Image.new("RGB", (16, 16), (i//256, i % 256, 200)).save(image)
        (inputs / "labels" / (image.stem + ".txt")).write_bytes(b"")
    broken = inputs / "labels/дополнение__0999.txt"
    broken.write_bytes(b"0 1 4")
    with pytest.raises(ValueError, match="0999"):
        capture(folder)
    broken.write_bytes(b"")
    before = {p: digest(p) for p in inputs.glob("*/*")}
    monkeypatch.chdir(folder)
    run(ws, "operator", DATA, "cpu")
    attempt = ws.load_progress()["active_attempts"]["operator:"+DATA]
    query = dict(id=DATA, track="operator", attempt=attempt)
    assert len(view(ws, dict(query, offset="0"))["rows"]) == 25
    page = view(ws, dict(query, offset="1000"))
    assert page["total"] == 1012 and len(page["rows"]) == 12
    assert {p: digest(p) for p in inputs.glob("*/*")} == before


def test_holdout_refuses_originals_and_new_predictions(own):
    from smartrain.services.learn.applied_worker import new_frames

    ws, folder = own
    _, frames = capture(folder)
    target = ws.create_project(DEFEND)
    photo = target / "new/повтор.png"
    shutil.copyfile(frames[0]["image"], photo)
    with pytest.raises(ValueError, match="новый снимок"):
        new_frames(target, frames)
    FIX["photo"](photo, 48, ["bolt", "nut"])
    new = new_frames(target, frames)
    record_usage(ws, [*frames, *new], "data", dict(model=dict(sha256="one"), parameters=dict(conf=.7)))
    with pytest.raises(ValueError, match="train или val"):
        record_usage(ws, [dict(new[0], split="test")], "other")


@pytest.mark.parametrize("ident", [TRAIN, DIAGNOSE, DATA, COMPARE, DEFEND])
def test_unrun_lesson_rejects_a_copied_report(tmp_path, ident):
    ws = LearningWorkspace(tmp_path)
    folder = ws.create_project(ident)
    save(folder/"report.json", dict(unit=ident, ok=True))
    assert not ws.run_check()["ok"] and not ws.unit_view(ident)["mastered"]


@pytest.mark.learn_slow
@pytest.mark.parametrize("topic", ["tray", "home"])
def test_cpu_applied_labs_and_tampered_weights(tmp_path, monkeypatch, topic):
    from smartrain.core.training.managed_model_resolver import (
        learn_model_cache_dir,
        prefetch_learn_model,
        verified_cached_model,
    )
    from smartrain.services.learn.jobs import JobManager
    from smartrain.services.learn.run_session import RunSession

    w = LearningWorkspace(tmp_path / "learn")
    models = learn_model_cache_dir(w.root)
    models.mkdir(parents=True, exist_ok=True)
    model = verified_cached_model("yolo11n.pt")
    if model is not None:
        shutil.copyfile(model, models / "yolo11n.pt")
    else:
        try:
            prefetch_learn_model("yolo11n.pt", w.root)
        except OSError as exc:
            pytest.skip(f"CPU labs require cached yolo11n.pt: {exc}")
    monkeypatch.setenv("SMART_TRAIN_LEARN_ROOT", str(w.root))
    pilot = runpy.run_path(str(Path(__file__).parents[1] / "scripts/learn/pilot_cpu.py"))
    manager = JobManager(w, RunSession())
    lessons = FIX["IDS"] if topic == "tray" else FIX["IDS"][3:]
    for uid in lessons:
        FIX["practice"](w, manager, uid, tmp_path, pilot["run"],
                        factor="conf" if topic == "tray" else "epochs", topic=topic)
    assert w.status()["mastered"] == len(lessons)
    project = read(w.project_dir(COMPARE), "report.json")
    assert (project["A"]["model"] == project["B"]["model"]) == (topic == "tray")
    model = w.state_dir / project["A"]["model"]["weights"]
    model.write_bytes(model.read_bytes()+b"changed")
    assert not w.unit_view(COMPARE)["mastered"] and not w.unit_view(DEFEND)["mastered"]
    assert w.unit_view(DATA)["mastered"]
