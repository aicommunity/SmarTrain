"""Offline checks for the photographic exercise. No model or source download needed."""

import hashlib
import json
import re
from collections import Counter
from pathlib import Path

import pytest
import yaml
from PIL import Image

pytestmark = pytest.mark.learn
PACK = Path(__file__).resolve().parents[1] / "smartrain/courses/assets/learn_real"
MANIFEST = json.loads((PACK / "manifest.json").read_text(encoding="utf-8"))
NAMES = ["bolt_head", "bolt_nut"]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_real_source_and_dataset_contract():
    assert digest(PACK / "manifest.json") == "68d8305af3ed9eb6ead43c7c026e4c57a3b3396521c13762fcc7fb9f03ad076a"
    source = MANIFEST["source"]
    assert (source["title"], source["version"], source["license"]) == ("NPU-BOLT", 3, "CC0-1.0")
    assert MANIFEST["names"] == NAMES
    assert digest(PACK / "data.yaml") == MANIFEST["data_yaml_sha256"]
    assert yaml.safe_load((PACK / "data.yaml").read_text()) == {
        "train": "train/images", "val": "val/images", "test": "test/images", "nc": 2, "names": NAMES,
    }
    assert len(MANIFEST["frames"]) == 76
    for key in ("image", "label", "image_sha256", "original_image_sha256", "original_xml_sha256"):
        assert len({frame[key] for frame in MANIFEST["frames"]}) == 76
    assert len({Path(frame["image"]).stem for frame in MANIFEST["frames"]}) == 76
    expected = {
        "train": (48, 32, 68, 2),
        "val": (12, 9, 14, 3),
        "test": (16, 16, 28, 3),
    }
    groups = set()
    for split, (count, heads, nuts, days) in expected.items():
        frames = [frame for frame in MANIFEST["frames"] if frame["image"].startswith(f"{split}/")]
        assert len(frames) == count
        sessions = {frame["group"] for frame in frames}
        assert len(sessions) == days
        assert sessions.isdisjoint(groups)
        groups.update(sessions)
        for field in ("image", "label"):
            recorded = {PACK / f[field] for f in frames}
            assert recorded == set((PACK / split / (field + "s")).iterdir())
        actual = Counter(int(line.split()[0]) for f in frames for line in (PACK / f["label"]).read_text().splitlines())
        assert actual == {0: heads, 1: nuts}
        assert MANIFEST["counts"][split] == {"images": count, "objects": dict(zip(NAMES, [heads, nuts]))}


@pytest.mark.parametrize("frame", MANIFEST["frames"], ids=lambda f: Path(f["image"]).stem)
def test_real_annotation_round_trip(frame):
    """Reconstruct VOC edges from normalized YOLO rows independently of the builder."""
    split, _, image = frame["image"].split("/")
    assert re.fullmatch(r"AUT-\d{4}\.jpg", image)
    assert frame["label"] == f"{split}/labels/{Path(image).stem}.txt"
    assert re.fullmatch(r"AUT-2022-\d\d-\d\d", frame["group"])
    for field in ("image", "label"):
        assert digest(PACK / frame[field]) == frame[field + "_sha256"]
    with Image.open(PACK / frame["image"]) as im:
        im.load()
        assert im.format == "JPEG" and im.mode == "RGB" and not im.getexif()
        assert list(im.size) == frame["size"] and sorted(im.size) == [360, 480]
    lines = (PACK / frame["label"]).read_text().splitlines()
    if "crop_xyxy" in frame:
        assert frame["exercise"] == "empty" and not lines
        left, top, right, bottom = frame["crop_xyxy"]
        for _, x1, y1, x2, y2 in frame["original_voc"]:
            assert x2 <= left or y2 <= top or x1 - 1 >= right or y1 - 1 >= bottom
        return
    width, height = frame["original_size"]
    assert len(lines) == len(frame["original_voc"]) > 0
    for line, (tag, *voc) in zip(lines, frame["original_voc"]):
        label, *values = line.split()
        assert label == {"bolt_a": "0", "bolt_b": "1"}[tag]
        x, y, w, h = map(float, values)
        assert 0 <= x - w / 2 < x + w / 2 <= 1
        assert 0 <= y - h / 2 < y + h / 2 <= 1
        assert min(w * width, h * height) * 192 / max(width, height) >= 8
        recovered = [(x - w / 2) * width + 1, (y - h / 2) * height + 1,
                     (x + w / 2) * width, (y + h / 2) * height]
        assert recovered == pytest.approx(voc, abs=0.0001)


def test_real_exercise_cases_have_clean_originals():
    frames = [f for f in MANIFEST["frames"] if "exercise" in f]
    assert len(frames) == 4 and all(f["image"].startswith("train/") for f in frames)
    cases = {f["exercise"]: (PACK / f["label"]).read_text().splitlines() for f in frames}
    assert cases["empty"] == []
    assert len(cases["missing"]) == 1 and min(map(float, cases["missing"][0].split()[3:])) > 0.2
    assert len(cases["duplicate"]) == 1 and len(cases["format"]) == 2
