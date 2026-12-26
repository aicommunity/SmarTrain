"""Rebuild the teaching subset from a pinned, local NPU-BOLT v3 zip.

The archive is a maintainer input. Installing and using Learn never needs it.
See smartrain/courses/assets/learn_real/README.md for the source and build steps.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import xml.etree.ElementTree as ET
import zipfile
from collections import Counter
from datetime import datetime
from pathlib import Path

from PIL import Image

SOURCE = {
    "title": "NPU-BOLT",
    "authors": ["Yadian Zhao", "Zhenglin Yang", "Chao Xu"],
    "version": 3,
    "published": "2022-05-25",
    "url": "https://www.kaggle.com/datasets/yartinz/npu-bolt/versions/3",
    "download": "https://www.kaggle.com/api/v1/datasets/download/yartinz/npu-bolt?datasetVersionNumber=3",
    "paper": "https://arxiv.org/abs/2205.11191",
    "license": "CC0-1.0",
    "license_url": "https://creativecommons.org/publicdomain/zero/1.0/",
    "archive_sha256": "8a9413a7615e2954db49d42510b802a2ecb26358df5b81400761f66d87de7e07",
}
LABELS = {"bolt_a": "bolt_head", "bolt_b": "bolt_nut"}
NAMES = list(LABELS.values())
# IDs in the authors' AUT collection only. Whole capture days stay together.
# Keep the selection independent of the model, scores and confidence thresholds.
SELECTED = {
    "train": [
        112, 113, 116, 118, 119, 121, 122, 123, 124, 129, 140, 144, 146, 147, 148, 150,
        152, 154, 156, 158, 159, 161, 169, 172, 174, 175, 177, 181, 182, 188, 189, 192,
        195, 196, 199, 202, 203, 3, 18, 21, 23, 30, 31, 35, 39, 40, 57, 69,
    ],
    "val": [173, 183, 24, 34, 45, 56, 66, 97, 108, 110, 111, 131],
    "test": [74, 76, 78, 82, 83, 84, 85, 89, 91, 94, 130, 132, 133, 134, 135, 136],
}
EXERCISES = {116: "empty", 182: "missing", 146: "duplicate", 122: "format"}
# A visually checked area of concrete and metal above the fastener in AUT-0116.
CROP = {116: (168, 0, 2568, 1800)}


def digest(blob: bytes) -> str:
    return hashlib.sha256(blob).hexdigest()


def prepare_frame(archive: zipfile.ZipFile, out: Path, split: str, index: int) -> dict:
    name = f"AUT-{index:04d}"
    raw_image = archive.read(f"VOCFormat/JPEGImages/{name}.jpg")
    raw_xml = archive.read(f"VOCFormat/Annotations/{name}.xml")
    annotation = ET.fromstring(raw_xml)
    if annotation.findtext("filename") != f"{name}.jpg":
        raise ValueError(f"{name}: mismatched annotation")
    with Image.open(io.BytesIO(raw_image)) as im:
        width, height = im.size
        if (width, height) != tuple(int(annotation.findtext(f"size/{k}")) for k in ("width", "height")):
            raise ValueError(f"{name}: image and XML sizes differ")
        exif = im.getexif()
        if exif.get(274, 1) not in (0, 1) or exif.get(272) != "TEL-AN00a":
            raise ValueError(f"{name}: unexpected camera or orientation")
        captured = datetime.strptime(exif.get_ifd(34665)[36867], "%Y:%m:%d %H:%M:%S")
        left, top, right, bottom = CROP.get(index, (0, 0, width, height))
        area = im.crop((left, top, right, bottom))
        size = (480, 360) if area.width > area.height else (360, 480)
        if area.width * size[1] != area.height * size[0]:
            raise ValueError(f"{name}: invalid aspect ratio")
        buf = io.BytesIO()
        area.convert("RGB").resize(size, Image.Resampling.LANCZOS).save(
            buf, "JPEG", quality=92, subsampling=0, optimize=True, exif=b""
        )
    labels = []
    original = []
    for obj in annotation.findall("object"):
        tag = obj.findtext("name")
        x1, y1, x2, y2 = (int(obj.findtext(f"bndbox/{key}")) for key in ("xmin", "ymin", "xmax", "ymax"))
        if tag not in LABELS or not (1 <= x1 <= x2 <= width and 1 <= y1 <= y2 <= height):
            raise ValueError(f"{name}: unexpected class or box")
        original.append([tag, x1, y1, x2, y2])
        # VOC uses one-based inclusive pixel coordinates. Convert to edges first.
        x1 -= 1
        y1 -= 1
        if index in CROP:
            if x1 < right and x2 > left and y1 < bottom and y2 > top:
                raise ValueError(f"{name}: annotation intersects background crop")
            continue
        if min(x2 - x1, y2 - y1) * 192 < 8 * max(width, height):
            raise ValueError(f"{name}: box too small for 192-pixel input")
        box = ((x1 + x2) / (2 * width), (y1 + y2) / (2 * height), (x2 - x1) / width, (y2 - y1) / height)
        labels.append(str(NAMES.index(LABELS[tag])) + " " + " ".join(f"{n:.8f}" for n in box) + "\n")
    if not original or (not labels and index not in CROP):
        raise ValueError(f"{name}: unexpected empty annotation")
    image = f"{split}/images/{name}.jpg"
    label = f"{split}/labels/{name}.txt"
    jpeg, txt = buf.getvalue(), "".join(labels).encode("ascii")
    (out / image).write_bytes(jpeg)
    (out / label).write_bytes(txt)
    frame = {
        "image": image,
        "label": label,
        "group": "AUT-" + captured.date().isoformat(),
        "image_sha256": digest(jpeg),
        "label_sha256": digest(txt),
        "original_image_sha256": digest(raw_image),
        "original_xml_sha256": digest(raw_xml),
        "original_size": [width, height],
        "original_voc": original,
        "size": list(size),
    }
    if index in CROP:
        frame["crop_xyxy"] = list(CROP[index])
    if index in EXERCISES:
        frame["exercise"] = EXERCISES[index]
    return frame


def build(archive_path: Path, out: Path) -> None:
    if out.exists() and any(out.iterdir()):
        raise ValueError("Choose a new or empty directory for the rebuilt data")
    checksum = hashlib.sha256()
    with archive_path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            checksum.update(chunk)
    if checksum.hexdigest() != SOURCE["archive_sha256"]:
        raise ValueError("Unexpected NPU-BOLT v3 archive SHA-256")
    frames, counts, groups = [], {}, {}
    with zipfile.ZipFile(archive_path) as archive:
        for split, ids in SELECTED.items():
            for sub in ("images", "labels"):
                (out / split / sub).mkdir(parents=True)
            objects = Counter()
            for index in ids:
                frame = prepare_frame(archive, out, split, index)
                if groups.setdefault(frame["group"], split) != split:
                    raise ValueError("A capture day occurs in multiple splits")
                if "crop_xyxy" not in frame:
                    objects.update(LABELS[tag] for tag, *_ in frame["original_voc"])
                frames.append(frame)
            counts[split] = {"images": len(ids), "objects": dict(sorted(objects.items()))}
    yaml = "train: train/images\nval: val/images\ntest: test/images\n" + f"nc: {len(NAMES)}\nnames: {NAMES}\n"
    (out / "data.yaml").write_bytes(yaml.encode("ascii"))
    manifest = {
        "version": 1,
        "source": SOURCE,
        "names": NAMES,
        "voc_classes": LABELS,
        "group_rule": "AUT + EXIF DateTimeOriginal calendar day",
        "counts": counts,
        "data_yaml_sha256": digest(yaml.encode("ascii")),
        "frames": frames,
    }
    (out / "manifest.json").write_bytes((json.dumps(manifest, indent=2) + "\n").encode("utf-8"))
    print(json.dumps(counts))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    build(args.archive, args.output)
