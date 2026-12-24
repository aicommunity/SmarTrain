"""Generate a reading-order review sheet without exporting answer keys."""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from smartrain.services.learn.catalog import load_catalog, load_checks, load_glossary

ROOT = Path(__file__).resolve().parents[2] / "smartrain" / "courses"
EXCEPTIONS = {"ID", "X", "Y", "H", "W", "B", "C", "R", "G", "A", "BGR", "README", "UTF", "OK", "UI"}
WORDS = re.compile(r"\b(?:[A-Z][A-Z0-9]+|mAP(?:50)?|IoU|split|run|seed|batch|checkpoint|baseline|loss|conf|imgsz)\b")
IMAGE = re.compile(r"!\[([^]]*)\]\(([^)]+)\)")


def inventory(unit, checks, glossary):
    events, issues, first, images, links = [], [], {}, [], set()

    def add(kind, ref, text):
        events.append({"kind": kind, "at": ref, "text": text})
        for word in WORDS.findall(re.sub(r"[\w./-]+/[\w./-]+|\.\w+|\b[A-Z]+_\w+", "", text)):
            if word not in EXCEPTIONS:
                first.setdefault(word, ref)

    def image(ref, src, alt):
        images.append(src)
        if not alt.strip() or not (ROOT / src).is_file():
            issues.append(ref)
        add("image", ref, alt)

    lines = (ROOT / unit["source"]).read_text(encoding="utf-8").splitlines()
    code = False
    for i, line in enumerate(lines, 1):
        ref = f'{unit["source"]}:{i}'
        if line.startswith("```"):
            code = not code
        if not line.strip():
            continue
        if code:
            add("code", ref, line)
            continue
        links.update(re.findall(r"\[\[([\w-]+)", line))
        for alt, src in IMAGE.findall(line):
            image(ref, src, alt)
        if line.startswith("|") and (i == 1 or not lines[i - 2].startswith("|")):
            if i == len(lines) or not re.match(r"\|\s*:?-+", lines[i]):
                issues.append(ref)
            add("table", ref, line)
        else:
            add("heading" if line.startswith("#") else "text", ref, line)
    for check_id in (unit["task"], unit.get("self_check")):
        check = checks.get(check_id, {})
        for item in check.get("stimuli", []):
            ref = check_id + "/" + item["id"]
            image(ref, item["image"], item["alt"])
            add("table", ref, json.dumps(item["table"], ensure_ascii=False))
        for q in check.get("questions", []):
            add("question", check_id + "/" + q["id"], q.get("prompt", q.get("text", "")))
    for k in ("first_step", "result_location", "default_file"):
        add("editor", k, unit.get("project", {}).get(k, ""))
    add("transfer", "transfer_prompt", unit.get("transfer_prompt", ""))
    issues.extend(sorted(links.difference(glossary)))
    terms = {t["term"].lower(): k for k, t in glossary.items()}
    review = [word for word in first if terms.get(word.lower()) not in links]
    return dict(first_use=first, review_inline_definitions=review, links=sorted(links), images=images,
                issues=issues, events=events)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    out = parser.parse_args().out
    out.mkdir(parents=True, exist_ok=True)
    records = {key: inventory(unit, load_checks(), load_glossary()) for key, unit in load_catalog()[1].items()}
    images = [src for row in records.values() for src in row["images"]]
    report = ["# Инвентаризация курса", "", f"{len(records)} уроков, {len(images)} включений, "
              f"{len(set(images))} разных иллюстраций.", "",
              "Имена параметров, пути, расширения и обозначения осей рассматриваются в контексте. "
              "Кандидаты на проверку могут иметь определение в обычном тексте.", ""]
    for key, row in records.items():
        report += ["## " + key, "Проверить пояснения в тексте — " + ", ".join(row["review_inline_definitions"]),
                   "", *(f"- {word} — {ref}" for word, ref in row["first_use"].items()),
                   *(f"- {e['kind']} — {e['at']} — {e['text']}" for e in row["events"]
                     if e["kind"] in {"heading", "image", "table", "question"}), ""]
    (out / "inventory.json").write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")
    (out / "inventory.md").write_text("\n".join(report), encoding="utf-8")
    print(report[2], {k: v["issues"] for k, v in records.items() if v["issues"]})
    return int(any(row["issues"] for row in records.values()))


if __name__ == "__main__":
    raise SystemExit(main())
