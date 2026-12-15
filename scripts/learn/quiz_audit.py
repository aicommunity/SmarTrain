"""Run with python -m scripts.learn.quiz_audit OUTPUT_PREFIX from the checkout."""
import json
import re
import sys
from pathlib import Path
from statistics import mean

from smartrain.services.learn.catalog import load_catalog, load_checks


def summary(rows):
    return {
        "count": len(rows),
        "longest": sum(r["ratio"] > 1 for r in rows),
        "shortest": sum(r["shortest"] for r in rows),
        "extreme": sum(r["ratio"] >= 1.5 for r in rows),
        "mean_ratio": round(mean(r["length"] for r in rows) / mean(r["wrong_mean"] for r in rows), 5),
        "positions": [sum(r["position"] == i for r in rows) for i in range(1, 5)],
        "missing_why": sum(r["missing_why"] for r in rows),
        "missing_hint": sum(r["missing_hint"] for r in rows),
    }


def audit():
    checks = load_checks()
    rows = []
    units = load_catalog()[1]
    for uid, unit in units.items():
        field = "self_check" if unit.get("self_check") else "task"
        check = checks[unit[field]]
        for q in check["questions"]:
            options = q["options"]
            lengths = [len(o["text"].strip()) for o in options]
            pos, = [i for i, o in enumerate(options) if o["id"] == q["correct"]]
            wrong = [o for i, o in enumerate(options) if i != pos]
            sizes = lengths[:pos] + lengths[pos + 1:]
            n = lengths[pos]
            rows.append(dict(
                unit=uid, question=q["id"], kind=field, options=len(options), lengths=lengths, position=pos + 1,
                length=n, wrong_mean=mean(sizes), rank=1 + sum(m > n for m in sizes), shortest=n < min(sizes),
                ratio=n / max(sizes), missing_why=sum(not o.get("why") for o in wrong),
                missing_hint=sum(not o.get("hint") for o in wrong),
                flags=[o["id"] for o in options if re.search(
                    r"\b(всегда|никогда|гарантированно|только)\b|да, но", o["text"], re.I)],
            ))
    groups = {"all": summary(rows)}
    for group in ["task", "self_check", *units]:
        groups[group] = summary([r for r in rows if group in (r["kind"], r["unit"])])
    return {"groups": groups, "questions": rows}


if __name__ == "__main__":
    prefix = Path(sys.argv[1])
    report = audit()
    Path(f"{prefix}.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    lines = ["# Аудит вопросов", "", "| Группа | Всего | Длиннее | Короче | ≥1,5 | Средние | Позиции | Без why | Без hint |",
             "|---|---:|---:|---:|---:|---:|---|---:|---:|"]
    for key, group in report["groups"].items():
        lines.append(f"| {key} | " + " | ".join(map(str, group.values())) + " |")
    lines.extend(["", "| Урок / вопрос | Тип | Длины | Позиция | Ранг | Отношение | Без why/hint | Маркеры |",
                  "|---|---|---|---|---|---|---|---|"])
    for row in report["questions"]:
        lines.append("| {unit}/{question} | {kind} | {lengths} | {position} | {rank} | {ratio:.2f} | "
                     "{missing_why}/{missing_hint} | {flags} |".format(**row))
    Path(f"{prefix}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines[4:7]))
