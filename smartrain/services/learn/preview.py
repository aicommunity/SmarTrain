"""Bounded text and record-aware CSV previews."""

from __future__ import annotations

import csv
import io
from pathlib import Path

TEXT_LIMIT = 512 * 1024
CSV_ROWS = 200


def text_preview(path: Path) -> dict:
    size = path.stat().st_size
    with path.open("rb") as stream:
        raw = stream.read(TEXT_LIMIT + 1)
    shortened = len(raw) > TEXT_LIMIT
    text = raw[:TEXT_LIMIT].decode("utf-8-sig", errors="replace")
    result = {"size": size, "truncated": shortened, "text": text,
              "truncation_reason": "byte_limit" if shortened else None}
    if path.suffix.casefold() != ".csv":
        return result
    records: list[list[str]] = []
    stream = io.StringIO(text, newline="")
    ends = [0]
    reader = csv.reader(stream, strict=True)
    try:
        for row in reader:
            if len(records) == CSV_ROWS + 1:
                result.update(truncated=True, truncation_reason="row_limit")
                break
            records.append(row)
            ends.append(stream.tell())
    except csv.Error:
        # A byte-limited preview can end inside a quoted field; never invent a partial record.
        result.update(truncated=True, truncation_reason="incomplete_csv_record")
    if result["truncation_reason"] == "byte_limit" and records and not text.endswith(("\n", "\r")):
        records.pop()
        result["partial_record"] = True
    output = io.StringIO(newline="")
    csv.writer(output).writerows(records)
    result.update(text=output.getvalue(), records=records, raw_text=text[:ends[len(records)]],
                  rows_shown=max(0, len(records) - 1))
    return result
