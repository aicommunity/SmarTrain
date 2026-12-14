import csv
import io

from smartrain.services.learn.preview import TEXT_LIMIT, text_preview


def test_csv_limit_counts_records_including_multiline_fields(tmp_path):
    path = tmp_path / "metrics.csv"
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["epoch", "note"])
        writer.writerows((i, "first\nsecond") for i in range(250))
    preview = text_preview(path)
    assert preview["rows_shown"] == 200
    assert len(list(csv.reader(io.StringIO(preview["text"])))) == 201
    assert preview["truncated"]


def test_large_text_is_bounded_before_decoding(tmp_path, monkeypatch):
    path = tmp_path / "run.log"
    path.write_bytes(b"x" * (TEXT_LIMIT * 3))
    monkeypatch.setattr(type(path), "read_bytes", lambda *_: (_ for _ in ()).throw(AssertionError("unbounded read")))
    preview = text_preview(path)
    assert len(preview["text"]) == TEXT_LIMIT
    assert preview["truncation_reason"] == "byte_limit"
