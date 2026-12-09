import assert from "node:assert/strict";
import test from "node:test";

import { parseCsv, parseCsvLine } from "../../smartrain/learn_ui/metrics.js";

test("CSV parser preserves quoted commas and escaped quotes", () => {
  assert.deepEqual(parseCsvLine('1,"0.5","class, helmet","say ""yes"""'), [
    "1", "0.5", "class, helmet", 'say "yes"',
  ]);
});

test("metric CSV values are parsed as numbers while blank input is ignored", () => {
  const parsed = parseCsv("epoch,metrics/mAP50(B)\r\n1,0.5\r\n2,0.75\r\n");
  assert.deepEqual(parsed.header, ["epoch", "metrics/mAP50(B)"]);
  assert.equal(parsed.rows[1]["metrics/mAP50(B)"], 0.75);
  assert.equal(parseCsv("epoch,metric\n"), null);
});

test("metric notes explain near-zero values and give the reference scale", async () => {
  const { metricNotes } = await import("../../smartrain/learn_ui/metrics.js");
  const reference = { map50: 0.81, map50_95: 0.52, test_frames: 64, test_objects: 190, train_frames: 240, epochs: 50 };
  const zero = metricNotes("metrics/mAP50(B)", 0.004, reference, 1);
  assert.equal(zero.length, 2);
  assert.match(zero[0], /Почти ноль — это не поломка\. После 1 эпохи/);
  assert.match(zero[1], /Эталон курса: 0\.810 на своём test \(64 кадров, 190 объектов\)/);
  assert.deepEqual(metricNotes("metrics/precision(B)", 0.6, reference, 20), []);
  assert.equal(metricNotes("metrics/mAP50-95(B)", 0.3, null, 20).length, 0);
});
