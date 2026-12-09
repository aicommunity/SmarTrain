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
