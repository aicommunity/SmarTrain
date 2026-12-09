import assert from "node:assert/strict";
import test from "node:test";

import { cleanLogLines, parseProgress } from "../../smartrain/learn_ui/log.js";

test("journal cleanup strips ANSI and keeps the final carriage-return update", () => {
  assert.deepEqual(cleanLogLines("\u001b[32mold 1%\u001b[0m\rnew 2%\nplain"), ["new 2%", "plain"]);
});

test("progress parser reads tqdm and current Ultralytics progress formats", () => {
  assert.deepEqual(parseProgress("  2/5   0G  1.23  45%|███  | 9/20 [00:03<00:04, 2.5it/s]"), {
    epoch: { current: 2, total: 5 }, percent: 45, eta: "00:04", download: null,
  });
  assert.deepEqual(parseProgress("45% ━━━━╸────"), {
    epoch: null, percent: 45, eta: null, download: null,
  });
  assert.equal(parseProgress("Downloading weights 45% ━━━━╸────").download, true);
});
