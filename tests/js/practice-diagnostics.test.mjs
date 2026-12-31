import assert from "node:assert/strict";
import test from "node:test";

import { legacyReason } from "../../smartrain/learn_ui/log.js";
import { diagnosticGroups, jobContextText, jobSummary } from "../../smartrain/learn_ui/results.js";

test("legacy worker explanation replaces a bare exit code without changing job state", () => {
  const log = "Проверьте задание: Сверьте split и дату.\r\n";
  assert.equal(legacyReason(log), "Сверьте split и дату.");
  const job = { kind: "run", state: "failed", detail: "Запуск завершён, код 1", log };
  assert.deepEqual(jobSummary(job, {}), {state: "failed", text: "Сверьте split и дату."});
  assert.equal(jobSummary({...job, state: "passed"}, {}).state, "neutral");
  assert.match(jobSummary({...job, log: ""}, {}).text, /запуск/);
});

test("repeated cases share a hint, distinct lines stay independent, no changes to history", () => {
  const item = {code: "syntax", stage: "Код", message: "Проверьте синтаксис", hint: "Проверьте отступы", line: 12};
  const result = { diagnostics: [item, {...item}, {...item, line: 13}] };
  const groups = diagnosticGroups(result);
  assert.deepEqual(groups.map(group => group.count), [2, 1]);
  assert.equal(result.diagnostics.length, 3);
  assert.equal(item.count, undefined);
  const job = {state: "failed", detail: "error", kind: "probe", result};
  assert.equal(jobSummary(job, {}).text, item.message);
  assert.match(jobSummary({...job, result:{...result, stale:true}}, {}).text, /прежней версии/);
});

test("replay job context labels non-credit copies instead of unknown attempt", () => {
  const units = [{ id: "st_01_workspace", title: "Рабочее пространство" }];
  const text = jobContextText({ unit_id: "st_01_workspace", attempt_id: "deadbeef", replay_id: "deadbeef", created_at: 1700000000 }, units, []);
  assert.match(text, /учебная копия/);
  assert.doesNotMatch(text, /попытка не определена/);
});
