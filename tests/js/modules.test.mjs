import assert from "node:assert/strict";
import test from "node:test";

import { requirementsText, attemptStatus, phaseLabel, runCommandText } from "../../smartrain/learn_ui/assignment.js";
import { lessonCountText, nextUnitAfter, routeProgress, unitState } from "../../smartrain/learn_ui/catalog.js";
import { quizFeedbackText, quizOutcomeText } from "../../smartrain/learn_ui/quiz.js";
import {
  diagnoseJob, jobAttemptNumber, jobMetaText, jobStateLabel, jobSummary, progressText,
} from "../../smartrain/learn_ui/results.js";
import { initialTheme } from "../../smartrain/learn_ui/theme.js";

test("phase label puts an edited solution before any earlier success", () => {
  assert.equal(phaseLabel({ mastered: true }, true), "Нужна повторная проверка");
  assert.equal(phaseLabel({ needs_recheck: true, mastered: true }), "Нужна повторная проверка");
  assert.equal(phaseLabel({ mastered: true }), "Навык подтверждён");
  assert.equal(phaseLabel({ phase: "transfer" }), "Новый вариант");
  assert.equal(phaseLabel({ phase: "practice", completed: true }), "Практика пройдена");
  assert.equal(phaseLabel({ phase: "practice" }), "Практика");
});

test("run preview names the command the Run button executes", () => {
  assert.equal(runCommandText({ project: { run: { kind: "python", target: "train.py" } } }), "python train.py");
  assert.equal(runCommandText({ project: { run: { kind: "cli", args: ["scan", "--json"] } } }), "smartrain scan --json");
  assert.equal(runCommandText({ project: { run: { kind: "none" } } }), "");
});

test("attempt status prefers a successful check and flags a stale one", () => {
  assert.equal(attemptStatus({ latest_successful_check: { current: true, phase: "transfer" } }), "Навык подтверждён");
  assert.equal(attemptStatus({ latest_successful_check: { current: false, phase: "practice" } }), "Нужно повторно проверить");
  assert.equal(attemptStatus({ latest_job: { state: "timeout" } }), "Последнее задание: тайм-аут");
  assert.equal(attemptStatus({}), "Проверок пока нет");
});

test("next lesson skips mastered ones and reports the end of the course", () => {
  const units = [{ id: "a", mastered: true }, { id: "b", mastered: true }, { id: "c", mastered: false }];
  assert.equal(nextUnitAfter(units, "a").id, "c");
  assert.equal(nextUnitAfter(units, "c"), null, "an unmastered lesson offers no next step");
  assert.deepEqual(nextUnitAfter([{ id: "a", mastered: true }], "a"), { done: true });
  assert.ok(nextUnitAfter([{ id: "a", mastered: true }, { id: "b", mastered: true }], "a").done);
  assert.equal(nextUnitAfter([{ id: "a" }, { id: "b", mastered: true }], "b").id, "a");
});

test("catalog helpers: route, state and Russian lesson counts", () => {
  const progress = { track: "operator", mastered: ["x"], tracks: { engineer: { mastered: ["y"] } } };
  assert.deepEqual(routeProgress(progress, "engineer"), { mastered: ["y"] });
  assert.equal(routeProgress(progress, "operator"), progress);
  assert.deepEqual(routeProgress({ track: "operator" }, "engineer"), {});
  assert.equal(unitState({ id: "x", needs_recheck: true }, new Set(["x"]), new Set()), "recheck");
  assert.equal(unitState({ id: "x" }, new Set(), new Set(["x"])), "completed");
  assert.deepEqual([1, 3, 5].map(lessonCountText), ["1 урок", "3 урока", "5 уроков"]);
});

test("quiz feedback hides the old solution on a wrong answer", () => {
  const text = quizFeedbackText({ correct: false, message: "Неверно.", selected_text: "A", selected_why: "A про другое.", expected_text: "B", explanation: "Потому что B." });
  assert.equal(text, "Вернитесь к примеру в уроке.");
  assert.equal(quizFeedbackText({correct:true, selected_text:"А.", explanation:"А"}), "Верно.");
  assert.match(quizFeedbackText({ correct: null }), /Ответ не выбран\./);
  assert.equal(quizOutcomeText({ ok: true, phase: "practice", diagnostics: [] }, { sameAttempt: true, hasTransfer: true }),
    "Практика пройдена.");
  assert.match(quizOutcomeText({ ok: true, diagnostics: [] }, { sameAttempt: false }), /предыдущей попытке/);
  assert.match(quizOutcomeText({ ok: true, stale: true }, { sameAttempt: true }), /устарела/);
});

test("job state label and summary say what to do next", () => {
  assert.equal(jobStateLabel({ state: "passed", kind: "run" }), "Запуск завершён");
  assert.equal(jobStateLabel({ state: "passed", kind: "check", result: { stale: true } }), "Результат устарел");
  assert.equal(jobStateLabel({ state: "timeout" }), "Превышено время");
  const practice = jobSummary({ state: "passed", kind: "check", phase: "practice", result: {} }, { sameAttempt: true, hasTransfer: true });
  assert.equal(practice.state, "passed");
  assert.match(practice.text, /Практика пройдена/);
  assert.equal(jobSummary({ state: "passed", kind: "check", phase: "practice", result: {} }, { sameAttempt: true, hasTransfer: false }).text,
    "Урок освоен.");
  assert.match(jobSummary({ state: "passed", kind: "check", phase: "transfer", result: {} }, { sameAttempt: false }).text, /Результат сохранён/);
  assert.deepEqual(jobSummary({ state: "failed", detail: "Нет файла" }, {}), { state: "failed", text: "Нет файла" });
  assert.equal(jobSummary({ state: "skipped" }, {}).state, "neutral");
});

test("job meta and attempt number", () => {
  const meta = jobMetaText({ kind: "check", command: ["python", "fix.py"], device: "cpu", started_at: 10, finished_at: 13, exit_code: 0 });
  assert.equal(meta, "Проверка: python fix.py · Устройство: cpu · Время: 3 с · Код завершения: 0");
  assert.equal(jobAttemptNumber({ attempt_id: "b" }, [{ id: "a" }, { id: "b" }]), 2);
  assert.equal(jobAttemptNumber({ attempt_id: "operator:ult_01:attempt-7" }, []), 7);
  assert.equal(jobAttemptNumber({ attempt_id: "x" }, []), null);
});

test("progress text reads epochs from the training log", () => {
  const job = { state: "running", kind: "run", started_at: 100, log: "      2/4      0G      1.2      3.4      1.1      8      64: 50%|█████     | 1/2 [00:01<00:01,  1.0it/s]\n" };
  const { share, text } = progressText(job, 165);
  assert.match(text, /эпоха 2 из 4/);
  assert.match(text, /прошло 1 мин 5 с/);
  assert.ok(share > 0.25 && share < 0.5, share);
  assert.deepEqual(progressText({ state: "queued" }), { share: null, text: "Задание в очереди…" });
});

test("diagnosis uses the final exception line, not an earlier traceback frame", () => {
  const log = [
    "Traceback (most recent call last):",
    '  File "train.py", line 3, in <module>',
    "FileNotFoundError: no such file",
    "During handling of the above exception, another exception occurred:",
    "yaml.scanner.ScannerError: mapping values are not allowed here",
  ].join("\n");
  const found = diagnoseJob({ state: "failed", log });
  assert.equal(found.title, "Файл YAML не читается");
  assert.equal(found.excerpt, "yaml.scanner.ScannerError: mapping values are not allowed here");
  assert.equal(diagnoseJob({ state: "failed", log: "ModuleNotFoundError: No module named 'onnx'" }).title, "Не установлен модуль «onnx»");
  assert.equal(diagnoseJob({ state: "timeout" }).title, "Задание не уложилось в отведённое время");
  assert.equal(diagnoseJob({ state: "passed", log: "ValueError: x" }), null);
  assert.equal(diagnoseJob({ state: "failed", log: "ValueError: bad value" }).title, "Программа завершилась с ошибкой");
  assert.equal(diagnoseJob({ state: "failed", log: "all fine" }), null);
});

test("theme: a saved choice wins over the system preference", () => {
  assert.equal(initialTheme("light", true), "light");
  assert.equal(initialTheme("dark", false), "dark");
  assert.equal(initialTheme(null, true), "dark");
  assert.equal(initialTheme("weird", false), "light");
});

test("independent code and archived checks are distinct", () => {
  const earned = {practice: {source:"0.0.13", source_attempt:"operator:x:attempt-2"}};
  const text = requirementsText({requirements:{earned, missing:["code", "transfer"]}}).join(" ");
  assert.match(text, /попытке 2/);
  assert.match(text, /Свой код/);
  assert.match(text, /Новый вариант/);
  assert.deepEqual(requirementsText({}), []);
  assert.match(jobSummary({kind:"probe",state:"passed",detail:"Три примера"},{}).text, /Три примера/);
});
