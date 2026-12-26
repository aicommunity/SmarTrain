import test from "node:test";
import assert from "node:assert/strict";
import { createDraftController } from "../../smartrain/learn_ui/drafts.js";

function fixture(outcomes) {
  const listeners = {};
  globalThis.window = { addEventListener(name, callback) { listeners[name] = callback; } };
  globalThis.document = { hidden: false, addEventListener() {} };
  const sent = [];
  const api = async (_, { body }) => {
    const ok = outcomes[Math.min(sent.length, outcomes.length - 1)];
    sent.push(JSON.parse(body));
    if (!ok) throw new Error("Нет связи");
    return { editor_token: "token-" + sent.length };
  };
  const status = { hidden: true, textContent: "" };
  const drafts = createDraftController(api, status);
  drafts.bind({ editable: true, editor_token: "token-0", relative_path: "solution.py", sha256: "0" }, "unit", "operator");
  return { drafts, sent, status, leave: () => listeners.pagehide() };
}

test("a draft that failed once is sent again by the next action", async () => {
  const { drafts, sent, status } = fixture([false, true]);
  drafts.edit("print(1)", true);
  await assert.rejects(drafts.flush(), /Нет связи/);
  assert.match(status.textContent, /Не удалось сохранить черновик/);
  await drafts.flush();
  assert.deepEqual(sent.map(item => item.content), ["print(1)", "print(1)"]);
  assert.equal(drafts.pending(), false);
  assert.match(status.textContent, /Черновик сохранён/);
  await drafts.flush();
  assert.equal(sent.length, 2);
});

test("a lasting failure is reported once per action", async () => {
  const { drafts, sent } = fixture([false]);
  drafts.edit("print(1)", true);
  await assert.rejects(drafts.flush());
  await assert.rejects(drafts.flush());
  assert.equal(sent.length, 2);
  assert.equal(drafts.pending(), true);
});

test("a newer edit replaces the failed draft", async () => {
  const { drafts, sent } = fixture([false, true]);
  drafts.edit("old", true);
  await assert.rejects(drafts.flush());
  drafts.edit("new", true);
  await drafts.flush();
  assert.deepEqual(sent.map(item => item.content), ["old", "new"]);
});

test("closing the page sends the failed draft again", async () => {
  const { drafts, sent, leave } = fixture([false, true]);
  drafts.edit("print(1)", true);
  await assert.rejects(drafts.flush());
  leave();
  await drafts.flush();
  assert.equal(sent.length, 2);
  assert.equal(drafts.pending(), false);
});
