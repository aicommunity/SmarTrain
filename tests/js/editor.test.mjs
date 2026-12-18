import test from "node:test";
import assert from "node:assert/strict";
import { createEditorController } from "../../smartrain/learn_ui/editor.js";

function node() {
  return {
    style: { setProperty(name, value) { this[name] = value; } }, className: "", title: "", textContent: "", children: [], scrollTop: 0, scrollLeft: 0,
    append(...children) { this.children.push(...children); },
    replaceChildren(...children) { this.children = children; },
  };
}

function fixture() {
  let shortcut;
  globalThis.ResizeObserver = class { observe() {} };
  globalThis.document = { createDocumentFragment: () => node(), addEventListener(_, cb) { shortcut = cb; },
    fonts: { ready: Promise.resolve() }, querySelector: () => null };
  const listeners = new Map(), editor = {
    getClientRects: () => [1], value: "", readOnly: false, scrollTop: 0, scrollLeft: 0, selectionStart: 0, selectionEnd: 0,
    addEventListener(name, callback) { listeners.set(name, callback); },
    closest() { return { classList: { toggle() {} } }; },
    dispatchEvent() { listeners.get("input")(); },
    setRangeText(value, start, end, selectionMode) {
      this.value = this.value.slice(0, start) + value + this.value.slice(end);
      const caret = start + value.length;
      this.selectionStart = this.selectionEnd = selectionMode === "end" ? caret : caret;
    },
    setSelectionRange(start, end) { this.selectionStart = start; this.selectionEnd = end; },
  };
  const lineNumbers = node(), highlights = node();
  const actions = [];
  const controller = createEditorController({
    editor, lineNumbers, highlights,
    make: (tag, className = "", text = "") => Object.assign(node(), { tag, className, textContent: text }),
    highlightInto: (target, line) => { target.textContent = line; },
    getLanguage: () => "python",
    onChange: () => actions.push("change"),
    onSave: () => actions.push("save"),
    onRun: (kind) => actions.push(kind),
    getRunAction: () => "check",
    isBusy: () => false,
  });
  const key = (event) => {
    let prevented = false;
    const action = { preventDefault() { prevented = true; }, ...event };
    listeners.get("keydown")(action); shortcut(action);
    return prevented;
  };
  return { editor, lineNumbers, highlights, actions, controller, key };
}

test("editor highlights requested lines and keeps dirty state while execution locks editing", () => {
  const { editor, lineNumbers, highlights, controller } = fixture();
  controller.setContent("# learn-edit:imgsz ИЗМЕНИТЬ размер\nIMGSZ = 64", { editable: true });
  assert.equal(lineNumbers.children[0].children[1].className, "target-line");
  assert.equal(highlights.children[0].children[1].className, "target-line");
  editor.value += "\n";
  editor.dispatchEvent();
  assert.equal(controller.isDirty(), true);
  controller.setBusy(true);
  assert.equal(editor.readOnly, true);
  assert.equal(controller.isDirty(), true);
  controller.setBusy(false);
  assert.equal(editor.readOnly, false);
});

test("editor ignores marker words outside comments and clears highlights on lesson changes", () => {
  const { editor, lineNumbers, highlights, controller } = fixture();
  controller.setContent('message = "# learn-edit:fake TODO change later"\nplain = "ИЗМЕНИТЬ параметр"\nvalue = 1', { editable: true });
  assert.equal(lineNumbers.children[0].children.filter((child) => child.className === "target-line").length, 0);

  controller.setContent("# learn-edit:imgsz ИЗМЕНИТЬ: выберите размер\nimgsz = 64", { editable: true });
  assert.equal(highlights.children[0].children[1].className, "target-line");
  controller.setContent("value = 2", { editable: true });
  assert.equal(lineNumbers.children[0].children.some((child) => child.className === "target-line"), false);
  assert.equal(highlights.children[0].children.some((child) => child.className === "target-line"), false);
});

test("editor supports four-space Tab, escape then Tab, save, and run shortcuts", () => {
  const { editor, actions, controller, key } = fixture();
  controller.setContent("x = 1", { editable: true });
  editor.selectionStart = editor.selectionEnd = 4;
  assert.equal(key({ key: "Tab", shiftKey: false }), true);
  assert.equal(editor.value, "x =     1");
  assert.equal(actions.at(-1), "change");
  key({ key: "Escape" });
  assert.equal(key({ key: "Tab", shiftKey: false }), false);
  assert.equal(editor.value, "x =     1");
  assert.ok(key({ key: "ы", code: "KeyS", ctrlKey: true }));
  assert.equal(actions.at(-1), "save");
  key({ key: "s", ctrlKey: true });
  key({ key: "Enter", ctrlKey: true });
  assert.deepEqual(actions.slice(-2), ["save", "check"]);
});
