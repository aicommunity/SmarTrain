export function createEditorController({
  editor,
  lineNumbers,
  highlights,
  make,
  highlightInto,
  getLanguage,
  onChange = () => {},
  onSave = () => {},
  onRun = () => {},
  getRunAction = () => "run",
  isBusy = () => false,
}) {
  let baseline = "";
  let editable = false;
  let busy = false;
  let escArmed = false;

  function isDirty() {
    return Boolean(editable && editor.value !== baseline);
  }

  function applyReadOnly() {
    editor.readOnly = busy || !editable;
    editor.closest(".editor-code").classList.toggle("readonly", editor.readOnly);
  }

  function renderLines() {
    const lines = editor.value.split(/\r?\n/), gutter = document.createDocumentFragment();
    const overlay = document.createDocumentFragment(), highlighted = new Set();
    // Подсвечиваем маркеры задания только в комментариях, а не внутри строк и обычного текста.
    const marker = /(?:^|\s)(?:#|\/\/|<!--)[^\r\n]*?(?:ИЗМЕНИТЬ|НАСТРОИТЬ|ЗАМЕНИТЬ|УКАЖИТЕ|TODO)/i;
    const isComment = (line) => /^(?:#|\/\/|\/\*|\*|<!--)/.test(line.trim());
    lines.forEach((line, index) => {
      if (!marker.test(line)) return;
      if (isComment(line)) {
        for (let next = index + 1; next < lines.length; next += 1) {
          if (!lines[next].trim() || isComment(lines[next])) continue;
          highlighted.add(next); break;
        }
      } else highlighted.add(index);
    });
    const language = lines.length <= 3000 ? getLanguage() : "";
    lines.forEach((line, index) => {
      const number = make("span", "", String(index + 1));
      const source = make("span");
      if (line && language) highlightInto(source, line, language);
      else source.textContent = line || "​";
      if (highlighted.has(index)) {
        number.className = "target-line";
        number.title = "Строка, которую нужно изменить для задания";
        source.className = "target-line";
      }
      gutter.append(number); overlay.append(source);
    });
    lineNumbers.replaceChildren(gutter);
    highlights.replaceChildren(overlay);
    syncScroll();
  }

  function syncScroll() {
    lineNumbers.scrollTop = editor.scrollTop;
    highlights.scrollTop = editor.scrollTop;
    highlights.scrollLeft = editor.scrollLeft;
  }

  function setContent(content, { editable: canEdit = true, clean = true } = {}) {
    editor.value = content || "";
    editable = canEdit;
    if (clean) baseline = editor.value;
    applyReadOnly();
    renderLines();
  }

  function setBusy(value) {
    busy = Boolean(value);
    applyReadOnly();
  }

  function acceptCurrent() {
    baseline = editor.value;
  }

  editor.addEventListener("input", () => { renderLines(); onChange(); });
  editor.addEventListener("scroll", syncScroll);
  editor.addEventListener("keydown", (event) => {
    if (event.key === "Escape") { escArmed = true; return; }
    if (event.key === "Tab") {
      if (escArmed || editor.readOnly) { escArmed = false; return; }
      event.preventDefault();
      const start = editor.selectionStart, end = editor.selectionEnd;
      if (event.shiftKey) {
        const lineStart = editor.value.lastIndexOf("\n", start - 1) + 1;
        const indent = /^ {1,4}/.exec(editor.value.slice(lineStart))?.[0] || "";
        if (indent) {
          editor.setRangeText("", lineStart, lineStart + indent.length, "preserve");
          editor.setSelectionRange(Math.max(lineStart, start - indent.length), Math.max(lineStart, end - indent.length));
        }
      } else editor.setRangeText("    ", start, end, "end");
      editor.dispatchEvent(new Event("input"));
      return;
    }
    escArmed = false;
    if ((event.ctrlKey || event.metaKey) && event.key.toLowerCase() === "s") {
      event.preventDefault();
      if (!isBusy()) onSave();
    }
    if ((event.ctrlKey || event.metaKey) && event.key === "Enter") {
      event.preventDefault();
      if (!isBusy()) onRun(event.shiftKey || getRunAction() === "check" ? "check" : "run");
    }
  });

  return { isDirty, renderLines, syncScroll, setContent, setBusy, acceptCurrent };
}
