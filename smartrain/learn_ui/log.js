export function cleanLogLines(log) {
  return String(log || "")
    .replace(/\x1b\[[0-9;?]*[A-Za-z]/g, "")
    .split("\n")
    .map((line) => {
      const parts = line.split("\r").filter((part) => part.length);
      return parts.length ? parts[parts.length - 1] : "";
    });
}

export function parseProgress(log) {
  const lines = cleanLogLines(log).slice(-80);
  let epoch = null, percent = null, eta = null, download = null;
  for (let index = lines.length - 1; index >= 0; index -= 1) {
    const line = lines[index];
    if (!epoch) {
      const match = /^\s*(\d+)\/(\d+)\s+(?:\d+(?:\.\d+)?[GM]|0G?)\s/.exec(line);
      if (match) epoch = { current: Number(match[1]), total: Number(match[2]) };
    }
    if (percent === null) {
      const match = /(\d{1,3})%\s*(?:\||[━╸╺─]+)/.exec(line);
      if (match) {
        percent = Number(match[1]);
        const time = /<(\d+:\d+(?::\d+)?|\d+(?:\.\d+)?s)/.exec(line);
        eta = time ? time[1] : null;
        if (!epoch && /Downloading\s/.test(line)) download = true;
      }
    }
    if (epoch && percent !== null) break;
  }
  return { epoch, percent, eta, download };
}

const MARKER_RE = /\b[A-Z][A-Z0-9_]*_OK\b|^(?:[A-Z][A-Z0-9_]*)=\S/;
const ERROR_RE = /Traceback \(most recent call last\)|^\S*(?:Error|Exception)\b|\bERROR\b|❌/;
const WARN_RE = /\bWARNING\b|⚠/;
const IMPORTANT_RE = /\b[A-Z][A-Z0-9_]*_OK\b|^(?:[A-Z][A-Z0-9_]*)=\S|Traceback|Error|ERROR|WARNING|⚠|Results saved|saved to|all\s+\d+\s+[\d.]+|^\+ |^(?:Проверьте|Отсутствует|Не удалось|Сначала нажмите|Ошибка|Истекло время|Проверка отменена|solution\.py)/;

export function legacyReason(log) {
  const line = cleanLogLines(log).reverse().find(row => /^Проверьте задание:\s*\S/.test(row));
  return line?.replace(/^Проверьте задание:\s*/, "").slice(0, 400) || "";
}

export function renderLog({
  text, isQuiz, importantOnly, lastText, force, logElement, summaryElement, createNode,
}) {
  if (isQuiz) {
    logElement.textContent = "";
    summaryElement.hidden = true;
    return { lastText, rendered: true };
  }
  if (text === lastText && !force) return { lastText, rendered: false };

  const atBottom = logElement.scrollHeight - logElement.scrollTop - logElement.clientHeight < 30;
  const lines = cleanLogLines(text);
  const fragment = document.createDocumentFragment();
  if (lines.length > 6000) fragment.append(lines.join("\n"));
  else lines.forEach((line, index) => {
    if (importantOnly && !IMPORTANT_RE.test(line)) return;
    const cls = ERROR_RE.test(line) ? "ln-err" : WARN_RE.test(line) ? "ln-warn" : MARKER_RE.test(line) ? "ln-ok" : "";
    if (cls) fragment.append(createNode("span", cls, line));
    else fragment.append(line);
    if (index < lines.length - 1) fragment.append("\n");
  });
  logElement.replaceChildren(fragment);
  if (atBottom) logElement.scrollTop = logElement.scrollHeight;
  renderLogSummary(lines, summaryElement, createNode);
  return { lastText: text, rendered: true };
}

function renderLogSummary(lines, box, createNode) {
  box.replaceChildren();
  const markers = new Set(), values = [];
  let errors = 0, warnings = 0, saved = "";
  lines.forEach((line) => {
    (line.match(/\b[A-Z][A-Z0-9_]*_OK\b/g) || []).forEach((item) => markers.add(item));
    const value = /^([A-Z][A-Z0-9_]*=.*)$/.exec(line.trim());
    if (value && values.length < 6) values.push(value[1]);
    if (ERROR_RE.test(line)) errors += 1;
    if (WARN_RE.test(line)) warnings += 1;
    const where = /Results saved to (.+)$/.exec(line);
    if (where) saved = where[1].trim();
  });
  markers.forEach((item) => box.append(createNode("span", "chip ok", `✓ ${item}`)));
  values.forEach((item) => box.append(createNode("span", "chip", item.length > 80 ? `${item.slice(0, 77)}…` : item)));
  if (saved) box.append(createNode("span", "chip", `Результаты: ${saved}`));
  if (errors) box.append(createNode("span", "chip bad", `Строк с ошибками: ${errors}`));
  if (warnings) box.append(createNode("span", "chip warn", `Предупреждений: ${warnings}`));
  box.hidden = !box.childNodes.length;
}
