// Job results: state labels, summary, progress, failure diagnosis and result files (E5: split out of app.js).
import { $, make } from "./dom.js";
import { cleanLogLines, legacyReason, parseProgress } from "./log.js";
import { predictionRows, renderCsv as renderCsvTable } from "./metrics.js";

// Compare the learner's two runs only. Older or incomplete reports may still
// be inspected frame by frame, but cannot confirm or refute a forecast.
export function predictionComparison(rows) {
  if (!rows.length || !rows.every(([base, selected]) =>
    base?.key === "baseline" && selected?.key === "selected" &&
    base.conf === 0.25 && selected.conf === 0.01 && base.imgsz === selected.imgsz &&
    base.sha256 && base.sha256 === selected.sha256 && base.name === selected.name &&
    [base, selected].every(item => Number.isInteger(item.box_count) && item.box_count >= 0)
  )) return null;
  const before = rows.reduce((total, row) => total + row[0].box_count, 0);
  const after = rows.reduce((total, row) => total + row[1].box_count, 0);
  return { before, after, delta: after - before };
}

export const JOB_STATE_NAMES = { queued: "В очереди", running: "Выполняется", passed: "Успешно", failed: "Не пройдено", error: "Ошибка", timeout: "Превышено время", cancelled: "Остановлено", skipped: "Пропущено" };

export function isRunning(state) { return state === "queued" || state === "running"; }

export function jobStateLabel(job) {
  if (job.state !== "passed") return JOB_STATE_NAMES[job.state] || job.state;
  if (job.result && job.result.stale) return "Результат устарел";
  return job.kind === "experiment" ? "Эксперимент завершён" : job.kind === "prepare" ? "Модель подготовлена" : job.kind === "run" ? "Запуск завершён" : job.kind === "demo" ? "Демонстрация завершена" : "Проверка пройдена";
}

export function jobMetaText(job, now = Date.now() / 1000) {
  const started = Number(job.started_at || job.created_at || 0), finished = Number(job.finished_at || now);
  const seconds = started ? Math.max(0, Math.round(finished - started)) : null;
  const exitCode = job.exit_code ?? (job.result && job.result.exit_code);
  const device = (job.result && job.result.device) || job.device || "не задано";
  const actionLabel = job.kind === "check" ? `Проверка: ${(job.command || []).join(" ") || "—"}`
    : job.kind === "demo" ? `Демонстрация: ${job.demo_id || "—"}`
      : `Команда: ${(job.command || []).join(" ") || "—"}`;
  return [
    actionLabel,
    `Устройство: ${device}`,
    seconds === null ? "Время: —" : `Время: ${seconds} с`,
    exitCode === null || exitCode === undefined ? "Код завершения: —" : `Код завершения: ${exitCode}`,
    job.log_truncated ? "Журнал сокращён" : "",
  ].filter(Boolean).join(" · ");
}

export function jobAttemptNumber(job, attempts) {
  const index = (attempts || []).findIndex((attempt) => attempt.id === job.attempt_id);
  const match = /:attempt-(\d+)$/.exec(job.attempt_id || "");
  return index >= 0 ? index + 1 : match ? Number(match[1]) : null;
}

export function jobContextText(job, units, attempts) {
  const unitTitle = (units || []).find((unit) => unit.id === job.unit_id)?.title || job.unit_id || "Урок";
  const attemptNumber = jobAttemptNumber(job, attempts);
  const created = Number(job.created_at || 0);
  const createdLabel = created ? new Date(created * 1000).toLocaleString("ru-RU", { dateStyle: "medium", timeStyle: "short" }) : "время неизвестно";
  const scope = job.replay_id ? "учебная копия" : attemptNumber ? `попытка ${attemptNumber}` : "попытка не определена";
  return `Урок «${unitTitle}» · ${scope} · ${createdLabel}`;
}

export function clearResultPanels() {
  $("job-state").textContent = "Нет задания";
  $("job-display-context").textContent = ""; $("job-context").textContent = ""; $("job-meta").textContent = "";
  $("job-technical").open = false; $("job-technical").dataset.jobId = "";
  $("log").textContent = ""; $("job-diagnosis").replaceChildren(); $("job-diagnosis").hidden = true;
  $("file-list").replaceChildren(); $("image-list").replaceChildren();
  $("file-preview").replaceChildren(); $("metric-summary").replaceChildren();
  $("metric-preview").textContent = "Результаты появятся после запуска или проверки.";
  $("job-progress").hidden = true; $("stdin-form").hidden = true;
}

const supportAdvice = "Откройте вкладку «Вывод» и «Технические сведения». При обращении приложите номер урока, идентификатор задания, код завершения и последние строки журнала без личных данных.";

// Keep the full receipt. Repeated failures of the same rule need only one explanation.
export function diagnosticGroups(result) {
  const grouped = new Map();
  for (const item of Array.isArray(result?.diagnostics) ? result.diagnostics : []) {
    if (!item || typeof item.message !== "string" || !item.message || !item.stage || !item.hint) continue;
    const key = JSON.stringify([item.stage, item.code, item.message, item.hint, item.file, item.line, item.field]);
    if (grouped.has(key)) grouped.get(key).count++;
    else grouped.set(key, { ...item, count: 1 });
  }
  return [...grouped.values()];
}

function failureReason(job) {
  const first = diagnosticGroups(job.result)[0];
  if (first && !["run_failed", "check_failed"].includes(first.code)) return first.message;
  const useful = [job.detail, job.result?.detail, job.result?.message, job.result?.diagnostics?.[0]?.message]
    .find(text => typeof text === "string" && text.trim() && !/^Запуск завершён, код |^Выполняется$/.test(text));
  const diagnosis = diagnoseJob(job);
  if (first && diagnosis) return diagnosis.title;
  return useful || legacyReason(job.log) || diagnosis?.title ||
    (job.kind === "run" ? "Не удалось завершить запуск программы." : "Не удалось завершить проверку задания.");
}

// One plain-language sentence about where the job stands and what to do next.
export function jobSummary(job, { sameAttempt, hasTransfer }) {
  const result = job.result || {};
  if (isRunning(job.state)) {
    const actions = { check: "Проверяем задание…", demo: "Читаем сведения о модели…",
      prepare: "Загружаем модель…", experiment: "Проводим эксперимент…" };
    return { state: "running", text: actions[job.kind] || "Программа выполняется…" };
  }
  if (result.stale) return { state: "failed", text: "Файл или попытка изменились. Ниже сохранён результат прежней версии." };
  if (["failed", "error", "timeout"].includes(job.state)) return { state: "failed", text: failureReason(job) };
  if (job.state === "passed" && job.kind === "experiment") return { state: "passed", text: "Сравните метрики и изображения обеих моделей." };
  if (job.state === "passed" && job.kind === "prepare") return { state: "passed", text: "Модель готова." };
  if ((job.kind === "probe" || job.project_mode) && ["passed", "failed"].includes(job.state)) {
    return {state: job.state === "passed" ? "neutral" : "failed", text: job.detail || result.detail};
  }
  if (job.state === "passed" && job.kind === "run") return { state: "neutral", text: "Запуск завершён." };
  if (job.state === "passed" && job.kind === "demo") return { state: "passed", text: "Сведения о модели сохранены." };
  if (job.state === "passed" && job.kind === "check") {
    const text = !sameAttempt ? "Результат сохранён для другой попытки."
      : job.phase === "practice" && hasTransfer ? "Практика пройдена." : "Урок освоен.";
    return { state: "passed", text };
  }
  if (job.state === "skipped") return { state: "neutral", text: "Проверка пропущена и не засчитывается. Посмотрите причину в журнале." };
  if (job.state === "cancelled") return { state: "failed", text: "Выполнение остановлено." };
  return {
    state: "failed",
    text: job.detail || result.message || result.detail || (job.state === "failed" ? "Условие задания не выполнено. Подробности и диагностика — в журнале ниже." : `Задание завершилось со статусом «${JOB_STATE_NAMES[job.state] || job.state}». Подробности — в журнале.`),
  };
}

export function progressText(job, now = Date.now() / 1000) {
  const { epoch, percent, eta, download } = parseProgress(job.log || "");
  const started = Number(job.started_at || job.created_at || 0);
  const elapsed = started ? Math.max(0, Math.round(now - started)) : 0;
  const elapsedText = elapsed >= 60 ? `${Math.floor(elapsed / 60)} мин ${elapsed % 60} с` : `${elapsed} с`;
  if (job.state === "queued") return { share: null, text: "Задание в очереди…" };
  if (epoch) {
    return {
      share: ((epoch.current - 1) + (percent === null ? 0 : percent / 100)) / Math.max(1, epoch.total),
      text: `Обучение: эпоха ${epoch.current} из ${epoch.total}${percent === null ? "" : ` · ${percent}% эпохи`}${eta ? ` · до конца эпохи ≈ ${eta}` : ""} · прошло ${elapsedText}`,
    };
  }
  if (download && percent !== null) return { share: percent / 100, text: `Загрузка стартовых весов: ${percent}%${eta ? ` · осталось ≈ ${eta}` : ""}. Это происходит один раз.` };
  if (percent !== null) return { share: percent / 100, text: `Выполнено ${percent}%${eta ? ` · осталось ≈ ${eta}` : ""} · прошло ${elapsedText}` };
  return { share: null, text: `${job.kind === "check" ? "Проверка" : job.kind === "demo" ? "Демонстрация" : "Программа"} выполняется · прошло ${elapsedText}` };
}

export function renderProgress(job, { isQuiz }) {
  const box = $("job-progress"), bar = box.querySelector(".job-progress-bar");
  box.hidden = !isRunning(job.state) || isQuiz;
  if (box.hidden) return;
  const { share, text } = progressText(job);
  bar.classList.toggle("indeterminate", share === null);
  $("job-progress-fill").style.width = share === null ? "" : `${Math.min(100, Math.round(share * 100))}%`;
  $("job-progress-text").textContent = text;
}

// Plain-language diagnosis of common failures (U20).
const DIAGNOSES = [
  { re: /CUDA out of memory|OutOfMemoryError/i, title: "Не хватило памяти видеокарты", advice: "Уменьшите batch (например, до 4) или imgsz и запустите снова. На CPU эта ошибка не возникает." },
  { re: /ScannerError|ParserError|mapping values are not allowed|while scanning/, title: "Файл YAML не читается", advice: "Проверьте отступы (только пробелы), двоеточие после каждого ключа и кавычки в строках." },
  { re: /ModuleNotFoundError: No module named '([^']+)'/, title: (m) => `Не установлен модуль «${m[1]}»`, advice: "Проверьте окружение командой smartrain learn doctor и установите пакет в то же окружение Python, из которого запущен учебный сервис." },
  { re: /(?:SyntaxError|IndentationError|TabError)\b.*/, title: "Ошибка в синтаксисе программы", advice: "Откройте строку, указанную в журнале (line N), и проверьте скобки, кавычки, двоеточия и отступы." },
  { re: /images not found|Dataset .*not found|missing path|DATASET_ERROR.*/i, title: "Не найдены изображения набора", advice: "Проверьте path, train и val в data.yaml: train и val отсчитываются от path и должны вести к каталогам images." },
  { re: /[Ll]abel class (\d+) exceeds|exceeds dataset class count|class (\d+) .*out of range/, title: "Номер класса в разметке больше числа классов", advice: "Сверьте список names в data.yaml с номерами в файлах разметки: ID начинаются с нуля и не превышают число классов минус один." },
  { re: /not found in (?:the )?(?:dataset )?index|Unknown dataset|[Dd]ataset key .*not found/, title: "Набор не найден в индексе", advice: "Сначала выполните smartrain scan в корне рабочего пространства: индекс знает только то, что нашёл последний scan." },
  { re: /PermissionError|Access is denied|being used by another process/i, title: "Файл занят другой программой", advice: "Закройте программы, которые держат файл открытым (редактор, Проводник с предпросмотром), и повторите." },
  { re: /FileNotFoundError.*|No such file or directory.*/, title: "Файл не найден", advice: "Проверьте путь в сообщении: файл ещё не создан предыдущим шагом или путь указан относительно другой папки." },
];

export function diagnoseJob(job) {
  if (!["failed", "error", "timeout"].includes(job.state)) return null;
  if (job.state === "timeout") return { title: "Задание не уложилось в отведённое время", advice: "Уменьшите число эпох или imgsz до значений из урока. Если обучение идёт на CPU, это ожидаемо медленнее, чем на видеокарте.", excerpt: "" };
  const text = `${job.log || ""}\n${job.detail || ""}\n${(job.result && (job.result.message || job.result.detail)) || ""}`;
  // The last exception line names the real cause; earlier traceback frames only show where it surfaced.
  const finals = cleanLogLines(text).filter((line) => /^[\w.]+(?:Error|Exception)\b/.test(line.trim()));
  const finalError = finals.length ? finals[finals.length - 1].trim() : "";
  for (const source of [finalError, text]) {
    if (!source) continue;
    for (const item of DIAGNOSES) {
      const match = item.re.exec(source);
      if (match) return { title: typeof item.title === "function" ? item.title(match) : item.title, advice: item.advice, excerpt: (source === finalError ? finalError : match[0].trim()).slice(0, 240) };
    }
  }
  if (finalError) return { title: "Программа завершилась с ошибкой", advice: "Прочитайте последнюю строку журнала: в ней тип ошибки и её причина. Строки выше показывают, в каком месте кода она возникла.", excerpt: finalError.slice(0, 240) };
  return null;
}

function renderFinding(item, target, first, openSource) {
  const count = item.count > 1 ? " · повторений " + item.count : "";
  const heading = item.stage + count + (first ? "" : " — " + item.message);
  target.append(make(first ? "h4" : "strong", "", heading), make("p", "advice", item.hint));
  if (!item.file) return;
  const label = item.file + (item.line ? " · строка " + item.line : "") + (item.field ? " · поле " + item.field : "");
  const context = make("details");
  context.append(make("summary", "", "При проверке · " + label),
    make("code", "", item.context || item.message));
  target.append(context);
  if (openSource && item.sha256) {
    const title = item.field ? "К полю " + item.field : item.line ? "К строке " + item.line : "Открыть " + item.file;
    const link = make("button", "secondary", title);
    link.type = "button";
    link.onclick = () => openSource(item, () => {
      context.open = true;
      link.replaceWith(make("p", "muted", "Файл изменён или недоступен. Показан сохранённый контекст."));
    });
    target.append(link);
  }
}

function renderFindings(box, result, groups, openSource) {
  const total = result.diagnostics_total || result.diagnostics.length;
  if (total > 1) box.append(make("p", "muted", "Замечаний " + total + " · разных причин " + groups.length));
  renderFinding(groups[0], box, true, openSource);
  if (groups.length > 1) {
    const list = make("ol");
    list.start = 2;
    const add = item => {
      const row = make("li");
      renderFinding(item, row, false, openSource);
      list.append(row);
    };
    groups.slice(1, 6).forEach(add);
    box.append(list);
    if (groups.length > 6) {
      const more = make("button", "link-button", "Ещё причин · " + (groups.length - 6));
      more.type = "button";
      more.onclick = () => { groups.slice(6).forEach(add); more.remove(); };
      box.append(more);
    }
  }
  if (result.diagnostics_truncated) box.append(make("p", "muted", "В сохранённом отчёте приведена только часть замечаний."));
}

export function renderDiagnosis(job, { isQuiz, commonErrorsLink, openSource }) {
  const box = $("job-diagnosis"); box.replaceChildren();
  box.className = "job-diagnosis";
  box.style.overflowWrap = "anywhere";
  if (isQuiz || !["failed", "error", "timeout", "cancelled"].includes(job.state)) { box.hidden = true; return; }
  const groups = diagnosticGroups(job.result);
  const found = diagnoseJob(job);
  if (groups.length && !(found && groups.length === 1 && ["run_failed", "check_failed"].includes(groups[0].code))) {
    renderFindings(box, job.result, groups, openSource);
  } else if (found) {
    box.append(make("h4", "", "Что пошло не так — " + found.title));
    if (found.excerpt) { const p = make("p"); p.append("Строка журнала: ", make("code", "", found.excerpt)); box.append(p); }
    box.append(make("p", "advice", found.advice));
  } else if (job.state !== "cancelled") {
    box.append(make("h4", "", job.kind === "run" ? "Запуск программы" : "Проверка задания"),
      make("p", "advice", supportAdvice));
  }
  if (job.result?.not_checked?.length) box.append(make("p", "muted", "Осталось проверить — " + job.result.not_checked.join(", ")));
  if (!box.childNodes.length) { box.hidden = true; return; }
  if (commonErrorsLink) {
    const link = make("button", "link-button", "Открыть «Типичные ошибки» урока"); link.type = "button";
    link.addEventListener("click", commonErrorsLink);
    box.append(link);
  }
  box.hidden = false;
}

export function renderDemoReport(report) {
  const box = $("job-diagnosis"); box.replaceChildren(); box.hidden = false;
  box.className = "job-diagnosis demo-report";
  box.append(make("h4", "", "Сведения о готовом checkpoint"));
  const table = make("table", "demo-report-table"), body = make("tbody");
  const rows = [
    ["Модель", report.source_checkpoint || report.model],
    ["Задача", report.task],
    ["Классов", report.class_count],
    ["Примеры имён", (report.class_names_sample || []).join(", ")],
    ["Есть класс helmet", report.helmet_in_classes ? "да" : "нет"],
    ["Слоёв", Number(report.layers || 0).toLocaleString("ru-RU")],
    ["Параметров", Number(report.parameters || 0).toLocaleString("ru-RU")],
    ["Источник", `${report.source?.version || "—"} · ${report.source?.license || "—"}`],
  ];
  rows.forEach(([label, value]) => {
    const tr = make("tr"); tr.append(make("th", "", String(label)), make("td", "", String(value ?? "—"))); body.append(tr);
  });
  table.append(body); box.append(table);
}

export function showResultTab(name, { focus = false } = {}) {
  document.querySelectorAll("[data-result-tab]").forEach((button) => {
    const active = button.dataset.resultTab === name;
    button.classList.toggle("active", active); button.setAttribute("aria-selected", String(active));
    button.tabIndex = active ? 0 : -1; if (active && focus) button.focus();
  });
  document.querySelectorAll(".result-pane").forEach((pane) => { pane.hidden = pane.id !== `result-${name}`; });
}

export function formatSize(size) { return size < 1024 ? `${size} Б` : size < 1024 * 1024 ? `${(size / 1024).toFixed(1)} КиБ` : `${(size / 1024 / 1024).toFixed(1)} МиБ`; }

// File previews never execute content or change tabs.
function textLines(source) {
  const lines = make("ol", "source-lines");
  for (const text of source.split(/\r\n?|\n/)) lines.append(make("li", "", text || " "));
  return lines;
}

function renderContent(data, content, path) {
  const reason = {row_limit: "Показаны первые 200 записей.", byte_limit: "Показаны первые 512 КиБ.",
    incomplete_csv_record: "Последняя неполная запись пропущена."};
  if (data.truncated) content.append(make("p", "muted", (reason[data.truncation_reason] || "") +
    (data.partial_record ? " Последняя неполная запись пропущена." : "")));
  if (data.text === undefined) {
    content.append(make("p", "", data.message));
    if (data.sha256) content.append(make("p", "", "SHA-256 · " + data.sha256));
    return;
  }
  const box = make("div", "preview-scroll");
  if (data.records) renderCsvTable(box, data.records, false, make);
  else if (/\.json$/i.test(path)) {
    try { box.append(textLines(JSON.stringify(JSON.parse(data.text), null, 2))); }
    catch { content.append(make("p", "muted", "Не удалось отформатировать JSON. Показан исходный текст.")); }
  }
  if (box.childElementCount) {
    const toggle = make("button", "secondary", "Исходный текст");
    const formatted = box.firstElementChild;
    toggle.onclick = () => {
      const raw = formatted.isConnected;
      box.replaceChildren(raw ? textLines(data.raw_text ?? data.text) : formatted);
      toggle.textContent = raw ? (data.records ? "Таблица" : "Форматированный JSON") : "Исходный текст";
    };
    content.append(toggle);
  } else box.append(textLines(data.text));
  content.append(box);
}

export function createResultFiles({ token, api, scopeUrl = path => path }) {
  const dialog = $("artifact-dialog"), content = $("artifact-content"), notice = $("artifact-notice");
  let controller, url, observer, gallery, generation = 0;
  const images = [];
  const fileUrl = (id, path) => "/api/results/" + encodeURIComponent(id) + "/file?path=" + encodeURIComponent(path);
  const request = (id, path, signal) => fetch(scopeUrl(fileUrl(id, path)), { signal, headers: { "X-ST-Token": token } });
  function close() {
    controller?.abort();
    if (url) URL.revokeObjectURL(url);
    url = null;
    content.replaceChildren();
  }
  dialog.onclose = () => { if (!dialog.open) close(); };
  $("artifact-close").onclick = () => dialog.close();
  function releaseImages() {
    generation++;
    observer?.disconnect(); gallery?.abort();
    for (const src of images.splice(0)) URL.revokeObjectURL(src);
    if (dialog.open) dialog.close();
    close();
    for (const id of ["file-tools", "file-list", "file-preview", "image-list", "metric-summary", "metric-preview"]) $(id).replaceChildren();
    $("metric-summary").dataset.jobId = "";
    return generation;
  }
  async function fetchText(id, path) {
    const response = await request(id, path, gallery?.signal);
    if (!response.ok) return null;
    const data = await response.json();
    return data.records ?? data.text ?? null;
  }
  async function reveal(data, path, target) {
    const ticket = generation;
    try {
      const body = {id:data.unit_id, track:data.track, attempt_id:data.attempt_id, job_id:data.job_id, path};
      const status = await api("/api/results/" + (path ? "reveal" : "open"), {method:"POST", body:JSON.stringify(body)});
      if (ticket === generation) target.textContent = status.foreground ? status.path : "Запрос передан системе. Путь — " + status.path;
    } catch (error) { if (ticket === generation) target.textContent = error.message; }
  }
  async function view(data, file) {
    close();
    controller = new AbortController();
    const { signal } = controller, path = file.path, filename = path.split("/").pop();
    const full = data.root + (data.root.includes("\\") ? "\\" + path.replaceAll("/", "\\") : "/" + path);
    $("artifact-title").textContent = filename;
    $("artifact-meta").textContent = [path, filename.includes(".") ? filename.split(".").pop().toUpperCase() : "Файл",
      formatSize(file.size), data.unit_id, data.attempt_id, data.job_id].join(" · ");
    $("artifact-copy").onclick = async () => {
      try { await navigator.clipboard.writeText(full); notice.textContent = "Путь скопирован."; }
      catch { notice.textContent = full; }
    };
    $("artifact-reveal").onclick = () => reveal(data, path, notice);
    notice.textContent = ""; content.textContent = "Загружаем файл…";
    dialog.showModal(); dialog.scrollTop = 0;
    try {
      const response = await request(data.job_id, path, signal);
      const isImage = response.ok && response.headers.get("Content-Type")?.startsWith("image/");
      const payload = isImage ? await response.blob() : await response.json();
      if (signal.aborted) return;
      if (!response.ok) throw new Error(payload.error || "Не удалось прочитать файл.");
      content.replaceChildren();
      if (isImage) {
        const image = make("img", "preview-image");
        image.src = url = URL.createObjectURL(payload); image.alt = filename;
        const zoom = make("button", "secondary", "Исходный размер");
        zoom.onclick = () => { zoom.textContent = image.classList.toggle("actual") ? "Уместить в окне" : "Исходный размер"; };
        const frame = make("div", "preview-scroll"); frame.append(image); content.append(zoom, frame);
      } else renderContent(payload, content, path);
    } catch (error) { if (!signal.aborted) content.textContent = error.message; }
  }

  function renderList(data) {
    gallery = new AbortController();
    const {signal} = gallery, files = data.files || [];
    const imagesPanel = $("image-list");
    imagesPanel.replaceChildren();
    observer = new IntersectionObserver(entries => {
      for (const entry of entries) {
        if (!entry.isIntersecting) continue;
        const button = entry.target;
        observer.unobserve(button);
        request(data.job_id, button.title, signal).then(r => r.ok ? r.blob() : null).then(blob => {
          if (signal.aborted || !blob || !blob.type.startsWith("image/")) return;
          const img = make("img"); img.alt = ""; img.src = URL.createObjectURL(blob);
          images.push(img.src); button.prepend(img);
        }).catch(() => {}); // Full error is available on opening the dialog.
      }
    });
    const report = files.find(item => item.path.endsWith("/prediction_report.json"));
    if (report) fetchText(data.job_id, report.path).then(raw => {
      if (signal.aborted || !raw) return;
      const rows = predictionRows(JSON.parse(raw));
      if (!rows.length) return;
      // Start on a visible threshold effect, keeping the frame numbers and order intact.
      const change = rows.findIndex(row => row.length === 3 && row[1].box_count > row[0].box_count);
      const detected = rows.findIndex(row => row.some(item => item.key === "selected" && item.box_count > 0));
      let index = change >= 0 ? change : Math.max(0, detected);
      const box = make("section", "prediction-view"), controls = make("div", "actions");
      const prev = make("button", "secondary", "Предыдущий кадр"), next = make("button", "secondary", "Следующий кадр");
      const summary = make("p", "muted"), pair = make("div", "prediction-pair");
      const comparison = predictionComparison(rows);
      if (comparison) {
        const {before, after, delta} = comparison;
        const why = delta > 0
          ? "Появились дополнительные рамки. Сверьте каждую из них с объектами на снимках. Среди них могут быть ложные срабатывания."
          : delta === 0
            ? "Количество не изменилось. Возможно, между порогами нет кандидатов, переживших подавление дублей. Сверьте ещё и координаты."
            : "Рамок стало меньше. Проверьте, совпадают ли веса и настройки обработки в обоих запусках.";
        box.append(make("p", "", window.LearnLesson.forecastReview(data.job_id, data.attempt_id, delta) +
          "Ваша модель, все кадры (" + rows.length + "). При conf = 0,25 рамок было " + before +
          ", при 0,01 стало " + after + ". " + why));
      }
      summary.setAttribute("aria-live", "polite");
      function display() {
        const row = rows[index];
        summary.textContent = (index + 1) + " из " + rows.length + " · " + row[0].name;
        if (comparison && Array.isArray(row[1].boxes) && row[1].boxes.length === row[1].box_count) {
          const scores = row[1].boxes.map(b => b.confidence);
          if (scores.every(Number.isFinite)) {
            const low = scores.filter(s => s > 0.01 && s <= 0.25).sort((a, b) => b - a);
            summary.textContent += low.length
              ? " · Оценки рамок между порогами у вашей модели — " +
                low.map(s => s.toLocaleString("ru", {maximumFractionDigits: 4})).join(", ")
              : " · У вашей модели нет рамок с оценкой между порогами.";
          }
        }
        pair.replaceChildren();
        for (const item of row) {
          const file = files.find(f => f.path === item.path && f.kind === "image");
          const name = item.title + " · " + item.imgsz + " px";
          const button = make("button", "secondary", name);
          button.append(make("span", "", "Рамок — " + (item.box_count ?? "нет данных") +
            (item.class_counts ? " · каски " + (item.class_counts[0] ?? 0) + " · жилеты " + (item.class_counts[1] ?? 0) : "")));
          if (file) {
            button.title = file.path;
            button.onclick = () => view(data, file);
            observer.observe(button);
          } else { button.disabled = true; button.append(" Изображение недоступно."); }
          pair.append(button);
        }
      }
      prev.onclick = () => { index = (index + rows.length - 1) % rows.length; display(); };
      next.onclick = () => { index = (index + 1) % rows.length; display(); };
      controls.append(prev, next);
      box.append(make("h4", "", "Один кадр · сравнение детекций"), controls, summary, pair);
      imagesPanel.prepend(box);
      display();
    }).catch(() => { if (!signal.aborted) imagesPanel.prepend(make("p", "", "Не удалось собрать пары по отчёту. Откройте изображения по отдельности.")); });
    for (const file of files.filter(item => item.kind === "image")) {
      const button = make("button", "secondary", file.path);
      button.title = file.path; button.onclick = () => view(data, file);
      imagesPanel.append(button); observer.observe(button);
    }
    if (!imagesPanel.childElementCount) imagesPanel.textContent = "У этого запуска нет сохранённых изображений.";
    const open = make("button", "secondary", "Открыть папку результата"), status = make("span", "muted");
    open.onclick = () => reveal(data, null, status);
    $("file-tools").append(open, status);
    const list = $("file-list"); list.replaceChildren();
    if (!files.length) {
      list.append(make("li", "muted", "У этого запуска нет сохранённых файлов."));
      return;
    }
    const search = make("input"), filter = make("select"), count = make("span", "muted");
    search.type = "search"; search.placeholder = "Имя файла или путь";
    search.setAttribute("aria-label", "Поиск по пути"); filter.setAttribute("aria-label", "Тип файла");
    for (const [value, label] of Object.entries({"":"Все типы", file:"Документы и другие", table:"Таблицы", image:"Изображения", model:"Модели"})) {
      filter.add(new Option(label, value));
    }
    count.role = "status";
    $("file-tools").append(search, filter, count);
    const key = /(^|\/)(args\.yaml|results\.csv|training_metadata\.json|learn-result\.json|comparison_runs\.json|runs_summary\.csv|[^/]+\.(pt|onnx))$|predict[^/]*\/.*\.(jpg|jpeg|webp|png)$/i;
    function draw() {
      list.replaceChildren();
      const query = search.value.toLowerCase().trim();
      const matches = files.filter(f => (!filter.value || filter.value === f.kind) && f.path.toLowerCase().includes(query));
      count.textContent = "Найдено " + matches.length + " из " + files.length + (data.truncated ? ". Список ограничен первыми 2000 файлами." : "");
      const groups = new Map();
      for (const f of matches) {
        const name = key.test(f.path) ? "Основные результаты" : f.path.split("/").slice(0,-1).join("/") || "Корень результата";
        if (!groups.has(name)) groups.set(name, []);
        groups.get(name).push(f);
      }
      const rank = ([name, group]) => name === "Основные результаты" ? 0 : group.some(f => f.declared) ? 1 : 2;
      for (const [name, group] of [...groups].sort((a,b) => rank(a) - rank(b))) {
        const section = make("li", "file-group"), details = make("details"), rows = make("ul", "artifact-list");
        details.open = Boolean(query) || group.length <= 8 || name === "Основные результаты";
        const render = () => {
          if (details.open && !rows.childElementCount) rows.append(...group.map(rowFor));
        };
        details.append(make("summary", "", name + " · " + group.length), rows);
        details.ontoggle = render; render();
        section.append(details); list.append(section);
      }
    }
    search.oninput = filter.onchange = draw;
    draw();
    function rowFor(file) {
      const item = make("li"), button = make("button", "secondary", file.kind === "model" ? "Сведения о модели" : "Просмотр");
      button.onclick = () => view(data, file);
      item.append(make("span", "", file.path + " · " + formatSize(file.size)), button);
      return item;
    }
  }
  return {fetchText, renderList, releaseImages, current: ticket => generation === ticket};
}

// Result tabs: a full tablist with arrow keys (U24).
export function bindResultTabs() {
  const tabs = Array.from(document.querySelectorAll("[data-result-tab]"));
  tabs.forEach((button, index) => {
    button.addEventListener("click", () => showResultTab(button.dataset.resultTab));
    button.addEventListener("keydown", (event) => {
      const moves = { ArrowRight: index + 1, ArrowLeft: index - 1, Home: 0, End: tabs.length - 1 };
      if (!(event.key in moves)) return;
      event.preventDefault();
      showResultTab(tabs[(moves[event.key] + tabs.length) % tabs.length].dataset.resultTab, { focus: true });
    });
  });
}
