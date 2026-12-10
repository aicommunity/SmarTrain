// Job results: state labels, summary, progress, failure diagnosis and result files (E5: split out of app.js).
import { $, make } from "./dom.js";
import { cleanLogLines, parseProgress } from "./log.js";
import { renderCsv as renderCsvTable } from "./metrics.js";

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
  return `Урок «${unitTitle}» · ${attemptNumber ? `попытка ${attemptNumber}` : "попытка не определена"} · ${createdLabel}`;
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

// One plain-language sentence about where the job stands and what to do next.
export function jobSummary(job, { sameAttempt, hasTransfer }) {
  const result = job.result || {};
  if (isRunning(job.state)) {
    return { state: "running", text: job.kind === "check" ? "Проверяем задание. Дождитесь результата ниже." : job.kind === "demo" ? "Читаем сведения о готовом checkpoint. Демонстрация не меняет прогресс урока." : "Программа запущена. Успешный запуск сам по себе ещё не подтверждает урок." };
  }
  if (job.state === "passed" && result.stale) return { state: "failed", text: "Проверка завершилась для старой версии файлов. Сохраните изменения и проверьте задание повторно." };
  if (job.state === "passed" && job.kind === "experiment") return { state: "passed", text: "Эксперимент завершён. Сравните метрики и изображения обеих моделей; рост качества не является условием прохождения." };
  if (job.state === "passed" && job.kind === "prepare") return { state: "passed", text: "Модель подготовлена и проверена по SHA-256. Можно выполнять урок без скачивания весов." };
  if (job.state === "passed" && job.kind === "run") return { state: "neutral", text: "Программа завершилась без ошибки. Чтобы подтвердить урок, нажмите «Проверить задание»." };
  if (job.state === "passed" && job.kind === "demo") return { state: "passed", text: "Сведения о готовой модели показаны ниже и сохранены во вкладке «Файлы». Демонстрация не обучает модель и не меняет прогресс урока." };
  if (job.state === "passed" && job.kind === "check") {
    let text;
    if (result.kind === "quiz") {
      text = sameAttempt
        ? `Квиз по уроку «${job.unit_id || ""}» пройден. Ответы и пояснения сохранены в карточке вопросов.`
        : `Квиз по уроку «${job.unit_id || ""}» пройден в другой попытке. Исторический результат сохранён.`;
    } else if (job.phase === "practice" && sameAttempt && hasTransfer) {
      text = "Практика пройдена. После проверки новое условие появится в карточке задания. Навык подтвердится после него.";
    } else if (sameAttempt && (job.phase === "transfer" || hasTransfer === false)) {
      text = "Задание пройдено. Навык подтверждён.";
    } else {
      text = `Проверка урока «${job.unit_id || ""}» пройдена. Результат сохранён для указанного урока и попытки.`;
    }
    return { state: "passed", text };
  }
  if (job.state === "skipped") return { state: "neutral", text: "Проверка пропущена и не засчитывается. Посмотрите причину в журнале." };
  if (job.state === "cancelled") return { state: "failed", text: "Задание остановлено. Прогресс не изменён." };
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

export function renderDiagnosis(job, { isQuiz, commonErrorsLink }) {
  const box = $("job-diagnosis"); box.replaceChildren();
  box.className = "job-diagnosis";
  const found = isQuiz ? null : diagnoseJob(job);
  if (!found) { box.hidden = true; return; }
  box.append(make("h4", "", `Что пошло не так: ${found.title}`));
  if (found.excerpt) { const p = make("p"); p.append("Строка журнала: ", make("code", "", found.excerpt)); box.append(p); }
  box.append(make("p", "advice", `Что сделать: ${found.advice}`));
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

// Result files of one job: the list, previews and image object URLs that must be released.
export function createResultFiles({ token, onError }) {
  let imageUrls = [];
  const fileUrl = (jobId, relative) => `/api/results/${encodeURIComponent(jobId)}/file?path=${encodeURIComponent(relative)}`;
  function releaseImages() { imageUrls.forEach((url) => URL.revokeObjectURL(url)); imageUrls = []; }
  async function fetchText(jobId, relative) {
    const response = await fetch(fileUrl(jobId, relative), { headers: { "X-ST-Token": token } });
    if (!response.ok) return null;
    const data = await response.json().catch(() => ({}));
    return data.text === undefined ? null : data.text;
  }
  async function view(jobId, relative, kind) {
    const response = await fetch(fileUrl(jobId, relative), { headers: { "X-ST-Token": token } });
    const type = response.headers.get("Content-Type") || "";
    if (!response.ok) { const error = await response.json().catch(() => ({})); throw new Error(error.error || "Не удалось прочитать файл"); }
    if (type.startsWith("image/")) {
      const blob = await response.blob(), url = URL.createObjectURL(blob); imageUrls.push(url);
      const figure = make("figure"), img = make("img");
      img.src = url; img.alt = relative; figure.append(img, make("figcaption", "", relative)); $("image-list").append(figure); return;
    }
    const data = await response.json();
    if (data.text !== undefined) {
      if (kind === "table" || relative.toLowerCase().endsWith(".csv")) renderCsvTable($("metric-preview"), data.text, data.truncated, make);
      else {
        const pre = make("pre", "log", data.text + (data.truncated ? "\n…файл сокращён до 512 КиБ" : ""));
        const target = /\.(json|ya?ml)$/i.test(relative) ? $("metric-preview") : $("file-preview"); target.replaceChildren(pre);
        if (/confidence.*\.json$/i.test(relative) && /no_positive_recall/.test(data.text)) {
          target.prepend(make("p", "status", "Рабочий порог не подтверждён: recall равен нулю. Значение fallback — запасное; проверьте данные и качество модели."));
        }
      }
    } else {
      const p = make("p", "", `${relative}: ${data.message || "предпросмотр недоступен"} (${formatSize(data.size || 0)})`);
      const target = kind === "model" ? $("metric-preview") : $("file-preview"); target.replaceChildren(p);
    }
  }
  function renderList(files, jobId) {
    const list = $("file-list"), images = $("image-list"); list.replaceChildren(); images.replaceChildren(); $("file-preview").replaceChildren();
    releaseImages();
    const metrics = files.filter((item) => item.kind === "table" || /\.(json|ya?ml)$/i.test(item.path));
    files.forEach((file) => {
      const li = make("li"); li.append(make("span", "", `${file.path} · ${formatSize(file.size)}`));
      const button = make("button", "secondary", file.kind === "model" ? "Сведения" : "Открыть"); button.type = "button";
      button.addEventListener("click", () => {
        const tab = file.kind === "image" ? "images" : metrics.includes(file) ? "metrics" : "files";
        showResultTab(tab); view(jobId, file.path, file.kind).catch(onError);
      }); li.append(button); list.append(li);
    });
    if (!files.length) list.append(make("li", "", "Файлы появятся после запуска или проверки."));
    $("metric-preview").textContent = metrics.length ? "Выберите таблицу или файл метрик во вкладке «Файлы»." : "Метрики появятся после запуска соответствующего урока.";
  }
  return { fetchText, view, renderList, releaseImages };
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
