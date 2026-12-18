export function parseCsvLine(line) {
  const cells = [];
  let cell = "", quoted = false;
  for (let index = 0; index < line.length; index += 1) {
    const character = line[index];
    if (character === '"' && line[index + 1] === '"' && quoted) {
      cell += '"';
      index += 1;
    } else if (character === '"') quoted = !quoted;
    else if (character === "," && !quoted) {
      cells.push(cell);
      cell = "";
    } else cell += character;
  }
  cells.push(cell);
  return cells;
}

export function parseCsv(text) {
  const rows = Array.isArray(text) ? text : String(text || "").split(/\r?\n/).filter((line) => line.trim()).map(parseCsvLine);
  if (rows.length < 2) return null;
  const header = rows[0].map((cell) => cell.trim());
  return {
    header,
    rows: rows.slice(1).map((row) => Object.fromEntries(header.map((name, index) => [name, row[index]?.trim() ? Number(row[index]) : NaN]))),
  };
}

export function renderCsv(target, source, truncated, createNode) {
  const rows = Array.isArray(source) ? source : source.split(/\r?\n/).filter(Boolean).map(parseCsvLine);
  target.replaceChildren();
  const table = createNode("table", "metric-table");
  rows.forEach((row, rowIndex) => {
    const tr = createNode("tr");
    row.forEach((value) => tr.append(createNode(rowIndex === 0 ? "th" : "td", "", value)));
    table.append(tr);
  });
  target.append(table);
  if (truncated) target.append(createNode("p", "muted", "Показаны первые 200 строк."));
}

const METRICS = [
  { key: "metrics/precision(B)", label: "Precision", about: "Доля найденных рамок, которые оказались верными." },
  { key: "metrics/recall(B)", label: "Recall", about: "Доля настоящих объектов, которые модель нашла." },
  { key: "metrics/mAP50(B)", label: "mAP50", about: "Качество поиска при пороге совпадения рамок IoU 0.5." },
  { key: "metrics/mAP50-95(B)", label: "mAP50-95", about: "То же при строгих порогах IoU: насколько точны границы рамок." },
];
const SVG_NS = "http://www.w3.org/2000/svg";

function svgNode(tag, attrs = {}, text) {
  const node = document.createElementNS(SVG_NS, tag);
  Object.entries(attrs).forEach(([key, value]) => node.setAttribute(key, String(value)));
  if (text !== undefined) node.textContent = text;
  return node;
}

function lineChart(title, rows, series) {
  const width = 360, height = 190, left = 40, right = 10, top = 26, bottom = 30;
  const svg = svgNode("svg", { viewBox: `0 0 ${width} ${height}`, class: "metric-chart", role: "img", "aria-label": title });
  svg.append(svgNode("text", { x: left, y: 15, "font-weight": 700 }, title));
  const xs = rows.map((row, index) => Number.isFinite(row.epoch) ? row.epoch : index + 1);
  const values = series.flatMap((item) => rows.map((row) => row[item.key])).filter(Number.isFinite);
  if (!values.length) return null;
  let low = Math.min(...values), high = Math.max(...values);
  if (series.every(item => item.key.startsWith("metrics/"))) { low = 0; high = 1; }
  else if (high - low < 1e-9) { low -= 0.5 * (Math.abs(low) || 1); high += 0.5 * (Math.abs(high) || 1); }
  const minX = Math.min(...xs), maxX = Math.max(...xs);
  const sx = (x) => left + (maxX === minX ? (width - left - right) / 2 : (x - minX) / (maxX - minX) * (width - left - right));
  const sy = (y) => top + (1 - (y - low) / (high - low)) * (height - top - bottom);
  for (let index = 0; index <= 3; index += 1) {
    const value = low + (high - low) * index / 3, y = sy(value);
    svg.append(svgNode("line", { x1: left, x2: width - right, y1: y, y2: y, class: "grid" }));
    svg.append(svgNode("text", { x: left - 4, y: y + 3, "text-anchor": "end" }, value.toFixed(value >= 10 ? 0 : 2)));
  }
  svg.append(svgNode("text", { x: (width + left) / 2, y: height - 6, "text-anchor": "middle" }, maxX === minX ? `эпоха ${minX}` : `эпохи ${minX}–${maxX}`));
  series.forEach((item, index) => {
    const points = rows.map((row, rowIndex) => [sx(xs[rowIndex]), row[item.key]])
      .filter(([, value]) => Number.isFinite(value)).map(([x, value]) => [x, sy(value)]);
    if (points.length > 1) svg.append(svgNode("polyline", { points: points.map((point) => point.join(",")).join(" "), fill: "none", stroke: item.color, "stroke-width": 2 }));
    points.forEach(([x, y]) => svg.append(svgNode("circle", { cx: x, cy: y, r: 3, fill: item.color })));
    svg.append(svgNode("rect", { x: left + 6 + index * 120, y: top - 2, width: 10, height: 3, fill: item.color }));
    svg.append(svgNode("text", { x: left + 20 + index * 120, y: top + 2 }, item.label));
  });
  return svg;
}

export function metricValue(value) {
  if (!Number.isFinite(value)) return "—";
  return value !== 0 && Math.abs(value) < 0.001 ? value.toPrecision(3) : value.toFixed(3);
}

const NEAR_ZERO = 0.05;
const REFERENCE_KEYS = { "metrics/mAP50(B)": "map50", "metrics/mAP50-95(B)": "map50_95" };

// Explanations under a metric card: why a value near zero is expected after a short run, and what the
// course reference reaches on its own held-out test, so the learner has a sense of scale (U29).
export function metricNotes(metricKey, value, reference, epochs) {
  const notes = [];
  if (Number.isFinite(value) && value < NEAR_ZERO) {
    const run = Number.isFinite(epochs) && epochs > 0 ? `${epochs} ${epochs === 1 ? "эпохи" : "эпох"}` : "короткого обучения";
    notes.push(`После ${run} значение близко к нулю. Проверьте разметку и число шагов обучения.`);
  }
  const field = REFERENCE_KEYS[metricKey];
  if (field && reference && Number.isFinite(reference[field])) {
    notes.push(`Эталон курса: ${reference[field].toFixed(3)} на своём test (${reference.test_frames} кадров, ${reference.test_objects} объектов) после ${reference.epochs} эпох на ${reference.train_frames} кадрах. Это ориентир масштаба: данные и split другие, поэтому сравнивайте порядок, а не сотые.`);
  }
  return notes;
}

export function predictionRows(report) {
  const groups = report?.selected?.conf === report?.baseline?.conf ? ["selected", "reference"] : ["baseline", "selected", "reference"];
  const frames = report?.selected?.frames;
  if (!Array.isArray(frames) || !frames.length) return [];
  return frames.map(frame => groups.map(key => {
    const group = report[key];
    const record = group?.frames?.find(x => x.name === frame.name && x.sha256 === frame.sha256);
    return { ...record, key, conf: group?.conf, imgsz: group?.imgsz, path: group?.output_dir + "/" + frame.name,
      title: (key === "reference" ? "Эталон" : "Ваша модель") + " · conf=" + group?.conf };
  }));
}

async function renderReport(files, jobId, job, target, make, fetchResultText) {
  const current = () => target.isConnected && target.dataset.jobId === jobId;
  const find = name => files.find(file => file.path.endsWith("/" + name) || file.path === name);
  const number = value => Number.isFinite(value) ? metricValue(value) : "нет данных";
  const note = text => target.append(make("p", "metric-note", text));
  function table(title, header, rows) {
    const grid = make("table", "metric-table");
    [header, ...rows].forEach((row, i) => {
      const tr = make("tr");
      row.forEach(value => tr.append(make(i ? "td" : "th", "", String(value ?? "нет данных"))));
      grid.append(tr);
    });
    target.append(make("h4", "", title), grid);
  }
  async function read(file) {
    try { return JSON.parse(await fetchResultText(jobId, file.path)); }
    catch { return null; }
  }
  for (const file of files.filter(f => f.path.endsWith("/training-source.json")).slice(0, 2)) {
    const source = await read(file);
    if (!current()) return true;
    if (source?.source) note((source.reused ? "Повторно использованы веса" : "Модель обучена") + " · " +
      source.source + " · imgsz=" + source.signature?.parameters?.imgsz + " · время исходного обучения " +
      number(source.seconds) + " с · SHA-256 " + String(source.files?.["weights/best.pt"] || "").slice(0, 12));
  }
  const key = job?.kind === "experiment" ? "experiment-comparison.json" : ({
    ult_03_val: "validation_report.json", ult_04_predict: "prediction_report.json", ult_05_export: "parity_report.json",
    lab_01_prep: "balance_manifest.json", lab_02_knobs: "knob_comparison.json"
  })[job?.unit_id];
  if (job?.unit_id === "st_06_test_registry" || job?.unit_id === "st_04_train_cli") {
    const selection = find("tested_run.json");
    const run = selection && (await read(selection))?.run_id;
    const tests = files.filter(f => /\/test_metrics[^/]*\.csv$/i.test(f.path) && (!run || f.path.startsWith(run + "/")));
    for (const file of tests.slice(-2)) {
      const rows = await fetchResultText(jobId, file.path);
      if (!current()) return true;
      if (Array.isArray(rows) && rows.length) {
        table("Оценка на test по классам", rows[0], rows.slice(1));
        note(file.path);
      }
    }
    return job.unit_id === "st_06_test_registry" && tests.length > 0;
  }
  const file = key && find(key);
  if (!file) return false;
  const report = await read(file);
  if (!current()) return true;
  if (!report) { note("Не удалось прочитать " + file.path); return true; }
  const header = ["Модель", "Класс", "Precision", "Recall", "mAP50", "mAP50-95"];
  const scores = m => [m?.precision, m?.recall, m?.map50, m?.map50_95].map(number);
  if (key === "validation_report.json") {
    table("Отдельная оценка на val · imgsz=" + report.imgsz, header,
      [report, report.reference].flatMap((data, i) => {
        const name = i ? "Эталон" : "Ваша модель";
        return [[name, "Все", ...scores(data?.metrics)], ...(data?.per_class || []).map(row => [name, row.name, ...scores(row)])];
      }));
    note("Ваш checkpoint · " + report.checkpoint + " · SHA-256 " + report.checkpoint_sha256?.slice(0, 12));
  } else if (key === "experiment-comparison.json") {
    table("Общая выборка test · 64 кадра", header, [["Исходная", "Все", ...scores(report.comparison?.baseline)],
      ["Эксперимент", "Все", ...scores(report.comparison?.experiment)]]);
    note(report.interpretation);
  } else if (key === "prediction_report.json") {
    const rows = predictionRows(report);
    if (!rows.length) return false;
    const totals = rows[0].map((_, i) => rows.reduce((sum, row) => Number.isInteger(row[i].box_count) ? sum + row[i].box_count : NaN, 0));
    table("Рамки на test", ["Кадр", ...rows[0].map(r => r.title)],
      [["Всего", ...totals.map(t => Number.isFinite(t) ? t : "нет данных")], ...rows.map(row => [row[0].name, ...row.map(r => r.box_count)])]);
    if (totals[0] === 0) note("Модель не нашла рамок выше порога. Сравните с эталоном на том же кадре. Проверьте порог, размер входа и исходные веса.");
    note("Откройте «Изображения» для сравнения одного кадра. При снижении порога количество рамок может остаться прежним. Дополнительные рамки могут оказаться ошибочными.");
  } else if (key === "parity_report.json") {
    table("Численная сверка до NMS", ["Параметр", "Значение"], [["Форма входа", report.input_shape?.join(" × ")],
      ["Кадров", report.frames_checked], ["Максимальная абсолютная ошибка", report.max_abs_error], ["rtol", report.rtol], ["atol", report.atol]]);
    note("Сверяются все элементы с учётом относительного и абсолютного допуска. Эта проверка не измеряет качество детекции.");
  } else if (key === "knob_comparison.json") {
    table("Время обучения и последняя эпоха на val", ["imgsz", "Время, с", "mAP50"], (report.runs || []).map(run =>
      [run.imgsz, number(run.time_s), number(run.metrics?.["mAP50(B)"])]));
    return false;
  } else if (key === "balance_manifest.json") {
    const before = report.class_counts_before_bbox, after = report.class_counts_after_bbox;
    if (!before || !after) return false;
    table("Объекты в train · " + report.strategy, ["Класс", "До", "После"], Object.keys(before).map(name => [name, before[name], after[name]]));
    note("Повтор кадра увеличивает число примеров. Новых независимых сцен он не создаёт.");
  }
  note("Источник · " + file.path);
  return true;
}

export function createMetricsRenderer({ make, api, fetchResultText, isJobBusy, showResultTab, resultsCard, jobSummary, getReference = () => null }) {
  async function renderSummary(files, jobId, job, target) {
    target.replaceChildren();
    target.dataset.jobId = jobId;
    if (await renderReport(files, jobId, job, target, make, fetchResultText)) return;
    if (!target.isConnected || target.dataset.jobId !== jobId) return;
    const analysis = job?.unit_id === "st_05_analyze";
    let csvFiles = files.filter((file) => /(^|\/)results\.csv$/i.test(file.path));
    const sizes = new Map();
    if (analysis && files.some(file => file.path === "analytics/comparison_runs.json")) {
      const raw = await fetchResultText(jobId, "analytics/comparison_runs.json");
      if (!target.isConnected || target.dataset.jobId !== jobId) return;
      let pair;
      try { pair = JSON.parse(raw); } catch { pair = null; }
      for (const size of [64, 96]) {
        const path = pair?.[`imgsz_${size}`];
        if (typeof path === "string") sizes.set(path + "/train-ultralytics/results.csv", size);
      }
      csvFiles = csvFiles.filter(file => sizes.has(file.path)).sort((a, b) => sizes.get(a.path) - sizes.get(b.path));
      if (csvFiles.length !== 2) {
        target.append(make("p", "metric-note", "В сохранённой копии нет полной пары CSV для 64 и 96. Откройте analytics/runs_summary.csv во вкладке «Файлы»."));
        return;
      }
    }
    if (!csvFiles.length) return;
    const runs = [];
    for (const file of csvFiles.slice(0, 4)) {
      const text = await fetchResultText(jobId, file.path);
      if (!target.isConnected || target.dataset.jobId !== jobId) return;
      const parsed = text && parseCsv(text);
      if (parsed?.rows.some(row => METRICS.some(m => Number.isFinite(row[m.key])))) {
        const saved = job?.metric_summaries?.find(item => item.path === file.path);
        const size = sizes.get(file.path) ?? saved?.parameters?.args?.imgsz;
        const folder = file.path.split("/").at(-2);
        const name = size && analysis ? `imgsz=${size}` : folder === "train-ultralytics" ? file.path.split("/").at(-3) : folder;
        runs.push({ path: file.path, name: name || file.path, ...parsed, saved });
      }
    }
    if (!runs.length) return;
    const zeroPair = analysis && runs.length === 2 &&
      runs.every(run => run.rows.length === 1 && METRICS.every(m => run.rows[0][m.key] === 0));
    runs.forEach((run) => {
      if (zeroPair) return;
      const last = run.rows[run.rows.length - 1];
      const saved = run.saved;
      const comparison = saved && job && job.metrics_comparison && job.metrics_comparison.status === "comparable"
        ? (job.metrics_comparison.runs || []).find((item) => item.run_id === saved.run_id) : null;
      const params = saved && saved.parameters && saved.parameters.args || {};
      const epochs = saved ? saved.epoch_count : run.rows.length;
      const section = make("section");
      section.append(make("h4", "", `Запуск ${run.name}: ${epochs} ${epochs === 1 ? "эпоха" : epochs < 5 ? "эпохи" : "эпох"}`));
      if (saved) {
        const parameterText = ["imgsz", "epochs", "batch", "device"]
          .filter((name) => params[name] !== undefined && params[name] !== null)
          .map((name) => `${name}=${params[name]}`).join(" · ");
        const provenance = `${saved.split === "test" ? "test" : saved.split === "val" ? "val" : "split не указан"} · ${saved.source}`;
        section.append(make("p", "metric-note", [provenance, parameterText].filter(Boolean).join(" · ")));
        if (saved.best_by && saved.best && Number.isFinite(saved.best[saved.best_by])) {
          section.append(make("p", "metric-note", `Лучшая строка по ${saved.best_by}: ${Number(saved.best[saved.best_by]).toFixed(3)}.`));
        }
      }
      const cards = make("div", "metric-cards");
      METRICS.forEach((metric) => {
        const record = saved && saved.metrics && saved.metrics[metric.key];
        const value = record && Number.isFinite(record.value) ? record.value : last[metric.key];
        const card = make("div", "metric-card");
        card.append(make("div", "label", metric.label), make("div", "value", metricValue(value)));
        if (!Number.isFinite(value)) card.append(make("div", "delta", "нет данных"));
        const deltaRecord = comparison && comparison.metrics && comparison.metrics[metric.key];
        if (deltaRecord && Number.isFinite(deltaRecord.delta)) {
          const delta = deltaRecord.delta;
          card.append(make("div", `delta ${delta > 0.0005 ? "up" : delta < -0.0005 ? "down" : ""}`, `${delta >= 0 ? "+" : ""}${delta.toFixed(3)} к прошлому сопоставимому запуску`));
        }
        card.append(make("p", "", metric.about));
        metricNotes(metric.key, analysis ? null : value, getReference(), epochs).forEach((note) => card.append(make("p", "metric-note", note)));
        cards.append(card);
      });
      section.append(cards);
      if (run.rows.length === 1) {
        section.append(make("p", "metric-note", "За одну эпоху получена одна точка. Для графика динамики нужны хотя бы две эпохи."));
        target.append(section);
        return;
      }
      const charts = make("div", "metric-charts");
      const loss = lineChart("Потери: box_loss", run.rows, [{ key: "train/box_loss", label: "train", color: "#2f7fc1" }, { key: "val/box_loss", label: "val", color: "#d1495b" }]);
      const quality = lineChart("Качество на val", run.rows, [{ key: "metrics/mAP50(B)", label: "mAP50", color: "#16845c" }, { key: "metrics/mAP50-95(B)", label: "mAP50-95", color: "#b7791f" }]);
      [loss, quality].filter(Boolean).forEach((chart) => charts.append(chart));
      section.append(charts);
      if (run.rows.length < 3) section.append(make("p", "metric-note", "Эпох слишком мало, чтобы увидеть тренд: на графике отдельные точки."));
      target.append(section);
    });
    if (job?.metric_summaries?.length && job.metrics_comparison) {
      const note = job.metrics_comparison.status === "comparable"
        ? "Показана разница с предыдущим успешным заданием этой попытки на том же наборе данных и с тем же смыслом метрик."
        : job.metrics_comparison.reason;
      if (note) target.prepend(make("p", "metric-note", note));
    }
    if (runs.length > 1) {
      const table = make("table", "compare-table"), head = make("tr");
      head.append(make("th", "", "Метрика"));
      runs.forEach((run) => head.append(make("th", "", run.name)));
      table.append(head);
      const fields = analysis ? [...METRICS,
        { key: "val/box_loss", label: "Потери рамок на val" },
        { key: "time", label: "Время обучения, с" }] : METRICS;
      fields.forEach((metric) => {
        const row = make("tr"); row.append(make("td", "", metric.label));
        const values = runs.map(run => run.saved?.last?.[metric.key] ?? run.rows.at(-1)[metric.key]);
        if (!metric.about && !values.some(Number.isFinite)) return;
        const best = Math.max(...values.filter(Number.isFinite));
        const uniqueBest = metric.about && values.every(Number.isFinite) && values.filter(v => v === best).length === 1;
        values.forEach(value => row.append(make("td", uniqueBest && value === best ? "best" : "", metricValue(value))));
        table.append(row);
      });
      if (analysis) {
        const bestScores = runs.map(run => run.saved?.best?.["metrics/mAP50-95(B)"] ??
          Math.max(...run.rows.map(row => row["metrics/mAP50-95(B)"]).filter(Number.isFinite)));
        const bestLine = make("tr");
        bestLine.append(make("th", "", "Лучшая mAP50-95 на val"));
        for (const score of bestScores) bestLine.append(make("td", "", metricValue(score)));
        table.append(bestLine);
        const equal = bestScores.every(score => Number.isFinite(score) && score === bestScores[0]);
        const explanation = zeroPair ? [
          "После одной эпохи обе модели получили 0 по всем четырём метрикам качества на val.",
          "Можно выбрать любой из двух запусков и указать 0 в поле metric_value.",
          "Повторный запуск скрипта использует ту же пару."
        ] : [
          "В таблице показана последняя эпоха. Для задания сравните лучшие mAP50-95 из runs_summary.csv.",
          equal ? "Лучшие mAP50-95 совпадают. Можно выбрать любой из двух запусков." : ""
        ];
        target.prepend(make("p", "metric-note", explanation.filter(Boolean).join(" ")));
      } else {
        target.prepend(make("p", "metric-note", "На маленьком наборе небольшая разница может быть случайной."));
      }
      target.prepend(table);
      target.prepend(make("h4", "", "Сравнение запусков этого задания"));
    }
    if (job && job.state === "passed") {
      const open = make("button", "secondary", "Графики и метрики"); open.type = "button";
      open.addEventListener("click", () => { showResultTab("metrics"); resultsCard.scrollIntoView({ block: "start", behavior: "smooth" }); });
      jobSummary.append(" ", open);
    }
    await renderCrossAttemptChooser(job, target);
  }

  async function renderCrossAttemptChooser(job, target) {
    if (!job || job.state !== "passed" || !(job.metric_summaries || []).length) return;
    let response;
    try {
      response = await api(`/api/jobs/comparison-options?job_id=${encodeURIComponent(job.job_id)}`);
    } catch (error) {
      if (target.isConnected && target.dataset.jobId === job.job_id) {
        target.append(make("p", "metric-note", `Не удалось получить список других попыток: ${error.message}`));
      }
      return;
    }
    if (!target.isConnected || target.dataset.jobId !== job.job_id) return;
    const section = make("section", "cross-attempt-comparison");
    section.append(make("h4", "", "Сравнить с другой попыткой"));
    section.append(make("p", "metric-note", "Сравнение выполняется только после явного выбора. При других данных или split сервис покажет причину и не будет оценивать изменение как улучшение."));
    const jobs = response.jobs || [];
    if (!jobs.length) {
      section.append(make("p", "muted", "В других попытках пока нет завершённых заданий с метриками."));
      target.append(section);
      return;
    }
    const controls = make("div", "cross-attempt-controls"), label = make("label", "", "Предыдущий результат");
    const select = make("select"); select.setAttribute("aria-label", "Выберите результат другой попытки");
    const placeholder = make("option", "", "Выберите попытку для сравнения"); placeholder.value = ""; select.append(placeholder);
    jobs.forEach((item) => {
      const option = make("option"); option.value = item.job_id;
      const when = item.created_at ? new Date(item.created_at * 1000).toLocaleString("ru-RU", { dateStyle: "short", timeStyle: "short" }) : "дата неизвестна";
      option.textContent = `Попытка ${item.attempt_number} · ${when} · ${item.kind === "check" ? "проверка" : "запуск"}`;
      select.append(option);
    });
    label.append(select);
    const button = make("button", "secondary", "Сравнить результаты"); button.type = "button"; button.disabled = true;
    const output = make("div", "cross-attempt-output"); output.setAttribute("role", "status"); output.setAttribute("aria-live", "polite");
    select.addEventListener("change", () => { button.disabled = !select.value || isJobBusy(); output.replaceChildren(); });
    button.addEventListener("click", async () => {
      if (!select.value || isJobBusy()) return;
      button.disabled = true; output.replaceChildren(make("p", "muted", "Сверяем данные и метрики…"));
      try {
        const comparison = await api(`/api/jobs/compare?job_id=${encodeURIComponent(job.job_id)}&against=${encodeURIComponent(select.value)}`);
        if (output.isConnected) renderSelectedComparison(output, comparison);
      } catch (error) {
        if (output.isConnected) output.replaceChildren(make("p", "metric-note", error.message));
      } finally {
        if (button.isConnected) button.disabled = !select.value || isJobBusy();
      }
    });
    controls.append(label, button); section.append(controls, output); target.append(section);
  }

  function renderSelectedComparison(target, comparison) {
    target.replaceChildren();
    if (comparison.status !== "comparable") {
      target.append(make("p", "metric-note", comparison.reason || "Эти результаты нельзя сопоставить."));
      return;
    }
    target.append(make("p", "metric-note", comparison.reason));
    const labels = new Map(METRICS.map((metric) => [metric.key, metric.label]));
    const table = make("table", "compare-table"), head = make("tr");
    ["Запуск", "Метрика", "Другая попытка", "Текущая", "Разница", "Источник"].forEach((value) => head.append(make("th", "", value)));
    table.append(head);
    (comparison.runs || []).forEach((run) => Object.entries(run.metrics || {}).forEach(([name, value]) => {
      const row = make("tr");
      const cells = [run.run_id || "запуск", labels.get(name) || name,
        Number(value.previous).toFixed(3), Number(value.current).toFixed(3),
        `${value.delta >= 0 ? "+" : ""}${Number(value.delta).toFixed(3)}`,
        `${value.split} · ${value.source}`];
      cells.forEach((cell) => row.append(make("td", "", cell)));
      table.append(row);
    }));
    target.append(table);
  }

  return { renderSummary };
}
