// Task card pieces: phase label, run preview, pinned models and attempts (E5: split out of app.js).
import { $, make } from "./dom.js";

export function phaseLabel(unit, dirty = false) {
  if (unit.replay) return "Учебная копия";
  if (dirty || unit.needs_recheck) return "Нужна повторная проверка";
  if (unit.mastered) return "Навык подтверждён";
  if (unit.phase === "transfer") return "Новый вариант";
  return unit.completed ? "Практика пройдена" : "Практика";
}

export function runCommandText(unit) {
  const run = (unit.project && unit.project.run) || {};
  if (run.kind === "python" && run.target) return `python ${run.target}`;
  if (run.kind === "cli") return `smartrain ${(run.args || []).join(" ")}`.trim();
  return "";
}

export function renderRunPreview(unit) {
  const target = $("run-preview"); target.replaceChildren();
  if (unit.id === "project_capstone" || unit.requirements?.code_only || unit.requirements?.upgrade) {
    target.hidden = true;
    return;
  }
  const command = runCommandText(unit);
  if (!command || unit.interaction === "quiz") { target.hidden = true; return; }
  target.hidden = false;
  if (["real", "independent"].includes(unit.category)) {
    target.append("Команда для выбранной папки Learn — ", make("code", "", command),
      ". Запуск готовит отчёт. После заполнения answer.json нажмите «Проверить».");
    if (unit.models?.length) target.append(make("p", "",
      "Стартовые веса yolo11n.pt. Параметры указаны в task.json. Повторная оценка читает сохранённые веса."));
    return;
  }
  target.append("«Запустить» выполнит ", make("code", "", command), " в папке урока. Проверка выполняется в отдельной копии. Её результаты доступны во вкладке «Файлы».");
  if (unit.models?.length) {
    const message = unit.selected_checkpoint
      ? "Используем выбранные веса из урока обучения. Попытка " + unit.selected_checkpoint.attempt_id + "."
      : "CPU · 24 кадра train, 3 эпохи, батч 4. Стартовые веса YOLO11n подготовлены на 120 других кадрах train. CUDA · 240 кадров, 20 эпох, базовая YOLO11n.";
    target.append(make("p", "", message));
    if (!unit.selected_checkpoint && unit.id !== "st_04_train_cli")
      target.append(make("p", "", "При совпадении данных и параметров используем проверенные веса. «Обучить заново» повторяет обучение. Оценка выполняется заново."));
    if (unit.id === "st_05_analyze") target.append(make("p", "", "Сначала подготовьте запуски 64 и 96 кнопкой «Запустить». Проверка сравнит их без повторного обучения."));
  }
}

export function formatMegabytes(bytes) {
  return `${(Number(bytes || 0) / 1024 / 1024).toLocaleString("ru-RU", { maximumFractionDigits: 1 })} МБ`;
}

export function renderModelStatus(unit, { onPrepare }) {
  const box = $("model-status"); box.replaceChildren();
  const models = unit.interaction === "quiz" ? [] : unit.models || [];
  box.hidden = !models.length;
  if (models.length) box.append(make("p", "", ["real", "independent"].includes(unit.category)
    ? "В этом практикуме для CPU и CUDA нужны проверенные базовые веса yolo11n.pt."
    : "На CPU используются встроенные стартовые веса. Базовые веса нужны для CUDA и отдельного расширенного опыта."));
  const missing = models.filter((model) => !model.ready);
  box.classList.toggle("missing", missing.length > 0);
  if (!models.length) return;
  if (!missing.length) {
    const names = models.map((model) => model.name).join(", ");
    box.append(make("p", "", `Предобученная модель ${names} уже на этом компьютере: запуск обойдётся без интернета.`));
    return;
  }
  for (const model of missing) {
    box.append(make("p", "", `Для урока нужна предобученная модель ${model.name} (${formatMegabytes(model.size_bytes)}, лицензия ${model.license || "см. THIRD_PARTY_NOTICES"}). `
      + "Её ещё нет на компьютере. Подготовьте её заранее — один раз для всех уроков; загрузка требует интернета и доступна отдельным отменяемым действием."));
    const button = make("button", "secondary", `Подготовить модель ${model.name}`);
    button.type = "button"; button.dataset.prepareModel = model.name;
    button.addEventListener("click", () => onPrepare(model.name, button));
    box.append(button);
  }
}

const ATTEMPT_STATES = { queued: "в очереди", running: "выполняется", passed: "успешно", failed: "не пройдено", error: "ошибка", timeout: "тайм-аут", cancelled: "остановлено", skipped: "пропущено" };

export function attemptStatus(attempt) {
  if (attempt.mastered) return "Навык подтверждён";
  if (attempt.completed) return attempt.needs_recheck ? "Практика пройдена. Перепроверьте новый вариант." : "Практика пройдена";
  const success = attempt.latest_successful_check;
  if (success && attempt.needs_recheck) return "Нужно повторно проверить";
  if (success) return success.current ? (success.phase === "transfer" ? "Навык подтверждён" : "Практика пройдена") : "Нужно повторно проверить";
  return attempt.latest_job ? `Последнее задание: ${ATTEMPT_STATES[attempt.latest_job.state] || attempt.latest_job.state}` : "Проверок пока нет";
}

export function renderAttempts(unit, { onView, onActivate }) {
  const box = $("attempts"); box.replaceChildren();
  const attempts = unit.attempts || [];
  if (!attempts.length) { box.append(make("p", "muted", "Попыток пока нет.")); return; }
  box.append(make("p", "", "Попытки этого урока:"));
  attempts.forEach((attempt, index) => {
    const when = attempt.created_at ? new Date(attempt.created_at * 1000).toLocaleString("ru-RU", { dateStyle: "short", timeStyle: "short" }) : "дата неизвестна";
    const row = make("section", `attempt-entry${attempt.active ? " current" : ""}`);
    row.append(make("strong", "", `${attempt.number || index + 1}. ${when}${attempt.active ? " — текущая" : ""}`));
    row.append(make("p", "attempt-status", attemptStatus(attempt)));
    const actions = make("div", "attempt-actions");
    if (attempt.latest_job?.artifacts_removed_at) row.append(make("span", "muted", "Файлы результата удалены."));
    if (attempt.latest_job && attempt.latest_job.job_id) {
      const view = make("button", "secondary", "Посмотреть результат"); view.type = "button";
      view.dataset.attemptView = attempt.latest_job.job_id;
      view.addEventListener("click", () => onView(attempt.latest_job.job_id));
      actions.append(view);
    }
    if (!attempt.active) {
      const activate = make("button", "secondary", "Сделать текущей"); activate.type = "button";
      activate.dataset.attemptActivate = attempt.id;
      activate.addEventListener("click", () => onActivate(attempt.id));
      actions.append(activate);
    }
    if (actions.childElementCount) row.append(actions);
    box.append(row);
  });
}

export function requirementsText(unit) {
  const req = unit.requirements;
  if (!req?.missing) return [];
  if (req.upgrade) return ["Это предыдущая версия задания. Проверьте, какие этапы можно зачесть. Старые файлы сохранятся."];
  const labels = { practice: "Практика", transfer: "Новый вариант", code: "Свой код", project: "Учебный проект" };
  const lines = Object.entries(req.earned).map(([id, proof]) => {
    const source = proof.source === "0.0.13" ? " по попытке " + proof.source_attempt.split("-").pop() + " из 0.0.13" : "";
    return labels[id] + " — зачтено" + source;
  });
  if (req.missing.length) lines.push("Осталось выполнить — " + req.missing.map(id => labels[id]).join(", "));
  if (req.code_only) lines.push("Напишите функцию в solution.py. Проверка использует сохранённые результаты без повторного обучения.");
  if (unit.id === "project_capstone") {
    const full = unit.project_runs?.full;
    lines.push(full ? "Для отладки будут использованы веса полного запуска этой попытки · SHA-256 " + full.sha256.slice(0, 12) +
      " · " + full.profile.epochs + " эпох. После изменения программы для сдачи нужен новый полный запуск."
      : "Для отладки нужны свои веса. Сначала выполните полный запуск.");
    lines.push("Изменения README можно проверить без обучения.");
  }
  return lines;
}

export function renderRequirements(unit, viewSource) {
  const box = $("requirements");
  const lines = unit.replay ? [] : requirementsText(unit);
  box.replaceChildren(...lines.map(text => make("p", "", text)));
  if (viewSource) {
    for (const [phase, receipt] of Object.entries(unit.requirements?.earned || {})) {
      if (receipt.source !== "0.0.13" || !receipt.job_id) continue;
      const button = make("button", "secondary", phase === "practice" ? "Посмотреть прежнюю практику" : "Посмотреть прежний вариант");
      button.type = "button";
      button.onclick = () => viewSource(receipt.job_id);
      box.append(button);
    }
  }
  box.hidden = !lines.length;
  const req = unit.requirements || {};
  const project = unit.id === "project_capstone";
  $("btn-upgrade").hidden = !req.upgrade;
  $("btn-check").hidden = Boolean(req.upgrade);
  $("btn-probe").hidden = !req.programming || req.upgrade || project;
  $("btn-analyze").hidden = !project || req.upgrade || !unit.project_runs?.full;
  $("btn-run").textContent = project ? "Обучить и проанализировать" : "Запустить";
  if (req.upgrade || req.code_only) $("btn-run").hidden = true;
  if (project || req.upgrade || req.code_only) $("btn-retrain").hidden = true;
  if (project) $("task-title").textContent = "Учебный проект";
  if (req.code_only) $("task-title").textContent = "Самостоятельный код";
}
