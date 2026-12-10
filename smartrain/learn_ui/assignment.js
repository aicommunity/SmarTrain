// Task card pieces: phase label, run preview, pinned models and attempts (E5: split out of app.js).
import { $, make } from "./dom.js";

export function phaseLabel(unit, dirty = false) {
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
  const command = runCommandText(unit);
  if (!command || unit.interaction === "quiz") { target.hidden = true; return; }
  target.hidden = false;
  target.append("«Запустить» выполнит ", make("code", "", command), " в папке урока. «Проверить задание» сохранит файлы и сверит результат с условием задания.");
}

export function formatMegabytes(bytes) {
  return `${(Number(bytes || 0) / 1024 / 1024).toLocaleString("ru-RU", { maximumFractionDigits: 1 })} МБ`;
}

export function renderModelStatus(unit, { onPrepare }) {
  const box = $("model-status"); box.replaceChildren();
  const models = unit.interaction === "quiz" ? [] : unit.models || [];
  box.hidden = !models.length;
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
  const success = attempt.latest_successful_check;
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
