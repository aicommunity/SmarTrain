import { $, make } from "./dom.js";

const labels = { practice: "Задание 1", transfer: "Задание 2" };
const bases = {
  starter: ["Решить заново", "Заготовка задания без готового ответа."],
  solution: ["Поэкспериментировать", "Ваши файлы на момент успешной проверки."],
  previous: ["Использовать повтор задания 1", "Начать новый опыт с результатом из учебной копии."],
};

export function replayUrl(path, id) {
  return id ? path + (path.includes("?") ? "&" : "?") + "replay_id=" + encodeURIComponent(id) : path;
}

export function scopedRequest(api, replayId, path, options = {}) {
  // Global progress, the service heartbeat and settings always refer to the learner.
  if (!replayId || !/^\/api\/(unit|code|open|workspace|jobs|results|project|hint|check|new-attempt|attempts|inputs|starter|self-check)([/?]|$)/.test(path))
    return api(path, options);
  if (options.method !== "POST") return api(replayUrl(path, replayId), options);
  return api(path, { ...options, body: JSON.stringify({ ...JSON.parse(options.body || "{}"), replay_id: replayId }) });
}

export function createStages({ api, change, flush, busy, onError, current }) {
  const panel = $("practice-stages"), dialog = $("stage-dialog"), content = $("stage-content");
  let generation = 0;
  const button = (label, action, style = "secondary") => {
    const b = make("button", style, label);
    b.type = "button";
    b.addEventListener("click", async () => {
      if (busy() || b.disabled) return;
      b.disabled = true;
      try { await action(); }
      catch (error) {
        if (dialog.open) $("stage-notice").textContent = error.message;
        else onError(error);
      } finally { b.disabled = false; }
    });
    return b;
  };
  $("stage-close").addEventListener("click", () => dialog.close());
  dialog.addEventListener("close", () => { ++generation; });
  const post = data => api("/api/replays", { method:"POST", body:JSON.stringify(data) });

  async function review(unit, phase) {
    await flush();
    if (current() !== unit) return;
    const seq = ++generation, entry = unit.stages[phase];
    const request = { id:unit.id, track:unit.track, attempt_id:entry.attempt_id, phase };
    const prompt = phase === "practice" ? unit.assignment : unit.transfer_prompt;
    $("stage-title").textContent = labels[phase] + " · зачтено";
    $("stage-notice").textContent = "";
    const text = make("div", "assignment");
    window.LearnLesson.renderMarkdown(text, prompt || unit.assignment, { glossary: unit.glossary || {} });
    const report = make("p", "muted", "Открываем сохранённый результат…");
    const actions = make("div", "stage-actions"), choices = make("div", "stage-options");
    content.replaceChildren(text, report, actions, choices);
    const enter = async id => {
      if (current() !== unit || generation !== seq) return;
      dialog.close();
      await change(id);
    };
    if (entry.replay_id) actions.append(button("Продолжить повтор", () => enter(entry.replay_id), ""));
    actions.append(button(entry.replay_id ? "Создать другую копию" : "Повторить в копии", async () => {
      $("stage-notice").textContent = "Проверяем файлы…";
      const info = await post({ ...request, preview:true });
      if (seq !== generation) return;
      $("stage-notice").textContent = "";
      choices.replaceChildren(make("strong", "", "С чего начать?"));
      if (info.replay_id) choices.append(make("p", "muted",
        "На одно задание сохраняется одна копия. Чтобы оставить её файлы, продолжите повтор и скопируйте их из папки проекта перед заменой."));
      for (const [mode, reason] of Object.entries(info.options)) {
        const [label, help] = bases[mode];
        const option = button(label, async () => {
          if (info.replay_id && !window.confirm("Заменить предыдущую учебную копию вместе с её черновиком и результатами? Основная попытка сохранится.")) return;
          const result = await post({ ...request, mode, replace_id:info.replay_id, fingerprint:info.fingerprint });
          await enter(result.replay_id);
        });
        option.disabled = Boolean(reason);
        choices.append(option, make("small", "", reason || help));
      }
      choices.querySelector("button:enabled")?.focus();
    }));
    dialog.showModal();
    try {
      const result = open => api("/api/replays/result", {method:"POST",
        body:JSON.stringify({...request, job_id:entry.job_id, open})});
      const job = await result(false);
      if (seq !== generation) return;
      report.textContent = job.message;
      actions.append(button("Открыть папку результата", () => result(true)));
    } catch {
      report.textContent = "Зачёт сохранён. Подробный результат этой проверки недоступен.";
    }
  }

  return function render(unit) {
    panel.replaceChildren();
    panel.hidden = !unit.stages && !unit.replay;
    if (panel.hidden) return;
    if (unit.replay) {
      panel.append(make("strong", "", "Учебная копия · без изменения зачёта"),
        make("span", "", labels[unit.phase] + " · " + bases[unit.replay.mode][0]),
        button("К черновику", () => change(null)));
      return;
    }
    for (const [phase, stage] of Object.entries(unit.stages)) {
      const state = stage.earned ? "зачтено" : phase === unit.phase ? "в работе" : "после задания 1";
      const b = button(labels[phase] + " · " + state, () => review(unit, phase));
      if (phase === unit.phase) b.setAttribute("aria-current", "step");
      if (!stage.earned) { b.disabled = true; b.dataset.locked = "true"; }
      else b.title = "Открыть условие, результат и повтор";
      panel.append(b);
    }
    if (Object.values(unit.stages).some(s => s.earned))
      panel.append(make("small", "", "Выберите зачтённое задание, чтобы посмотреть или повторить его."));
  };
}
