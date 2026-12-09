(() => {
"use strict";

// Adapted UI workflow patterns from VirtualComputer; see THIRD_PARTY_NOTICES.md.

  const token = document.querySelector('meta[name="st-token"]').content;
  const $ = (id) => document.getElementById(id);
  const unitsEl = $("units"), titleEl = $("unit-title"), introEl = $("unit-intro"), mdEl = $("markdown");
  const assignmentEl = $("assignment"), quizEl = $("quiz"), editor = $("editor"), feedback = $("feedback");
  const logEl = $("log"), trackInputs = Array.from(document.querySelectorAll('input[name="track"]'));
  const lineNumbers = $("line-numbers");
  const BASE_TITLE = document.title;
  let catalogUnits = [], activeTrack = "operator", currentId = null, currentUnit = null, currentPath = "";
  let editorBaseline = "", codeMeta = { sha256: "", editable: false, path: "" }, activeJob = null;
  let activeJobKind = null, activeJobState = null, actionPending = false;
  let loadSequence = 0, pollTimer = null, currentConflict = null, imageUrls = [];
  let skillNames = {}, lastProgress = null, lastLogText = null, escArmed = false;

  // ------------------------------------------------------------------ service link (U22)
  const service = { failures: 0, offline: false, restarted: false, instance: "" };
  async function api(path, opts = {}) {
    const headers = Object.assign({ "X-ST-Token": token }, opts.headers || {});
    if (opts.body !== undefined) headers["Content-Type"] = "application/json";
    let response;
    try { response = await fetch(path, Object.assign({}, opts, { headers })); }
    catch (networkError) {
      serviceFailed();
      const error = new Error("Нет связи с учебным сервисом"); error.status = 0; error.offline = true; throw error;
    }
    const data = await response.json().catch(() => ({}));
    if (response.status === 403 && path.startsWith("/api/")) serviceRestarted();
    else serviceOk();
    if (!response.ok) {
      const error = new Error(data.error || response.statusText || "Ошибка запроса");
      error.status = response.status;
      error.data = data;
      throw error;
    }
    return data;
  }
  function serviceFailed() {
    service.failures += 1;
    if (service.failures >= 2) showOffline("Страница больше не может связаться с локальным сервисом SmarTrain Learn. Ваши сохранённые файлы и прогресс не пострадали.");
  }
  function serviceRestarted() {
    service.restarted = true;
    showOffline("Учебный сервис был перезапущен: у этой вкладки устаревший ключ доступа. Откройте новую ссылку из терминала или обновите страницу.");
  }
  function serviceOk() {
    service.failures = 0;
    if (service.offline && !service.restarted) { service.offline = false; const dialog = $("service-offline"); if (dialog.open) dialog.close(); }
  }
  function showOffline(message) {
    service.offline = true; $("offline-message").textContent = message;
    const dialog = $("service-offline");
    if (!dialog.open) { try { dialog.showModal(); } catch (_) { dialog.setAttribute("open", ""); } }
  }
  async function heartbeat() {
    if (document.hidden && !service.offline) return;
    try {
      const status = await api("/api/status");
      if (service.instance && status.instance_id && status.instance_id !== service.instance) serviceRestarted();
    } catch (_) { /* counted in api() */ }
  }

  // ------------------------------------------------------------------ small helpers
  function make(tag, className, text) {
    const node = document.createElement(tag);
    if (className) node.className = className;
    if (text !== undefined && text !== null) node.textContent = text;
    return node;
  }
  function setFeedback(text, isError = false) {
    feedback.textContent = text || "";
    feedback.className = `feedback${isError ? " error" : ""}`;
  }
  function setSaveState(value) {
    const state = $("save-state");
    state.textContent = value;
    state.className = `save-state${value === "Есть изменения" ? " dirty" : value === "Сохранено" ? " saved" : ""}`;
  }
  function isJobBusy() { return actionPending || ["queued", "running"].includes(activeJobState); }
  function updateActionAvailability() {
    const busy = isJobBusy();
    $("btn-save").disabled = busy || !codeMeta.editable || !isDirty();
    ["btn-run", "btn-check", "btn-check-quiz"].forEach((id) => { const control = $(id); control.disabled = busy || control.hidden; });
    ["btn-new-attempt", "btn-open-folder", "btn-open-editor"].forEach((id) => { const control = $(id); control.disabled = busy || control.hidden || !currentUnit || currentUnit.interaction === "quiz"; });
    $("btn-hint").disabled = busy || $("btn-hint").hidden || !currentUnit || currentUnit.hints_revealed >= currentUnit.hints_total;
    document.querySelectorAll("[data-demo-action]").forEach((button) => {
      button.disabled = busy || button.dataset.ready !== "true";
    });
    $("btn-load-disk").disabled = busy || $("conflict-panel").hidden;
    $("btn-branch-draft").disabled = busy || $("conflict-panel").hidden;
    document.querySelectorAll("[data-attempt-activate]").forEach((button) => { button.disabled = busy; });
    document.querySelectorAll("[data-attempt-view]").forEach((button) => { button.disabled = busy; });
    $("file-select").disabled = busy || $("file-select").options.length < 2;
    editor.readOnly = busy || !codeMeta.editable;
    editor.closest(".editor-code").classList.toggle("readonly", editor.readOnly);
    trackInputs.forEach((input) => { input.disabled = busy; });
    $("btn-stop").disabled = !["queued", "running"].includes(activeJobState);
    $("stdin-value").disabled = !(activeJobKind === "run" && activeJobState === "running");
    const submit = $("stdin-form").querySelector('button[type="submit"]');
    if (submit) submit.disabled = !(activeJobKind === "run" && activeJobState === "running");
  }
  function setExternalStatus(message, state = "") {
    const status = $("external-action-status");
    status.textContent = message || "";
    status.className = `action-status${state ? ` ${state}` : ""}`;
  }
  function setJobSummary(message, state = "neutral") {
    const summary = $("job-summary");
    summary.textContent = message;
    summary.className = `job-summary ${state}`;
  }
  async function withActionLock(action) {
    if (isJobBusy()) return;
    actionPending = true; updateActionAvailability();
    try { await action(); }
    finally { actionPending = false; updateActionAvailability(); }
  }
  function selectTrack(track) { trackInputs.forEach((input) => { input.checked = input.value === track; }); }
  function routeProgress(progress, track = activeTrack) {
    return (progress.tracks && progress.tracks[track]) || (track === progress.track ? progress : {});
  }
  function scrollToLessonHeading(text) {
    const heading = Array.from(mdEl.querySelectorAll("h2")).find((node) => node.textContent.trim().startsWith(text));
    if (heading) { heading.scrollIntoView({ block: "start", behavior: "smooth" }); heading.setAttribute("tabindex", "-1"); heading.focus({ preventScroll: true }); }
  }

  // ------------------------------------------------------------------ theme (U26)
  const THEME_KEY = "smartrain-learn-theme";
  function applyTheme(theme) {
    document.documentElement.dataset.theme = theme;
    $("btn-theme").setAttribute("aria-pressed", String(theme === "dark"));
    $("btn-theme").textContent = theme === "dark" ? "Светлая тема" : "Тёмная тема";
  }
  function initialTheme() {
    const saved = localStorage.getItem(THEME_KEY);
    if (saved === "dark" || saved === "light") return saved;
    return window.matchMedia && window.matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light";
  }

  // ------------------------------------------------------------------ catalog and sidebar (U9, U11)
  const categoryNames = { foundations: "Основы", ultralytics: "Ultralytics YOLO", smartrain: "SmarTrain", lab: "Лабораторные", project: "Итоговый проект" };
  const categoryAbout = {
    foundations: "Как модель видит изображение и как она учится; задачи компьютерного зрения; что такое YOLO.",
    ultralytics: "Набор данных, обучение, метрики, предсказания и экспорт — напрямую через библиотеку Ultralytics.",
    smartrain: "Тот же цикл в SmarTrain: рабочее пространство, индекс наборов, merge, запуски, анализ и реестр моделей.",
    lab: "Самостоятельная подготовка данных и эксперимент с параметрами обучения.",
    project: "Мини-пайплайн от данных до README, который может проверить другой человек.",
  };
  function recommendedUnit(units) { return units.find((unit) => !unit.mastered) || null; }
  async function refreshCatalog() {
    const [data, progress] = await Promise.all([
      api(`/api/catalog?track=${encodeURIComponent(activeTrack)}`), api("/api/progress"),
    ]);
    lastProgress = progress; skillNames = progress.skill_names || skillNames;
    const route = routeProgress(progress);
    const mastered = new Set(route.mastered || []), completed = new Set(route.completed || []);
    $("progress-count").textContent = `${mastered.size} / ${data.units.length} освоено`;
    $("progress-fill").style.width = `${data.units.length ? Math.round(100 * mastered.size / data.units.length) : 0}%`;
    const recommended = recommendedUnit(data.units);
    unitsEl.replaceChildren();
    const groups = new Map();
    data.units.forEach((unit) => {
      if (!groups.has(unit.category)) groups.set(unit.category, []);
      groups.get(unit.category).push(unit);
    });
    groups.forEach((units, category) => {
      const section = make("section", "unit-group");
      const heading = make("h3", "", categoryNames[category] || category);
      heading.append(make("small", "", `${units.filter((unit) => mastered.has(unit.id)).length}/${units.length}`));
      section.append(heading);
      const list = make("div", "unit-list");
      units.forEach((unit) => {
        const button = make("button"); button.type = "button"; button.dataset.id = unit.id;
        if (unit.id === currentId) { button.classList.add("active"); button.setAttribute("aria-current", "page"); }
        if (recommended && unit.id === recommended.id) button.classList.add("recommended");
        const state = unit.needs_recheck ? "recheck" : mastered.has(unit.id) ? "mastered" : completed.has(unit.id) ? "completed" : "new";
        const status = { recheck: "Решение изменено после проверки", mastered: "Навык подтверждён", completed: "Практика пройдена", new: "" }[state];
        const icon = make("span", `status-icon ${state}`, state === "mastered" ? "✓" : state === "recheck" ? "!" : "");
        icon.setAttribute("aria-hidden", "true");
        const title = make("strong", "", unit.title);
        const meta = make("span", "meta", [unit.duration_minutes ? `≈ ${unit.duration_minutes} мин.` : "", status, recommended && unit.id === recommended.id && state !== "mastered" ? "следующий шаг" : ""].filter(Boolean).join(" · "));
        button.setAttribute("aria-label", [unit.title, status || "не начат", unit.duration_minutes ? `${unit.duration_minutes} минут` : ""].filter(Boolean).join(", "));
        button.append(icon, title, meta);
        button.addEventListener("click", () => navigateToUnit(unit.id).catch(showError)); list.append(button);
      });
      section.append(list); unitsEl.append(section);
    });
    catalogUnits = data.units; renderNextUnit(); renderSkills(); renderWelcomeBlocks();
    return { units: data.units, progress };
  }

  function renderSkills() {
    const bySkill = new Map();
    catalogUnits.forEach((unit) => (unit.skills || []).forEach((skill) => {
      if (!bySkill.has(skill)) bySkill.set(skill, []);
      bySkill.get(skill).push(unit);
    }));
    const list = $("skills-list"); list.replaceChildren();
    let done = 0;
    bySkill.forEach((units, skill) => {
      const masteredCount = units.filter((unit) => unit.mastered).length;
      if (masteredCount === units.length) done += 1;
      const li = make("li");
      li.append(make("span", "", skillNames[skill] || skill));
      li.append(make("span", `skill-state${masteredCount === units.length ? " done" : ""}`, masteredCount === units.length ? "освоен" : `${masteredCount}/${units.length} ${units.length === 1 ? "урок" : "уроков"}`));
      list.append(li);
    });
    $("skills-count").textContent = bySkill.size ? `· ${done} из ${bySkill.size}` : "";
    $("skills-panel").hidden = !bySkill.size;
  }

  // ------------------------------------------------------------------ welcome (U8)
  function renderWelcomeBlocks() {
    const target = $("welcome-blocks"); target.replaceChildren();
    const groups = new Map();
    catalogUnits.forEach((unit) => {
      if (!groups.has(unit.category)) groups.set(unit.category, []);
      groups.get(unit.category).push(unit);
    });
    groups.forEach((units, category) => {
      const block = make("div", "welcome-block");
      const minutes = units.reduce((sum, unit) => sum + (Number(unit.duration_minutes) || 0), 0);
      block.append(make("h3", "", categoryNames[category] || category));
      block.append(make("p", "", categoryAbout[category] || ""));
      block.append(make("p", "", `${units.length} ${units.length === 1 ? "урок" : units.length < 5 ? "урока" : "уроков"} · ≈ ${Math.round(minutes / 5) * 5} мин.`));
      target.append(block);
    });
  }
  function showWelcome() {
    $("welcome").hidden = false; $("lesson").hidden = true;
    $("btn-welcome-close").hidden = !currentId;
    const heading = $("welcome-title"); heading.setAttribute("tabindex", "-1"); heading.focus({ preventScroll: true });
  }
  function hideWelcome() { $("welcome").hidden = true; $("lesson").hidden = false; }

  // ------------------------------------------------------------------ next unit (U7)
  function nextUnitAfterCurrent() {
    const index = catalogUnits.findIndex((unit) => unit.id === currentId);
    if (index < 0 || !catalogUnits[index].mastered) return null;
    return catalogUnits.slice(index + 1).find((unit) => !unit.mastered) || catalogUnits[index + 1] || { done: true };
  }
  function nextUnitButton(next) {
    const button = make("button", "", `Следующий урок: ${next.title} →`); button.type = "button";
    button.addEventListener("click", () => navigateToUnit(next.id).catch(showError));
    return button;
  }
  function renderNextUnit() {
    const box = $("next-unit"); if (!box) return null;
    const next = nextUnitAfterCurrent(); box.replaceChildren(); box.hidden = !next;
    if (!next) return null;
    box.append(make("span", "", next.done ? "Навык подтверждён. Все уроки курса освоены." : "Навык подтверждён."));
    if (!next.done) box.append(nextUnitButton(next));
    return next;
  }

  // ------------------------------------------------------------------ self-check and quiz
  function renderSelfCheck(unit) {
    const box = $("self-check"), list = $("self-check-questions");
    const data = unit.self_check;
    box.hidden = !data || !(data.questions || []).length;
    list.replaceChildren(); $("self-check-result").textContent = ""; $("self-check-result").className = "self-check-result";
    if (box.hidden) return;
    renderQuizStimuli(list, data.questions || [], data.stimuli || []);
    const prior = new Map(((data.last && data.last.diagnostics) || []).map((item) => [item.question_id, item]));
    data.questions.forEach((question, index) => {
      const fieldset = make("fieldset", "quiz-question");
      fieldset.append(make("legend", "", `${index + 1}. ${question.prompt}`));
      const saved = prior.get(question.id);
      (question.options || []).forEach((option) => {
        const label = make("label", "quiz-option");
        const input = make("input"); input.type = "radio"; input.name = `self-${question.id}`; input.value = option.id;
        input.checked = Boolean(saved && saved.selected === option.id);
        input.addEventListener("change", () => {
          $("btn-self-check").disabled = false;
          fieldset.classList.remove("is-missing");
          const missingCount = $("self-check-questions").querySelectorAll("fieldset.is-missing").length;
          if (missingCount) $("self-check-result").textContent = `Ответьте на все вопросы: осталось ${missingCount}.`;
          else if ($("self-check-result").textContent.startsWith("Ответьте на все вопросы")) {
            $("self-check-result").textContent = "";
          }
        });
        label.append(input, make("span", "", option.text)); fieldset.append(label);
      });
      if (saved) appendQuizFeedback(fieldset, saved);
      list.append(fieldset);
    });
    if (data.last) showSelfCheckScore(data.last);
    $("btn-self-check").disabled = false;
  }
  function showSelfCheckScore(result) {
    const target = $("self-check-result");
    target.className = `self-check-result ${result.ok ? "passed" : "partial"}`;
    const unanswered = (result.diagnostics || []).filter((item) => item.correct === null).length;
    target.textContent = unanswered
      ? `Ответьте на все вопросы: осталось ${unanswered}.`
      : result.ok
        ? `Все ${result.total} ответов верны. Можно переходить к практике.`
        : `Верно ${result.correct} из ${result.total}. Перечитайте пояснения и разделы урока, на которые они ссылаются.`;
  }
  async function submitSelfCheck() {
    if (!currentUnit || !currentUnit.self_check) return;
    const answers = {};
    currentUnit.self_check.questions.forEach((question) => {
      const checked = document.querySelector(`input[name="self-${CSS.escape(question.id)}"]:checked`);
      if (checked) answers[question.id] = checked.value;
    });
    const missing = currentUnit.self_check.questions.filter((question) => !answers[question.id]);
    if (missing.length) {
      const fieldsets = Array.from($("self-check-questions").querySelectorAll("fieldset"));
      fieldsets.forEach((fieldset) => fieldset.classList.toggle("is-missing", missing.some((item) =>
        fieldset.querySelector(`input[name="self-${CSS.escape(item.id)}"]`))));
      $("self-check-result").className = "self-check-result partial";
      $("self-check-result").textContent = `Ответьте на все вопросы: осталось ${missing.length}.`;
      fieldsets.find((fieldset) => fieldset.classList.contains("is-missing"))?.querySelector("input")?.focus({ preventScroll: true });
      return;
    }
    $("btn-self-check").disabled = true;
    try {
      const result = await api("/api/self-check", { method: "POST", body: JSON.stringify({ id: currentId, track: activeTrack, answers }) });
      currentUnit.self_check.last = result;
      $("self-check-questions").querySelectorAll(".quiz-feedback").forEach((node) => node.remove());
      const byId = new Map(result.diagnostics.map((item) => [item.question_id, item]));
      $("self-check-questions").querySelectorAll("fieldset").forEach((fieldset, index) => {
        const item = byId.get(currentUnit.self_check.questions[index].id); if (item) appendQuizFeedback(fieldset, item);
      });
      showSelfCheckScore(result);
    } catch (error) { showError(error); }
    finally { $("btn-self-check").disabled = false; }
  }
  function renderHints(unit) {
    const list = $("hints-list"); list.replaceChildren();
    (unit.hints || []).forEach((hint) => { const li = make("li"); window.LearnLesson.appendInline(li, hint, { glossary: {} }); list.append(li); });
    $("hint-count").textContent = `${unit.hints_revealed} / ${unit.hints_total}`;
    $("btn-hint").disabled = unit.hints_revealed >= unit.hints_total;
    $("btn-hint").textContent = unit.hints_revealed >= unit.hints_total ? "Все подсказки показаны" : "Показать следующую подсказку";
    $("hints-card").hidden = !unit.hints_total;
  }
  function renderQuiz(unit) {
    quizEl.replaceChildren(); quizEl.hidden = unit.interaction !== "quiz";
    if (unit.interaction !== "quiz") return;
    const history = unit.quiz_history || {};
    if (unit.phase === "transfer" && history.practice) {
      const details = make("details", "quiz-history");
      details.append(make("summary", "", `Практика пройдена · ${(history.practice.diagnostics || []).length} вопроса · показать ответы`));
      const list = make("ol");
      (history.practice.diagnostics || []).forEach((item, index) => {
        const row = make("li", item.correct ? "quiz-history-correct" : "quiz-history-wrong");
        row.append(make("strong", "", `${index + 1}. ${item.prompt}`), make("p", "", `Ваш ответ: ${item.selected_text || "нет ответа"}`),
          make("p", "", `Правильный ответ: ${item.expected_text}`), make("p", "", item.explanation || ""));
        list.append(row);
      });
      details.append(list); quizEl.append(details);
    }
    const phaseResult = history[unit.phase];
    if (phaseResult) {
      const banner = make("div", `quiz-outcome ${phaseResult.ok ? "passed" : "failed"}`);
      banner.setAttribute("role", "status");
      const answerCount = (phaseResult.diagnostics || []).length;
      banner.textContent = phaseResult.ok
        ? (unit.phase === "practice" && unit.has_transfer
          ? "Практика пройдена. Подтвердите навык на новом варианте задания."
          : `Навык подтверждён. Ответы на ${answerCount} вопросов и пояснения сохранены ниже.`)
        : "Ответы проверены. Изучите пояснения и попробуйте ещё раз.";
      quizEl.append(banner);
    }
    const start = Number(unit.quiz_question_start || 1), total = Number(unit.quiz_question_total || (unit.quiz_questions || []).length);
    const progress = make("p", "quiz-progress"); progress.id = "quiz-progress";
    progress.textContent = total === 1 ? `Вопрос ${start} из ${total}` : `Все ${total} вопросов`;
    quizEl.append(progress);
    renderQuizStimuli(quizEl, unit.quiz_questions || [], unit.quiz_stimuli || []);
    const prior = new Map((phaseResult && phaseResult.diagnostics || []).map((item) => [item.question_id, item]));
    (unit.quiz_questions || []).forEach((question, index) => {
      const fieldset = make("fieldset", "quiz-question");
      fieldset.append(make("legend", "", `${start + index}. ${question.prompt}`));
      const saved = prior.get(question.id);
      (question.options || []).forEach((option) => {
        const label = make("label", "quiz-option");
        const input = make("input"); input.type = "radio"; input.name = question.id; input.value = option.id;
        input.checked = Boolean(saved && saved.selected === option.id);
        label.append(input, make("span", "", option.text)); fieldset.append(label);
      });
      if (saved) appendQuizFeedback(fieldset, saved);
      quizEl.append(fieldset);
    });
  }
  function renderQuizStimuli(target, questions, stimuli) {
    const referenced = new Set((questions || []).map((question) => question.stimulus_id).filter(Boolean));
    (stimuli || []).forEach((stimulus) => {
      if (!referenced.has(stimulus.id)) return;
      const section = make("section", "quiz-stimulus");
      const figure = make("figure"), image = make("img");
      image.src = `/course-assets/${String(stimulus.image || "").split("/").map(encodeURIComponent).join("/")}`;
      image.alt = stimulus.alt || "Иллюстрация к вопросам";
      figure.append(image); section.append(figure);
      const data = stimulus.table || {};
      if (Array.isArray(data.columns) && Array.isArray(data.rows)) {
        const tableWrap = make("div", "quiz-stimulus-table-wrap");
        const table = make("table", "quiz-stimulus-table");
        if (data.caption) table.append(make("caption", "", data.caption));
        const head = make("thead"), header = make("tr");
        data.columns.forEach((value) => {
          const cell = make("th", "", value); cell.scope = "col"; header.append(cell);
        });
        head.append(header); table.append(head);
        const body = make("tbody");
        data.rows.forEach((row) => {
          const tr = make("tr");
          row.forEach((value, index) => {
            const cell = make(index === 0 ? "th" : "td", "", value);
            if (index === 0) cell.scope = "row";
            tr.append(cell);
          });
          body.append(tr);
        });
        table.append(body); tableWrap.append(table); section.append(tableWrap);
      }
      target.append(section);
    });
  }
  function appendQuizFeedback(fieldset, item) {
    const state = item.correct === null ? "missing" : item.correct ? "correct" : "incorrect";
    const note = make("p", `quiz-feedback ${state}`);
    const answer = item.selected_text ? ` Ваш ответ: ${item.selected_text}.` : " Ответ не выбран.";
    const why = !item.correct && item.selected_why ? ` Почему нет: ${item.selected_why}` : "";
    const expected = item.expected_text ? ` Правильный ответ: ${item.expected_text}.` : "";
    note.textContent = `${item.message || "Проверьте ответ."}${answer}${why}${expected} ${item.explanation || ""}`;
    fieldset.append(note);
  }
  function showQuizNotice(message, state = "failed") {
    const old = quizEl.querySelector(".quiz-outcome"); if (old) old.remove();
    const banner = make("div", `quiz-outcome ${state}`, message);
    banner.setAttribute("role", "status"); quizEl.prepend(banner);
  }

  // ------------------------------------------------------------------ editor (U15)
  function editorLanguage() {
    const name = (currentPath || codeMeta.relative_path || "").toLowerCase();
    if (name.endsWith(".py")) return "python";
    if (name.endsWith(".yaml") || name.endsWith(".yml")) return "yaml";
    return "";
  }
  function renderEditorLines() {
    const lines = editor.value.split(/\r?\n/), gutter = document.createDocumentFragment();
    const overlay = document.createDocumentFragment(), highlighted = new Set();
    // JS \b is ASCII-oriented; match Russian marker words directly.
    const marker = /(?:ИЗМЕНИТЬ|НАСТРОИТЬ|ЗАМЕНИТЬ|УКАЖИТЕ|TODO)/i;
    const isComment = (line) => /^(?:#|\/\/|\/\*|\*|<!--)/.test(line.trim());
    lines.forEach((line, index) => {
      if (!marker.test(line)) return;
      if (isComment(line) && line.indexOf(marker.exec(line)[0]) > line.search(/\S/)) {
        for (let next = index + 1; next < lines.length; next += 1) {
          if (!lines[next].trim() || isComment(lines[next])) continue;
          highlighted.add(next); break;
        }
      } else highlighted.add(index);
    });
    const language = lines.length <= 3000 ? editorLanguage() : "";
    lines.forEach((line, index) => {
      const number = make("span", "", String(index + 1));
      const source = make("span");
      if (line && language) window.LearnLesson.highlightInto(source, line, language);
      else source.textContent = line || "​";
      if (highlighted.has(index)) {
        number.className = "target-line"; number.title = "Строка, которую нужно изменить для задания";
        source.className = "target-line";
      }
      gutter.append(number); overlay.append(source);
    });
    lineNumbers.replaceChildren(gutter); $("editor-highlights").replaceChildren(overlay);
    syncEditorScroll();
  }
  function syncEditorScroll() {
    lineNumbers.scrollTop = editor.scrollTop;
    $("editor-highlights").scrollTop = editor.scrollTop; $("editor-highlights").scrollLeft = editor.scrollLeft;
  }
  function isDirty() { return Boolean(codeMeta.editable && editor.value !== editorBaseline); }
  function phaseLabel(unit, dirty = false) {
    if (dirty || unit.needs_recheck) return "Нужна повторная проверка";
    if (unit.mastered) return "Навык подтверждён";
    if (unit.phase === "transfer") return "Новый вариант";
    return unit.completed ? "Практика пройдена" : "Практика";
  }
  function updateDirty() {
    setSaveState(isDirty() ? "Есть изменения" : codeMeta.editable ? "Сохранено" : "Без редактора");
    if (currentUnit) $("phase-badge").textContent = phaseLabel(currentUnit, isDirty());
    updateActionAvailability();
  }
  function shortPath(full) {
    const parts = String(full || "").split(/[\\/]+/).filter(Boolean);
    return parts.length > 3 ? `…/${parts.slice(-3).join("/")}` : String(full || "");
  }
  function renderProjectPath(full) {
    const label = $("project-path"); label.textContent = shortPath(full); label.title = full || "";
    label.dataset.full = full || "";
  }
  async function loadCode(path = null) {
    const query = new URLSearchParams({ id: currentId, track: activeTrack }); if (path) query.set("path", path);
    const code = await api(`/api/code?${query}`); codeMeta = code; currentPath = code.relative_path || "";
    editor.value = code.content || ""; editorBaseline = editor.value; editor.readOnly = !code.editable;
    renderProjectPath(currentUnit.project_dir || code.path || "");
    const select = $("file-select"); select.replaceChildren();
    (code.files || []).filter((item) => item.editable).forEach((item) => {
      const option = make("option", "", item.path); option.value = item.path;
      option.selected = item.path === currentPath; select.append(option);
    });
    $("file-select").disabled = select.options.length < 2; renderEditorLines(); updateDirty(); updateActionAvailability();
  }

  // ------------------------------------------------------------------ unit view
  function runCommandText(unit) {
    const run = (unit.project && unit.project.run) || {};
    if (run.kind === "python" && run.target) return `python ${run.target}`;
    if (run.kind === "cli") return `smartrain ${(run.args || []).join(" ")}`.trim();
    return "";
  }
  function renderRunPreview(unit) {
    const target = $("run-preview"); target.replaceChildren();
    const command = runCommandText(unit);
    if (!command || unit.interaction === "quiz") { target.hidden = true; return; }
    target.hidden = false;
    target.append("«Запустить» выполнит ", make("code", "", command), " в папке урока. «Проверить задание» сохранит файлы и сверит результат с условием задания.");
  }
  function renderAssignment(unit) {
    const text = unit.phase === "transfer" ? (unit.transfer_prompt || unit.assignment) : unit.assignment;
    window.LearnLesson.renderMarkdown(assignmentEl, text || "", { glossary: unit.glossary || {} });
    for (const demo of unit.available_demos || []) {
      const card = make("section", "demo-card");
      card.append(make("strong", "", demo.title));
      card.append(make("p", "muted", demo.message));
      const button = make("button", "secondary", demo.title);
      button.type = "button"; button.dataset.demoAction = demo.id;
      button.dataset.ready = String(Boolean(demo.ready));
      button.disabled = !demo.ready || isJobBusy();
      button.addEventListener("click", () => startJob("demo", demo.id).catch(showError));
      card.append(button);
      assignmentEl.append(card);
    }
  }
  function renderAttempts(unit) {
    const box = $("attempts"); box.replaceChildren();
    const stateNames = { queued: "в очереди", running: "выполняется", passed: "успешно", failed: "не пройдено", error: "ошибка", timeout: "тайм-аут", cancelled: "остановлено", skipped: "пропущено" };
    const attempts = unit.attempts || [];
    if (!attempts.length) { box.append(make("p", "muted", "Попыток пока нет.")); return; }
    box.append(make("p", "", "Попытки этого урока:"));
    attempts.forEach((attempt, index) => {
      const when = attempt.created_at ? new Date(attempt.created_at * 1000).toLocaleString("ru-RU", { dateStyle: "short", timeStyle: "short" }) : "дата неизвестна";
      const success = attempt.latest_successful_check;
      const status = success
        ? success.current ? (success.phase === "transfer" ? "Навык подтверждён" : "Практика пройдена") : "Нужно повторно проверить"
        : attempt.latest_job ? `Последнее задание: ${stateNames[attempt.latest_job.state] || attempt.latest_job.state}` : "Проверок пока нет";
      const row = make("section", `attempt-entry${attempt.active ? " current" : ""}`);
      row.append(make("strong", "", `${attempt.number || index + 1}. ${when}${attempt.active ? " — текущая" : ""}`));
      row.append(make("p", "attempt-status", status));
      const actions = make("div", "attempt-actions");
      if (attempt.latest_job && attempt.latest_job.job_id) {
        const view = make("button", "secondary", "Посмотреть результат"); view.type = "button";
        view.dataset.attemptView = attempt.latest_job.job_id;
        view.addEventListener("click", () => showSavedJob(attempt.latest_job.job_id).catch(showError));
        actions.append(view);
      }
      if (!attempt.active) {
        const activate = make("button", "secondary", "Сделать текущей"); activate.type = "button";
        activate.dataset.attemptActivate = attempt.id;
        activate.addEventListener("click", () => activateAttempt(attempt.id).catch(showError));
        actions.append(activate);
      }
      if (actions.childElementCount) row.append(actions);
      box.append(row);
    });
  }
  async function showSavedJob(jobId) {
    if (isJobBusy() && jobId !== activeJob) {
      setFeedback("Сначала завершите текущее задание. Его журнал и контекст остаются на панели результатов.");
      return;
    }
    const job = await api(`/api/jobs/${encodeURIComponent(jobId)}`);
    activeJob = job.job_id; activeJobKind = job.kind; activeJobState = job.state; lastLogText = null;
    if (["queued", "running"].includes(job.state)) localStorage.setItem("smartrain-learn-active-job", job.job_id);
    else localStorage.removeItem("smartrain-learn-active-job");
    renderJob(job); showResultTab("output");
    if (["queued", "running"].includes(job.state)) pollJob(job.job_id);
    else if (!((job.result || {}).kind === "quiz")) await refreshResultFiles(job.job_id, job);
  }
  async function activateAttempt(attemptId) {
    if (!window.confirm("Сделать эту попытку текущей? Файлы текущей попытки сохранятся отдельно.")) return;
    await withActionLock(async () => {
      if (!await prepareAction()) return;
      await api("/api/attempts/activate", { method: "POST", body: JSON.stringify({
        id: currentId, track: activeTrack, attempt_id: attemptId,
      }) });
      await openUnit(currentId, activeTrack, { history: "none", focus: false });
      setFeedback(`Текущая попытка изменена: ${attemptId}.`);
    });
  }
  function unitHash(id) { return `#/unit/${encodeURIComponent(id)}`; }
  function unitFromHash() {
    const match = /^#\/unit\/([^/?#]+)/.exec(location.hash || "");
    return match ? decodeURIComponent(match[1]) : null;
  }
  function clearJobResult() {
    activeJob = null; activeJobKind = null; activeJobState = null; lastLogText = null;
    localStorage.removeItem("smartrain-learn-active-job");
    imageUrls.forEach((url) => URL.revokeObjectURL(url)); imageUrls = [];
    $("job-state").textContent = "Нет задания";
    $("job-display-context").textContent = ""; $("job-context").textContent = ""; $("job-meta").textContent = "";
    $("job-technical").open = false; $("job-technical").dataset.jobId = "";
    $("log").textContent = ""; $("job-diagnosis").replaceChildren(); $("job-diagnosis").hidden = true;
    $("file-list").replaceChildren(); $("image-list").replaceChildren();
    $("file-preview").replaceChildren(); $("metric-summary").replaceChildren();
    $("metric-preview").textContent = "Результаты появятся после запуска или проверки.";
    $("job-progress").hidden = true; $("stdin-form").hidden = true;
    setJobSummary("Результаты появятся после запуска или проверки.");
  }
  async function restoreUnitLatestJob(unit) {
    if (["queued", "running"].includes(activeJobState)) return;
    if (!unit.latest_job) { clearJobResult(); return; }
    await showSavedJob(unit.latest_job.job_id);
  }

  async function openUnit(id, track = activeTrack, { focusTask = false, history = "push", focus = true } = {}) {
    const sequence = ++loadSequence;
    currentId = id; currentPath = ""; currentConflict = null; $("conflict-panel").hidden = true;
    await api("/api/workspace", { method: "POST", body: JSON.stringify({ id, track }) });
    const unit = await api(`/api/unit?id=${encodeURIComponent(id)}&track=${encodeURIComponent(track)}`);
    if (sequence !== loadSequence) return;
    currentUnit = unit;
    if (history === "push" && unitFromHash() !== id) window.history.pushState({ unit: id }, "", unitHash(id));
    else if (history === "replace") window.history.replaceState({ unit: id }, "", unitHash(id));
    document.title = `${unit.title} — ${BASE_TITLE}`;
    titleEl.textContent = unit.title; introEl.textContent = unit.intro || unit.objective || "";
    $("unit-meta").textContent = [categoryNames[unit.category] || unit.category, unit.duration_minutes ? `≈ ${unit.duration_minutes} мин.` : ""].filter(Boolean).join(" · ");
    $("phase-badge").textContent = phaseLabel(unit);
    $("task-title").textContent = unit.interaction === "quiz" ? "Проверьте понимание" : unit.phase === "transfer" ? "Новый вариант" : "Практическое задание";
    const rendered = window.LearnLesson.renderMarkdown(mdEl, unit.markdown, { glossary: unit.glossary || {} });
    window.LearnLesson.renderToc($("lesson-toc"), rendered.toc);
    renderSelfCheck(unit);
    renderAssignment(unit);
    renderHints(unit); renderQuiz(unit); renderRunPreview(unit); renderAttempts(unit);
    const quiz = unit.interaction === "quiz";
    document.querySelector(".results-card").classList.toggle("quiz-result-mode", quiz);
    $("workbench").hidden = quiz;
    $("quiz-actions").hidden = !quiz;
    $("btn-run").hidden = quiz || unit.project.run.kind === "none";
    $("btn-check").textContent = "Проверить задание";
    $("btn-hint").hidden = quiz && !unit.hints_total;
    $("first-step").textContent = unit.first_step || "";
    $("result-location").textContent = unit.result_location || "";
    $("more-actions").open = false;
    if (quiz) { editor.value = ""; editorBaseline = ""; codeMeta = { editable: false, sha256: "", path: "" }; }
    else await loadCode();
    setFeedback(unit.phase === "transfer" ? "Практика пройдена. Подтвердите навык на новом варианте." : "Начните с текущего задания.");
    await refreshCatalog();
    await restoreUnitLatestJob(unit);
    setExternalStatus("");
    if (!$("welcome").hidden) { updateActionAvailability(); return; }
    if (focusTask) {
      $("btn-check-quiz").focus({ preventScroll: true });
    } else if (focus) {
      titleEl.setAttribute("tabindex", "-1"); titleEl.focus({ preventScroll: true });
      document.querySelector("#lesson").scrollIntoView({ block: "start", behavior: "smooth" });
    }
    updateActionAvailability();
  }

  async function saveCode({ allowConflict = false } = {}) {
    if (!currentId || !codeMeta.editable || !isDirty()) return true;
    setSaveState("Сохранение…");
    try {
      const saved = await api("/api/code/save", { method: "POST", body: JSON.stringify({
        id: currentId, track: activeTrack, path: currentPath, content: editor.value, expected_sha256: codeMeta.sha256,
      }) });
      codeMeta = Object.assign({}, codeMeta, saved); editorBaseline = editor.value;
      $("conflict-panel").hidden = true; currentConflict = null; updateDirty();
      try {
        currentUnit = await api(`/api/unit?id=${encodeURIComponent(currentId)}&track=${encodeURIComponent(activeTrack)}`);
        $("phase-badge").textContent = phaseLabel(currentUnit);
        renderAttempts(currentUnit);
        await refreshCatalog();
      } catch (_) { /* The save is committed; status refresh can happen on the next action. */ }
      return true;
    } catch (error) {
      if (error.status === 409) {
        currentConflict = error.data; $("conflict-panel").hidden = false;
        $("conflict-message").textContent = `На диске сохранена другая версия файла «${error.data.path}». Черновик в редакторе оставлен без изменений.`;
        setSaveState("Конфликт сохранения");
        updateActionAvailability();
        if (allowConflict) return false;
      }
      throw error;
    }
  }
  async function refreshCleanFile() {
    if (!codeMeta.editable || isDirty()) return;
    const latest = await api(`/api/code?id=${encodeURIComponent(currentId)}&track=${encodeURIComponent(activeTrack)}&path=${encodeURIComponent(currentPath)}`);
    if (latest.sha256 !== codeMeta.sha256) {
      codeMeta = latest; editor.value = latest.content; editorBaseline = latest.content; renderEditorLines(); updateDirty();
      setFeedback("Файл изменился извне. Перед действием загружена актуальная версия.");
    }
  }
  async function prepareAction() {
    if (!await saveCode({ allowConflict: true })) return false;
    await refreshCleanFile();
    return true;
  }
  async function navigateToUnit(id, options = {}) {
    if (!$("welcome").hidden) hideWelcome();
    if (id === currentId) {
      if (options.history !== "none" && unitFromHash() !== id) window.history.pushState({ unit: id }, "", unitHash(id));
      titleEl.setAttribute("tabindex", "-1"); titleEl.focus({ preventScroll: true });
      return;
    }
    if (!await prepareAction()) return;
    await openUnit(id, activeTrack, options);
  }
  async function switchTrack(nextTrack) {
    if (nextTrack === activeTrack || isJobBusy()) return;
    const previousTrack = activeTrack;
    try {
      if (!await prepareAction()) { selectTrack(previousTrack); return; }
      const progress = await api("/api/track", { method: "POST", body: JSON.stringify({ track: nextTrack }) });
      activeTrack = nextTrack; selectTrack(activeTrack);
      const catalog = await refreshCatalog(), available = new Set(catalog.units.map((unit) => unit.id));
      const savedCurrent = (routeProgress(progress, nextTrack) || {}).current_unit;
      const target = currentId && available.has(currentId) ? currentId : savedCurrent && available.has(savedCurrent) ? savedCurrent : (catalog.units[0] && catalog.units[0].id);
      if (target) await openUnit(target, nextTrack);
    } catch (error) {
      activeTrack = previousTrack; selectTrack(previousTrack); showError(error);
    }
  }
  function quizAnswers() {
    const answers = {};
    quizEl.querySelectorAll("fieldset.quiz-question").forEach((fieldset) => {
      const selected = fieldset.querySelector("input:checked");
      if (selected) answers[selected.name] = selected.value;
    });
    return answers;
  }

  // ------------------------------------------------------------------ jobs
  async function startJob(kind, demoId = null) {
    if (!currentId) return;
    if (kind === "check" && currentUnit && currentUnit.interaction === "quiz") {
      const questions = Array.from(quizEl.querySelectorAll("fieldset.quiz-question"));
      const missing = questions.filter((fieldset) => !fieldset.querySelector("input:checked"));
      if (missing.length) {
        questions.forEach((fieldset) => fieldset.classList.toggle("is-missing", missing.includes(fieldset)));
        showQuizNotice(`Ответьте на все вопросы. Осталось: ${missing.length}.`, "incomplete");
        missing[0].querySelector("input")?.focus({ preventScroll: true });
        return;
      }
      questions.forEach((fieldset) => fieldset.classList.remove("is-missing"));
    }
    await withActionLock(async () => {
      if (!await prepareAction()) return;
      setFeedback(kind === "check" ? "Проверка запущена…" : kind === "demo" ? "Загружаем готовый checkpoint и читаем сведения…" : "Программа запускается…");
      const body = { kind, id: currentId, track: activeTrack };
      if (kind === "check") { body.task_id = currentUnit.task_id; if (currentUnit.interaction === "quiz") body.answers = quizAnswers(); }
      if (kind === "demo") body.demo_id = demoId;
      const job = await api("/api/jobs", { method: "POST", body: JSON.stringify(body) });
      activeJob = job.job_id; activeJobKind = job.kind; activeJobState = job.state; lastLogText = null;
      localStorage.setItem("smartrain-learn-active-job", activeJob);
      $("job-diagnosis").hidden = true; $("metric-summary").replaceChildren();
      renderJob(job);
      if (kind === "demo" || currentUnit.interaction !== "quiz") {
        showResultTab("output");
        $("results-card").scrollIntoView({ block: "start", behavior: "smooth" });
      }
      pollJob(activeJob);
    });
  }

  // Ultralytics prints "  2/5   0G  1.23 ...  45%|████  | 9/20 [00:03<00:04, ...]" for every batch (U17).
  function parseProgress(log) {
    const lines = cleanLogLines(log).slice(-80);
    let epoch = null, percent = null, eta = null, download = null;
    for (let index = lines.length - 1; index >= 0; index -= 1) {
      const line = lines[index];
      if (!epoch) { const match = /^\s*(\d+)\/(\d+)\s+(?:\d+(?:\.\d+)?[GM]|0G?)\s/.exec(line); if (match) epoch = { current: Number(match[1]), total: Number(match[2]) }; }
      if (percent === null) {
        // tqdm style "45%|███  |" and the newer Ultralytics style "45% ━━━━╸────".
        const match = /(\d{1,3})%\s*(?:\||[━╸╺─]+)/.exec(line);
        if (match) {
          percent = Number(match[1]);
          const time = /<(\d+:\d+(?::\d+)?|\d+(?:\.\d+)?s)/.exec(line); eta = time ? time[1] : null;
          if (!epoch && /Downloading\s/.test(line)) download = true;
        }
      }
      if (epoch && percent !== null) break;
    }
    return { epoch, percent, eta, download };
  }
  function renderProgress(job) {
    const box = $("job-progress"), bar = box.querySelector(".job-progress-bar");
    const running = ["queued", "running"].includes(job.state);
    box.hidden = !running || (currentUnit && currentUnit.interaction === "quiz");
    if (box.hidden) return;
    const { epoch, percent, eta, download } = parseProgress(job.log || "");
    const started = Number(job.started_at || job.created_at || 0);
    const elapsed = started ? Math.max(0, Math.round(Date.now() / 1000 - started)) : 0;
    const elapsedText = elapsed >= 60 ? `${Math.floor(elapsed / 60)} мин ${elapsed % 60} с` : `${elapsed} с`;
    let share = null, text;
    if (job.state === "queued") text = "Задание в очереди…";
    else if (epoch) {
      share = ((epoch.current - 1) + (percent === null ? 0 : percent / 100)) / Math.max(1, epoch.total);
      text = `Обучение: эпоха ${epoch.current} из ${epoch.total}${percent === null ? "" : ` · ${percent}% эпохи`}${eta ? ` · до конца эпохи ≈ ${eta}` : ""} · прошло ${elapsedText}`;
    } else if (download && percent !== null) {
      share = percent / 100; text = `Загрузка стартовых весов: ${percent}%${eta ? ` · осталось ≈ ${eta}` : ""}. Это происходит один раз.`;
    } else if (percent !== null) {
      share = percent / 100; text = `Выполнено ${percent}%${eta ? ` · осталось ≈ ${eta}` : ""} · прошло ${elapsedText}`;
    } else text = `${job.kind === "check" ? "Проверка" : job.kind === "demo" ? "Демонстрация" : "Программа"} выполняется · прошло ${elapsedText}`;
    bar.classList.toggle("indeterminate", share === null);
    $("job-progress-fill").style.width = share === null ? "" : `${Math.min(100, Math.round(share * 100))}%`;
    $("job-progress-text").textContent = text;
  }

  // Log handling (U21): keep the last carriage-return segment of each line, highlight markers and errors.
  function cleanLogLines(log) {
    return String(log || "").replace(/\x1b\[[0-9;?]*[A-Za-z]/g, "").split("\n").map((line) => { const parts = line.split("\r").filter((part) => part.length); return parts.length ? parts[parts.length - 1] : ""; });
  }
  const MARKER_RE = /\b[A-Z][A-Z0-9_]*_OK\b|^(?:[A-Z][A-Z0-9_]*)=\S/;
  const ERROR_RE = /Traceback \(most recent call last\)|^\S*(?:Error|Exception)\b|\bERROR\b|❌/;
  const WARN_RE = /\bWARNING\b|⚠/;
  const IMPORTANT_RE = /\b[A-Z][A-Z0-9_]*_OK\b|^(?:[A-Z][A-Z0-9_]*)=\S|Traceback|Error|ERROR|WARNING|⚠|Results saved|saved to|all\s+\d+\s+[\d.]+|^\+ /;
  function renderLog(text, isQuiz) {
    if (isQuiz) { logEl.textContent = ""; $("log-summary").hidden = true; return; }
    if (text === lastLogText && !$("log-important").dataset.changed) return;
    lastLogText = text; delete $("log-important").dataset.changed;
    const atBottom = logEl.scrollHeight - logEl.scrollTop - logEl.clientHeight < 30;
    const lines = cleanLogLines(text);
    const importantOnly = $("log-important").checked;
    const fragment = document.createDocumentFragment();
    if (lines.length > 6000) fragment.append(lines.join("\n"));
    else lines.forEach((line, index) => {
      if (importantOnly && !IMPORTANT_RE.test(line)) return;
      const cls = ERROR_RE.test(line) ? "ln-err" : WARN_RE.test(line) ? "ln-warn" : MARKER_RE.test(line) ? "ln-ok" : "";
      if (cls) fragment.append(make("span", cls, line)); else fragment.append(line);
      if (index < lines.length - 1) fragment.append("\n");
    });
    logEl.replaceChildren(fragment);
    if (atBottom) logEl.scrollTop = logEl.scrollHeight;
    renderLogSummary(lines);
  }
  function renderLogSummary(lines) {
    const box = $("log-summary"); box.replaceChildren();
    const markers = new Set(), values = [];
    let errors = 0, warnings = 0, saved = "";
    lines.forEach((line) => {
      (line.match(/\b[A-Z][A-Z0-9_]*_OK\b/g) || []).forEach((item) => markers.add(item));
      const value = /^([A-Z][A-Z0-9_]*=.*)$/.exec(line.trim()); if (value && values.length < 6) values.push(value[1]);
      if (ERROR_RE.test(line)) errors += 1;
      if (WARN_RE.test(line)) warnings += 1;
      const where = /Results saved to (.+)$/.exec(line); if (where) saved = where[1].replace(/\x1b\[[0-9;]*m/g, "").trim();
    });
    markers.forEach((item) => box.append(make("span", "chip ok", `✓ ${item}`)));
    values.forEach((item) => box.append(make("span", "chip", item.length > 80 ? `${item.slice(0, 77)}…` : item)));
    if (saved) box.append(make("span", "chip", `Результаты: ${saved}`));
    if (errors) box.append(make("span", "chip bad", `Строк с ошибками: ${errors}`));
    if (warnings) box.append(make("span", "chip warn", `Предупреждений: ${warnings}`));
    box.hidden = !box.childNodes.length;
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
  function renderDiagnosis(job) {
    const box = $("job-diagnosis"); box.replaceChildren();
    box.className = "job-diagnosis";
    const failed = ["failed", "error", "timeout"].includes(job.state);
    if (!failed || (currentUnit && currentUnit.interaction === "quiz")) { box.hidden = true; return; }
    const text = `${job.log || ""}\n${job.detail || ""}\n${(job.result && (job.result.message || job.result.detail)) || ""}`;
    let found = null;
    if (job.state === "timeout") found = { title: "Задание не уложилось в отведённое время", advice: "Уменьшите число эпох или imgsz до значений из урока. Если обучение идёт на CPU, это ожидаемо медленнее, чем на видеокарте.", excerpt: "" };
    else {
      // The last exception line names the real cause; earlier traceback frames only show where it surfaced.
      const finals = cleanLogLines(text).filter((line) => /^[\w.]+(?:Error|Exception)\b/.test(line.trim()));
      const finalError = finals.length ? finals[finals.length - 1].trim() : "";
      for (const source of [finalError, text]) {
        if (!source) continue;
        for (const item of DIAGNOSES) {
          const match = item.re.exec(source);
          if (match) { found = { title: typeof item.title === "function" ? item.title(match) : item.title, advice: item.advice, excerpt: (source === finalError ? finalError : match[0].trim()).slice(0, 240) }; break; }
        }
        if (found) break;
      }
      if (!found && finalError) found = { title: "Программа завершилась с ошибкой", advice: "Прочитайте последнюю строку журнала: в ней тип ошибки и её причина. Строки выше показывают, в каком месте кода она возникла.", excerpt: finalError.slice(0, 240) };
    }
    if (!found) { box.hidden = true; return; }
    box.append(make("h4", "", `Что пошло не так: ${found.title}`));
    if (found.excerpt) { const p = make("p"); p.append("Строка журнала: ", make("code", "", found.excerpt)); box.append(p); }
    box.append(make("p", "advice", `Что сделать: ${found.advice}`));
    if (mdEl.querySelector("h2") && Array.from(mdEl.querySelectorAll("h2")).some((node) => node.textContent.startsWith("Типичные ошибки"))) {
      const link = make("button", "link-button", "Открыть «Типичные ошибки» урока"); link.type = "button";
      link.addEventListener("click", () => scrollToLessonHeading("Типичные ошибки"));
      box.append(link);
    }
    box.hidden = false;
  }

  function renderJob(job) {
    const previousState = activeJobState;
    if ($("job-technical").dataset.jobId !== job.job_id) $("job-technical").open = false;
    $("job-technical").dataset.jobId = job.job_id || "";
    activeJobKind = job.kind; activeJobState = job.state;
    const stateNames = { queued: "В очереди", running: "Выполняется", passed: "Успешно", failed: "Не пройдено", error: "Ошибка", timeout: "Превышено время", cancelled: "Остановлено", skipped: "Пропущено" };
    const stateLabel = job.state === "passed"
      ? (job.result && job.result.stale ? "Результат устарел" : job.kind === "run" ? "Запуск завершён" : job.kind === "demo" ? "Демонстрация завершена" : "Проверка пройдена")
      : stateNames[job.state] || job.state;
    const phaseSuffix = job.phase === "transfer" ? " · новый вариант" : job.phase === "practice" ? " · практика" : "";
    $("job-state").textContent = `${stateLabel}${phaseSuffix}`;
    const unitTitle = catalogUnits.find((unit) => unit.id === job.unit_id)?.title || job.unit_id || "Урок";
    const attempts = lastProgress && lastProgress.attempts && lastProgress.attempts[`${job.track}:${job.unit_id}`] || [];
    const attemptIndex = attempts.findIndex((attempt) => attempt.id === job.attempt_id);
    const attemptMatch = /:attempt-(\d+)$/.exec(job.attempt_id || "");
    const attemptNumber = attemptIndex >= 0 ? attemptIndex + 1 : attemptMatch ? Number(attemptMatch[1]) : null;
    const created = Number(job.created_at || 0);
    const createdLabel = created ? new Date(created * 1000).toLocaleString("ru-RU", { dateStyle: "medium", timeStyle: "short" }) : "время неизвестно";
    $("job-display-context").textContent = `Урок «${unitTitle}» · ${attemptNumber ? `попытка ${attemptNumber}` : "попытка не определена"} · ${createdLabel}`;
    $("job-context").textContent = [job.unit_id, job.track, job.attempt_id, job.job_id].filter(Boolean).join(" · ");
    const started = Number(job.started_at || job.created_at || 0), finished = Number(job.finished_at || Date.now() / 1000);
    const seconds = started ? Math.max(0, Math.round(finished - started)) : null;
    const exitCode = job.exit_code ?? (job.result && job.result.exit_code);
    const device = (job.result && job.result.device) || job.device || "не задано";
    const actionLabel = job.kind === "check" ? `Проверка: ${(job.command || []).join(" ") || "—"}`
      : job.kind === "demo" ? `Демонстрация: ${job.demo_id || "—"}`
        : `Команда: ${(job.command || []).join(" ") || "—"}`;
    $("job-meta").textContent = [
      actionLabel,
      `Устройство: ${device}`,
      seconds === null ? "Время: —" : `Время: ${seconds} с`,
      exitCode === null || exitCode === undefined ? "Код завершения: —" : `Код завершения: ${exitCode}`,
      job.log_truncated ? "Журнал сокращён" : "",
    ].filter(Boolean).join(" · ");
    const result = job.result || {};
    const isQuiz = Boolean(job.kind === "check" && result.kind === "quiz"
      && job.unit_id === currentId && job.track === activeTrack);
    document.querySelector(".results-card").classList.toggle("quiz-result-mode", isQuiz);
    renderLog(job.log || (job.detail || "Ожидание вывода…"), isQuiz);
    renderProgress(job);
    $("stdin-form").hidden = !(job.kind === "run" && job.state === "running");
    const activeAttemptId = currentUnit && (currentUnit.attempts || []).find((item) => item.active)?.id;
    const sameAttempt = job.unit_id === currentId && job.track === activeTrack && job.attempt_id === activeAttemptId;
    let summary = ""; let summaryState = "neutral";
    if (["queued", "running"].includes(job.state)) {
      summaryState = "running";
      summary = job.kind === "check" ? "Проверяем задание. Дождитесь результата ниже." : job.kind === "demo" ? "Читаем сведения о готовом checkpoint. Демонстрация не меняет прогресс урока." : "Программа запущена. Успешный запуск сам по себе ещё не подтверждает урок.";
    } else if (job.state === "passed" && result.stale) {
      summaryState = "failed"; summary = "Проверка завершилась для старой версии файлов. Сохраните изменения и проверьте задание повторно.";
    } else if (job.state === "passed" && job.kind === "run") {
      summaryState = "neutral"; summary = "Программа завершилась без ошибки. Чтобы подтвердить урок, нажмите «Проверить задание».";
    } else if (job.state === "passed" && job.kind === "demo") {
      summaryState = "passed"; summary = "Сведения о готовой модели показаны ниже и сохранены во вкладке «Файлы». Демонстрация не обучает модель и не меняет прогресс урока.";
    } else if (job.state === "passed" && job.kind === "check") {
      summaryState = "passed";
      if (result.kind === "quiz") {
        summary = sameAttempt
          ? `Квиз по уроку «${job.unit_id || ""}» пройден. Ответы и пояснения сохранены в карточке вопросов.`
          : `Квиз по уроку «${job.unit_id || ""}» пройден в другой попытке. Исторический результат сохранён.`;
      } else if (job.phase === "practice" && sameAttempt && currentUnit && currentUnit.has_transfer) {
        summary = "Практика пройдена. После проверки новое условие появится в карточке задания. Навык подтвердится после него.";
      } else if (sameAttempt && (job.phase === "transfer" || currentUnit && !currentUnit.has_transfer)) {
        summary = "Задание пройдено. Навык подтверждён.";
      } else {
        summary = `Проверка урока «${job.unit_id || ""}» пройдена. Результат сохранён для указанного урока и попытки.`;
      }
    } else if (job.state === "skipped") {
      summary = "Проверка пропущена и не засчитывается. Посмотрите причину в журнале.";
    } else if (job.state === "cancelled") {
      summaryState = "failed"; summary = "Задание остановлено. Прогресс не изменён.";
    } else {
      summaryState = "failed";
      summary = job.detail || result.message || result.detail || (job.state === "failed" ? "Условие задания не выполнено. Подробности и диагностика — в журнале ниже." : `Задание завершилось со статусом «${stateNames[job.state] || job.state}». Подробности — в журнале.`);
    }
    setJobSummary(summary, summaryState);
    renderDiagnosis(job);
    if (result.kind === "demo" && result.report) renderDemoReport(result.report);
    if (isQuiz) {
      if (["queued", "running"].includes(job.state) && !quizEl.querySelector(".quiz-outcome.running")) {
        showQuizNotice(`Проверяем ответы на ${currentUnit && currentUnit.quiz_questions ? currentUnit.quiz_questions.length : "все"} вопросов…`, "running");
      } else if (job.result && Array.isArray(job.result.diagnostics)) {
        renderDiagnostics(job.result.diagnostics);
        renderQuizOutcome(job.result);
      }
    }
    if (["queued", "running"].includes(previousState) && !["queued", "running"].includes(job.state)) notifyFinished(job, stateLabel);
    updateActionAvailability();
  }
  function renderDemoReport(report) {
    const box = $("job-diagnosis"); box.replaceChildren(); box.hidden = false;
    box.className = "job-diagnosis demo-report";
    box.append(make("h4", "", "Сведения о готовом checkpoint"));
    const table = make("table", "demo-report-table"), body = make("tbody");
    const sample = (report.class_names_sample || []).join(", ");
    const rows = [
      ["Модель", report.source_checkpoint || report.model],
      ["Задача", report.task],
      ["Классов", report.class_count],
      ["Примеры имён", sample],
      ["Есть класс helmet", report.helmet_in_classes ? "да" : "нет"],
      ["Слоёв", Number(report.layers || 0).toLocaleString("ru-RU")],
      ["Параметров", Number(report.parameters || 0).toLocaleString("ru-RU")],
      ["Источник", `${report.source?.version || "—"} · ${report.source?.license || "—"}`],
    ];
    rows.forEach(([label, value]) => {
      const tr = make("tr"), th = make("th", "", String(label)), td = make("td", "", String(value ?? "—"));
      tr.append(th, td); body.append(tr);
    });
    table.append(body); box.append(table);
  }
  function notifyFinished(job, label) {
    if (!document.hidden) return;
    document.title = `${job.state === "passed" ? "✓" : "✗"} ${label} — ${BASE_TITLE}`;
  }

  async function refreshCurrentUnitAfterCheck() {
    const previousPhase = currentUnit && currentUnit.phase;
    const unit = await api(`/api/unit?id=${encodeURIComponent(currentId)}&track=${encodeURIComponent(activeTrack)}`);
    currentUnit = unit;
    $("phase-badge").textContent = phaseLabel(unit, isDirty());
    $("task-title").textContent = unit.phase === "transfer" ? "Новый вариант" : "Практическое задание";
    renderAssignment(unit);
    renderHints(unit); renderAttempts(unit);
    return previousPhase !== unit.phase;
  }
  function renderDiagnostics(items) {
    items.forEach((item) => {
      if (item.question_id) {
        const question = quizEl.querySelector(`input[name="${CSS.escape(item.question_id)}"]`)?.closest("fieldset");
        if (question && !question.querySelector(".quiz-feedback")) appendQuizFeedback(question, item);
      }
    });
  }
  function renderQuizOutcome(result) {
    const old = quizEl.querySelector(".quiz-outcome"); if (old) old.remove();
    const passed = result.ok && !result.stale;
    const activeAttemptId = currentUnit && (currentUnit.attempts || []).find((item) => item.active)?.id;
    const sameAttempt = result.attempt_id === activeAttemptId;
    const banner = make("div", `quiz-outcome ${passed ? "passed" : "failed"}`);
    banner.setAttribute("role", "status");
    const answerCount = (result.diagnostics || []).length;
    banner.textContent = passed
      ? !sameAttempt
        ? "Квиз пройден в предыдущей попытке. Результат не засчитывает текущую попытку."
        : (result.phase === "practice" && currentUnit && currentUnit.has_transfer
        ? "Практика пройдена. Переходим к новому варианту задания."
        : `Навык подтверждён. Ответы на ${answerCount} вопросов и пояснения сохранены.`)
      : (result.stale ? "Проверка устарела. Отправьте ответы ещё раз." : "Проверка не пройдена. Исправьте ответы по пояснениям ниже.");
    quizEl.prepend(banner);
  }

  function pollJob(jobId) {
    if (pollTimer) clearTimeout(pollTimer);
    async function poll() {
      try {
        const job = await api(`/api/jobs/${encodeURIComponent(jobId)}`); renderJob(job);
        if (["queued", "running"].includes(job.state)) { pollTimer = setTimeout(poll, 400); return; }
        pollTimer = null; localStorage.removeItem("smartrain-learn-active-job");
        const result = job.result || {};
        const isQuiz = job.kind === "check" && result.kind === "quiz"
          && job.unit_id === currentId && job.track === activeTrack;
        if (!isQuiz) setFeedback(job.state === "passed" ? (job.kind === "run" ? "Программа завершилась без ошибки." : (result.success || result.detail || "Задание пройдено")) : (job.detail || result.detail || `Итог: ${job.state}`), !["passed", "skipped"].includes(job.state));
        let phaseChanged = false;
        if (job.kind === "check") {
          await refreshCatalog();
          if (job.unit_id === currentId && job.track === activeTrack && isQuiz) {
            if (job.state === "passed" && job.phase === "practice" && currentUnit.has_transfer) {
              await openUnit(currentId, activeTrack, { focusTask: true, history: "none" });
            } else if (job.state === "passed") {
              currentUnit = await api(`/api/unit?id=${encodeURIComponent(currentId)}&track=${encodeURIComponent(activeTrack)}`);
              $("phase-badge").textContent = phaseLabel(currentUnit);
            }
          } else if (job.state === "passed" && job.unit_id === currentId && job.track === activeTrack) {
            phaseChanged = await refreshCurrentUnitAfterCheck();
          }
        }
        if (phaseChanged) {
          setJobSummary("Практика пройдена. Новый вариант готов в карточке задания; после его проверки навык будет подтверждён.", "passed");
          const jump = make("button", "secondary", "Показать новое задание"); jump.type = "button";
          jump.addEventListener("click", () => document.querySelector(".task-card").scrollIntoView({ block: "start", behavior: "smooth" }));
          $("job-summary").append(" Новое условие обновлено выше. ", jump);
        }
        if (job.kind === "check" && job.state === "passed" && job.unit_id === currentId && !isQuiz) {
          const next = nextUnitAfterCurrent();
          if (next && !next.done) $("job-summary").append(" ", nextUnitButton(next));
        }
        if (!isQuiz) await refreshResultFiles(jobId, job);
      } catch (error) {
        $("job-state").textContent = "Переподключение";
        const message = `Сервис недоступен: ${error.message}. Если сервис перезапускался, обновите вкладку.`;
        if (currentUnit && currentUnit.interaction === "quiz") showQuizNotice(message);
        else { setFeedback(message, true); setJobSummary(message, "failed"); }
        if (!service.restarted) pollTimer = setTimeout(poll, 1500);
      }
    }
    poll();
  }

  // ------------------------------------------------------------------ results, metrics (U18, U19)
  async function refreshResultFiles(jobId, job = null) {
    try {
      const data = await api(`/api/results/${encodeURIComponent(jobId)}/files`);
      renderArtifactList(data.files || [], jobId);
      await renderMetricSummary(data.files || [], jobId, job);
    } catch (_) {
      $("file-list").replaceChildren(); $("image-list").replaceChildren(); $("metric-preview").textContent = "Для этого задания пока нет файловых результатов.";
    }
  }
  function showResultTab(name, { focus = false } = {}) {
    document.querySelectorAll("[data-result-tab]").forEach((button) => {
      const active = button.dataset.resultTab === name;
      button.classList.toggle("active", active); button.setAttribute("aria-selected", String(active));
      button.tabIndex = active ? 0 : -1; if (active && focus) button.focus();
    });
    document.querySelectorAll(".result-pane").forEach((pane) => { pane.hidden = pane.id !== `result-${name}`; });
  }
  function renderArtifactList(files, jobId) {
    const list = $("file-list"), images = $("image-list"); list.replaceChildren(); images.replaceChildren(); $("file-preview").replaceChildren();
    imageUrls.forEach((url) => URL.revokeObjectURL(url)); imageUrls = [];
    const metrics = files.filter((item) => item.kind === "table" || /\.(json|ya?ml)$/i.test(item.path));
    files.forEach((file) => {
      const li = make("li"); li.append(make("span", "", `${file.path} · ${formatSize(file.size)}`));
      const button = make("button", "secondary", file.kind === "model" ? "Сведения" : "Открыть"); button.type = "button";
      button.addEventListener("click", () => {
        const tab = file.kind === "image" ? "images" : metrics.includes(file) ? "metrics" : "files";
        showResultTab(tab); viewResultFile(jobId, file.path, file.kind).catch(showError);
      }); li.append(button); list.append(li);
    });
    if (!files.length) list.append(make("li", "", "Файлы появятся после запуска или проверки."));
    $("metric-preview").textContent = metrics.length ? "Выберите таблицу или файл метрик во вкладке «Файлы»." : "Метрики появятся после запуска соответствующего урока.";
  }
  function formatSize(size) { return size < 1024 ? `${size} Б` : size < 1024 * 1024 ? `${(size / 1024).toFixed(1)} КиБ` : `${(size / 1024 / 1024).toFixed(1)} МиБ`; }
  async function fetchResultText(jobId, relative) {
    const response = await fetch(`/api/results/${encodeURIComponent(jobId)}/file?path=${encodeURIComponent(relative)}`, { headers: { "X-ST-Token": token } });
    if (!response.ok) return null;
    const data = await response.json().catch(() => ({}));
    return data.text === undefined ? null : data.text;
  }
  async function viewResultFile(jobId, relative, kind) {
    const response = await fetch(`/api/results/${encodeURIComponent(jobId)}/file?path=${encodeURIComponent(relative)}`, { headers: { "X-ST-Token": token } });
    const type = response.headers.get("Content-Type") || "";
    if (!response.ok) { const error = await response.json().catch(() => ({})); throw new Error(error.error || "Не удалось прочитать файл"); }
    if (type.startsWith("image/")) {
      const blob = await response.blob(), url = URL.createObjectURL(blob); imageUrls.push(url);
      const figure = make("figure"), img = make("img");
      img.src = url; img.alt = relative; figure.append(img, make("figcaption", "", relative)); $("image-list").append(figure); return;
    }
    const data = await response.json();
    if (data.text !== undefined) {
      if (kind === "table" || relative.toLowerCase().endsWith(".csv")) renderCsv($("metric-preview"), data.text, data.truncated);
      else {
        const pre = make("pre", "log", data.text + (data.truncated ? "\n…файл сокращён до 512 КиБ" : ""));
        const target = /\.(json|ya?ml)$/i.test(relative) ? $("metric-preview") : $("file-preview"); target.replaceChildren(pre);
      }
    } else {
      const p = make("p", "", `${relative}: ${data.message || "предпросмотр недоступен"} (${formatSize(data.size || 0)})`);
      const target = kind === "model" ? $("metric-preview") : $("file-preview"); target.replaceChildren(p);
    }
  }
  function parseCsvLine(line) {
    const cells = []; let cell = "", quoted = false;
    for (let i = 0; i < line.length; i += 1) { const ch = line[i]; if (ch === '"' && line[i + 1] === '"' && quoted) { cell += '"'; i += 1; } else if (ch === '"') quoted = !quoted; else if (ch === "," && !quoted) { cells.push(cell); cell = ""; } else cell += ch; }
    cells.push(cell); return cells;
  }
  function parseCsv(text) {
    const rows = String(text || "").split(/\r?\n/).filter((line) => line.trim()).map(parseCsvLine);
    if (rows.length < 2) return null;
    const header = rows[0].map((cell) => cell.trim());
    return { header, rows: rows.slice(1).map((row) => Object.fromEntries(header.map((name, index) => [name, Number(row[index])]))) };
  }
  function renderCsv(target, source, truncated) {
    const rows = source.split(/\r?\n/).filter(Boolean).map(parseCsvLine); target.replaceChildren();
    const table = make("table", "metric-table");
    rows.forEach((row, rowIndex) => { const tr = make("tr"); row.forEach((value) => tr.append(make(rowIndex === 0 ? "th" : "td", "", value))); table.append(tr); });
    target.append(table); if (truncated) target.append(make("p", "muted", "Показаны первые 200 строк."));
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
    if (high - low < 1e-9) { low -= 0.5 * (Math.abs(low) || 1); high += 0.5 * (Math.abs(high) || 1); }
    const minX = Math.min(...xs), maxX = Math.max(...xs);
    const sx = (x) => left + (maxX === minX ? (width - left - right) / 2 : (x - minX) / (maxX - minX) * (width - left - right));
    const sy = (y) => top + (1 - (y - low) / (high - low)) * (height - top - bottom);
    for (let i = 0; i <= 3; i += 1) {
      const value = low + (high - low) * i / 3, y = sy(value);
      svg.append(svgNode("line", { x1: left, x2: width - right, y1: y, y2: y, class: "grid" }));
      svg.append(svgNode("text", { x: left - 4, y: y + 3, "text-anchor": "end" }, value.toFixed(value >= 10 ? 0 : 2)));
    }
    svg.append(svgNode("text", { x: (width + left) / 2, y: height - 6, "text-anchor": "middle" }, maxX === minX ? `эпоха ${minX}` : `эпохи ${minX}–${maxX}`));
    series.forEach((item, index) => {
      const points = rows.map((row, i) => [sx(xs[i]), row[item.key]]).filter(([, y]) => Number.isFinite(y)).map(([x, y]) => [x, sy(y)]);
      if (points.length > 1) svg.append(svgNode("polyline", { points: points.map((p) => p.join(",")).join(" "), fill: "none", stroke: item.color, "stroke-width": 2 }));
      points.forEach(([x, y]) => svg.append(svgNode("circle", { cx: x, cy: y, r: 3, fill: item.color })));
      svg.append(svgNode("rect", { x: left + 6 + index * 120, y: top - 2, width: 10, height: 3, fill: item.color }));
      svg.append(svgNode("text", { x: left + 20 + index * 120, y: top + 2 }, item.label));
    });
    return svg;
  }
  async function renderMetricSummary(files, jobId, job) {
    const target = $("metric-summary"); target.replaceChildren();
    target.dataset.jobId = jobId;
    const csvFiles = files.filter((file) => /(^|\/)results\.csv$/i.test(file.path)).slice(0, 4);
    if (!csvFiles.length) return;
    const runs = [];
    for (const file of csvFiles) {
      const text = await fetchResultText(jobId, file.path);
      const parsed = text && parseCsv(text);
      if (parsed && parsed.rows.length) runs.push({ path: file.path, name: file.path.split("/").slice(-2, -1)[0] || file.path, ...parsed });
    }
    if (!runs.length) return;
    runs.forEach((run) => {
      const last = run.rows[run.rows.length - 1];
      const saved = (job && job.metric_summaries || []).find((item) => item.path === run.path);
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
        card.append(make("div", "label", metric.label), make("div", "value", Number.isFinite(value) ? value.toFixed(3) : "—"));
        if (!Number.isFinite(value)) card.append(make("div", "delta", "нет данных"));
        const deltaRecord = comparison && comparison.metrics && comparison.metrics[metric.key];
        if (deltaRecord && Number.isFinite(deltaRecord.delta)) {
          const delta = deltaRecord.delta;
          card.append(make("div", `delta ${delta > 0.0005 ? "up" : delta < -0.0005 ? "down" : ""}`, `${delta >= 0 ? "+" : ""}${delta.toFixed(3)} к прошлому сопоставимому запуску`));
        }
        card.append(make("p", "", metric.about)); cards.append(card);
      });
      section.append(cards);
      const charts = make("div", "metric-charts");
      const loss = lineChart("Потери: box_loss", run.rows, [{ key: "train/box_loss", label: "train", color: "#2f7fc1" }, { key: "val/box_loss", label: "val", color: "#d1495b" }]);
      const quality = lineChart("Качество на val", run.rows, [{ key: "metrics/mAP50(B)", label: "mAP50", color: "#16845c" }, { key: "metrics/mAP50-95(B)", label: "mAP50-95", color: "#b7791f" }]);
      [loss, quality].filter(Boolean).forEach((chart) => charts.append(chart));
      section.append(charts);
      if (run.rows.length < 3) section.append(make("p", "metric-note", "Эпох слишком мало, чтобы увидеть тренд: на графике отдельные точки. Учебные метрики после короткого обучения на синтетике близки к нулю — это ожидаемо."));
      target.append(section);
    });
    if (job && job.metrics_comparison) {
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
      METRICS.forEach((metric) => {
        const row = make("tr"); row.append(make("td", "", metric.label));
        const values = runs.map((run) => run.rows[run.rows.length - 1][metric.key]);
        const best = Math.max(...values.filter(Number.isFinite));
        values.forEach((value) => row.append(make("td", Number.isFinite(value) && value === best && values.length > 1 ? "best" : "", Number.isFinite(value) ? value.toFixed(3) : "—")));
        table.append(row);
      });
      target.prepend(make("p", "metric-note", "Разница меньше нескольких сотых на маленьком наборе — обычно шум. Чтобы делать вывод, повторите запуски."));
      target.prepend(table);
      target.prepend(make("h4", "", "Сравнение запусков этого задания"));
    }
    if (job && job.state === "passed") {
      const open = make("button", "secondary", "Графики и метрики"); open.type = "button";
      open.addEventListener("click", () => { showResultTab("metrics"); $("results-card").scrollIntoView({ block: "start", behavior: "smooth" }); });
      $("job-summary").append(" ", open);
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

  // ------------------------------------------------------------------ conflicts and errors
  async function chooseDiskVersion() {
    if (!currentConflict) return;
    const code = await api(`/api/code?id=${encodeURIComponent(currentId)}&track=${encodeURIComponent(activeTrack)}&path=${encodeURIComponent(currentPath)}`);
    codeMeta = code; editor.value = code.content; editorBaseline = code.content; currentConflict = null;
    $("conflict-panel").hidden = true; renderEditorLines(); updateDirty(); setFeedback("Загружена актуальная версия файла с диска.");
  }
  async function branchDraft() {
    if (!currentConflict) return;
    const result = await api("/api/new-attempt", { method: "POST", body: JSON.stringify({ id: currentId, track: activeTrack, path: currentPath, content: editor.value }) });
    $("conflict-panel").hidden = true; currentConflict = null; await openUnit(currentId, activeTrack, { history: "none" });
    setFeedback(`Черновик сохранён как новая попытка ${result.attempt_id}.`);
  }
  function showError(error) {
    if (error && error.offline) return;
    const message = error.message || String(error);
    if (currentUnit && currentUnit.interaction === "quiz") showQuizNotice(message);
    else { setFeedback(message, true); setJobSummary(message, "failed"); }
  }

  // ------------------------------------------------------------------ start
  async function initialize() {
    applyTheme(initialTheme());
    const progress = await api("/api/progress"); activeTrack = progress.track || "operator"; selectTrack(activeTrack);
    skillNames = progress.skill_names || {};
    const status = await api("/api/status"); service.instance = status.instance_id || "";
    $("service-id").textContent = `${status.instance_id} · ${status.ui_version}`;
    let startupJob = null;
    const storedJobId = localStorage.getItem("smartrain-learn-active-job");
    if (storedJobId) {
      try {
        const savedJob = await api(`/api/jobs/${encodeURIComponent(storedJobId)}`);
        if (["queued", "running"].includes(savedJob.state)) startupJob = savedJob;
        else localStorage.removeItem("smartrain-learn-active-job");
      } catch (error) {
        if (error.status === 404) localStorage.removeItem("smartrain-learn-active-job");
        else throw error;
      }
    }
    if (!startupJob) {
      const recentJobs = await api("/api/jobs?limit=100");
      startupJob = (recentJobs.jobs || []).find((job) => ["queued", "running"].includes(job.state)) || null;
      if (startupJob) localStorage.setItem("smartrain-learn-active-job", startupJob.job_id);
    }
    if (startupJob) {
      activeJob = startupJob.job_id; activeJobKind = startupJob.kind; activeJobState = startupJob.state;
    }
    const catalog = await refreshCatalog(), route = routeProgress(progress, activeTrack);
    const fromHash = unitFromHash();
    const saved = route.current_unit || progress.current_unit;
    const known = (id) => catalog.units.some((unit) => unit.id === id);
    const initial = known(fromHash) ? fromHash : known(saved) ? saved : (catalog.units[0] && catalog.units[0].id);
    const fresh = !fromHash && !saved && !(route.mastered || []).length && !(route.completed || []).length;
    if (fresh) showWelcome();
    if (initial) await openUnit(initial, activeTrack, { history: "replace", focus: !fresh });
    if (startupJob) {
      renderJob(startupJob);
      if (["queued", "running"].includes(startupJob.state)) pollJob(startupJob.job_id);
      else if ((startupJob.result || {}).kind !== "quiz") await refreshResultFiles(startupJob.job_id, startupJob);
    }
    setInterval(heartbeat, 5000);
  }

  $("btn-save").addEventListener("click", () => withActionLock(() => saveCode()).catch(showError));
  quizEl.addEventListener("change", (event) => {
    if (event.target.matches('input[type="radio"]')) {
      const fieldset = event.target.closest("fieldset");
      fieldset?.classList.remove("is-missing");
      fieldset?.querySelector(".quiz-feedback")?.remove();
      const missingCount = quizEl.querySelectorAll("fieldset.is-missing").length;
      if (missingCount) showQuizNotice(`Ответьте на все вопросы. Осталось: ${missingCount}.`, "incomplete");
      else quizEl.querySelector(".quiz-outcome.incomplete")?.remove();
      quizEl.querySelector(".quiz-outcome.failed")?.remove();
    }
  });
  $("btn-run").addEventListener("click", () => startJob("run").catch(showError));
  $("btn-check").addEventListener("click", () => startJob("check").catch(showError));
  $("btn-check-quiz").addEventListener("click", () => startJob("check").catch(showError));
  $("btn-stop").addEventListener("click", async () => { if (!activeJob || !["queued", "running"].includes(activeJobState)) return; $("btn-stop").disabled = true; try { const job = await api(`/api/jobs/${encodeURIComponent(activeJob)}/cancel`, { method: "POST", body: "{}" }); renderJob(job); } catch (error) { showError(error); } finally { updateActionAvailability(); } });
  $("btn-self-check").addEventListener("click", () => submitSelfCheck());
  $("btn-hint").addEventListener("click", async () => withActionLock(async () => {
    try { await saveCode({ allowConflict: true }); if (currentConflict) return;
      await api("/api/hint", { method: "POST", body: JSON.stringify({ id: currentId, track: activeTrack }) });
      currentUnit = await api(`/api/unit?id=${encodeURIComponent(currentId)}&track=${encodeURIComponent(activeTrack)}`); renderHints(currentUnit);
    } catch (error) { showError(error); }
  }));
  $("btn-open-folder").addEventListener("click", () => withActionLock(async () => {
    if (!await prepareAction()) return;
    const result = await api("/api/project/open", { method: "POST", body: JSON.stringify({ id: currentId, track: activeTrack }) });
    setExternalStatus(result.foreground === false
      ? `Папка открыта, но Windows не вывел её поверх браузера. Переключитесь в Проводник через Alt+Tab. Путь: ${result.path}`
      : `Папка урока открыта в Проводнике: ${result.path}`, result.foreground === false ? "" : "success");
  }).catch((error) => { showError(error); setExternalStatus(error.message, "error"); }));
  $("btn-copy-path").addEventListener("click", async () => {
    const full = $("project-path").dataset.full || "";
    try { await navigator.clipboard.writeText(full); setExternalStatus(`Путь скопирован: ${full}`, "success"); }
    catch (_) { setExternalStatus(`Скопируйте путь вручную: ${full}`); }
  });
  $("btn-open-editor").addEventListener("click", () => withActionLock(async () => {
    if (!await prepareAction()) return;
    const result = await api("/api/open", { method: "POST", body: JSON.stringify({ id: currentId, track: activeTrack, path: currentPath }) });
    setExternalStatus(`Файл открыт в ${result.editor}: ${result.path}`, "success");
  }).catch((error) => { showError(error); setExternalStatus(error.message, "error"); }));
  $("btn-new-attempt").addEventListener("click", () => {
    if (!window.confirm("Начать новую попытку с чистого стартера? Текущие файлы останутся в папке прежней попытки.")) return;
    withActionLock(async () => { if (await prepareAction()) { await api("/api/new-attempt", { method: "POST", body: JSON.stringify({ id: currentId, track: activeTrack }) }); await openUnit(currentId, activeTrack, { history: "none" }); setFeedback("Начата новая попытка."); } }).catch(showError);
  });
  $("btn-load-disk").addEventListener("click", () => withActionLock(chooseDiskVersion).catch(showError));
  $("btn-branch-draft").addEventListener("click", () => withActionLock(branchDraft).catch(showError));
  $("file-select").addEventListener("change", (event) => withActionLock(async () => { if (await prepareAction()) await loadCode(event.target.value); }).catch(showError));
  $("stdin-form").addEventListener("submit", async (event) => { event.preventDefault(); if (!activeJob || activeJobKind !== "run" || activeJobState !== "running" || $("stdin-form").hidden) return; try { await api(`/api/jobs/${encodeURIComponent(activeJob)}/input`, { method: "POST", body: JSON.stringify({ value: $("stdin-value").value }) }); $("stdin-value").value = ""; } catch (error) { showError(error); } });

  // Result tabs: a full tablist with arrow keys (U24).
  const resultTabs = Array.from(document.querySelectorAll("[data-result-tab]"));
  resultTabs.forEach((button, index) => {
    button.addEventListener("click", () => showResultTab(button.dataset.resultTab));
    button.addEventListener("keydown", (event) => {
      const moves = { ArrowRight: index + 1, ArrowLeft: index - 1, Home: 0, End: resultTabs.length - 1 };
      if (!(event.key in moves)) return;
      event.preventDefault();
      const next = resultTabs[(moves[event.key] + resultTabs.length) % resultTabs.length];
      showResultTab(next.dataset.resultTab, { focus: true });
    });
  });
  $("log-important").addEventListener("change", () => { $("log-important").dataset.changed = "1"; renderLog(lastLogText || "", false); });
  trackInputs.forEach((input) => input.addEventListener("change", () => { if (input.checked) switchTrack(input.value); }));

  editor.addEventListener("input", () => { renderEditorLines(); updateDirty(); });
  editor.addEventListener("scroll", syncEditorScroll);
  editor.addEventListener("keydown", (event) => {
    if (event.key === "Escape") { escArmed = true; return; }
    if (event.key === "Tab") {
      // Esc, then Tab leaves the editor, so keyboard users are never trapped.
      if (escArmed || editor.readOnly) { escArmed = false; return; }
      event.preventDefault();
      const start = editor.selectionStart, end = editor.selectionEnd;
      if (event.shiftKey) {
        const lineStart = editor.value.lastIndexOf("\n", start - 1) + 1;
        const indent = /^ {1,4}/.exec(editor.value.slice(lineStart))?.[0] || "";
        if (indent) { editor.setRangeText("", lineStart, lineStart + indent.length, "preserve"); editor.setSelectionRange(Math.max(lineStart, start - indent.length), Math.max(lineStart, end - indent.length)); }
      } else editor.setRangeText("    ", start, end, "end");
      editor.dispatchEvent(new Event("input")); return;
    }
    escArmed = false;
    if ((event.ctrlKey || event.metaKey) && event.key.toLowerCase() === "s") { event.preventDefault(); if (!isJobBusy()) withActionLock(() => saveCode()).catch(showError); }
    if ((event.ctrlKey || event.metaKey) && event.key === "Enter") {
      event.preventDefault();
      const target = event.shiftKey || $("btn-run").hidden ? "check" : "run";
      if (!isJobBusy()) startJob(target).catch(showError);
    }
  });

  $("btn-theme").addEventListener("click", () => {
    const theme = document.documentElement.dataset.theme === "dark" ? "light" : "dark";
    localStorage.setItem(THEME_KEY, theme); applyTheme(theme);
  });
  $("btn-welcome").addEventListener("click", showWelcome);
  $("btn-welcome-close").addEventListener("click", () => { hideWelcome(); titleEl.setAttribute("tabindex", "-1"); titleEl.focus(); });
  $("btn-welcome-start").addEventListener("click", () => {
    const first = catalogUnits[0]; hideWelcome();
    if (first) navigateToUnit(first.id).catch(showError);
  });
  document.querySelectorAll(".view-jump a").forEach((link) => link.addEventListener("click", (event) => {
    event.preventDefault();
    const target = document.querySelector(link.getAttribute("href"));
    if (target) target.scrollIntoView({ block: "start", behavior: "smooth" });
  }));
  $("btn-offline-retry").addEventListener("click", () => heartbeat());
  $("btn-offline-reload").addEventListener("click", () => window.location.reload());
  $("service-offline").addEventListener("cancel", (event) => { if (service.offline) event.preventDefault(); });
  window.addEventListener("popstate", () => {
    const id = unitFromHash();
    if (id && catalogUnits.some((unit) => unit.id === id)) navigateToUnit(id, { history: "none" }).catch(showError);
  });
  document.addEventListener("visibilitychange", () => { if (!document.hidden && currentUnit) document.title = `${currentUnit.title} — ${BASE_TITLE}`; });
  window.addEventListener("beforeunload", (event) => { if (isDirty()) { event.preventDefault(); event.returnValue = ""; } });
  initialize().catch(showError);
})();
