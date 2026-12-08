(() => {
"use strict";

// Adapted UI workflow patterns from VirtualComputer; see THIRD_PARTY_NOTICES.md.

  const token = document.querySelector('meta[name="st-token"]').content;
  const $ = (id) => document.getElementById(id);
  const unitsEl = $("units"), titleEl = $("unit-title"), introEl = $("unit-intro"), mdEl = $("markdown");
  const assignmentEl = $("assignment"), quizEl = $("quiz"), editor = $("editor"), feedback = $("feedback");
  const logEl = $("log"), trackInputs = Array.from(document.querySelectorAll('input[name="track"]'));
  const lineNumbers = $("line-numbers");
  let catalogUnits = [], activeTrack = "operator", currentId = null, currentUnit = null, currentPath = "";
  let editorBaseline = "", codeMeta = { sha256: "", editable: false, path: "" }, activeJob = null;
  let activeJobKind = null, activeJobState = null, actionPending = false;
  let loadSequence = 0, pollTimer = null, currentConflict = null, imageUrls = [];

  async function api(path, opts = {}) {
    const headers = Object.assign({ "X-ST-Token": token }, opts.headers || {});
    if (opts.body !== undefined) headers["Content-Type"] = "application/json";
    const response = await fetch(path, Object.assign({}, opts, { headers }));
    const data = await response.json().catch(() => ({}));
    if (!response.ok) {
      const error = new Error(data.error || response.statusText || "Ошибка запроса");
      error.status = response.status;
      error.data = data;
      throw error;
    }
    return data;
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
    $("btn-load-disk").disabled = busy || $("conflict-panel").hidden;
    $("btn-branch-draft").disabled = busy || $("conflict-panel").hidden;
    $("file-select").disabled = busy || $("file-select").options.length < 2;
    editor.readOnly = busy || !codeMeta.editable;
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

  const categoryNames = { foundations: "Основы", ultralytics: "Ultralytics YOLO", smartrain: "SmarTrain", lab: "Лабораторные", project: "Итоговый проект" };
  async function refreshCatalog() {
    const [data, progress] = await Promise.all([
      api(`/api/catalog?track=${encodeURIComponent(activeTrack)}`), api("/api/progress"),
    ]);
    const route = routeProgress(progress);
    const mastered = new Set(route.mastered || []), completed = new Set(route.completed || []);
    $("progress-count").textContent = `${mastered.size} / ${data.units.length} освоено`;
    unitsEl.replaceChildren();
    const groups = new Map();
    data.units.forEach((unit) => {
      if (!groups.has(unit.category)) groups.set(unit.category, []);
      groups.get(unit.category).push(unit);
    });
    groups.forEach((units, category) => {
      const section = document.createElement("section"); section.className = "unit-group";
      const heading = document.createElement("h3"); heading.textContent = categoryNames[category] || category; section.append(heading);
      const list = document.createElement("div"); list.className = "unit-list";
      units.forEach((unit) => {
        const button = document.createElement("button"); button.type = "button"; button.dataset.id = unit.id;
        if (unit.id === currentId) button.classList.add("active");
        const status = unit.needs_recheck ? "Решение изменено после проверки" : mastered.has(unit.id) ? "Навык подтверждён" : completed.has(unit.id) ? "Практика пройдена" : "";
        const title = document.createElement("strong"); title.textContent = unit.title;
        const meta = document.createElement("span"); meta.className = "meta";
        meta.textContent = [unit.duration_minutes ? `≈ ${unit.duration_minutes} мин.` : "", status].filter(Boolean).join(" · "); button.title = unit.id; button.append(title, meta);
        button.addEventListener("click", () => navigateToUnit(unit.id).catch(showError)); list.append(button);
      });
      section.append(list); unitsEl.append(section);
    });
    catalogUnits = data.units; renderNextUnit();
    return { units: data.units, progress };
  }

  function nextUnitAfterCurrent() {
    const index = catalogUnits.findIndex((unit) => unit.id === currentId);
    if (index < 0 || !catalogUnits[index].mastered) return null;
    return catalogUnits.slice(index + 1).find((unit) => !unit.mastered) || catalogUnits[index + 1] || { done: true };
  }
  function nextUnitButton(next) {
    const button = document.createElement("button"); button.type = "button";
    button.textContent = `Следующий урок: ${next.title} →`;
    button.addEventListener("click", () => navigateToUnit(next.id).catch(showError));
    return button;
  }
  function renderNextUnit() {
    const box = $("next-unit"); if (!box) return null;
    const next = nextUnitAfterCurrent(); box.replaceChildren(); box.hidden = !next;
    if (!next) return null;
    const text = document.createElement("span");
    text.textContent = next.done ? "Навык подтверждён. Все уроки курса освоены." : "Навык подтверждён.";
    box.append(text); if (!next.done) box.append(nextUnitButton(next));
    return next;
  }

  function appendInline(parent, source) {
    const pattern = /`([^`]+)`|\*\*([^*]+)\*\*|\*([^*]+)\*|\[([^\]]+)\]\(([^)]+)\)/g;
    let offset = 0, match;
    while ((match = pattern.exec(source)) !== null) {
      if (match.index > offset) parent.append(document.createTextNode(source.slice(offset, match.index)));
      if (match[1]) { const node = document.createElement("code"); node.textContent = match[1]; parent.append(node); }
      else if (match[2]) { const node = document.createElement("strong"); node.textContent = match[2]; parent.append(node); }
      else if (match[3]) { const node = document.createElement("em"); node.textContent = match[3]; parent.append(node); }
      else if (match[4]) {
        const node = document.createElement("a"); node.textContent = match[4]; const href = match[5].trim();
        if (/^(https?:\/\/|mailto:)/i.test(href)) { node.href = href; if (/^https?:\/\//i.test(href)) { node.target = "_blank"; node.rel = "noopener noreferrer"; } }
        parent.append(node);
      }
      offset = pattern.lastIndex;
    }
    if (offset < source.length) parent.append(document.createTextNode(source.slice(offset)));
  }

  function assetUrl(relative) {
    const parts = relative.replace(/\\/g, "/").split("/");
    if (parts.some((part) => !part || part === "." || part === "..") || parts[0] !== "illustrations") return null;
    return `/course-assets/${parts.map(encodeURIComponent).join("/")}`;
  }
  function isBlockStart(line) {
    return /^#{1,3}\s+/.test(line) || /^```/.test(line) || /^\s*[-*+]\s+/.test(line) || /^\s*\d+[.)]\s+/.test(line) || /^!\[[^\]]*\]\([^)]+\)\s*$/.test(line);
  }
  function renderMarkdown(target, markdown) {
    const lines = String(markdown || "").split(/\r?\n/); target.replaceChildren(); let index = 0;
    while (index < lines.length) {
      const line = lines[index]; if (!line.trim()) { index += 1; continue; }
      const fence = line.match(/^```\s*([\w+-]*)/);
      if (fence) {
        index += 1; const content = [];
        while (index < lines.length && !/^```\s*$/.test(lines[index])) content.push(lines[index++]);
        if (index < lines.length) index += 1;
        const pre = document.createElement("pre"), code = document.createElement("code");
        if (fence[1]) code.dataset.language = fence[1]; code.textContent = content.join("\n"); pre.append(code); target.append(pre); continue;
      }
      const heading = line.match(/^(#{1,3})\s+(.+)$/);
      if (heading) { const node = document.createElement(`h${heading[1].length}`); appendInline(node, heading[2]); target.append(node); index += 1; continue; }
      const image = line.match(/^!\[([^\]]*)\]\(([^)]+)\)\s*$/);
      if (image) {
        const figure = document.createElement("figure"), img = document.createElement("img"), src = assetUrl(image[2].trim());
        img.alt = image[1] || "Иллюстрация к уроку"; if (src) img.src = src;
        figure.append(img); if (image[1]) { const caption = document.createElement("figcaption"); caption.textContent = image[1]; figure.append(caption); }
        target.append(figure); index += 1; continue;
      }
      const first = line.match(/^\s*([-*+]|\d+[.)])\s+(.+)$/);
      if (first) {
        const ordered = /^\d/.test(first[1]), list = document.createElement(ordered ? "ol" : "ul");
        while (index < lines.length) { const item = lines[index].match(/^\s*([-*+]|\d+[.)])\s+(.+)$/); if (!item || /^\d/.test(item[1]) !== ordered) break; const li = document.createElement("li"); appendInline(li, item[2]); list.append(li); index += 1; }
        target.append(list); continue;
      }
      const p = document.createElement("p"), block = [];
      while (index < lines.length && lines[index].trim() && !isBlockStart(lines[index])) block.push(lines[index++]);
      if (!block.length) block.push(lines[index++]); appendInline(p, block.join("\n")); target.append(p);
    }
  }

  function renderHints(unit) {
    const list = $("hints-list"); list.replaceChildren();
    (unit.hints || []).forEach((hint) => { const li = document.createElement("li"); li.textContent = hint; list.append(li); });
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
      const details = document.createElement("details"); details.className = "quiz-history";
      const summary = document.createElement("summary");
      summary.textContent = `Практика пройдена · ${(history.practice.diagnostics || []).length} вопроса · показать ответы`;
      details.append(summary);
      const list = document.createElement("ol");
      (history.practice.diagnostics || []).forEach((item, index) => {
        const row = document.createElement("li"); row.className = item.correct ? "quiz-history-correct" : "quiz-history-wrong";
        const prompt = document.createElement("strong"); prompt.textContent = `${index + 1}. ${item.prompt}`;
        const answer = document.createElement("p"); answer.textContent = `Ваш ответ: ${item.selected_text || "нет ответа"}`;
        const expected = document.createElement("p"); expected.textContent = `Правильный ответ: ${item.expected_text}`;
        const explanation = document.createElement("p"); explanation.textContent = item.explanation || "";
        row.append(prompt, answer, expected, explanation); list.append(row);
      });
      details.append(list); quizEl.append(details);
    }
    const phaseResult = history[unit.phase];
    if (phaseResult) {
      const banner = document.createElement("div");
      banner.className = `quiz-outcome ${phaseResult.ok ? "passed" : "failed"}`;
      banner.setAttribute("role", "status");
      banner.textContent = phaseResult.ok
        ? (unit.phase === "practice" && unit.has_transfer
          ? "Практика пройдена. Теперь ответьте на последний вопрос, чтобы подтвердить навык."
          : "Навык подтверждён. Все три ответа и пояснения сохранены ниже.")
        : "Ответы проверены. Изучите пояснения и попробуйте ещё раз.";
      quizEl.append(banner);
    }
    const start = Number(unit.quiz_question_start || 1), total = Number(unit.quiz_question_total || (unit.quiz_questions || []).length);
    const progress = document.createElement("p"); progress.id = "quiz-progress"; progress.className = "quiz-progress";
    progress.textContent = unit.phase === "transfer"
      ? `Вопрос ${start} из ${total}`
      : `Вопросы ${start}–${start + (unit.quiz_questions || []).length - 1} из ${total}`;
    quizEl.append(progress);
    const prior = new Map((phaseResult && phaseResult.diagnostics || []).map((item) => [item.question_id, item]));
    (unit.quiz_questions || []).forEach((question, index) => {
      const fieldset = document.createElement("fieldset"); fieldset.className = "quiz-question";
      const legend = document.createElement("legend"); legend.textContent = `${start + index}. ${question.prompt}`; fieldset.append(legend);
      const saved = prior.get(question.id);
      (question.options || []).forEach((option) => {
        const label = document.createElement("label"); label.className = "quiz-option";
        const input = document.createElement("input"); input.type = "radio"; input.name = question.id; input.value = option.id;
        input.checked = Boolean(saved && saved.selected === option.id);
        const text = document.createElement("span"); text.textContent = option.text; label.append(input, text); fieldset.append(label);
      });
      if (saved) appendQuizFeedback(fieldset, saved);
      quizEl.append(fieldset);
    });
  }

  function appendQuizFeedback(fieldset, item) {
    const note = document.createElement("p");
    note.className = `quiz-feedback ${item.correct ? "correct" : "incorrect"}`;
    const answer = item.selected_text ? ` Ваш ответ: ${item.selected_text}.` : " Ответ не выбран.";
    note.textContent = `${item.message || "Проверьте ответ."}${answer} Правильный ответ: ${item.expected_text || ""} ${item.explanation || ""}`;
    fieldset.append(note);
  }

  function showQuizNotice(message, state = "failed") {
    const old = quizEl.querySelector(".quiz-outcome"); if (old) old.remove();
    const banner = document.createElement("div"); banner.className = `quiz-outcome ${state}`;
    banner.setAttribute("role", "status"); banner.textContent = message; quizEl.prepend(banner);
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
    lines.forEach((line, index) => {
      const number = document.createElement("span"); number.textContent = String(index + 1);
      const source = document.createElement("span"); source.textContent = line || "\u200b";
      if (highlighted.has(index)) {
        number.className = "target-line"; number.title = "Строка, которую нужно изменить для задания";
        source.className = "target-line";
      }
      gutter.append(number); overlay.append(source);
    });
    lineNumbers.replaceChildren(gutter); $("editor-highlights").replaceChildren(overlay);
    lineNumbers.scrollTop = editor.scrollTop; $("editor-highlights").scrollTop = editor.scrollTop;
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

  async function loadCode(path = null) {
    const query = new URLSearchParams({ id: currentId, track: activeTrack }); if (path) query.set("path", path);
    const code = await api(`/api/code?${query}`); codeMeta = code; currentPath = code.relative_path || "";
    editor.value = code.content || ""; editorBaseline = editor.value; editor.readOnly = !code.editable;
    $("project-path").textContent = code.path || currentUnit.project_dir || "";
    const select = $("file-select"); select.replaceChildren();
    (code.files || []).filter((item) => item.editable).forEach((item) => {
      const option = document.createElement("option"); option.value = item.path; option.textContent = item.path;
      option.selected = item.path === currentPath; select.append(option);
    });
    $("file-select").disabled = select.options.length < 2; renderEditorLines(); updateDirty(); updateActionAvailability();
  }

  async function openUnit(id, track = activeTrack, { focusTask = false } = {}) {
    const sequence = ++loadSequence;
    currentId = id; currentPath = ""; currentConflict = null; $("conflict-panel").hidden = true;
    await api("/api/workspace", { method: "POST", body: JSON.stringify({ id, track }) });
    const unit = await api(`/api/unit?id=${encodeURIComponent(id)}&track=${encodeURIComponent(track)}`);
    if (sequence !== loadSequence) return;
    currentUnit = unit;
    titleEl.textContent = unit.title; introEl.textContent = unit.intro || unit.objective || "";
    $("unit-meta").textContent = [categoryNames[unit.category] || unit.category, unit.duration_minutes ? `≈ ${unit.duration_minutes} мин.` : ""].filter(Boolean).join(" · ");
    $("phase-badge").textContent = phaseLabel(unit);
    $("task-title").textContent = unit.interaction === "quiz" ? "Проверьте понимание" : unit.phase === "transfer" ? "Новый вариант" : "Практическое задание";
    renderMarkdown(mdEl, unit.markdown);
    assignmentEl.textContent = unit.phase === "transfer" ? (unit.transfer_prompt || unit.assignment) : unit.assignment;
    renderHints(unit); renderQuiz(unit);
    const quiz = unit.interaction === "quiz";
    document.querySelector(".results-card").classList.toggle("quiz-result-mode", quiz);
    $("workbench").hidden = quiz;
    $("quiz-actions").hidden = !quiz;
    $("btn-run").hidden = quiz || unit.project.run.kind === "none";
    $("btn-check").textContent = "Проверить задание";
    $("btn-hint").hidden = quiz && !unit.hints_total;
    $("first-step").textContent = unit.first_step || "";
    $("result-location").textContent = unit.result_location || "";
    if (quiz) { editor.value = ""; editorBaseline = ""; codeMeta = { editable: false, sha256: "", path: "" }; }
    else await loadCode();
    setFeedback(unit.phase === "transfer" ? "Практика пройдена. Подтвердите навык на новом варианте." : "Начните с текущего задания.");
    await refreshCatalog();
    setExternalStatus("");
    if (focusTask) {
      $("btn-check-quiz").focus({ preventScroll: true });
    } else {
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

  async function navigateToUnit(id) {
    if (id === currentId) return;
    if (!await prepareAction()) return;
    await openUnit(id, activeTrack);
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

  async function startJob(kind) {
    if (!currentId) return;
    await withActionLock(async () => {
      if (!await prepareAction()) return;
      setFeedback(kind === "check" ? "Проверка запущена…" : "Программа запускается…");
      const body = { kind, id: currentId, track: activeTrack };
      if (kind === "check") { body.task_id = currentUnit.task_id; if (currentUnit.interaction === "quiz") body.answers = quizAnswers(); }
      const job = await api("/api/jobs", { method: "POST", body: JSON.stringify(body) });
      activeJob = job.job_id; activeJobKind = job.kind; activeJobState = job.state;
      localStorage.setItem("smartrain-learn-active-job", activeJob);
      renderJob(job);
      if (currentUnit.interaction !== "quiz") {
        showResultTab("output");
        $("results-card").scrollIntoView({ block: "start", behavior: "smooth" });
      }
      pollJob(activeJob);
    });
  }

  function renderJob(job) {
    activeJobKind = job.kind; activeJobState = job.state;
    const stateNames = { queued: "В очереди", running: "Выполняется", passed: "Успешно", failed: "Не пройдено", error: "Ошибка", timeout: "Превышено время", cancelled: "Остановлено", skipped: "Пропущено" };
    const stateLabel = job.state === "passed"
      ? (job.result && job.result.stale ? "Результат устарел" : job.kind === "run" ? "Запуск завершён" : "Проверка пройдена")
      : stateNames[job.state] || job.state;
    $("job-state").textContent = `${stateLabel}${job.phase ? ` · ${job.phase === "transfer" ? "новый вариант" : "практика"}` : ""}`;
    $("job-context").textContent = [job.unit_id, job.track, job.attempt_id, job.job_id].filter(Boolean).join(" · ");
    const started = Number(job.started_at || job.created_at || 0), finished = Number(job.finished_at || Date.now() / 1000);
    const seconds = started ? Math.max(0, Math.round(finished - started)) : null;
    const exitCode = job.exit_code ?? (job.result && job.result.exit_code);
    const device = (job.result && job.result.device) || job.device || "не задано";
    $("job-meta").textContent = [
      `${job.kind === "check" ? "Проверка" : "Команда"}: ${(job.command || []).join(" ") || "—"}`,
      `Устройство: ${device}`,
      seconds === null ? "Время: —" : `Время: ${seconds} с`,
      exitCode === null || exitCode === undefined ? "Код завершения: —" : `Код завершения: ${exitCode}`,
      job.log_truncated ? "Журнал сокращён" : "",
    ].filter(Boolean).join(" · ");
    const isQuiz = Boolean(job.kind === "check" && job.unit_id === currentId && job.track === activeTrack && (
      job.result && job.result.kind === "quiz" || currentUnit && currentUnit.interaction === "quiz"
    ));
    document.querySelector(".results-card").classList.toggle("quiz-result-mode", isQuiz);
    logEl.textContent = isQuiz ? "" : (job.log || (job.detail || "Ожидание вывода…"));
    $("stdin-form").hidden = !(job.kind === "run" && job.state === "running");
    const result = job.result || {};
    let summary = ""; let summaryState = "neutral";
    if (["queued", "running"].includes(job.state)) {
      summaryState = "running";
      summary = job.kind === "check" ? "Проверяем задание. Дождитесь результата ниже." : "Программа запущена. Успешный запуск сам по себе ещё не подтверждает урок.";
    } else if (job.state === "passed" && result.stale) {
      summaryState = "failed"; summary = "Проверка завершилась для старой версии файлов. Сохраните изменения и проверьте задание повторно.";
    } else if (job.state === "passed" && job.kind === "run") {
      summaryState = "neutral"; summary = "Программа завершилась без ошибки. Чтобы подтвердить урок, нажмите «Проверить задание».";
    } else if (job.state === "passed" && job.kind === "check") {
      summaryState = "passed";
      if (result.kind === "quiz") {
        summary = `Квиз по уроку «${job.unit_id || ""}» пройден. Ответы и пояснения сохранены в карточке вопросов.`;
      } else if (job.phase === "practice" && job.unit_id === currentId && job.track === activeTrack && currentUnit && currentUnit.has_transfer) {
        summary = "Практика пройдена. После проверки новое условие появится в карточке задания. Навык подтвердится после него.";
      } else if (job.phase === "transfer" || job.unit_id === currentId && currentUnit && !currentUnit.has_transfer) {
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
    if (isQuiz) {
      if (["queued", "running"].includes(job.state) && !quizEl.querySelector(".quiz-outcome.running")) {
        showQuizNotice("Проверяем все три ответа…", "running");
      }
      else if (job.result && Array.isArray(job.result.diagnostics)) {
        renderDiagnostics(job.result.diagnostics);
        renderQuizOutcome(job.result);
      }
    }
    updateActionAvailability();
  }

  async function refreshCurrentUnitAfterCheck() {
    const previousPhase = currentUnit && currentUnit.phase;
    const unit = await api(`/api/unit?id=${encodeURIComponent(currentId)}&track=${encodeURIComponent(activeTrack)}`);
    currentUnit = unit;
    $("phase-badge").textContent = phaseLabel(unit, isDirty());
    $("task-title").textContent = unit.phase === "transfer" ? "Новый вариант" : "Практическое задание";
    assignmentEl.textContent = unit.phase === "transfer" ? (unit.transfer_prompt || unit.assignment) : unit.assignment;
    renderHints(unit);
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
    const banner = document.createElement("div");
    const passed = result.ok && !result.stale;
    banner.className = `quiz-outcome ${passed ? "passed" : "failed"}`;
    banner.setAttribute("role", "status");
    banner.textContent = passed
      ? (result.phase === "practice" && currentUnit && currentUnit.has_transfer
        ? "Практика пройдена. Переходим к последнему вопросу."
        : "Навык подтверждён. Все три ответа и пояснения сохранены.")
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
        const isQuiz = job.kind === "check" && job.unit_id === currentId && job.track === activeTrack
          && (result.kind === "quiz" || currentUnit && currentUnit.interaction === "quiz");
        if (!isQuiz) setFeedback(job.state === "passed" ? (result.success || result.detail || "Задание пройдено") : (job.detail || result.detail || `Итог: ${job.state}`), !["passed", "skipped"].includes(job.state));
        let phaseChanged = false;
        if (job.kind === "check") {
          await refreshCatalog();
          if (job.unit_id === currentId && job.track === activeTrack && isQuiz) {
            if (job.state === "passed" && job.phase === "practice" && currentUnit.has_transfer) {
              await openUnit(currentId, activeTrack, { focusTask: true });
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
          const note = document.createElement("span");
          note.textContent = " Новое условие обновлено выше. ";
          const jump = document.createElement("button"); jump.type = "button"; jump.className = "secondary";
          jump.textContent = "Показать новое задание";
          jump.addEventListener("click", () => document.querySelector(".task-card").scrollIntoView({ block: "start", behavior: "smooth" }));
          $("job-summary").append(note, jump);
        }
        if (job.kind === "check" && job.state === "passed" && job.unit_id === currentId && !isQuiz) {
          const next = nextUnitAfterCurrent();
          if (next && !next.done) { const space = document.createElement("span"); space.textContent = " "; $("job-summary").append(space, nextUnitButton(next)); }
        }
        if (!isQuiz) await refreshResultFiles(jobId);
      } catch (error) {
        $("job-state").textContent = "Переподключение";
        const message = `Сервис недоступен: ${error.message}. Если сервис перезапускался, обновите вкладку.`;
        if (currentUnit && currentUnit.interaction === "quiz") showQuizNotice(message);
        else { setFeedback(message, true); setJobSummary(message, "failed"); }
        pollTimer = setTimeout(poll, 1500);
      }
    }
    poll();
  }

  async function refreshResultFiles(jobId) {
    try {
      const data = await api(`/api/results/${encodeURIComponent(jobId)}/files`);
      renderArtifactList(data.files || [], jobId);
    } catch (_) {
      $("file-list").replaceChildren(); $("image-list").replaceChildren(); $("metric-preview").textContent = "Для этого задания пока нет файловых результатов.";
    }
  }

  function showResultTab(name) {
    document.querySelectorAll("[data-result-tab]").forEach((button) => button.classList.toggle("active", button.dataset.resultTab === name));
    document.querySelectorAll(".result-pane").forEach((pane) => { pane.hidden = pane.id !== `result-${name}`; });
  }

  function renderArtifactList(files, jobId) {
    const list = $("file-list"), images = $("image-list"); list.replaceChildren(); images.replaceChildren(); $("file-preview").replaceChildren();
    imageUrls.forEach((url) => URL.revokeObjectURL(url)); imageUrls = [];
    const metrics = files.filter((item) => item.kind === "table" || /\.(json|ya?ml)$/i.test(item.path));
    files.forEach((file) => {
      const li = document.createElement("li"), name = document.createElement("span"); name.textContent = `${file.path} · ${formatSize(file.size)}`; li.append(name);
      const button = document.createElement("button"); button.type = "button"; button.className = "secondary"; button.textContent = file.kind === "model" ? "Сведения" : "Открыть";
      button.addEventListener("click", () => {
        const tab = file.kind === "image" ? "images" : metrics.includes(file) ? "metrics" : "files";
        showResultTab(tab); viewResultFile(jobId, file.path, file.kind).catch(showError);
      }); li.append(button); list.append(li);
    });
    if (!files.length) { const li = document.createElement("li"); li.textContent = "Файлы появятся после запуска или проверки."; list.append(li); }
    $("metric-preview").textContent = metrics.length ? "Выберите таблицу или файл метрик во вкладке «Файлы»." : "Метрики появятся после запуска соответствующего урока.";
  }

  function formatSize(size) { return size < 1024 ? `${size} Б` : size < 1024 * 1024 ? `${(size / 1024).toFixed(1)} КиБ` : `${(size / 1024 / 1024).toFixed(1)} МиБ`; }
  async function viewResultFile(jobId, relative, kind) {
    const response = await fetch(`/api/results/${encodeURIComponent(jobId)}/file?path=${encodeURIComponent(relative)}`, { headers: { "X-ST-Token": token } });
    const type = response.headers.get("Content-Type") || "";
    if (!response.ok) { const error = await response.json().catch(() => ({})); throw new Error(error.error || "Не удалось прочитать файл"); }
    if (type.startsWith("image/")) {
      const blob = await response.blob(), url = URL.createObjectURL(blob); imageUrls.push(url);
      const figure = document.createElement("figure"), img = document.createElement("img"), caption = document.createElement("figcaption");
      img.src = url; img.alt = relative; caption.textContent = relative; figure.append(img, caption); $("image-list").append(figure); return;
    }
    const data = await response.json();
      if (data.text !== undefined) {
      if (kind === "table" || relative.toLowerCase().endsWith(".csv")) renderCsv($("metric-preview"), data.text, data.truncated);
      else {
        const pre = document.createElement("pre"); pre.className = "log"; pre.textContent = data.text + (data.truncated ? "\n…файл сокращён до 512 КиБ" : "");
        const target = /\.(json|ya?ml)$/i.test(relative) ? $("metric-preview") : $("file-preview"); target.replaceChildren(pre);
      }
    } else {
      const p = document.createElement("p"); p.textContent = `${relative}: ${data.message || "предпросмотр недоступен"} (${formatSize(data.size || 0)})`;
      const target = kind === "model" ? $("metric-preview") : $("file-preview"); target.replaceChildren(p);
    }
  }

  function parseCsvLine(line) {
    const cells = []; let cell = "", quoted = false;
    for (let i = 0; i < line.length; i += 1) { const ch = line[i]; if (ch === '"' && line[i + 1] === '"' && quoted) { cell += '"'; i += 1; } else if (ch === '"') quoted = !quoted; else if (ch === "," && !quoted) { cells.push(cell); cell = ""; } else cell += ch; }
    cells.push(cell); return cells;
  }
  function renderCsv(target, source, truncated) {
    const rows = source.split(/\r?\n/).filter(Boolean).map(parseCsvLine); target.replaceChildren();
    const table = document.createElement("table"); table.className = "metric-table";
    rows.forEach((row, rowIndex) => { const tr = document.createElement("tr"); row.forEach((value) => { const cell = document.createElement(rowIndex === 0 ? "th" : "td"); cell.textContent = value; tr.append(cell); }); table.append(tr); });
    target.append(table); if (truncated) { const note = document.createElement("p"); note.className = "muted"; note.textContent = "Показаны первые 200 строк."; target.append(note); }
  }

  async function chooseDiskVersion() {
    if (!currentConflict) return;
    const code = await api(`/api/code?id=${encodeURIComponent(currentId)}&track=${encodeURIComponent(activeTrack)}&path=${encodeURIComponent(currentPath)}`);
    codeMeta = code; editor.value = code.content; editorBaseline = code.content; currentConflict = null;
    $("conflict-panel").hidden = true; renderEditorLines(); updateDirty(); setFeedback("Загружена актуальная версия файла с диска.");
  }

  async function branchDraft() {
    if (!currentConflict) return;
    const result = await api("/api/new-attempt", { method: "POST", body: JSON.stringify({ id: currentId, track: activeTrack, path: currentPath, content: editor.value }) });
    $("conflict-panel").hidden = true; currentConflict = null; await openUnit(currentId, activeTrack);
    setFeedback(`Черновик сохранён как новая попытка ${result.attempt_id}.`);
  }

  function showError(error) {
    const message = error.message || String(error);
    if (currentUnit && currentUnit.interaction === "quiz") showQuizNotice(message);
    else { setFeedback(message, true); setJobSummary(message, "failed"); }
  }

  async function initialize() {
    const progress = await api("/api/progress"); activeTrack = progress.track || "operator"; selectTrack(activeTrack);
    const status = await api("/api/status"); $("service-id").textContent = `${status.instance_id} · ${status.ui_version}`;
    const catalog = await refreshCatalog(), route = routeProgress(progress, activeTrack);
    const saved = route.current_unit || progress.current_unit;
    const initial = catalog.units.some((unit) => unit.id === saved) ? saved : (catalog.units[0] && catalog.units[0].id);
    if (initial) await openUnit(initial, activeTrack);
    const jobId = localStorage.getItem("smartrain-learn-active-job");
    if (jobId) { activeJob = jobId; const job = await api(`/api/jobs/${encodeURIComponent(jobId)}`); renderJob(job); if (["queued", "running"].includes(job.state)) pollJob(jobId); else if (!(job.result && job.result.kind === "quiz")) await refreshResultFiles(jobId); }
  }

  $("btn-save").addEventListener("click", () => withActionLock(() => saveCode()).catch(showError));
  quizEl.addEventListener("change", (event) => {
    if (event.target.matches('input[type="radio"]')) {
      event.target.closest("fieldset")?.querySelector(".quiz-feedback")?.remove();
      quizEl.querySelector(".quiz-outcome")?.remove();
    }
  });
  $("btn-run").addEventListener("click", () => startJob("run").catch(showError));
  $("btn-check").addEventListener("click", () => startJob("check").catch(showError));
  $("btn-check-quiz").addEventListener("click", () => startJob("check").catch(showError));
  $("btn-stop").addEventListener("click", async () => { if (!activeJob || !["queued", "running"].includes(activeJobState)) return; $("btn-stop").disabled = true; try { const job = await api(`/api/jobs/${encodeURIComponent(activeJob)}/cancel`, { method: "POST", body: "{}" }); renderJob(job); } catch (error) { showError(error); } finally { updateActionAvailability(); } });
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
      : `Папка проекта открыта в Проводнике: ${result.path}`, result.foreground === false ? "" : "success");
  }).catch((error) => { showError(error); setExternalStatus(error.message, "error"); }));
  $("btn-open-editor").addEventListener("click", () => withActionLock(async () => {
    if (!await prepareAction()) return;
    const result = await api("/api/open", { method: "POST", body: JSON.stringify({ id: currentId, track: activeTrack, path: currentPath }) });
    setExternalStatus(`Файл открыт в ${result.editor}: ${result.path}`, "success");
  }).catch((error) => { showError(error); setExternalStatus(error.message, "error"); }));
  $("btn-new-attempt").addEventListener("click", () => withActionLock(async () => { if (await prepareAction()) { await api("/api/new-attempt", { method: "POST", body: JSON.stringify({ id: currentId, track: activeTrack }) }); await openUnit(currentId, activeTrack); } }).catch(showError));
  $("btn-load-disk").addEventListener("click", () => withActionLock(chooseDiskVersion).catch(showError));
  $("btn-branch-draft").addEventListener("click", () => withActionLock(branchDraft).catch(showError));
  $("file-select").addEventListener("change", (event) => withActionLock(async () => { if (await prepareAction()) await loadCode(event.target.value); }).catch(showError));
  $("stdin-form").addEventListener("submit", async (event) => { event.preventDefault(); if (!activeJob || activeJobKind !== "run" || activeJobState !== "running" || $("stdin-form").hidden) return; try { await api(`/api/jobs/${encodeURIComponent(activeJob)}/input`, { method: "POST", body: JSON.stringify({ value: $("stdin-value").value }) }); $("stdin-value").value = ""; } catch (error) { showError(error); } });
  document.querySelectorAll("[data-result-tab]").forEach((button) => button.addEventListener("click", () => showResultTab(button.dataset.resultTab)));
  trackInputs.forEach((input) => input.addEventListener("change", () => { if (input.checked) switchTrack(input.value); }));
  editor.addEventListener("input", () => { renderEditorLines(); updateDirty(); });
  editor.addEventListener("scroll", () => { lineNumbers.scrollTop = editor.scrollTop; $("editor-highlights").scrollTop = editor.scrollTop; });
  editor.addEventListener("keydown", (event) => {
    if (event.key === "Tab" && !editor.readOnly) { event.preventDefault(); const start = editor.selectionStart, end = editor.selectionEnd; editor.setRangeText("    ", start, end, "end"); editor.dispatchEvent(new Event("input")); }
    if ((event.ctrlKey || event.metaKey) && event.key.toLowerCase() === "s") { event.preventDefault(); if (!isJobBusy()) withActionLock(() => saveCode()).catch(showError); }
  });
  window.addEventListener("beforeunload", (event) => { if (isDirty()) { event.preventDefault(); event.returnValue = ""; } });
  initialize().catch(showError);
})();
