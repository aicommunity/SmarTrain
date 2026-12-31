import { createStages, replayUrl, scopedRequest } from "./replays.js";
import { bindProfile } from "./profile.js";
import { renderApplied } from "./applied.js";
import "./lesson.js";
import { bindLessonNavigation } from "./navigation.js";
import { bindStoragePanel } from "./maintenance.js";
import { renderLog as renderJobLog } from "./log.js";
import { createMetricsRenderer } from "./metrics.js";
import { createEditorController } from "./editor.js";
import { createDraftController } from "./drafts.js";
import { $, make } from "./dom.js";
import { createServiceLink } from "./service.js";
import { initTheme } from "./theme.js";
import { categoryNames, nextUnitAfter, renderSkills, renderUnitList, renderWelcomeBlocks, routeProgress } from "./catalog.js";
import { createSelfCheck, remainingText, quizAnswers, renderQuiz, renderQuizDiagnostics, renderQuizOutcome, showQuizNotice as showQuizNoticeIn } from "./quiz.js";
import { renderRequirements, phaseLabel, renderAttempts as renderAttemptsList, renderModelStatus as renderModelStatusBox, renderRunPreview } from "./assignment.js";
import { bindResultTabs, clearResultPanels, createResultFiles, isRunning, jobContextText, jobMetaText, jobStateLabel, jobSummary, renderDemoReport, renderDiagnosis, renderProgress, showResultTab } from "./results.js";

(() => {
"use strict";

// Adapted UI workflow patterns from VirtualComputer; see THIRD_PARTY_NOTICES.md.

  const token = document.querySelector('meta[name="st-token"]').content;
  const unitsEl = $("units"), titleEl = $("unit-title"), introEl = $("unit-intro"), mdEl = $("markdown");
  const assignmentEl = $("assignment"), quizEl = $("quiz"), editor = $("editor"), feedback = $("feedback");
  const logEl = $("log");
  const lineNumbers = $("line-numbers");
  const BASE_TITLE = document.title;
  let catalogUnits = [], activeTrack = "operator", currentId = null, currentUnit = null, currentPath = "";
  let codeMeta = { sha256: "", editable: false, path: "" }, activeJob = null;
  let activeJobKind = null, activeJobState = null, actionPending = false;
  // While a lesson opens, its controls belong to no lesson yet: actions wait until it is ready (E11).
  let unitLoading = false, unitLoadingTimers = [];
  let loadSequence = 0, codeLoadSequence = 0, pollTimer = null, currentConflict = null;
  let skillNames = {}, lastProgress = null, lastLogText = null;

  // ------------------------------------------------------------------ service link (U22)
  let replayId = null, returnPoint = null;
  const api = (path, options) => scopedRequest(mainApi, replayId, path, options);
  const { api: mainApi, service, heartbeat } = createServiceLink({ token, onReset: () => {
    if (!isDirty()) window.location.reload();
    else {
      const status = $("reset-status");
      status.textContent = "Прогресс сброшен. Сохраните изменения и обновите страницу.";
      setExternalStatus(status.textContent);
    }
  }});
  const onOpen = (id) => navigateToUnit(id).catch(showError);
  const navigation = bindLessonNavigation(onOpen);
  const resultFiles = createResultFiles({ token, api, scopeUrl:path => replayUrl(path, replayId) });
  const renderStages = createStages({api:mainApi, change:switchReplay, flush:rememberEditor,
    busy:() => unitLoading || isJobBusy(), current:() => currentUnit, onError:showError});
  const selfCheck = createSelfCheck({
    api, onError: showError, onScore:refreshCatalog,
    getState: () => ({ unit: currentUnit, id: currentId, track: activeTrack, loading: unitLoading }),
  });
  const metricsRenderer = createMetricsRenderer({
    make, api, fetchResultText: resultFiles.fetchText, isJobBusy,
    showResultTab: (name) => showResultTab(name),
    resultsCard: $("results-card"), jobSummary: $("job-summary"),
    getReference: () => service.reference,
  });
  const drafts = createDraftController(api, $("draft-status"));
  const editorController = createEditorController({
    onTargets: (count) => { $("editor-help").textContent = `Целевых строк в этом файле: ${count}. ${count ? "Они отмечены жёлтым." : "Следуйте условию задания; для старой попытки доступен новый стартер."} Ctrl+S — сохранить, Ctrl+Enter — запустить, Esc, затем Tab — выйти.`; },
    editor, lineNumbers, highlights: $("editor-highlights"), make,
    highlightInto: window.LearnLesson.highlightInto,
    getLanguage: () => {
      const name = (currentPath || codeMeta.relative_path || "").toLowerCase();
      if (name.endsWith(".py")) return "python";
      if (name.endsWith(".yaml") || name.endsWith(".yml")) return "yaml";
      return "";
    },
    onChange: () => { updateDirty(); drafts.edit(editor.value, isDirty()); },
    onSave: () => isDirty() ? withActionLock(() => saveCode()).catch(showError) : setSaveState("Изменений нет"),
    onRun: (target) => startJob(target).catch(showError),
    getRunAction: () => $("btn-run").hidden ? "check" : "run",
    isBusy: isJobBusy,
  });
  // ------------------------------------------------------------------ small helpers
  const showQuizNotice = (message, state) => showQuizNoticeIn(quizEl, message, state);
  function setFeedback(text, isError = false) {
    feedback.textContent = text || "";
    feedback.className = `feedback${isError ? " error" : ""}`;
  }
  function setSaveState(value) {
    const state = $("save-state");
    state.textContent = value;
    state.className = `save-state${value === "Есть изменения" ? " dirty" : value === "Сохранено" ? " saved" : ""}`;
  }
  function isJobBusy() { return actionPending || isRunning(activeJobState); }
  function setUnitLoading(loading) {
    unitLoading = loading;
    unitLoadingTimers.forEach(clearTimeout); unitLoadingTimers = [];
    const note = $("unit-loading");
    document.querySelector("#lesson").setAttribute("aria-busy", loading ? "true" : "false");
    for (const id of ["part-theory", "part-practice", "to-practice", "jump-work", "jump-results"]) {
      $(id).disabled = loading;
    }
    if (!loading) { note.hidden = true; note.textContent = ""; return; }
    // A short delay keeps instant opens from flashing the indicator.
    unitLoadingTimers.push(setTimeout(() => { note.textContent = "Готовим урок…"; note.hidden = false; }, 250));
    unitLoadingTimers.push(setTimeout(() => {
      note.textContent = "Готовим учебную папку и данные урока. Первое открытие урока может занять несколько секунд.";
    }, 2000));
  }
  function updateActionAvailability() {
    const busy = isJobBusy() || unitLoading;
    $("practice-stages").inert = busy;
    $("btn-save").disabled = busy || !codeMeta.editable || !isDirty();
    ["btn-probe", "btn-upgrade", "btn-analyze", "btn-run", "btn-retrain", "btn-check", "btn-check-quiz"].forEach((id) => { const control = $(id); control.disabled = busy || control.hidden; });
    ["btn-new-attempt", "btn-open-folder", "btn-open-editor"].forEach((id) => { const control = $(id); control.disabled = busy || control.hidden || !currentUnit || currentUnit.interaction === "quiz"; });
    $("btn-self-check").disabled = unitLoading || selfCheck.busy();
    quizEl.querySelectorAll("fieldset").forEach(field => { field.disabled = busy; });
    $("btn-hint").disabled = busy || $("btn-hint").hidden || !currentUnit || currentUnit.hints_revealed >= currentUnit.hints_total;
    document.querySelectorAll("[data-demo-action]").forEach((button) => {
      button.disabled = busy || button.dataset.ready !== "true";
    });
    $("btn-load-disk").disabled = busy || $("conflict-panel").hidden;
    $("btn-branch-draft").disabled = busy || $("conflict-panel").hidden;
    $("draft-panel").hidden = !codeMeta.editable || !isDirty();
    $("btn-discard-draft").disabled = busy;
    $("btn-discard-draft").hidden = Boolean(currentConflict);
    document.querySelectorAll("[data-experiment-action]").forEach((button) => {
      button.disabled = busy || button.dataset.experimentAction !== "ready";
    });
    document.querySelectorAll("[data-prepare-model]").forEach((button) => { button.disabled = busy; });
    document.querySelectorAll("[data-attempt-activate]").forEach((button) => { button.disabled = busy; });
    document.querySelectorAll("[data-attempt-view]").forEach((button) => { button.disabled = busy; });
    $("file-select").disabled = busy || $("file-select").options.length < 2;
    editorController.setBusy(busy);
    $("btn-stop").disabled = !isRunning(activeJobState);
    const practice = $("part-practice");
    practice.classList.toggle("running", isRunning(activeJobState));
    practice.title = isRunning(activeJobState) ? "Задание выполняется" : "";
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
    delete summary.dataset.source;
    summary.textContent = message;
    summary.className = `job-summary ${state}`;
  }
  async function withActionLock(action) {
    if (isJobBusy() || unitLoading) return;
    actionPending = true; updateActionAvailability();
    try { await action(); }
    finally { actionPending = false; updateActionAvailability(); }
  }
  function hasLessonHeading(text) {
    return Array.from(mdEl.querySelectorAll("h2")).some((node) => node.textContent.startsWith(text));
  }
  function scrollToLessonHeading(text) {
    const heading = Array.from(mdEl.querySelectorAll("h2")).find((node) => node.textContent.trim().startsWith(text));
    if (heading) navigation.show("theory", heading, "start");
  }

  // ------------------------------------------------------------------ catalog and sidebar (U9, U11)
  async function refreshCatalog() {
    const [data, progress] = await Promise.all([
      api(`/api/catalog?track=${encodeURIComponent(activeTrack)}`), api("/api/progress"),
    ]);
    lastProgress = progress; skillNames = progress.skill_names || skillNames;
    renderUnitList(unitsEl, data.units, { currentId, route: routeProgress(progress, activeTrack),
      onOpen });
    catalogUnits = data.units; renderNextUnit(); renderSkills(catalogUnits, skillNames); renderWelcomeBlocks(catalogUnits);
    return { units: data.units, progress };
  }
  let welcomePosition = 0;
  function showWelcome() {
    if ($("welcome").hidden) welcomePosition = window.scrollY;
    $("welcome").hidden = false; $("lesson").hidden = true;
    $("btn-welcome-close").hidden = !currentId;
    window.scrollTo({ top: 0, behavior: "instant" });
    const heading = $("welcome-title"); heading.setAttribute("tabindex", "-1"); heading.focus({ preventScroll: true });
  }
  function hideWelcome() { $("welcome").hidden = true; $("lesson").hidden = false; }
  function nextUnitButton(next) {
    const button = make("button", "", `${next.needs_recheck ? "Подтвердить повторно" : "Следующий урок"}: ${next.title} →`); button.type = "button";
    button.addEventListener("click", () => navigateToUnit(next.id).catch(showError));
    return button;
  }
  function renderNextUnit() {
    const box = $("next-unit"); if (!box) return null;
    const next = nextUnitAfter(catalogUnits, currentId); box.replaceChildren(); box.hidden = !next;
    if (!next) return null;
    if (next.done) box.append(make("span", "", "Все уроки курса освоены."));
    if (!next.done) box.append(nextUnitButton(next));
    return next;
  }
  function renderHints(unit) {
    const list = $("hints-list"); list.replaceChildren();
    (unit.hints || []).forEach((hint) => { const li = make("li"); window.LearnLesson.appendInline(li, hint, { glossary: {} }); list.append(li); });
    $("hint-count").textContent = `${unit.hints_revealed} / ${unit.hints_total}`;
    // Availability (also while the lesson is still loading) is decided in one place.
    updateActionAvailability();
    $("btn-hint").textContent = unit.hints_revealed >= unit.hints_total ? "Все подсказки показаны" : "Показать следующую подсказку";
    $("hints-card").hidden = !unit.hints_total;
  }

  // ------------------------------------------------------------------ editor (U15)
  function isDirty() { return editorController.isDirty(); }
  function updateDirty() {
    if (isDirty() && $("job-summary").dataset.source === currentPath) {
      setJobSummary("Код изменён после проверки. Проверьте функцию ещё раз.");
    }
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
  function displayCode(code) {
    codeMeta = code;
    currentPath = code.relative_path || "";
    currentConflict = null;
    $("conflict-panel").hidden = true;
    const options = { editable: code.editable, targets: code.edit_targets || [] };
    editorController.setContent(code.content || "", options);
    if (code.draft) {
      editorController.setContent(code.draft.content, { ...options, clean: false });
      if (code.draft.expected_sha256 !== code.sha256) {
        currentConflict = code.draft;
        $("conflict-panel").hidden = false;
        $("conflict-message").textContent = "После создания черновика файл «" + currentPath +
          "» изменился. В редакторе ваш черновик. Выберите версию с диска или сохраните черновик новой попыткой.";
        codeMeta.sha256 = code.draft.expected_sha256;
      }
    }
    drafts.bind(codeMeta, currentId, activeTrack);
    updateDirty();
  }
  async function loadCode(path = null, unitSequence = loadSequence, expectedSource = null) {
    const request = ++codeLoadSequence;
    const requestedId = currentId, requestedTrack = activeTrack;
    const query = new URLSearchParams({ id: requestedId, track: requestedTrack }); if (path) query.set("path", path);
    let code;
    try { code = await api(`/api/code?${query}`); }
    catch (error) {
      if (request !== codeLoadSequence || unitSequence !== loadSequence || requestedId !== currentId || requestedTrack !== activeTrack) return;
      throw error;
    }
    if (request !== codeLoadSequence || unitSequence !== loadSequence || requestedId !== currentId || requestedTrack !== activeTrack) return;
    if (expectedSource && (code.sha256 !== expectedSource || code.draft || isDirty())) return false;
    displayCode(code);
    renderProjectPath(currentUnit.project_dir || code.path || "");
    const select = $("file-select"); select.replaceChildren();
    (code.files || []).filter((item) => item.editable && item.exists !== false).forEach((item) => {
      const option = make("option", "", item.path); option.value = item.path;
      option.selected = item.path === currentPath; select.append(option);
    });
    $("file-select").disabled = select.options.length < 2; updateDirty(); updateActionAvailability();
    return true;
  }

  // ------------------------------------------------------------------ unit view
  function renderModelStatus(unit) {
    renderModelStatusBox(unit, { onPrepare: (name, button) => prepareModel(name, button).catch(showError) });
  }
  async function prepareModel(name, button) {
    await startJob("prepare", null, name);
  }

  function rememberEditor() {
    // Capture the selection before opening the modal or yielding to a network request.
    returnPoint = { file:currentPath, a:editor.selectionStart, b:editor.selectionEnd,
      top:editor.scrollTop, left:editor.scrollLeft, id:currentId, track:activeTrack };
    return drafts.flush();
  }
  async function switchReplay(next) {
    if (unitLoading || isJobBusy()) return;
    const seq = loadSequence;
    await drafts.flush();
    if (seq !== loadSequence || isJobBusy()) return;
    const previous = replayId;
    try {
      await openUnit(currentId, activeTrack, { history:"none", focus:false, part:"practice",
        replay:next, file:!next && returnPoint?.id === currentId && returnPoint.track === activeTrack ? returnPoint.file : null });
    } catch (error) {
      if (seq + 1 === loadSequence && previous !== next)
        await openUnit(currentId, activeTrack, { history:"none", part:"practice", replay:previous });
      throw error;
    }
    if (seq + 1 !== loadSequence) return;
    if (!next && returnPoint?.file === currentPath) {
      editor.focus({preventScroll:true});
      editor.setSelectionRange(returnPoint.a, returnPoint.b);
      editor.scrollTop = returnPoint.top; editor.scrollLeft = returnPoint.left;
      returnPoint = null;
    }
    $("practice-stages").scrollIntoView({block:"center"});
  }
  function renderAssignment(unit) {
    renderStages(unit);
    $("btn-new-attempt").hidden = Boolean(unit.replay);
    $("btn-branch-draft").hidden = Boolean(unit.replay);
    $("lesson").classList.toggle("in-replay", Boolean(unit.replay));
    const text = unit.phase === "transfer" ? (unit.transfer_prompt || unit.assignment) : unit.assignment;
    window.LearnLesson.renderMarkdown(assignmentEl, text || "", { glossary: unit.glossary || {} });
    if (["real", "independent"].includes(unit.category)) renderApplied(assignmentEl, unit, api);
    if (!unit.replay && unit.id === "ult_02_train") {
      const button = make("button", "secondary", "Расширенный CPU-эксперимент: 120 кадров, 10 эпох, 128 px");
      const source = unit.experiment_baseline;
      button.type = "button"; button.dataset.experimentAction = source ? "ready" : "missing";
      button.disabled = !source;
      button.addEventListener("click", () => startJob("experiment").catch(showError));
      const summary = source
        ? `Источник весов best.pt — ${source.attempt_id}, ${source.kind === "check" ? "проверка" : "запуск"} ${source.job_id.slice(0, 8)}, ${source.epochs} эпохи, ${source.imgsz} px. SHA-256 ${source.sha256.slice(0, 12)}…`
        : "Выполните короткое обучение на CPU в этой попытке. Для сравнения нужны сохранённые веса best.pt.";
      assignmentEl.append(make("p", "muted", "Эксперимент сравнит модели на одинаковых 64 тестовых кадрах в отдельной попытке. Текущая работа и её зачёт сохранятся."), make("p", "muted", summary), button);
    }
    for (const demo of unit.replay ? [] : unit.available_demos || []) {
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
    renderAttemptsList(unit, {
      onView: (jobId) => showSavedJob(jobId).catch(showError),
      onActivate: (attemptId) => activateAttempt(attemptId).catch(showError),
    });
  }
  function renderStarterUpdate(unit) {
    const update = unit.starter_update;
    if (unit.interaction === "quiz") assignmentEl.append(make("p", "muted", "Можно изменить ответы и проверить их снова в этом уроке."));
    if (!update) return;
    const notice = make("section", "checkpoint-choice");
    notice.append(make("p", "", update.unchanged
      ? "Учебный скрипт устарел. Перед обновлением сохраним его копию. Снова нажмите «Запустить» после обновления. Может потребоваться однократное обучение."
      : "В этой попытке изменён старый скрипт. Создайте новую попытку с актуальным скриптом. Ваша работа останется доступной."));
    const button = make("button", "secondary", update.unchanged ? "Обновить учебный скрипт" : "Создать новую попытку");
    button.type = "button";
    button.addEventListener("click", () => {
      if (!update.unchanged) return $("btn-new-attempt").click();
      withActionLock(async () => {
        if (!await prepareAction()) return;
        const data = await api("/api/starter/update", {method: "POST", body: JSON.stringify({
          id: unit.id, track: activeTrack, sha256: update.sha256,
        })});
        await openUnit(unit.id, activeTrack, {history: "none", focus: false, feedback: `Скрипт обновлён. Копия сохранена в ${data.backup}. Нажмите «Запустить».`});
      }).catch(showError);
    });
    notice.append(button); assignmentEl.append(notice);
  }
  async function renderCheckpointChoices(unit, sequence) {
    if (unit.replay || !["ult_03_val", "ult_04_predict", "ult_05_export"].includes(unit.id)) return;
    const response = await api(`/api/checkpoints?id=${encodeURIComponent(unit.id)}&track=${encodeURIComponent(activeTrack)}`);
    if (sequence !== loadSequence || currentId !== unit.id) return;
    const section = make("section", "checkpoint-choice");
    section.append(make("p", "muted", "Можно явно выбрать свои веса из урока обучения. Без выбора Learn найдёт проверенную модель с теми же условиями или обучит новую."));
    const select = make("select"); select.setAttribute("aria-label", "Checkpoint из урока обучения");
    for (const item of response.checkpoints || []) {
      const option = make("option", "", `${item.attempt_id} · ${item.parameters?.id || "CPU"} · SHA-256 ${item.sha256.slice(0, 12)}`);
      option.value = item.job_id; select.append(option);
    }
    const button = make("button", "secondary", "Использовать выбранные веса"); button.type = "button";
    button.disabled = select.options.length === 0;
    button.addEventListener("click", () => withActionLock(async () => {
      if (!await prepareAction()) return;
      await api("/api/inputs/checkpoint", { method: "POST", body: JSON.stringify({ id: currentId, track: activeTrack, job_id: select.value }) });
      $("btn-retrain").hidden = true;
      unit.selected_checkpoint = response.checkpoints.find(item => item.job_id === select.value);
      renderRunPreview(unit);
      setFeedback("Веса скопированы как явный вход. Происхождение и хеш сохранены; запуск оценит эту модель.");
    }).catch(showError));
    section.append(select, button); assignmentEl.append(section);
  }
  async function showSavedJob(jobId, expectedUnitSequence = null) {
    // Only a running job blocks another result; a pending action (saving a draft) does not.
    if (isRunning(activeJobState) && jobId !== activeJob) {
      setFeedback("Сначала завершите текущее задание. Его журнал и контекст остаются на панели результатов.");
      return;
    }
    const job = await api(`/api/jobs/${encodeURIComponent(jobId)}`);
    if (expectedUnitSequence !== null && expectedUnitSequence !== loadSequence) return;
    resultFiles.releaseImages();
    activeJob = job.job_id; activeJobKind = job.kind; activeJobState = job.state; lastLogText = null;
    if (!replayId) {
      if (isRunning(job.state)) localStorage.setItem("smartrain-learn-active-job", job.job_id);
      else localStorage.removeItem("smartrain-learn-active-job");
    }
    renderJob(job, true); showResultTab("output");
    if (isRunning(job.state)) pollJob(job.job_id);
    else if (!((job.result || {}).kind === "quiz")) await refreshResultFiles(job.job_id, job);
  }
  async function activateAttempt(attemptId) {
    if (!window.confirm("Сделать эту попытку текущей? Файлы текущей попытки сохранятся отдельно.")) return;
    await withActionLock(async () => {
      if (!await prepareAction()) return;
      await api("/api/attempts/activate", { method: "POST", body: JSON.stringify({
        id: currentId, track: activeTrack, attempt_id: attemptId,
      }) });
      await openUnit(currentId, activeTrack, { history: "none", focus: false, feedback: `Текущая попытка изменена: ${attemptId}.` });
    });
  }
  function unitHash(id) { return `#/unit/${encodeURIComponent(id)}`; }
  function unitFromHash() {
    const match = /^#\/unit\/([^/?#]+)/.exec(location.hash || "");
    return match ? decodeURIComponent(match[1]) : null;
  }
  function clearJobResult() {
    activeJob = null; activeJobKind = null; activeJobState = null; lastLogText = null;
    if (!replayId) localStorage.removeItem("smartrain-learn-active-job");
    resultFiles.releaseImages(); clearResultPanels();
    setJobSummary("Результаты появятся после запуска или проверки.");
  }
  async function restoreUnitLatestJob(unit) {
    if (isRunning(activeJobState)) return;
    if (!unit.latest_job) { clearJobResult(); return; }
    await showSavedJob(unit.latest_job.job_id, loadSequence);
  }

  async function openUnit(id, track = activeTrack, options = {}) {
    $("lesson-error").hidden = true;
    const sequence = ++loadSequence;
    setUnitLoading(true); updateActionAvailability();
    try {
      await loadUnit(id, track, sequence, options);
    } finally {
      // Only the newest open may unlock the lesson; an older one was superseded.
      if (sequence === loadSequence) { setUnitLoading(false); updateActionAvailability(); }
    }
  }
  async function loadUnit(id, track, sequence, {
    start = navigation.start(), focusTask = false, history = "push", focus = true, feedback = "",
    part = id === currentId ? navigation.part : "theory", replay = null, file = null,
  } = {}) {
    // Поздний ответ с кодом предыдущего урока не должен перерисовать новый редактор.
    ++codeLoadSequence;
    currentId = id; currentPath = ""; currentConflict = null; codeMeta = { editable: false, sha256: "", path: "" };
    drafts.bind(null);
    editorController.setContent("", { editable: false });
    $("file-select").replaceChildren(); renderProjectPath(""); $("conflict-panel").hidden = true;
    // Opening the workspace already returns this unit, including its validated
    // attempts. Re-reading it here would scan the same dataset a second time.
    const { unit } = await scopedRequest(mainApi, replay, "/api/workspace", { method: "POST", body: JSON.stringify({ id, track }) });
    if (sequence !== loadSequence) return;
    replayId = replay;
    // Settle at the incoming lesson's start before the old content is replaced.
    if (focus && !focusTask && $("welcome").hidden) navigation.top(start);
    currentUnit = unit;
    if (history === "push" && unitFromHash() !== id) window.history.pushState({ unit: id }, "", unitHash(id));
    else if (history === "replace") window.history.replaceState({ unit: id }, "", unitHash(id));
    document.title = `${unit.title} — ${BASE_TITLE}`;
    titleEl.textContent = unit.title; introEl.textContent = unit.intro || unit.objective || "";
    $("unit-meta").textContent = [categoryNames[unit.category] || unit.category, unit.duration_minutes ? `≈ ${unit.duration_minutes} мин.` : ""].filter(Boolean).join(" · ");
    $("phase-badge").textContent = phaseLabel(unit);
    $("task-title").textContent = unit.interaction === "quiz" ? "Проверьте понимание" : unit.phase === "transfer" ? "Новый вариант" : "Практическое задание";
    // The catalog title already heads both parts. Keep the guided steps and links in the reading view.
    const body = unit.markdown.replace(/^# [^\n]+\n/, "");
    const reading = unit.interaction === "quiz" ? body.replace(/^## Практика$/m, "## Как пройти тест")
      : body.replace(/^## (?:Практика|Задание)[^\S\r\n]*\r?\n([\s\S]*?)(?=^##\s|(?![\s\S]))/m, (_, instructions) => {
        // Keep links to tools, but show the full task only on its practice tab.
        const actions = instructions.match(/^> \[!ACTION\].*(?:\r?\n>.*)*/gm) || [];
        return actions.length ? "## Как выполнить задание\n\n" + actions.join("\n\n") + "\n\n" : "";
      });
    const rendered = window.LearnLesson.renderMarkdown(mdEl, reading, {
      glossary: unit.glossary || {},
      predictAttempt: id === "ult_04_predict" ? unit.attempts?.find(a => a.active)?.id : null,
      showValidation: () => navigateToUnit("ult_03_val", { part: "theory" }).catch(showError),
    });
    window.LearnLesson.renderToc($("lesson-toc"), rendered.toc);
    selfCheck.render(unit);
    renderAssignment(unit);
    await renderCheckpointChoices(unit, sequence);
    if (sequence !== loadSequence) return;
    renderHints(unit); renderQuiz(quizEl, unit); renderRunPreview(unit); renderModelStatus(unit); renderAttempts(unit); renderStarterUpdate(unit);
    const quiz = unit.interaction === "quiz";
    document.querySelector(".results-card").classList.toggle("quiz-result-mode", quiz);
    $("jump-work").textContent = quiz ? "К вопросам" : "К редактору";
    $("workbench").hidden = quiz;
    $("quiz-actions").hidden = !quiz;
    $("btn-run").hidden = quiz || unit.project.run.kind === "none";
    $("btn-retrain").hidden = Boolean(unit.replay) || !unit.models?.length || quiz || unit.id === "st_04_train_cli" || Boolean(unit.selected_checkpoint);
    $("btn-check").textContent = "Проверить задание";
    $("btn-hint").hidden = quiz && !unit.hints_total;
    $("first-step").textContent = unit.requirements?.upgrade ? "Предыдущая попытка" : unit.first_step || "";
    renderRequirements(unit, id => showSavedJob(id, loadSequence).catch(showError));
    $("result-location").textContent = unit.result_location || "";
    $("more-actions").open = false;
    if (quiz) { editorController.setContent("", { editable: false }); codeMeta = { editable: false, sha256: "", path: "" }; }
    else await loadCode(file, sequence);
    if (sequence !== loadSequence) return;
    await refreshCatalog();
    if (sequence !== loadSequence) return;
    navigation.setLesson(id, catalogUnits, focusTask || codeMeta.draft ? "practice" : part);
    await restoreUnitLatestJob(unit);
    if (sequence !== loadSequence) return;
    // The message is set once, by the open that finished last: an action's own result wins over the default.
    setFeedback(feedback || "");
    setExternalStatus("");
    if (!$("welcome").hidden) { updateActionAvailability(); return; }
    if (focusTask) {
      $("btn-check-quiz").focus({ preventScroll: true });
    } else if (focus) {
      navigation.top(start);
    }
    updateActionAvailability();
  }

  async function saveCode({ allowConflict = false } = {}) {
    await drafts.flush();
    if (!currentId || !codeMeta.editable || !isDirty()) return true;
    const meta = codeMeta, content = editor.value, unit = currentId, file = currentPath;
    const matches = () => currentId === unit && currentPath === file && codeMeta === meta;
    setSaveState("Сохранение…");
    try {
      const saved = await api("/api/code/save", { method: "POST", body: JSON.stringify({
        id: currentId, track: activeTrack, path: currentPath, content, expected_sha256: meta.sha256,
        editor_token: meta.editor_token,
      }) });
      if (!matches()) return false;
      codeMeta = Object.assign({}, meta, saved, {content, draft: null}); editorController.acceptCurrent(content);
      drafts.bind(codeMeta, currentId, activeTrack);
      $("conflict-panel").hidden = true; currentConflict = null; updateDirty();
      try {
        const seq = loadSequence, savedMeta = codeMeta;
        const updated = await api(`/api/unit?id=${encodeURIComponent(currentId)}&track=${encodeURIComponent(activeTrack)}`);
        if (seq !== loadSequence || codeMeta !== savedMeta) return false;
        currentUnit = updated;
        $("phase-badge").textContent = phaseLabel(currentUnit);
        if (["real", "independent"].includes(currentUnit.category)) renderAssignment(currentUnit);
        else renderStages(currentUnit);
        renderAttempts(currentUnit); renderRequirements(currentUnit, id => showSavedJob(id, loadSequence).catch(showError));
        await refreshCatalog();
      } catch (_) { /* The save is committed; status refresh can happen on the next action. */ }
      return true;
    } catch (error) {
      if (!matches()) return false;
      if (error.status === 409 && error.data?.current_sha256) {
        currentConflict = error.data; $("conflict-panel").hidden = false;
        $("conflict-message").textContent = `На диске сохранена другая версия файла «${error.data.path}». Черновик в редакторе оставлен без изменений.`;
        setSaveState("Конфликт сохранения");
        navigation.contents.close();
        hideWelcome();
        navigation.show("practice", $("conflict-panel"));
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
      displayCode(latest);
      setFeedback("Файл изменился извне. Перед действием загружена актуальная версия.");
    }
  }
  async function prepareAction() {
    if (!await saveCode({ allowConflict: true })) return false;
    await refreshCleanFile();
    return true;
  }
  async function navigateToUnit(id, options = {}) {
    const start = $("welcome").hidden ? navigation.start() : 0;
    navigation.contents.close();
    if (!$("welcome").hidden) hideWelcome();
    if (id === currentId && !replayId) {
      if (options.history !== "none" && unitFromHash() !== id) window.history.pushState({ unit: id }, "", unitHash(id));
      navigation.top(start);
      return;
    }
    // From the click on, the previous lesson's buttons must not act: saving its draft is still in progress.
    const sequence = loadSequence;
    setUnitLoading(true); updateActionAvailability();
    let opened = false;
    try {
      if (replayId) {
        if (isJobBusy()) return;
        await drafts.flush();
      } else if (!await prepareAction()) return;
      opened = true;
      await openUnit(id, activeTrack, { ...options, start });
    } finally {
      if (!opened && sequence === loadSequence) { setUnitLoading(false); updateActionAvailability(); }
    }
  }
  // ------------------------------------------------------------------ jobs
  async function startJob(kind, demoId = null, modelName = null, force = false, mode = "full") {
    if (!currentId || unitLoading) return;
    if (kind === "check" && currentUnit && currentUnit.interaction === "quiz") {
      const questions = Array.from(quizEl.querySelectorAll("fieldset.quiz-question"));
      const missing = questions.filter((fieldset) => !fieldset.querySelector("input:checked"));
      if (missing.length) {
        questions.forEach((fieldset) => fieldset.classList.toggle("is-missing", missing.includes(fieldset)));
        showQuizNotice(remainingText(missing.length), "incomplete");
        missing[0].querySelector("input")?.focus();
        return;
      }
      questions.forEach((fieldset) => fieldset.classList.remove("is-missing"));
    }
    await withActionLock(async () => {
      if (!await prepareAction()) return;
      setFeedback("");
      if (currentUnit.interaction === "quiz" && kind === "check") showQuizNotice("Проверяем ответы…", "running");
      else setJobSummary(kind === "run" ? "Запускаем программу…" : "Подготовка…", "running");
      const body = { kind, id: currentId, track: activeTrack };
      if (kind === "experiment") {
        body.source_job_id = currentUnit.experiment_baseline.job_id;
        body.baseline_sha256 = currentUnit.experiment_baseline.sha256;
      }
      if (kind === "check") { body.task_id = currentUnit.task_id; if (currentUnit.interaction === "quiz") body.answers = quizAnswers(quizEl); }
      if (kind === "run" && currentId === "project_capstone") {
        body.project_mode = mode;
        if (mode === "analyze") body.source_job_id = currentUnit.project_runs.full.job_id;
      }
      if (force) body.force_retrain = true;
      if (kind === "demo") body.demo_id = demoId;
      if (kind === "prepare") body.model_name = modelName;
      const forecast = currentId === "ult_04_predict" ? window.LearnLesson.currentForecast(mdEl) : null;
      const job = await api("/api/jobs", { method: "POST", body: JSON.stringify(body) });
      if (forecast) window.LearnLesson.recordForecast(job.job_id, forecast);
      resultFiles.releaseImages();
      activeJob = job.job_id; activeJobKind = job.kind; activeJobState = job.state; lastLogText = null;
      if (!replayId) localStorage.setItem("smartrain-learn-active-job", activeJob);
      $("job-diagnosis").hidden = true; $("metric-summary").replaceChildren();
      renderJob(job);
      if (kind === "demo" || currentUnit.interaction !== "quiz") {
        showResultTab("output");
        $("results-card").scrollIntoView({ block: "start", behavior: "smooth" });
      }
      pollJob(activeJob);
    });
  }

  function renderLog(text, isQuiz) {
    const importantFilter = $("log-important");
    const result = renderJobLog({
      text, isQuiz, importantOnly: importantFilter.checked, lastText: lastLogText,
      force: Boolean(importantFilter.dataset.changed), logElement: logEl,
      summaryElement: $("log-summary"), createNode: make,
    });
    if (!isQuiz) {
      lastLogText = result.lastText;
      delete importantFilter.dataset.changed;
    }
  }

  function openDiagnosticSource(item, showSaved) {
    const sequence = loadSequence;
    let selected = false;
    withActionLock(async () => {
      if (isDirty() || !currentUnit.project?.editable_files?.includes(item.file)) return showSaved();
      const loaded = await loadCode(item.file, sequence, item.sha256);
      if (sequence !== loadSequence) return;
      if (!loaded || currentPath !== item.file || codeMeta.sha256 !== item.sha256) return showSaved();
      const rows = editor.value.split("\n");
      const line = item.line || 1;
      if (!Number.isInteger(line) || line < 1 || line > rows.length) return showSaved();
      const start = rows.slice(0, line-1).reduce((n, row) => n + row.length + 1, 0);
      editor.setSelectionRange(start, start + rows[line-1].length);
      selected = true;
      editor.scrollTop = Math.max(0, (line - 3) * parseFloat(getComputedStyle(editor).lineHeight));
      editor.scrollIntoView({block: "center"});
    }).then(() => { if (selected && sequence === loadSequence) editor.focus(); })
      .catch(showSaved);
  }

  function renderJob(job, restoring = false) {
    const previousState = activeJobState;
    if ($("job-technical").dataset.jobId !== job.job_id) $("job-technical").open = false;
    $("job-technical").dataset.jobId = job.job_id || "";
    activeJobKind = job.kind; activeJobState = job.state;
    const stateLabel = jobStateLabel(job);
    const phaseSuffix = job.phase === "transfer" ? " · новый вариант" : job.phase === "practice" ? " · практика" : "";
    $("job-state").textContent = `${stateLabel}${phaseSuffix}`;
    $("job-display-context").textContent = jobContextText(job, catalogUnits,
      lastProgress && lastProgress.attempts && lastProgress.attempts[`${job.track}:${job.unit_id}`] || []);
    $("job-context").textContent = [job.unit_id, job.track, job.attempt_id, job.job_id].filter(Boolean).join(" · ");
    $("job-meta").textContent = jobMetaText(job);
    const result = job.result || {};
    const isQuiz = Boolean(job.kind === "check" && result.kind === "quiz"
      && job.unit_id === currentId && job.track === activeTrack);
    document.querySelector(".results-card").classList.toggle("quiz-result-mode", isQuiz);
    renderLog(job.log || (job.detail || "Ожидание вывода…"), isQuiz);
    const quizUnit = Boolean(currentUnit && currentUnit.interaction === "quiz");
    renderProgress(job, { isQuiz: quizUnit });
    $("stdin-form").hidden = Boolean(job.project_mode) || !(job.kind === "run" && job.state === "running");
    const activeAttemptId = currentUnit && (currentUnit.attempts || []).find((item) => item.active)?.id;
    const sameAttempt = job.unit_id === currentId && job.track === activeTrack && job.attempt_id === activeAttemptId;
    const summary = jobSummary(job, { sameAttempt, hasTransfer: currentUnit ? Boolean(currentUnit.has_transfer) : undefined });
    setJobSummary(summary.text, summary.state);
    if (sameAttempt && !isRunning(job.state) && (job.kind === "probe" || job.kind === "check") &&
        currentUnit.project?.editable_files?.includes("solution.py")) {
      const isCode = job.kind === "probe" || result.diagnostics?.some(item => item.file === "solution.py") || /solution\.py/.test(job.detail || "");
      if (isCode) $("job-summary").dataset.source = "solution.py";
    }
    $("job-state").hidden = !isQuiz && (isRunning(job.state) || ["passed", "cancelled"].includes(job.state));
    if (sameAttempt && job.project_mode !== "full" && job.kind === "run" && job.state === "passed" && !job.artifacts_removed_at &&
        (!currentUnit.mastered || currentUnit.needs_recheck) && job.phase === currentUnit.phase) {
      const check = make("button", "secondary", "Проверить задание");
      check.type = "button";
      check.onclick = () => $("btn-check").click();
      $("job-summary").append(" ", check);
    }
    renderDiagnosis(job, { isQuiz: quizUnit,
      openSource: sameAttempt && !result.stale && (job.replay_id || null) === replayId ? openDiagnosticSource : null,
      commonErrorsLink: hasLessonHeading("Типичные ошибки") ? () => scrollToLessonHeading("Типичные ошибки") : null });
    if (result.kind === "demo" && result.report) renderDemoReport(result.report);
    if (isQuiz && sameAttempt && !restoring) {
      if (isRunning(job.state) && !quizEl.querySelector(".quiz-outcome.running")) {
        showQuizNotice(`Проверяем ответы на ${currentUnit && currentUnit.quiz_questions ? currentUnit.quiz_questions.length : "все"} вопросов…`, "running");
      } else if (job.result?.editorial_version === currentUnit.quiz_editorial_version &&
                 Array.isArray(job.result.diagnostics) &&
                 job.result.diagnostics.every(item => quizAnswers(quizEl)[item.question_id] === item.selected)) {
        renderQuizDiagnostics(quizEl, job.result.diagnostics);
        const attemptId = currentUnit && (currentUnit.attempts || []).find((item) => item.active)?.id;
        renderQuizOutcome(quizEl, job.result, { sameAttempt: job.result.attempt_id === attemptId, hasTransfer: Boolean(currentUnit && currentUnit.has_transfer) });
      }
    }
    if (isRunning(previousState) && !isRunning(job.state)) notifyFinished(job, stateLabel);
    updateActionAvailability();
  }
  function notifyFinished(job, label) {
    if (!document.hidden) return;
    document.title = `${job.state === "passed" ? "✓" : "✗"} ${label} — ${BASE_TITLE}`;
  }

  async function refreshCurrentUnitAfterCheck() {
    const sequence = loadSequence, requestedId = currentId;
    const previousPhase = currentUnit && currentUnit.phase;
    const unit = await api(`/api/unit?id=${encodeURIComponent(currentId)}&track=${encodeURIComponent(activeTrack)}`);
    if (sequence !== loadSequence || currentId !== requestedId) return false;
    currentUnit = unit;
    $("phase-badge").textContent = phaseLabel(unit, isDirty());
    $("task-title").textContent = unit.phase === "transfer" ? "Новый вариант" : "Практическое задание";
    renderAssignment(unit);
    await renderCheckpointChoices(unit, sequence);
    if (sequence !== loadSequence) return;
    renderHints(unit); renderAttempts(unit); renderStarterUpdate(unit); renderRequirements(unit, id => showSavedJob(id, loadSequence).catch(showError));
    if (previousPhase !== unit.phase && !isDirty()) await loadCode(null, sequence);
    return previousPhase !== unit.phase;
  }
  function pollJob(jobId) {
    if (pollTimer) clearTimeout(pollTimer);
    async function poll() {
      try {
        const job = await api(`/api/jobs/${encodeURIComponent(jobId)}`);
        if (jobId !== activeJob) return;
        renderJob(job);
        if (isRunning(job.state)) { pollTimer = setTimeout(poll, 400); return; }
        pollTimer = null; if (!replayId) localStorage.removeItem("smartrain-learn-active-job");
        const result = job.result || {};
        const isQuiz = job.kind === "check" && result.kind === "quiz"
          && job.unit_id === currentId && job.track === activeTrack;
        if (!isQuiz) setFeedback("");
        if (job.kind === "prepare" && job.unit_id === currentId) {
          const seq = loadSequence;
          const updated = await api(`/api/unit?id=${encodeURIComponent(currentId)}&track=${encodeURIComponent(activeTrack)}`);
          if (seq !== loadSequence || activeJob !== jobId) return;
          currentUnit = updated;
          renderStages(currentUnit);
          renderModelStatus(currentUnit);
        }
        if ((job.project_mode || (job.kind === "run" && ["real", "independent"].includes(currentUnit?.category))
            || (currentId === "ult_02_train" && ["run", "experiment"].includes(job.kind)))
            && job.unit_id === currentId && job.track === activeTrack) {
          await refreshCurrentUnitAfterCheck();
          updateActionAvailability();
        }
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
        if (phaseChanged && !currentUnit.mastered) {
          setJobSummary("Практика пройдена.", "passed");
          const jump = make("button", "secondary", "Открыть новый вариант"); jump.type = "button";
          jump.addEventListener("click", () => document.querySelector(".task-card").scrollIntoView({ block: "start", behavior: "smooth" }));
          $("job-summary").append(" ", jump);
        }
        if (!isQuiz && job.kind !== "prepare") await refreshResultFiles(jobId, job);
      } catch (error) {
        $("job-state").textContent = "Переподключение";
        const message = `Сервис недоступен: ${error.message}. Если сервис перезапускался, обновите вкладку.`;
        if (currentUnit && currentUnit.interaction === "quiz") showQuizNotice(message);
        else { setFeedback(""); setJobSummary(message, "failed"); }
    if (error.code === "dataset_profile_mismatch") {
      const button = make("button", "secondary", "Создать новую попытку под выбранное устройство"); button.type = "button";
      button.addEventListener("click", () => $("btn-new-attempt").click()); $("job-summary").append(button);
    }
        if (!service.restarted) pollTimer = setTimeout(poll, 1500);
      }
    }
    poll();
  }

  // ------------------------------------------------------------------ results, metrics (U18, U19)
  async function refreshResultFiles(jobId, job = null) {
    const ticket = resultFiles.releaseImages();
    const empty = "Для этого задания нет числовых метрик.";
    $("metric-preview").textContent = empty;
    try {
      const data = await api("/api/results/" + encodeURIComponent(jobId) + "/files");
      if (!resultFiles.current(ticket) || data.unit_id !== currentId) return;
      resultFiles.renderList(data);
      await metricsRenderer.renderSummary(data.files || [], jobId, job, $("metric-summary"));
      if (resultFiles.current(ticket) && $("metric-summary").childElementCount) $("metric-preview").textContent = "";
    } catch (error) {
      if (resultFiles.current(ticket)) $("file-preview").textContent = job?.artifacts_removed_at ?
        "Файлы результата удалены." : error.message;
    }
  }
  // ------------------------------------------------------------------ conflicts and errors
  async function chooseDiskVersion() {
    if (!currentConflict && !isDirty()) return;
    await drafts.discard();
    const code = await api(`/api/code?id=${encodeURIComponent(currentId)}&track=${encodeURIComponent(activeTrack)}&path=${encodeURIComponent(currentPath)}`);
    displayCode(code);
    setFeedback("Загружена актуальная версия файла с диска.");
  }
  async function branchDraft() {
    if (!currentConflict) return;
    await drafts.flush();
    const result = await api("/api/new-attempt", { method: "POST", body: JSON.stringify({
      id: currentId, track: activeTrack, path: currentPath, content: editor.value,
      expected_sha256: codeMeta.sha256, editor_token: codeMeta.editor_token,
    }) });
    $("conflict-panel").hidden = true; currentConflict = null;
    await openUnit(currentId, activeTrack, { history: "none", feedback: `Черновик сохранён как новая попытка ${result.attempt_id}.` });
  }
  function showError(error) {
    if (error && error.offline) return;
    const message = error.message || String(error);
    if (navigation.part === "theory") {
      const alert = $("lesson-error");
      alert.textContent = message;
      alert.hidden = false;
      alert.scrollIntoView({block: "nearest"});
      return;
    }
    if (currentUnit && currentUnit.interaction === "quiz") showQuizNotice(message);
    else { setFeedback(""); setJobSummary(message, "failed"); }
    if (error.code === "dataset_profile_mismatch") {
      const button = make("button", "secondary", "Создать новую попытку под выбранное устройство"); button.type = "button";
      button.addEventListener("click", () => $("btn-new-attempt").click()); $("job-summary").append(button);
    }
  }

  // ------------------------------------------------------------------ start
  bindStoragePanel({ api, onReplaysRemoved: async () => {
    if (replayId) await switchReplay(null);
    else if (currentUnit) {
      const unit = await api("/api/unit?id=" + encodeURIComponent(currentId) + "&track=" + encodeURIComponent(activeTrack));
      currentUnit.stages = unit.stages; renderStages(currentUnit);
    }
  }, onRemoved: async ids => {
    if (ids.includes(activeJob)) {
      resultFiles.releaseImages();
      $("file-preview").textContent = $("metric-preview").textContent = "Файлы результата удалены.";
      setJobSummary("Файлы результата удалены.");
    }
    const previous = currentUnit;
    if (previous) {
      const unit = await api("/api/unit?id=" + encodeURIComponent(currentId) + "&track=" + encodeURIComponent(activeTrack));
      if (previous === currentUnit) { currentUnit.attempts = unit.attempts; renderAttempts(currentUnit); }
    }
  }});

  $("btn-reset-progress").onclick = async () => {
    const status = $("reset-status");
    if (isJobBusy() || unitLoading) { status.textContent = "Дождитесь завершения задания."; return; }
    if (!window.confirm("Сбросить прогресс всего курса? Зачёты, ответы и подсказки будут сброшены во всех профилях. Проекты, попытки, результаты и модели сохранятся. Будет создана резервная копия прогресса.")) return;
    $("btn-reset-progress").disabled = true;
    try {
      if (currentUnit && !await prepareAction()) return;
      await api("/api/progress/reset", {method:"POST", body:JSON.stringify({confirm:true})});
      window.history.replaceState(null, "", window.location.pathname + window.location.search);
      window.location.reload();
    } catch (error) { status.textContent = error.message; }
    finally { $("btn-reset-progress").disabled = false; }
  };

  async function initialize() {
    await bindProfile(api, {
      beforeEdit: drafts.flush,
      afterEdit: async () => { if (codeMeta.editable) await loadCode(currentPath); },
    });
    const progress = await api("/api/progress"); activeTrack = progress.track || "operator";
    skillNames = progress.skill_names || {};
    const status = await api("/api/status"); service.instance = status.instance_id || "";
    service.resetAt = status.reset_at || 0;
    service.reference = status.reference || null;
    $("service-id").textContent = `${status.instance_id} · ${status.ui_version}`;
    const pathWarning = status.paths && !status.paths.ok ? status.paths.message : "";
    $("path-warning").textContent = pathWarning || ""; $("path-warning").hidden = !pathWarning;
    let startupJob = null;
    const storedJobId = localStorage.getItem("smartrain-learn-active-job");
    if (storedJobId) {
      try {
        const savedJob = await api(`/api/jobs/${encodeURIComponent(storedJobId)}`);
        if (isRunning(savedJob.state)) startupJob = savedJob;
        else localStorage.removeItem("smartrain-learn-active-job");
      } catch (error) {
        if (error.status === 404) localStorage.removeItem("smartrain-learn-active-job");
        else throw error;
      }
    }
    if (!startupJob) {
      const recentJobs = await api("/api/jobs?limit=100");
      startupJob = (recentJobs.jobs || []).find((job) => isRunning(job.state)) || null;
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
    const part = history.state?.unit === initial ? history.state.part : undefined;
    if (initial) await openUnit(initial, activeTrack, { history: "replace", focus: !fresh, part });
    if (startupJob) {
      renderJob(startupJob);
      if (isRunning(startupJob.state)) pollJob(startupJob.job_id);
      else if ((startupJob.result || {}).kind !== "quiz") await refreshResultFiles(startupJob.job_id, startupJob);
    }
    setInterval(heartbeat, 5000);
  }

  mdEl.addEventListener("click", event => {
    const button = event.target.closest("[data-lesson-action]");
    if (!button) return;
    const action = button.dataset.lessonAction;
    let destination;
    if (action === "editor") destination = editor;
    else if (action === "check") destination = $("btn-check");
    else if (action === "quiz") destination = quizEl.querySelector("input");
    else {
      showResultTab(action);
      destination = $("tab-" + action);
    }
    if (!destination) return;
    navigation.openPractice(destination, button);
  });
  $("btn-save").addEventListener("click", () => withActionLock(() => saveCode()).catch(showError));
  $("btn-probe").addEventListener("click", () => startJob("probe").catch(showError));
  $("btn-analyze").addEventListener("click", () => startJob("run", null, null, false, "analyze").catch(showError));
  $("btn-upgrade").addEventListener("click", () => withActionLock(async () => {
    if (!await prepareAction()) return;
    const seq = loadSequence;
    const body = {id: currentId, track: activeTrack, attempt_id: currentUnit.attempts.find(a => a.active)?.id};
    const request = extra => api("/api/attempts/upgrade", {method:"POST", body:JSON.stringify({...body, ...extra})});
    const plan = await request({preview:true});
    if (seq !== loadSequence) return;
    const rows = currentId === "project_capstone" ? ["Напишите собственную программу с двумя режимами."] :
      ["practice", "transfer"].map((key, index) => (index ? "Новый вариант" : "Практика") +
        (plan.earned[key] ? " — зачтено" : " — повторить. " + plan.missing[key]));
    if (!window.confirm([...rows, "Начать обновлённое задание в новой попытке? История сохранится."].join("\n"))) return;
    await request({preview:false, plan:plan.plan});
    if (seq === loadSequence) await openUnit(currentId, activeTrack, {history:"none", feedback:"Открыто обновлённое задание."});
  }).catch(showError));
  $("btn-retrain").addEventListener("click", () => startJob("run", null, null, true).catch(showError));
  $("btn-run").addEventListener("click", () => startJob("run").catch(showError));
  $("btn-check").addEventListener("click", () => startJob("check").catch(showError));
  $("btn-check-quiz").addEventListener("click", () => startJob("check").catch(showError));
  $("btn-stop").addEventListener("click", async () => { if (!activeJob || !isRunning(activeJobState)) return; $("btn-stop").disabled = true; try { const job = await api(`/api/jobs/${encodeURIComponent(activeJob)}/cancel`, { method: "POST", body: "{}" }); renderJob(job); } catch (error) { showError(error); } finally { updateActionAvailability(); } });
  $("btn-self-check").addEventListener("click", () => selfCheck.submit());
  $("btn-hint").addEventListener("click", async () => withActionLock(async () => {
    const id = currentId, track = activeTrack, sequence = loadSequence;
    try { await saveCode({ allowConflict: true }); if (currentConflict) return;
      await api("/api/hint", { method: "POST", body: JSON.stringify({ id, track }) });
      const unit = await api(`/api/unit?id=${encodeURIComponent(id)}&track=${encodeURIComponent(track)}`);
      // The learner may have opened another lesson meanwhile: never draw its hints over the new one.
      if (sequence !== loadSequence || id !== currentId) return;
      currentUnit = unit; renderHints(currentUnit); renderStages(currentUnit);
    } catch (error) { showError(error); }
  }));
  $("btn-open-folder").addEventListener("click", () => withActionLock(async () => {
    if (!await prepareAction()) return;
    const result = await api("/api/project/open", { method: "POST", body: JSON.stringify({
      id: currentId, track: activeTrack, attempt_id: currentUnit.attempts.find(a => a.active)?.id,
    }) });
    setExternalStatus(!result.opened ? `Проверьте путь в Проводнике: ${result.path}`
      : result.foreground === false ? `Переключитесь в Проводник через Alt+Tab. ${result.path}`
      : `Папка урока: ${result.path}`);
  }).catch((error) => { showError(error); setExternalStatus(error.message, "error"); }));
  $("btn-copy-path").addEventListener("click", async () => {
    const full = $("project-path").dataset.full || "";
    try { await navigator.clipboard.writeText(full); setExternalStatus(`Путь скопирован: ${full}`, "success"); }
    catch (_) { setExternalStatus(`Скопируйте путь вручную: ${full}`); }
  });
  $("btn-open-editor").addEventListener("click", () => withActionLock(async () => {
    if (!await prepareAction()) return;
    const result = await api("/api/open", { method: "POST", body: JSON.stringify({
      id: currentId, track: activeTrack, path: currentPath, attempt_id: currentUnit.attempts.find(a => a.active)?.id,
    }) });
    setExternalStatus(`Файл открыт в ${result.editor}: ${result.path}`, "success");
  }).catch((error) => { showError(error); setExternalStatus(error.message, "error"); }));
  $("btn-new-attempt").addEventListener("click", () => {
    if (!window.confirm("Начать новую попытку с чистого стартера? Текущие файлы останутся в папке прежней попытки.")) return;
    withActionLock(async () => { if (await prepareAction()) { await api("/api/new-attempt", { method: "POST", body: JSON.stringify({ id: currentId, track: activeTrack }) }); await openUnit(currentId, activeTrack, { history: "none", feedback: "Начата новая попытка." }); } }).catch(showError);
  });
  $("btn-load-disk").addEventListener("click", () => withActionLock(chooseDiskVersion).catch(showError));
  $("btn-discard-draft").addEventListener("click", () => withActionLock(chooseDiskVersion).catch(showError));
  $("btn-branch-draft").addEventListener("click", () => withActionLock(branchDraft).catch(showError));
  $("file-select").addEventListener("change", (event) => withActionLock(async () => { if (await prepareAction()) await loadCode(event.target.value); }).catch(showError));
  $("stdin-form").addEventListener("submit", async (event) => { event.preventDefault(); if (!activeJob || activeJobKind !== "run" || activeJobState !== "running" || $("stdin-form").hidden) return; try { await api(`/api/jobs/${encodeURIComponent(activeJob)}/input`, { method: "POST", body: JSON.stringify({ value: $("stdin-value").value }) }); $("stdin-value").value = ""; } catch (error) { showError(error); } });

  bindResultTabs();
  $("log-important").addEventListener("change", () => { $("log-important").dataset.changed = "1"; renderLog(lastLogText || "", false); });

  initTheme();
  $("btn-welcome").addEventListener("click", showWelcome);
  $("btn-welcome-close").addEventListener("click", () => {
    hideWelcome();
    window.scrollTo({ top: welcomePosition, behavior: "instant" });
    $("part-" + navigation.part).focus({preventScroll:true});
  });
  $("btn-welcome-start").addEventListener("click", () => {
    const first = catalogUnits[0];
    if (first) navigateToUnit(first.id).catch(showError);
  });
  window.addEventListener("popstate", () => {
    const id = unitFromHash();
    if (id && catalogUnits.some((unit) => unit.id === id)) navigateToUnit(id, { history: "none", part: history.state?.part }).catch(showError);
  });
  document.addEventListener("visibilitychange", () => { if (!document.hidden && currentUnit) document.title = `${currentUnit.title} — ${BASE_TITLE}`; });
  window.addEventListener("beforeunload", event => {
    if (!drafts.pending()) return;
    drafts.storeNow();
    event.preventDefault(); event.returnValue = "";
  });
  initialize().catch(showError);
})();
