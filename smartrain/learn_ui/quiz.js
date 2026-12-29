// Lesson quizzes and the self-check card (E5: split out of app.js).
import { $, make } from "./dom.js";

export function contextKey(unit) {
  const version = unit.self_check?.editorial_version ?? unit.quiz_editorial_version;
  return `learn-answers-${unit.quiz_context}-${version}`;
}

// Reproducible Fisher–Yates permutation. Option IDs stay unchanged for grading.
export function orderedOptions(unit, question) {
  let seed = 2166136261;
  for (const ch of contextKey(unit) + question.id) seed = Math.imul(seed ^ ch.charCodeAt(0), 16777619);
  const items = [...question.options];
  for (let i = items.length - 1; i > 0; i--) {
    seed ^= seed << 13; seed ^= seed >>> 17; seed ^= seed << 5;
    const j = Math.floor((seed >>> 0) * (i + 1) / 4294967296);
    [items[i], items[j]] = [items[j], items[i]];
  }
  return items;
}

export function renderQuizStimuli(target, questions, stimuli) {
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

export function quizFeedbackText(item) {
  if (item.correct === null) return "Ответ не выбран.";
  if (!item.correct) return item.hint || "Вернитесь к примеру в уроке.";
  const norm = (text) => String(text || "").trim().replace(/[.!?]+$/, "").toLowerCase();
  const extra = norm(item.explanation) !== norm(item.selected_text) ? item.explanation : "";
  return extra ? "Верно. " + extra : "Верно.";
}

function feedback(fieldset, item, review) {
  fieldset.querySelector(".quiz-feedback")?.remove();
  const node = make("div", "quiz-feedback " + (item.correct ? "correct" : "incorrect"), quizFeedbackText(item));
  if (item.correct === false && review) {
    const button = make("button", "link-button", "Показать разбор");
    button.type = "button";
    const details = make("div");
    button.onclick = async () => {
      button.disabled = true;
      try {
        const data = await review(item.question_id);
        if (!node.isConnected) return;
        details.replaceChildren(make("p", "", data.reason), make("strong", "", data.answer), make("p", "", data.explanation));
        button.remove();
      } catch (error) {
        details.textContent = error.message;
        button.disabled = false;
      }
    };
    node.append(" ", button, details);
  }
  fieldset.append(node);
}

export function remainingText(n) {
  return "Осталось ответить на " + n + " " + (n === 1 ? "вопрос." : n < 5 ? "вопроса." : "вопросов.");
}

function score(result) {
  const items = result.diagnostics;
  const count = items.filter(item => item.correct).length;
  return count + " из " + items.length + " верно.";
}

export function quizOutcomeText(result, { sameAttempt, hasTransfer }) {
  if (result.stale) return "Проверка устарела. Отправьте ответы ещё раз.";
  if (!sameAttempt) return "Результат сохранён в предыдущей попытке.";
  if (!result.ok) return score(result);
  if (result.phase === "practice" && hasTransfer) return "Практика пройдена.";
  return score(result) + " Урок освоен.";
}

export function showQuizNotice(quizEl, message, state = "failed") {
  quizEl.querySelector(".quiz-outcome")?.remove();
  const banner = make("div", "quiz-outcome " + state, message);
  banner.setAttribute("role", "status");
  quizEl.append(banner);
}

export function renderQuizOutcome(quizEl, result, context) {
  showQuizNotice(quizEl, quizOutcomeText(result, context), result.ok && !result.stale ? "passed" : "failed");
  if (!result.ok) linkErrors(quizEl, quizEl.querySelector(".quiz-outcome"));
}

function linkErrors(list, target) {
  const fields = [...list.querySelectorAll("fieldset")];
  const errors = fields.filter(field => field.querySelector(".quiz-feedback.incorrect"));
  if (!errors.length) return;
  const links = make("span", "quiz-links");
  errors.forEach(field => {
    const number = fields.indexOf(field) + 1;
    const jump = make("button", "link-button", "Вопрос " + number);
    jump.type = "button";
    jump.setAttribute("aria-label", "Перейти к вопросу " + number);
    jump.onclick = () => {
      field.scrollIntoView({block: "center"});
      field.querySelector(":checked")?.focus({preventScroll: true});
    };
    const row = make("span", "quiz-link-row");
    const explanation = field.querySelector(".quiz-feedback.incorrect").firstChild?.textContent || "";
    row.append(jump, make("span", "", explanation));
    links.append(row);
  });
  target.append(links);
}

export function quizAnswers(list) {
  return Object.fromEntries([...list.querySelectorAll("fieldset")].flatMap(field => {
    const selected = field.querySelector(":checked");
    return selected ? [[field.dataset.question, selected.value]] : [];
  }));
}

export function renderQuizDiagnostics(list, items, review) {
  const draft = readDraft(list.dataset.draftKey);
  if (!review && items.length && items.every(item => draft[item.question_id] === item.selected))
    localStorage.removeItem(list.dataset.draftKey);
  const byId = new Map(items.map(item => [item.question_id, item]));
  for (const field of list.querySelectorAll("fieldset")) {
    const item = byId.get(field.dataset.question);
    if (item && field.querySelector(":checked")?.value === item.selected) feedback(field, item, review);
  }
}

function readDraft(key) {
  try { return JSON.parse(localStorage.getItem(key)) || {}; }
  catch { return {}; }
}

function renderQuestions(list, unit, data, result, changed) {
  const key = contextKey(unit);
  list.dataset.draftKey = key;
  const draft = readDraft(key);
  let dirty = false;
  const prior = new Map((result?.diagnostics || []).map(item => [item.question_id, item.selected]));
  renderQuizStimuli(list, data.questions, data.stimuli);
  data.questions.forEach((question, index) => {
    const field = make("fieldset", "quiz-question");
    field.dataset.question = question.id;
    field.append(make("legend", "", (index + 1) + ". " + question.prompt));
    orderedOptions(unit, question).forEach(option => {
      const label = make("label", "quiz-option");
      const input = make("input");
      input.type = "radio";
      input.name = (unit.self_check ? "self-" : "") + question.id;
      input.value = option.id;
      input.checked = (draft[question.id] ?? prior.get(question.id)) === option.id;
      if (input.checked && prior.get(question.id) !== option.id) dirty = true;
      label.append(input, make("span", "", option.text));
      field.append(label);
    });
    field.onchange = () => {
      localStorage.setItem(key, JSON.stringify(quizAnswers(list)));
      field.classList.remove("is-missing");
      field.querySelector(".quiz-feedback")?.remove();
      const missing = list.querySelectorAll(".is-missing").length;
      changed(missing ? remainingText(missing) : "Ответ изменён. Проверьте ещё раз.", missing);
    };
    list.append(field);
  });
  return dirty;
}

export function renderQuiz(list, unit) {
  list.replaceChildren();
  list.hidden = unit.interaction !== "quiz";
  if (list.hidden) return;
  const result = unit.quiz_history?.[unit.phase];
  list.append(make("p", "quiz-progress", "Все " + unit.quiz_questions.length + " вопросов"));
  const dirty = renderQuestions(list, unit, {questions: unit.quiz_questions, stimuli: unit.quiz_stimuli}, result,
    (text, missing) => showQuizNotice(list, text, missing ? "incomplete" : "running"));
  if (result) {
    renderQuizDiagnostics(list, result.diagnostics);
    if (!dirty) renderQuizOutcome(list, result, {sameAttempt: true, hasTransfer: unit.has_transfer});
  }
  if (dirty) showQuizNotice(list, "Ответ изменён. Проверьте ещё раз.", "running");
}

export function createSelfCheck({ api, getState, onScore }) {
  const button = $("btn-self-check"), list = $("self-check-questions"), target = $("self-check-result");
  let generation = 0, pending = false;
  function notice(text) {
    target.className = "self-check-result";
    target.textContent = text;
  }
  function showScore(result, unit) {
    renderQuizDiagnostics(list, result.diagnostics, question_id => api("/api/self-check/review", {
      method: "POST", body: JSON.stringify({id: unit.id, track: unit.track, question_id, submission_id: result.submission_id}),
    }));
    notice(score(result));
    if (result.ok) target.classList.add("passed");
    else linkErrors(list, target);
  }
  function render(unit) {
    generation++; pending = false;
    list.replaceChildren(); notice("");
    const data = unit.self_check;
    $("self-check").hidden = !data;
    if (!data) return;
    const dirty = renderQuestions(list, unit, data, data.last, notice);
    if (data.last) showScore(data.last, unit);
    if (dirty) notice("Ответ изменён. Проверьте ещё раз.");
  }
  async function submit() {
    const { unit, id, track, loading } = getState();
    if (pending || !unit?.self_check || loading) return;
    const answers = quizAnswers(list);
    const fields = [...list.querySelectorAll("fieldset")];
    const missing = fields.filter(field => !answers[field.dataset.question]);
    for (const field of fields) field.classList.toggle("is-missing", missing.includes(field));
    if (missing.length) {
      notice(remainingText(missing.length));
      missing[0].querySelector("input").focus();
      return;
    }
    const request = generation;
    pending = button.disabled = true;
    fields.forEach(field => { field.disabled = true; });
    try {
      const result = await api("/api/self-check", {method:"POST", body:JSON.stringify({id, track, answers})});
      if (request !== generation || getState().id !== id) return;
      if (JSON.stringify(readDraft(contextKey(unit))) === JSON.stringify(answers))
        localStorage.removeItem(contextKey(unit));
      unit.self_check.last = result;
      // The score links are usable as soon as they appear, even while the
      // navigation panel is still reloading the independent theory mark.
      fields.forEach(field => { field.disabled = false; });
      showScore(result, unit);
      await onScore?.();
    } catch (error) { if (request === generation) notice(error.message); }
    finally {
      if (request === generation) {
        pending = false; button.disabled = getState().loading;
        fields.forEach(field => { field.disabled = false; });
      }
    }
  }
  return {render, submit, busy: () => pending};
}
