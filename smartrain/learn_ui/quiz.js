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
  const answer = item.selected_text ? ` Ваш ответ: ${item.selected_text}.` : " Ответ не выбран.";
  const why = !item.correct && item.selected_why ? ` Почему нет: ${item.selected_why}` : "";
  const expected = item.expected_text ? ` Правильный ответ: ${item.expected_text}.` : "";
  return `${item.message || "Проверьте ответ."}${answer}${why}${expected} ${item.explanation || ""}`;
}

export function appendQuizFeedback(fieldset, item) {
  const state = item.correct === null ? "missing" : item.correct ? "correct" : "incorrect";
  fieldset.append(make("p", `quiz-feedback ${state}`, quizFeedbackText(item)));
}

export function renderQuiz(quizEl, unit) {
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
    orderedOptions(unit, question).forEach((option) => {
      const label = make("label", "quiz-option");
      const input = make("input"); input.type = "radio"; input.name = question.id; input.value = option.id;
      input.checked = Boolean(saved && saved.selected === option.id);
      label.append(input, make("span", "", option.text)); fieldset.append(label);
    });
    if (saved) appendQuizFeedback(fieldset, saved);
    quizEl.append(fieldset);
  });
}

export function showQuizNotice(quizEl, message, state = "failed") {
  const old = quizEl.querySelector(".quiz-outcome"); if (old) old.remove();
  const banner = make("div", `quiz-outcome ${state}`, message);
  banner.setAttribute("role", "status"); quizEl.prepend(banner);
}

export function renderQuizDiagnostics(quizEl, items) {
  items.forEach((item) => {
    if (item.question_id) {
      const question = quizEl.querySelector(`input[name="${CSS.escape(item.question_id)}"]`)?.closest("fieldset");
      if (question && !question.querySelector(".quiz-feedback")) appendQuizFeedback(question, item);
    }
  });
}

export function quizOutcomeText(result, { sameAttempt, hasTransfer }) {
  const passed = result.ok && !result.stale;
  const answerCount = (result.diagnostics || []).length;
  if (!passed) return result.stale ? "Проверка устарела. Отправьте ответы ещё раз." : "Проверка не пройдена. Исправьте ответы по пояснениям ниже.";
  if (!sameAttempt) return "Квиз пройден в предыдущей попытке. Результат не засчитывает текущую попытку.";
  return result.phase === "practice" && hasTransfer
    ? "Практика пройдена. Переходим к новому варианту задания."
    : `Навык подтверждён. Ответы на ${answerCount} вопросов и пояснения сохранены.`;
}

export function renderQuizOutcome(quizEl, result, context) {
  const old = quizEl.querySelector(".quiz-outcome"); if (old) old.remove();
  const banner = make("div", `quiz-outcome ${result.ok && !result.stale ? "passed" : "failed"}`, quizOutcomeText(result, context));
  banner.setAttribute("role", "status");
  quizEl.prepend(banner);
}

export function quizAnswers(quizEl) {
  const answers = {};
  quizEl.querySelectorAll("fieldset.quiz-question").forEach((fieldset) => {
    const selected = fieldset.querySelector("input:checked");
    if (selected) answers[selected.name] = selected.value;
  });
  return answers;
}

// Self-check before the practice: answers are scored by the server and do not change progress.
export function createSelfCheck({ api, getState, onError }) {
  const button = () => $("btn-self-check");
  function showScore(result) {
    const target = $("self-check-result");
    target.className = `self-check-result ${result.ok ? "passed" : "partial"}`;
    const unanswered = (result.diagnostics || []).filter((item) => item.correct === null).length;
    target.textContent = unanswered
      ? `Ответьте на все вопросы: осталось ${unanswered}.`
      : result.ok
        ? `Все ${result.total} ответов верны. Можно переходить к практике.`
        : `Верно ${result.correct} из ${result.total}. Перечитайте пояснения и разделы урока, на которые они ссылаются.`;
  }
  function render(unit) {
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
      orderedOptions(unit, question).forEach((option) => {
        const label = make("label", "quiz-option");
        const input = make("input"); input.type = "radio"; input.name = `self-${question.id}`; input.value = option.id;
        input.checked = Boolean(saved && saved.selected === option.id);
        input.addEventListener("change", () => {
          button().disabled = getState().loading;
          fieldset.classList.remove("is-missing");
          const missingCount = list.querySelectorAll("fieldset.is-missing").length;
          if (missingCount) $("self-check-result").textContent = `Ответьте на все вопросы: осталось ${missingCount}.`;
          else if ($("self-check-result").textContent.startsWith("Ответьте на все вопросы")) $("self-check-result").textContent = "";
        });
        label.append(input, make("span", "", option.text)); fieldset.append(label);
      });
      if (saved) appendQuizFeedback(fieldset, saved);
      list.append(fieldset);
    });
    if (data.last) showScore(data.last);
    button().disabled = getState().loading;
  }
  async function submit() {
    const { unit, id, track, loading } = getState();
    if (!unit || !unit.self_check || loading) return;
    const answers = {};
    unit.self_check.questions.forEach((question) => {
      const checked = document.querySelector(`input[name="self-${CSS.escape(question.id)}"]:checked`);
      if (checked) answers[question.id] = checked.value;
    });
    const missing = unit.self_check.questions.filter((question) => !answers[question.id]);
    if (missing.length) {
      const fieldsets = Array.from($("self-check-questions").querySelectorAll("fieldset"));
      fieldsets.forEach((fieldset) => fieldset.classList.toggle("is-missing", missing.some((item) =>
        fieldset.querySelector(`input[name="self-${CSS.escape(item.id)}"]`))));
      $("self-check-result").className = "self-check-result partial";
      $("self-check-result").textContent = `Ответьте на все вопросы: осталось ${missing.length}.`;
      fieldsets.find((fieldset) => fieldset.classList.contains("is-missing"))?.querySelector("input")?.focus({ preventScroll: true });
      return;
    }
    button().disabled = true;
    try {
      const result = await api("/api/self-check", { method: "POST", body: JSON.stringify({ id, track, answers }) });
      unit.self_check.last = result;
      $("self-check-questions").querySelectorAll(".quiz-feedback").forEach((node) => node.remove());
      const byId = new Map(result.diagnostics.map((item) => [item.question_id, item]));
      $("self-check-questions").querySelectorAll("fieldset").forEach((fieldset, index) => {
        const item = byId.get(unit.self_check.questions[index].id); if (item) appendQuizFeedback(fieldset, item);
      });
      showScore(result);
    } catch (error) { onError(error); }
    finally { button().disabled = getState().loading; }
  }
  return { render, submit };
}

// A new answer clears that question's old feedback and keeps the "answer all" notice in step.
export function bindQuizAnswers(quizEl) {
  quizEl.addEventListener("change", (event) => {
    if (!event.target.matches('input[type="radio"]')) return;
    const fieldset = event.target.closest("fieldset");
    fieldset?.classList.remove("is-missing");
    fieldset?.querySelector(".quiz-feedback")?.remove();
    const missingCount = quizEl.querySelectorAll("fieldset.is-missing").length;
    if (missingCount) showQuizNotice(quizEl, `Ответьте на все вопросы. Осталось: ${missingCount}.`, "incomplete");
    else quizEl.querySelector(".quiz-outcome.incomplete")?.remove();
    quizEl.querySelector(".quiz-outcome.failed")?.remove();
  });
}
