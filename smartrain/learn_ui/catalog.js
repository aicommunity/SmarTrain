// Sidebar catalog, skills panel, welcome blocks and the "next lesson" choice (E5: split out of app.js).
import { $, make } from "./dom.js";

export const categoryNames = { foundations: "Основы", ultralytics: "Ultralytics YOLO", smartrain: "SmarTrain", lab: "Лабораторные", project: "Учебный проект", real: "Реальные снимки", independent: "Свой проект и защита" };
export const categoryAbout = {
  foundations: "Как модель видит изображение и как она учится; задачи компьютерного зрения; что такое YOLO.",
  ultralytics: "Набор данных, обучение, метрики, предсказания и экспорт — напрямую через библиотеку Ultralytics.",
  smartrain: "Тот же цикл в SmarTrain: рабочее пространство, индекс наборов, merge, запуски, анализ и реестр моделей.",
  lab: "Самостоятельная подготовка данных и эксперимент с параметрами обучения.",
  project: "Мини-пайплайн от данных до README, который может проверить другой человек.",
  real: "Проверка разметки, обучение и диагностика на фотографиях крепежа.",
  independent: "Свои съёмки, проверка гипотезы и защита на независимых данных.",
};

const masteredNow = unit => unit.mastered && !unit.needs_recheck;
export function recommendedUnit(units) { return units.find(unit => !masteredNow(unit)) || null; }

export function routeProgress(progress, track) {
  return (progress.tracks && progress.tracks[track]) || (track === progress.track ? progress : {});
}

function groupByCategory(units) {
  const groups = new Map();
  units.forEach((unit) => {
    if (!groups.has(unit.category)) groups.set(unit.category, []);
    groups.get(unit.category).push(unit);
  });
  return groups;
}

export function unitState(unit, mastered, completed) {
  return unit.needs_recheck ? "recheck" : mastered.has(unit.id) ? "mastered" : completed.has(unit.id) ? "completed" : "new";
}

export function renderUnitList(target, units, { currentId, route, onOpen }) {
  const mastered = new Set(units.filter(masteredNow).map(unit => unit.id)), completed = new Set(route.completed || []);
  $("progress-count").textContent = `${mastered.size} / ${units.length} освоено`;
  const previous = route.previous_programme;
  document.querySelector(".previous-programme")?.remove();
  if (previous) {
    const label = previous.complete
      ? `Редакция ${previous.version} завершена (${previous.total} из ${previous.total}).`
      : `Редакция ${previous.version} · подтверждено ${previous.confirmed.length} из ${previous.total}.`;
    const needed = units.filter(unit => unit.needs_recheck && !mastered.has(unit.id));
    const info = make("details", "previous-programme");
    info.append(make("summary", "", label));
    info.append(make("small", "", needed.length
      ? `Перепроверьте в текущей программе следующие уроки — ${needed.map(unit => unit.title).join(", ")}.`
      : "Для текущей попытки повторных проверок нет."));
    $("progress-count").closest("h2").after(info);
  }
  $("progress-fill").style.width = `${units.length ? Math.round(100 * mastered.size / units.length) : 0}%`;
  const recommended = recommendedUnit(units);
  target.replaceChildren();
  groupByCategory(units).forEach((group, category) => {
    const section = make("section", "unit-group");
    const heading = make("h3", "", categoryNames[category] || category);
    heading.append(make("small", "", `${group.filter((unit) => mastered.has(unit.id)).length}/${group.length}`));
    section.append(heading);
    const list = make("div", "unit-list");
    group.forEach((unit) => {
      const button = make("button"); button.type = "button"; button.dataset.id = unit.id;
      if (unit.id === currentId) { button.classList.add("active"); button.setAttribute("aria-current", "page"); }
      const isRecommended = recommended && unit.id === recommended.id;
      if (isRecommended) button.classList.add("recommended");
      const state = unitState(unit, mastered, completed);
      const status = { recheck: "Нужна повторная проверка", mastered: "Навык подтверждён", completed: "Практика пройдена", new: "" }[state];
      const icon = make("span", `status-icon ${state}`, state === "mastered" ? "✓" : state === "recheck" ? "!" : "");
      icon.setAttribute("aria-hidden", "true");
      const theory = unit.theory && ("Теория — " + (unit.theory.submitted
        ? unit.theory.correct + " из " + unit.theory.total : "ещё не проходили"));
      const practice = theory ? "Практика — " + (state === "mastered" ? "навык подтверждён"
        : state === "recheck" ? "нужна проверка" : state === "completed" ? "первый этап пройден" : "не завершена") : status;
      const meta = make("span", "meta", [unit.duration_minutes ? `≈ ${unit.duration_minutes} мин.` : "", theory ? "" : status, isRecommended && state !== "mastered" ? "следующий шаг" : ""].filter(Boolean).join(" · "));
      button.setAttribute("aria-label", [unit.title, theory, practice || "не начат", unit.duration_minutes ? `${unit.duration_minutes} минут` : ""].filter(Boolean).join(", "));
      button.append(icon, make("strong", "", unit.title), meta);
      if (theory) meta.append(make("span", "unit-score", theory), make("span", "unit-score", practice));
      button.addEventListener("click", () => onOpen(unit.id));
      list.append(button);
    });
    section.append(list); target.append(section);
  });
}

export function renderSkills(units, skillNames) {
  const bySkill = new Map();
  units.forEach((unit) => (unit.skills || []).forEach((skill) => {
    if (!bySkill.has(skill)) bySkill.set(skill, []);
    bySkill.get(skill).push(unit);
  }));
  const list = $("skills-list"); list.replaceChildren();
  let done = 0;
  bySkill.forEach((group, skill) => {
    const masteredCount = group.filter(masteredNow).length;
    if (masteredCount === group.length) done += 1;
    const li = make("li");
    li.append(make("span", "", skillNames[skill] || skill));
    li.append(make("span", `skill-state${masteredCount === group.length ? " done" : ""}`, masteredCount === group.length ? "освоен" : `${masteredCount}/${group.length} ${group.length === 1 ? "урок" : "уроков"}`));
    list.append(li);
  });
  $("skills-count").textContent = bySkill.size ? `· ${done} из ${bySkill.size}` : "";
  $("skills-panel").hidden = !bySkill.size;
}

export function lessonCountText(count) {
  return `${count} ${count === 1 ? "урок" : count < 5 ? "урока" : "уроков"}`;
}

export function renderWelcomeBlocks(units) {
  const target = $("welcome-blocks"); target.replaceChildren();
  groupByCategory(units).forEach((group, category) => {
    const block = make("div", "welcome-block");
    const minutes = group.reduce((sum, unit) => sum + (Number(unit.duration_minutes) || 0), 0);
    block.append(make("h3", "", categoryNames[category] || category));
    block.append(make("p", "", categoryAbout[category] || ""));
    block.append(make("p", "", `${lessonCountText(group.length)} · ≈ ${Math.round(minutes / 5) * 5} мин.`));
    target.append(block);
  });
}

export function nextUnitAfter(units, currentId) {
  const index = units.findIndex(unit => unit.id === currentId);
  if (index < 0 || !masteredNow(units[index])) return null;
  return recommendedUnit(units.slice(index + 1)) || recommendedUnit(units) || {done: true};
}
