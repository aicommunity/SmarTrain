import { $ } from "./dom.js";

// The same catalog (including progress and maintenance actions) lives in a drawer on small screens.
function bindContents() {
  const button = $("contents"), dialog = $("contents-dialog"), program = $("program");
  const layout = program.parentElement;
  const compact = matchMedia("(max-width: 900px)");

  function revealCurrent() {
    const current = program.querySelector('[aria-current="page"]');
    if (!current) return;
    const rect = current.getBoundingClientRect(), box = program.getBoundingClientRect();
    if (rect.top < box.top || rect.bottom > box.bottom) {
      program.scrollTop += rect.top - box.top - (box.height - rect.height) / 2;
    }
  }

  function close() {
    if (dialog.open) dialog.close();
    if (program.parentElement !== layout) layout.prepend(program);
  }

  function sync() {
    const expanded = !layout.classList.contains("program-collapsed");
    const label = compact.matches ? "Содержание" : (expanded ? "Скрыть содержание" : "Показать содержание");
    button.title = label;
    button.setAttribute("aria-label", label);
    if (compact.matches) {
      button.setAttribute("aria-haspopup", "dialog");
      button.removeAttribute("aria-expanded");
    } else {
      close();
      button.removeAttribute("aria-haspopup");
      button.setAttribute("aria-expanded", String(expanded));
      if (expanded) revealCurrent();
    }
  }

  function toggle() {
    if (compact.matches) {
      dialog.append(program);
      dialog.showModal();
      revealCurrent();
    } else {
      layout.classList.toggle("program-collapsed");
      sync();
    }
  }

  button.addEventListener("click", toggle);
  $("welcome-contents").addEventListener("click", toggle);
  dialog.addEventListener("close", () => { if (!dialog.open) close(); });
  compact.addEventListener("change", sync);
  sync();
  return { close, revealCurrent };
}

// Switching parts never rebuilds the editor, quiz, or job views. Only lesson changes call onOpen.
export function bindLessonNavigation(onOpen) {
  const nav = $("lesson-nav"), contents = bindContents();
  const parts = ["theory", "practice"];
  let unitId, part = "theory", positions = {}, returnLink;
  history.scrollRestoration = "manual";
  new ResizeObserver(() => {
    if (nav.offsetHeight) document.documentElement.style.setProperty("--nav-height", nav.offsetHeight + "px");
  }).observe(nav);

  // Measure before changing the DOM. A shorter page may clamp scrollY immediately.
  const lessonStart = () => nav.parentElement.getBoundingClientRect().top + window.scrollY;
  const header = document.querySelector(".topbar");
  const start = () => header.getBoundingClientRect().bottom <= 0 ? lessonStart() : window.scrollY;

  function top(y = start()) {
    $("unit-title").focus({ preventScroll: true });
    window.scrollTo({ top: y, behavior: "instant" });
  }

  function select(name) {
    part = name;
    for (const key of parts) {
      $(key).hidden = key !== part;
      $("part-" + key).setAttribute("aria-pressed", String(key === part));
    }
    history.replaceState({ unit: unitId, part }, "");
  }

  function show(name, destination = null, block = "center") {
    if (name !== part) {
      const y = start();
      positions[part] = Math.max(0, window.scrollY - lessonStart());
      select(name);
      if (!destination) {
        const offset = positions[part];
        window.scrollTo({ top: offset ? lessonStart() + offset : y, behavior: "instant" });
        const target = name === "theory" && returnLink?.isConnected ? returnLink : $("part-" + name);
        target.focus({ preventScroll: true });
      }
      returnLink = null;
    }
    if (destination) {
      destination.focus({ preventScroll: true });
      destination.scrollIntoView({ block, behavior: "instant" });
    }
  }

  function openPractice(destination, source) {
    show("practice", destination);
    returnLink = source;
  }

  function setLesson(id, units, initialPart) {
    const at = units.findIndex(unit => unit.id === id);
    unitId = id;
    positions = {};
    returnLink = null;
    select(initialPart === "practice" ? "practice" : "theory");
    $("lesson-top").textContent = `Урок ${at + 1} из ${units.length}`;
    for (const [key, adjacent, label] of [
      ["prev", units[at - 1], "Предыдущий урок"], ["next", units[at + 1], "Следующий урок"],
    ]) {
      const button = $("lesson-" + key);
      button.disabled = !adjacent;
      button.title = adjacent ? label + " — " + adjacent.title : label;
      button.setAttribute("aria-label", button.title);
      button.onclick = adjacent ? () => onOpen(adjacent.id) : null;
    }
    contents.revealCurrent();
  }

  for (const name of parts) {
    const button = $("part-" + name);
    button.onclick = () => show(name);
    button.onkeydown = event => {
      if (!["ArrowLeft", "ArrowRight", "Home", "End"].includes(event.key)) return;
      event.preventDefault();
      show(["ArrowLeft", "Home"].includes(event.key) ? "theory" : "practice");
    };
  }
  $("lesson-top").onclick = () => top();
  $("to-practice").onclick = () => show("practice");
  $("jump-work").onclick = () => show("practice", $("workbench").hidden ? $("quiz").querySelector("input") : $("editor"));
  $("jump-results").onclick = () => show("practice", $("results-card"), "start");
  return { setLesson, show, openPractice, start, top, contents, get part() { return part; } };
}
