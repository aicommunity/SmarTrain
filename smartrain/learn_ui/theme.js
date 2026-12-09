// Light and dark theme, remembered in the browser (U26).
import { $ } from "./dom.js";

const THEME_KEY = "smartrain-learn-theme";

function applyTheme(theme) {
  document.documentElement.dataset.theme = theme;
  $("btn-theme").setAttribute("aria-pressed", String(theme === "dark"));
  $("btn-theme").textContent = theme === "dark" ? "Светлая тема" : "Тёмная тема";
}

export function initialTheme(saved, prefersDark) {
  if (saved === "dark" || saved === "light") return saved;
  return prefersDark ? "dark" : "light";
}

export function initTheme() {
  const prefersDark = Boolean(window.matchMedia && window.matchMedia("(prefers-color-scheme: dark)").matches);
  applyTheme(initialTheme(localStorage.getItem(THEME_KEY), prefersDark));
  $("btn-theme").addEventListener("click", () => {
    const theme = document.documentElement.dataset.theme === "dark" ? "light" : "dark";
    localStorage.setItem(THEME_KEY, theme); applyTheme(theme);
  });
}
