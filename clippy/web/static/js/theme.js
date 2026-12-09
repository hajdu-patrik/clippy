import { store } from "./util.js";

const KEY = "clippy-theme";
const MODES = ["system", "light", "dark"];
const PAGE = { dark: "#18171a", light: "#ffffff" };
const systemLight = matchMedia("(prefers-color-scheme: light)");
const reduced = matchMedia("(prefers-reduced-motion: reduce)");

export const themeMode = () => {
  const saved = store.get(KEY);
  return MODES.includes(saved) ? saved : "system";
};

const resolve = (mode) => (mode === "system" ? (systemLight.matches ? "light" : "dark") : mode);

function paint(mode) {
  const root = document.documentElement;
  root.dataset.theme = resolve(mode);
  root.dataset.themeMode = mode;
  document.querySelector('meta[name="theme-color"]').content = PAGE[root.dataset.theme];
  for (const btn of document.querySelectorAll("[data-theme-set]")) {
    btn.setAttribute("aria-pressed", String(btn.dataset.themeSet === mode));
  }
}

function apply(mode, animate) {
  const changes = resolve(mode) !== document.documentElement.dataset.theme;
  if (!animate || !changes || reduced.matches) return paint(mode);
  if (document.startViewTransition) {
    document.startViewTransition(() => paint(mode));
    return;
  }
  const root = document.documentElement;
  root.classList.add("theme-anim");
  paint(mode);
  setTimeout(() => root.classList.remove("theme-anim"), 350);
}

export function setTheme(mode) {
  if (!MODES.includes(mode)) return;
  store.set(KEY, mode);
  apply(mode, true);
}

export function bindTheme() {
  paint(themeMode());
  for (const btn of document.querySelectorAll("[data-theme-set]")) {
    btn.addEventListener("click", () => setTheme(btn.dataset.themeSet));
  }
  systemLight.addEventListener("change", () => { if (themeMode() === "system") apply("system", true); });
  window.addEventListener("storage", (e) => { if (e.key === KEY) apply(themeMode(), true); });
}
