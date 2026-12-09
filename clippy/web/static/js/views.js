import { t } from "./i18n.js";
import { $, lazy, toast } from "./util.js";

export const VIEWS = ["projects", "calendar", "results", "daily", "watched", "campaigns", "brand", "settings"];
const TITLES = { projects: "page.projects", calendar: "sched.title", results: "results.title", daily: "picks.title",
  watched: "watch.title", campaigns: "camp.title", brand: "kit.title", settings: "settings.title" };

const MODULES = {
  calendar: () => import("./schedule.js"),
  campaigns: () => import("./campaigns.js"),
  daily: () => import("./picks.js"),
  watched: () => import("./watches.js"),
  results: () => import("./results.js"),
  brand: () => import("./kit.js"),
  settings: () => import("./settings.js"),
};

const PAGES = {
  calendar: lazy(async () => (await MODULES.calendar()).bindSchedule()),
  campaigns: lazy(async () => (await MODULES.campaigns()).bindCampaigns()),
  daily: lazy(async () => (await MODULES.daily()).bindPicks()),
  watched: lazy(async () => (await MODULES.watched()).bindWatches()),
  results: lazy(async () => (await MODULES.results()).bindResults()),
  brand: lazy(async () => (await MODULES.brand()).bindKit()),
  settings: lazy(async () => (await MODULES.settings()).bindSettings()),
};

export function prefetchPages() {
  const fetchAll = () => {
    for (const load of Object.values(MODULES)) load().catch(() => {});
    import("./publish.js").catch(() => {});
  };
  if ("requestIdleCallback" in window) requestIdleCallback(fetchAll, { timeout: 5000 });
  else setTimeout(fetchAll, 3000);
}

let active = null;
const bound = new Set();

export function warm(name) {
  PAGES[name === "automate" ? "daily" : name]?.().catch(() => {});
}

export const isActive = (name) => active === name;

export function viewOf(hash) {
  const name = (hash || "").replace(/^#\/?/, "").split("/")[0];
  return VIEWS.includes(name) ? name : null;
}

export function showView(name) {
  const left = active && active !== name ? $(`#view-${active}`) : null;
  if (left) left.scrollTop = 0;
  active = VIEWS.includes(name) ? name : null;
  $(".main").dataset.view = active ? "page" : "chat";
  for (const v of VIEWS) {
    const el = $(`#view-${v}`);
    el.hidden = v !== active;
    el.inert = v !== active;
  }
  const navTarget = ["daily", "watched", "campaigns"].includes(active) ? "automate" : active;
  for (const link of document.querySelectorAll(".nav-item[data-view]")) {
    if (link.dataset.view === navTarget) link.setAttribute("aria-current", "page");
    else link.removeAttribute("aria-current");
  }
  if (!active) return;
  $("#chatTitle").textContent = t(TITLES[active]);
  $("#chatSub").textContent = "";
  document.title = `${t(TITLES[active])} · Clippy`;
  announce(active);
}

function announce(name) {
  if (bound.has(name) || !PAGES[name]) {
    document.dispatchEvent(new CustomEvent("clippy:view", { detail: name }));
    return;
  }
  PAGES[name]().then(() => {
    bound.add(name);
    if (active === name) document.dispatchEvent(new CustomEvent("clippy:view", { detail: name }));
  }, () => toast(t("view.failed")));
}

export function onView(name, handler) {
  document.addEventListener("clippy:view", (e) => { if (e.detail === name) handler(); });
}

export function go(name) {
  location.hash = name ? `#/${name}` : "";
}
