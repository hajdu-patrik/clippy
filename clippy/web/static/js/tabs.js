const BARS = ".settings-tabs, .sub-tabs";
const reduced = matchMedia("(prefers-reduced-motion: reduce)");

function sync(bar) {
  bar.classList.toggle("more-start", bar.scrollLeft > 1);
  bar.classList.toggle("more-end", bar.scrollLeft + bar.clientWidth < bar.scrollWidth - 1);
}

function reveal(bar, tab, smooth = false) {
  if (!tab || bar.clientWidth === 0) return;
  const left = tab.offsetLeft - (bar.clientWidth - tab.offsetWidth) / 2;
  bar.scrollTo({ left: Math.max(0, left), behavior: smooth && !reduced.matches ? "smooth" : "auto" });
}

function syncAll(focusActive) {
  for (const bar of document.querySelectorAll(BARS)) {
    if (focusActive) reveal(bar, bar.querySelector('[aria-selected="true"], [aria-current="page"]'));
    sync(bar);
  }
}

export function bindTabs() {
  document.addEventListener("scroll", (e) => {
    if (e.target instanceof Element && e.target.matches(BARS)) sync(e.target);
  }, true);
  document.addEventListener("click", (e) => {
    const tab = e.target.closest?.(".seg-tab");
    const bar = tab?.closest(BARS);
    if (bar) reveal(bar, tab, true);
  });
  document.addEventListener("clippy:view", () => requestAnimationFrame(() => syncAll(true)));
  addEventListener("resize", () => syncAll(false));
  syncAll(true);
}
