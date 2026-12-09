(function () {
  var KEY = "clippy-site-theme";
  var PAGE = { dark: "#18171a", light: "#f4f3f5" };
  var root = document.documentElement;
  var systemLight = matchMedia("(prefers-color-scheme: light)");
  var reduced = matchMedia("(prefers-reduced-motion: reduce)");

  function saved() {
    var mode = null;
    try { mode = localStorage.getItem(KEY); } catch (e) { mode = null; }
    return mode === "light" || mode === "dark" ? mode : "system";
  }

  function resolved(mode) {
    return mode === "system" ? (systemLight.matches ? "light" : "dark") : mode;
  }

  function paint(mode) {
    if (mode === "system") root.removeAttribute("data-theme");
    else root.setAttribute("data-theme", mode);
    var metas = document.querySelectorAll('meta[name="theme-color"]');
    for (var i = 0; i < metas.length; i++) {
      var forLight = (metas[i].getAttribute("media") || "").indexOf("light") !== -1;
      metas[i].setAttribute("content", mode === "system" ? PAGE[forLight ? "light" : "dark"] : PAGE[mode]);
    }
    var buttons = document.querySelectorAll("[data-theme-set]");
    for (var j = 0; j < buttons.length; j++) {
      buttons[j].setAttribute("aria-pressed", String(buttons[j].getAttribute("data-theme-set") === mode));
    }
  }

  function choose(mode) {
    try { localStorage.setItem(KEY, mode); } catch (e) { return paint(mode); }
    var changes = resolved(mode) !== resolved(root.getAttribute("data-theme") || "system");
    if (changes && document.startViewTransition && !reduced.matches) document.startViewTransition(function () { paint(mode); });
    else paint(mode);
  }

  paint(saved());
  document.addEventListener("DOMContentLoaded", function () {
    paint(saved());
    var buttons = document.querySelectorAll("[data-theme-set]");
    for (var i = 0; i < buttons.length; i++) {
      buttons[i].addEventListener("click", function (event) { choose(event.currentTarget.getAttribute("data-theme-set")); });
    }
  });
  window.addEventListener("storage", function (event) { if (event.key === KEY) paint(saved()); });
})();
