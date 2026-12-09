(function () {
  var mode = "system";
  try { mode = localStorage.getItem("clippy-theme") || "system"; } catch (e) { mode = "system"; }
  if (mode !== "light" && mode !== "dark") mode = "system";
  var theme = mode === "system" ? (matchMedia("(prefers-color-scheme: light)").matches ? "light" : "dark") : mode;
  var root = document.documentElement;
  root.dataset.theme = theme;
  root.dataset.themeMode = mode;
})();
