import { api } from "./api.js";
import { isActive } from "./views.js";
import { t, tx } from "./i18n.js";
import { onLive } from "./live.js";
import { $, esc, toast } from "./util.js";

let found = null;
let playbook = null;

function valueText(f) {
  if (f.dimension === "hook") return t(`hooktype.${f.value}`);
  if (f.dimension === "kind") return t(`results.kind.${f.value}`);
  if (f.dimension === "hour") return t(`results.hour.${f.value}`);
  if (f.dimension === "category") return t(`results.cat.${f.value}`);
  if (f.dimension === "formula") return t(`results.formula.${f.value}`);
  if (f.dimension === "variant") return t(`results.variant.${f.value}`);
  return f.value;
}

function findingRow(f) {
  const detail = [t("results.count", { n: f.count }),
    f.watched != null ? t("results.watchedShort", { p: Math.round(100 * f.watched) }) : ""].filter(Boolean).join(" · ");
  return `<li class="finding ${f.factor >= 1 ? "up" : "down"}">
    <span>${esc(t(`results.dim.${f.dimension}`, { value: valueText(f) }))}<small>${esc(detail)}</small></span>
    <b>${esc(t("results.factor", { x: new Intl.NumberFormat(document.documentElement.lang || undefined).format(f.factor) }))}</b></li>`;
}

const percent = (x) => Math.round(100 * Math.min(1, x));

function holdRow(f) {
  const detail = [t("results.count", { n: f.count }), t("results.holdUsual", { p: percent(f.usual) })].join(" · ");
  return `<li class="finding ${f.hold >= f.usual ? "up" : "down"}">
    <span>${esc(t(`results.dim.${f.dimension}`, { value: valueText(f) }))}<small>${esc(detail)}</small></span>
    <b>${esc(t("results.holdValue", { p: percent(f.hold) }))}</b></li>`;
}

function playbookRow(item, up) {
  const bits = [
    item.seconds ? `${Math.round(item.seconds)} s` : "",
    item.engagement != null ? t("results.engagement", { p: (100 * item.engagement).toFixed(1) }) : "",
  ].filter(Boolean).join(" · ");
  return `<li class="finding ${up ? "up" : "down"}">
    <span>${esc(item.title || "—")}${bits ? `<small>${esc(bits)}</small>` : ""}</span>
    <b>${esc(t("results.factor", { x: new Intl.NumberFormat(document.documentElement.lang || undefined).format(item.factor) }))}</b></li>`;
}

function renderPlaybook() {
  const title = $("#resultsPlaybookTitle"), summary = $("#resultsPlaybookSummary"), list = $("#resultsPlaybook");
  if (!title || !summary || !list) return;
  const rows = [
    ...(playbook?.winners || []).map((w) => playbookRow(w, true)),
    ...(playbook?.losers || []).map((l) => playbookRow(l, false)),
  ];
  title.hidden = summary.hidden = !rows.length;
  if (rows.length) summary.textContent = t("results.playbookSummary", { n: playbook.total_clips || rows.length });
  list.innerHTML = rows.join("");
}

function renderHolds() {
  const held = found.held || 0, holds = found.holds || [];
  const summary = $("#resultsHoldsSummary");
  $("#resultsHoldsTitle").hidden = summary.hidden = !held;
  if (held < 5) summary.textContent = t("results.holdsFew", { n: held });
  else if (!holds.length) summary.textContent = t("results.holdsNothing", { n: held });
  else summary.textContent = t("results.holdsSummary", { n: held });
  $("#resultsHolds").innerHTML = holds.map(holdRow).join("");
}

function render() {
  const list = $("#resultsList");
  if (!list || !found) return;
  const summary = $("#resultsSummary");
  if (!found.measured) summary.textContent = t("results.none");
  else if (found.compared < 5) summary.textContent = t("results.few", { n: found.measured });
  else if (!found.findings.length) summary.textContent = t("results.nothing", { n: found.compared });
  else summary.textContent = t("results.summary", { n: found.compared });
  list.innerHTML = found.findings.map(findingRow).join("");
  renderHolds();
  renderPlaybook();
  $("#resultsAnalytics").hidden = found.analytics !== false;
}

export async function loadResults() {
  try {
    [found, playbook] = await Promise.all([api.results(), api.playbook().catch(() => null)]);
  } catch { return; }
  render();
}

async function refresh() {
  const button = $("#resultsRefresh");
  button.disabled = true;
  try {
    const [answer, pb] = await Promise.all([api.refreshResults(), api.playbook().catch(() => null)]);
    found = { ...found, ...answer };
    if (pb) playbook = pb;
    render();
    toast(t("results.read", { n: answer.read }));
  } catch (err) {
    toast(tx(err.t, err.message));
  } finally {
    button.disabled = false;
  }
}

async function syncYouTube() {
  const button = $("#resultsSync");
  if (!button) return;
  button.disabled = true;
  try {
    const answer = await api.syncResults();
    if (answer.playbook) playbook = answer.playbook;
    render();
    toast(t("results.synced", { n: answer.synced || 0 }));
  } catch (err) {
    toast(tx(err.t, err.message));
  } finally {
    button.disabled = false;
  }
}

export function bindResults() {
  $("#resultsRefresh").addEventListener("click", refresh);
  $("#resultsSync")?.addEventListener("click", syncYouTube);
  onLive((event) => {
    if (event.type === "results" && isActive("results")) loadResults();
  });
}
