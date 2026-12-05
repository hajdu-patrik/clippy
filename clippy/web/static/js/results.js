import { api } from "./api.js";
import { isActive } from "./views.js";
import { t, tx } from "./i18n.js";
import { onLive } from "./live.js";
import { $, esc, toast } from "./util.js";

let found = null;
let playbook = null;
let overview = null;

function valueText(f) {
  if (f.dimension === "hook") return t(`hooktype.${f.value}`);
  if (f.dimension === "kind") return t(`results.kind.${f.value}`);
  if (f.dimension === "hour") return t(`results.hour.${f.value}`);
  if (f.dimension === "category") return t(`results.cat.${f.value}`);
  if (f.dimension === "formula") return t(`results.formula.${f.value}`);
  if (f.dimension === "variant") return t(`results.variant.${f.value}`);
  return f.value;
}

const fmtNum = (n) => new Intl.NumberFormat(document.documentElement.lang || undefined).format(Number(n || 0));

function findingRow(f) {
  const detail = [t("results.count", { n: f.count }),
    f.watched != null ? t("results.watchedShort", { p: Math.round(100 * f.watched) }) : ""].filter(Boolean).join(" · ");
  return `<li class="finding ${f.factor >= 1 ? "up" : "down"}">
    <span>${esc(t(`results.dim.${f.dimension}`, { value: valueText(f) }))}<small>${esc(detail)}</small></span>
    <b>${esc(t("results.factor", { x: fmtNum(f.factor) }))}</b></li>`;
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
    item.artist || "",
    item.seconds ? `${Math.round(item.seconds)} s` : "",
    item.engagement != null ? t("results.engagement", { p: (100 * item.engagement).toFixed(1) }) : "",
    item.watched != null ? t("results.watchedShort", { p: Math.round(100 * item.watched) }) : "",
  ].filter(Boolean).join(" · ");
  return `<li class="finding ${up ? "up" : "down"}">
    <span>${esc(item.title || "—")}${bits ? `<small>${esc(bits)}</small>` : ""}</span>
    <b>${esc(t("results.factor", { x: fmtNum(item.factor) }))}</b></li>`;
}

function renderOverviewBlocks() {
  const kpis = $("#resultsKpis");
  if (kpis && overview) {
    const plats = overview.platforms || [];
    const totalViews = plats.reduce((a, p) => a + (p.views || 0), 0);
    const totalLikes = plats.reduce((a, p) => a + (p.likes || 0), 0);
    const totalComments = plats.reduce((a, p) => a + (p.comments || 0), 0);
    const totalClips = (overview.measured || 0) + (overview.playbook?.total_clips || 0);
    kpis.innerHTML = totalClips ? [
      ["Measured clips", fmtNum(totalClips)],
      ["Tracked views", fmtNum(totalViews)],
      ["Likes", fmtNum(totalLikes)],
      ["Comments", fmtNum(totalComments)],
    ].map(([lbl, val]) => `<div class="kpi"><span>${esc(lbl)}</span><b>${esc(val)}</b></div>`).join("") : "";
  }
  const lastEl = $("#resultsLastSynced");
  if (lastEl) {
    const ts = overview?.last_synced;
    lastEl.hidden = !ts;
    if (ts) lastEl.textContent = `Last updated: ${new Date(ts * 1000).toLocaleString()}`;
  }
  const recs = overview?.recommendations || [];
  const recsBox = $("#resultsRecsBox"), recsList = $("#resultsRecs");
  if (recsBox && recsList) {
    recsBox.hidden = !recs.length;
    recsList.innerHTML = recs.map((r) => `<li class="rec-card"><b>${esc(r.title)}</b><span>${esc(r.detail)}</span></li>`).join("");
  }
  const entities = overview?.entities || [];
  const entBox = $("#resultsEntitiesBox"), entList = $("#resultsEntities");
  if (entBox && entList) {
    entBox.hidden = !entities.length;
    entList.innerHTML = entities.map((e) => {
      const bits = [t("results.count", { n: e.count }),
        e.engagement != null ? t("results.engagement", { p: (100 * e.engagement).toFixed(1) }) : ""].filter(Boolean).join(" · ");
      return `<li class="finding ${e.factor >= 1 ? "up" : "down"}">
        <span>${esc(e.name)}<small>${esc(bits)}</small></span>
        <b>${esc(t("results.factor", { x: fmtNum(e.factor) }))}</b></li>`;
    }).join("");
  }
  const hours = overview?.best_hours || [];
  const hrBox = $("#resultsHoursBox"), hrRow = $("#resultsHours");
  if (hrBox && hrRow) {
    hrBox.hidden = !hours.length;
    hrRow.innerHTML = hours.map((h) =>
      `<span class="badge ${h.factor >= 1 ? "ok" : ""}">${esc(h.hour)} · ${fmtNum(h.factor)}× (${h.count})</span>`).join("");
  }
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
  renderOverviewBlocks();
  renderHolds();
  renderPlaybook();
  $("#resultsAnalytics").hidden = found.analytics !== false;
}

export async function loadResults() {
  try {
    overview = await api.resultsOverview();
    found = overview;
    playbook = overview.playbook;
  } catch {
    try {
      [found, playbook] = await Promise.all([api.results(), api.playbook().catch(() => null)]);
    } catch { return; }
  }
  render();
}

async function refresh() {
  const button = $("#resultsRefresh");
  button.disabled = true;
  try {
    const answer = await api.refreshResults();
    await loadResults();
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
    await loadResults();
    toast(t("results.synced", { n: answer.synced || 0 }));
  } catch (err) {
    toast(tx(err.t, err.message));
  } finally {
    button.disabled = false;
  }
}

async function importCsv() {
  const btn = $("#resultsImportBtn");
  const text = $("#resultsImportText")?.value.trim();
  const platform = $("#resultsImportPlatform")?.value || "tiktok";
  if (!text) return;
  btn.disabled = true;
  try {
    const res = await api.importResultsCsv(text, platform);
    overview = res.overview;
    found = overview;
    playbook = overview.playbook;
    $("#resultsImportText").value = "";
    render();
    toast(t("results.imported", { n: res.imported || 0 }));
  } catch (err) {
    toast(tx(err.t, err.message));
  } finally {
    btn.disabled = false;
  }
}

export function bindResults() {
  $("#resultsRefresh").addEventListener("click", refresh);
  $("#resultsSync")?.addEventListener("click", syncYouTube);
  $("#resultsImportBtn")?.addEventListener("click", importCsv);
  $("#resultsImportFile")?.addEventListener("change", async (e) => {
    const file = e.target.files?.[0];
    if (!file) return;
    $("#resultsImportText").value = await file.text();
    e.target.value = "";
  });
  onLive((event) => {
    if (event.type === "results" && isActive("results")) loadResults();
  });
}
