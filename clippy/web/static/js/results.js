import { api } from "./api.js";
import { isActive, onView } from "./views.js";
import { t, tx } from "./i18n.js";
import { onLive } from "./live.js";
import { ListEditor } from "./listedit.js";
import { LABELS, platformIcon } from "./platforms.js";
import { $, esc, intl, toast } from "./util.js";

let found = null;
let playbook = null;
let overview = null;
let profileEditor = null;

const PROFILES = {
  "youtube.com": ["youtube", /^@([a-z0-9._-]{3,30})(?:\/shorts)?$/, (h) => `https://www.youtube.com/@${h}`],
  "tiktok.com": ["tiktok", /^@([a-z0-9._]{2,24})$/, (h) => `https://www.tiktok.com/@${h}`],
  "instagram.com": ["instagram", /^([a-z0-9._]{1,30})$/, (h) => `https://www.instagram.com/${h}`],
};
const NOT_HANDLES = new Set(["p", "reel", "reels", "tv", "stories", "explore", "accounts", "direct", "about", "legal",
  "web", "developer", "challenge", "directory"]);

function valueText(f) {
  if (f.dimension === "hook") return t(`hooktype.${f.value}`);
  if (f.dimension === "kind") return t(`results.kind.${f.value}`);
  if (f.dimension === "hour") return t(`results.hour.${f.value}`);
  if (f.dimension === "category") return t(`results.cat.${f.value}`);
  if (f.dimension === "formula") return t(`results.formula.${f.value}`);
  if (f.dimension === "variant") return t(`results.variant.${f.value}`);
  return f.value;
}

function parseProfile(raw) {
  const bad = { error: t("results.profileBad") };
  let link;
  try { link = new URL(raw); } catch { return bad; }
  const rule = PROFILES[link.hostname.toLowerCase().replace(/^(www|m)\./, "")];
  if (!rule || link.protocol !== "https:" || link.username || link.password || link.port) return bad;
  const hit = rule[1].exec(link.pathname.replace(/^\/+|\/+$/g, "").toLowerCase());
  if (!hit || NOT_HANDLES.has(hit[1])) return bad;
  return { value: { url: rule[2](hit[1]), platform: rule[0], handle: hit[1] } };
}

function ago(seconds) {
  const diff = seconds - Date.now() / 1000;
  const rtf = intl("RelativeTimeFormat", { numeric: "auto" });
  const [unit, size] = [["day", 86400], ["hour", 3600], ["minute", 60]].find(([, s]) => Math.abs(diff) >= s) || ["second", 1];
  return rtf.format(Math.round(diff / size), unit);
}

function profileState(p) {
  if (p.problem) {
    if (p.problem.key === "profile.needs_instagram") {
      return `<a class="profile-state link" href="#/settings">${esc(t("results.connectInstagram"))}</a>`;
    }
    return `<small class="profile-state bad">${esc(tx(p.problem, t("results.profileBad")))}</small>`;
  }
  const text = p.read_at ? t("results.profileRead", { n: p.clips, when: ago(p.read_at) }) : t("results.profileNew");
  return `<small class="profile-state">${esc(text)}</small>`;
}

function profileRow(p) {
  return `<span class="profile-row">${platformIcon(p.platform)}<span class="profile-text"><b>@${esc(p.handle)}</b>${profileState(p)}</span></span>`;
}

function platformRow(p) {
  const cols = [["pfClips", p.posts], ["pfViews", p.views], ["pfLikes", p.likes], ["pfComments", p.comments]];
  if (p.shares) cols.push(["pfShares", p.shares]);
  if (p.saved) cols.push(["pfSaved", p.saved]);
  if (p.subscribers) cols.push(["pfFollowers", p.subscribers]);
  const nums = cols.map(([key, n]) => `<span>${esc(t(`results.${key}`, { n: fmtNum(n) }))}</span>`).join("");
  return `<li class="platform-row">${platformIcon(p.platform)}<b>${esc(LABELS[p.platform] || p.platform)}</b><span class="platform-nums">${nums}</span></li>`;
}

const fmtNum = (n) => intl("NumberFormat").format(Number(n || 0));

function findingRow(f) {
  const detail = [
    t("results.count", { n: f.count }),
    f.watched != null ? t("results.watchedShort", { p: Math.round(100 * f.watched) }) : "",
    f.engagement != null ? t("results.engagement", { p: (100 * f.engagement).toFixed(1) }) : "",
    f.share_rate ? t("results.shareRate", { p: (100 * f.share_rate).toFixed(2) }) : "",
    f.save_rate ? t("results.saveRate", { p: (100 * f.save_rate).toFixed(2) }) : "",
    f.follow_rate ? t("results.followRate", { p: (100 * f.follow_rate).toFixed(2) }) : "",
  ].filter(Boolean).join(" · ");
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
    item.shares ? t("results.pfShares", { n: fmtNum(item.shares) }) : "",
    item.saved ? t("results.pfSaved", { n: fmtNum(item.saved) }) : "",
    item.subscribers ? t("results.pfFollowers", { n: fmtNum(item.subscribers) }) : "",
    item.watched != null ? t("results.watchedShort", { p: Math.round(100 * item.watched) }) : "",
  ].filter(Boolean).join(" · ");
  return `<li class="finding ${up ? "up" : "down"}">
    <span>${esc(item.title || "—")}${bits ? `<small>${esc(bits)}</small>` : ""}</span>
    <b>${esc(t("results.factor", { x: fmtNum(item.factor) }))}</b></li>`;
}

function renderOverviewBlocks() {
  const kpis = $("#resultsKpis");
  if (kpis && overview) {
    const totals = overview.totals || {};
    const cards = totals.clips ? [
      ["results.kpiClips", totals.clips],
      ["results.kpiViews", totals.views],
      ["results.kpiLikes", totals.likes],
      ["results.kpiComments", totals.comments],
      ...(totals.shares ? [["results.kpiShares", totals.shares]] : []),
      ...(totals.saved ? [["results.kpiSaved", totals.saved]] : []),
      ...(totals.subscribers ? [["results.kpiFollowers", totals.subscribers]] : []),
    ] : [];
    kpis.innerHTML = cards.map(([key, val]) => `<div class="kpi"><span>${esc(t(key))}</span><b>${esc(fmtNum(val))}</b></div>`).join("");
  }
  const plats = overview?.platforms || [];
  $("#resultsPlatformsBox").hidden = !plats.length;
  $("#resultsPlatforms").innerHTML = plats.map(platformRow).join("");
  const lastEl = $("#resultsLastSynced");
  if (lastEl) {
    const ts = overview?.last_synced;
    lastEl.hidden = !ts;
    if (ts) lastEl.textContent = t("results.updated", { when: new Date(ts * 1000).toLocaleString() });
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
  summary.hidden = !found.measured && Boolean(found.totals?.clips);
  $("#resultsFindingsBox").hidden = summary.hidden && !found.findings.length;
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

async function loadProfiles() {
  try {
    const { profiles } = await api.resultsProfiles();
    if (!$("#resultsProfiles input")?.value) profileEditor.set(profiles);
  } catch (err) {
    toast(tx(err.t, err.message));
  }
}

async function loadResults() {
  loadProfiles();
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
    const measured = await api.refreshResults();
    const synced = await api.syncResults();
    await loadResults();
    toast(t("results.read", { n: (measured.read || 0) + (synced.synced || 0) }));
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
  onView("results", loadResults);
  $("#resultsRefresh").addEventListener("click", refresh);
  profileEditor = new ListEditor($("#resultsProfiles"), {
    type: "url", variant: "rows", label: t("results.profilesLabel"), placeholder: t("results.profilesPlaceholder"),
    max: 6, maxLength: 200, parse: parseProfile, show: profileRow, name: (p) => p.url,
    save: async (next) => (await api.saveResultsProfiles(next.map((p) => p.url))).profiles,
  });
  profileEditor.set([]);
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
