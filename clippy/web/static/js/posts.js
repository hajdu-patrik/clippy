import { t, tx } from "./i18n.js";
import { platformLabel } from "./platforms.js";
import { esc, intl } from "./util.js";

export function whenText(seconds) {
  return intl("DateTimeFormat", { month: "short", day: "numeric", hour: "2-digit", minute: "2-digit" }).format(seconds * 1000);
}

const count = (n) => intl("NumberFormat", { notation: "compact" }).format(n || 0);

const percent = (x) => Math.round(100 * Math.min(1, x));

function curveHtml(s) {
  const curve = (s.curve || []).filter((p) => Array.isArray(p) && p.length === 2);
  if (curve.length < 2) return "";
  const top = Math.max(1, ...curve.map((p) => p[1]));
  const points = [[0, curve[0][1]], ...curve].map(([x, y]) => `${(100 * x).toFixed(1)},${(30 - 28 * y / top).toFixed(1)}`);
  const label = t("results.curve", { p: percent(s.hold ?? curve[0][1]) });
  return `<svg class="retention" viewBox="0 0 100 30" preserveAspectRatio="none" role="img" aria-label="${esc(label)}">
    <polyline points="${points.join(" ")}"/></svg>`;
}

function statsHtml(s) {
  if (!s) return "";
  const parts = [
    t("results.views", { n: count(s.views) }),
    s.likes ? `❤ ${count(s.likes)}` : "",
    s.comments ? `💬 ${count(s.comments)}` : "",
    s.shares ? `↗ ${count(s.shares)}` : "",
    s.saved ? `🔖 ${count(s.saved)}` : "",
    s.subscribers ? `+${count(s.subscribers)} ${t("results.followersShort")}` : "",
    s.watched != null ? t("results.watched", { p: Math.round(100 * s.watched) }) : "",
    s.hold != null ? t("results.hold", { p: percent(s.hold) }) : "",
  ].filter(Boolean);
  return `<span class="post-stats">${esc(parts.join(" · "))}</span>${curveHtml(s)}`;
}

function plannedHtml(c) {
  return (c.scheduled || []).map((s) => `<li class="post planned"><b>${esc(whenText(s.due))}</b>
    <span class="pf-list">${s.platforms.map(platformLabel).join("")}</span>
    <button type="button" class="link-btn" data-act="unschedule" data-sid="${s.id}">${esc(t("publish.unschedule"))}</button></li>`).join("");
}

export function postsHtml(c) {
  const posts = c.posts || [];
  const planned = plannedHtml(c);
  if (!posts.length && !planned) return "";
  const items = posts.map((p) => {
    const label = platformLabel(p.platform);
    if (p.state === "failed" || p.state === "unconfirmed") {
      return `<li class="post failed"><b>${label}</b> ${esc(tx(p.error_t, t(`publish.state.${p.state}`)))}</li>`;
    }
    const what = esc(t(`publish.state.${p.state}`));
    const link = p.url ? ` <a href="${esc(p.url)}" target="_blank" rel="noopener noreferrer">${esc(t("publish.open"))}</a>` : "";
    const unlink = p.state === "linked"
      ? ` <button type="button" class="link-btn" data-act="unlink" data-pid="${Number(p.id)}">${esc(t("publish.unlink"))}</button>` : "";
    const logStats = ` <button type="button" class="link-btn" data-act="stats" data-pid="${Number(p.id)}">${esc(t("stats.edit"))}</button>`;
    return `<li class="post ok"><b>${label}</b> ${what}${link}${logStats}${unlink}${statsHtml(p.stats)}</li>`;
  }).join("");
  return `<ul class="posts" aria-label="${esc(t("publish.posts"))}">${planned}${items}</ul>`;
}
