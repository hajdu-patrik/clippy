import { api } from "./api.js";
import { go } from "./views.js";
import { t, tx } from "./i18n.js";
import { onLive } from "./live.js";
import { POSTING } from "./platforms.js";
import { whenText } from "./posts.js";
import { loadAccounts, state } from "./state.js";
import { $, esc, toast } from "./util.js";
import { PlatformPicker } from "./ui.js";

let target = null;

function caption(c) {
  return (c.txt || "").split("\n---\n")[0].trim() || c.clip?.description || c.clip?.title || "";
}

let picker = null;
const platforms = () => (picker ||= new PlatformPicker($("#postPlatforms"), { accounts: () => state.accounts?.accounts }));

function renderPlatforms() {
  platforms().render(platforms().usable());
  const any = platforms().usable().length > 0;
  $("#postSend").disabled = !any;
  $("#postSettings").hidden = any;
  syncOptions();
}

function chosen() {
  return platforms().selected();
}

function syncOptions() {
  const picked = new Set(chosen());
  const timed = picked.has("youtube") && $("#postWhen").value === "later";
  const any = POSTING.some((name) => state.accounts?.accounts?.[name]?.connected);
  $("#ytOption").hidden = !picked.has("youtube") || timed;
  $("#ttOption").hidden = !picked.has("tiktok");
  $("#postNote").textContent = timed ? t("sched.youtube") : state.accounts ? t(any ? "publish.note" : "publish.noAccount") : "";
  if (state.accounts) $("#postSend").disabled = !picked.size;
}

export async function openPostDialog(clip) {
  target = clip;
  $("#postTitle").textContent = t("publish.title", { n: clip.number });
  $("#postCaption").value = caption(clip);
  const d = clip.clip || {};
  $("#variantOption").hidden = !d.alt_title;
  $("#postVariant").innerHTML = [["a", d.title], ["b", d.alt_title]].filter(([, x]) => x)
    .map(([v, x]) => `<option value="${v}">${esc(t(v === "a" ? "publish.variantA" : "publish.variantB", { title: x }))}</option>`).join("");
  $("#postWhen").value = "now";
  $("#postAt").value = "";
  syncWhen();
  $("#postPlatforms").innerHTML = "";
  $("#ytOption").hidden = $("#ttOption").hidden = $("#postSend").disabled = true;
  if (state.accounts) renderPlatforms();
  $("#postDialog").showModal();
  await loadAccounts();
  if (target === clip) renderPlatforms();
}

async function send(event) {
  event.preventDefault();
  if (!target) return;
  const platforms = chosen();
  if (!platforms.length) return;
  const later = $("#postWhen").value === "later";
  const at = later ? new Date($("#postAt").value).getTime() / 1000 : null;
  if (later && !at) {
    $("#postAt").focus();
    return;
  }
  const button = $("#postSend");
  button.disabled = true;
  try {
    await api.publish(state.current, target.number, {
      platforms, youtube_privacy: $("#ytPrivacy").value, tiktok_mode: $("#ttMode").value, at,
      variant: $("#postVariant").value || "a",
    });
    $("#postDialog").close();
    toast(later ? t("publish.planned", { date: whenText(at) }) : t("publish.started"));
  } catch (err) {
    toast(t("publish.failed", { error: tx(err.t, err.message) }));
  } finally {
    button.disabled = false;
  }
}

let linking = null;

export function openLinkDialog(clip) {
  linking = clip;
  $("#linkTitle").textContent = t("link.title", { n: clip.number });
  $("#linkUrl").value = "";
  $("#linkDialog").showModal();
  $("#linkUrl").focus();
}

async function sendLink(event) {
  event.preventDefault();
  const url = $("#linkUrl").value.trim();
  if (!linking || !url) return;
  const button = $("#linkSend");
  button.disabled = true;
  try {
    await api.linkPost(state.current, linking.number, url);
    $("#linkDialog").close();
    toast(t("link.done"));
  } catch (err) {
    toast(tx(err.t, err.message));
  } finally {
    button.disabled = false;
  }
}

export async function unlinkPost(clip, postId) {
  try {
    await api.unlinkPost(state.current, clip.number, postId);
    toast(t("publish.unlinked"));
  } catch (err) {
    toast(tx(err.t, err.message));
  }
}

let statsTarget = null;

export function openStatsDialog(clip, postId) {
  const post = (clip.posts || []).find((p) => Number(p.id) === Number(postId));
  if (!post) return;
  statsTarget = { clip, postId: Number(postId) };
  const s = post.stats || {};
  $("#statsTitle").textContent = t("stats.title", { n: clip.number });
  $("#statsViews").value = s.views ?? "";
  $("#statsLikes").value = s.likes ?? "";
  $("#statsComments").value = s.comments ?? "";
  $("#statsShares").value = s.shares ?? "";
  $("#statsSaved").value = s.saved ?? "";
  $("#statsSubs").value = s.subscribers ?? "";
  $("#statsDialog").showModal();
  $("#statsViews").focus();
}

async function sendStats(event) {
  event.preventDefault();
  if (!statsTarget) return;
  const num = (sel) => {
    const raw = $(sel).value.trim();
    return raw === "" ? null : Math.max(0, Math.round(Number(raw)));
  };
  const body = {
    views: num("#statsViews"),
    likes: num("#statsLikes"),
    comments: num("#statsComments"),
    shares: num("#statsShares"),
    saved: num("#statsSaved"),
    subscribers: num("#statsSubs"),
  };
  const btn = $("#statsSend");
  btn.disabled = true;
  try {
    await api.updatePostStats(state.current, statsTarget.clip.number, statsTarget.postId, body);
    $("#statsDialog").close();
    toast(t("stats.saved"));
  } catch (err) {
    toast(tx(err.t, err.message));
  } finally {
    btn.disabled = false;
  }
}

export async function cancelPlanned(id) {
  try {
    await api.cancelScheduled(id);
    toast(t("publish.unscheduled"));
  } catch (err) {
    toast(tx(err.t, err.message));
  }
}

function syncWhen() {
  const later = $("#postWhen").value === "later";
  $("#postAtBox").hidden = !later;
  if (later && !$("#postAt").value) {
    const soon = new Date(Date.now() + 3600 * 1000);
    soon.setMinutes(0, 0, 0);
    $("#postAt").value = new Date(soon.getTime() - soon.getTimezoneOffset() * 60000).toISOString().slice(0, 16);
  }
  $("#postSend").textContent = t(later ? "publish.schedule" : "publish.send");
  syncOptions();
}

export function bindPublish() {
  $("#postWhen").addEventListener("change", syncWhen);
  $("#postCancel").addEventListener("click", () => $("#postDialog").close());
  $("#postForm").addEventListener("submit", send);
  $("#linkForm").addEventListener("submit", sendLink);
  $("#linkCancel").addEventListener("click", () => $("#linkDialog").close());
  $("#statsForm")?.addEventListener("submit", sendStats);
  $("#statsCancel")?.addEventListener("click", () => $("#statsDialog").close());
  $("#postPlatforms").addEventListener("change", syncOptions);
  $("#postSettings").addEventListener("click", () => {
    $("#postDialog").close();
    go("settings");
  });
  onLive((event) => {
    if (event.type !== "accounts") return;
    loadAccounts().then(() => { if ($("#postDialog").open && target) renderPlatforms(); });
  });
}
