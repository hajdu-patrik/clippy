import { api } from "./api.js";
import { currentChat, state } from "./state.js";
import { closeDrawer } from "./drawer.js";
import { chatTitle, t, tx } from "./i18n.js";
import { fmtEta, stageName, updateTitle } from "./progress.js";
import { $, store, toast } from "./util.js";

const SIDE_COLLAPSED_KEY = "clippy-side-collapsed";
let filterQuery = "";

export function formatBytes(bytes) {
  const n = Number(bytes || 0);
  if (n <= 0) return "0 KB";
  if (n < 1024 * 1024) return `${Math.max(1, Math.round(n / 1024))} KB`;
  if (n < 1024 * 1024 * 1024) return `${(n / (1024 * 1024)).toFixed(1)} MB`;
  return `${(n / (1024 * 1024 * 1024)).toFixed(2)} GB`;
}

export function setHeader() {
  const chat = currentChat();
  $("#chatTitle").textContent = chat ? chatTitle(chat.title) : "Clippy";
  $("#chatSub").textContent = chat?.video_title ? t("header.video", { title: chat.video_title }) : (chat?.source || "");
  updateTitle();
}

export async function loadChats() {
  state.chats = await api.chats();
  renderSidebar();
  setHeader();
}

function busyChats() {
  const ids = new Set((state.status?.queue || []).map((q) => q.chat_id));
  for (const job of state.status?.running || []) ids.add(job.chat_id);
  if (state.status?.current) ids.add(state.status.current.chat_id);
  return ids;
}

function chatItem(chat, busy) {
  const el = document.createElement("div");
  el.className = "chat-item" + (chat.id === state.current ? " active" : "");
  el.setAttribute("role", "listitem");
  if (busy) {
    const dot = document.createElement("span");
    dot.className = "running";
    dot.title = t("side.running");
    el.append(dot);
  }
  const title = document.createElement("a");
  title.className = "t";
  title.href = `#/chat/${chat.id}`;
  const label = document.createElement("span");
  label.className = "t-text";
  label.textContent = chatTitle(chat.title);
  title.append(label);
  const actions = document.createElement("span");
  actions.className = "actions";
  for (const [act, btnLabel, icon] of [["rename", t("side.rename"), "#i-edit"], ["delete", t("side.delete"), "#i-trash"]]) {
    const btn = document.createElement("button");
    btn.className = "icon-btn";
    btn.dataset.act = act;
    btn.title = btnLabel;
    btn.setAttribute("aria-label", `${btnLabel}: ${chatTitle(chat.title)}`);
    btn.innerHTML = `<svg aria-hidden="true"><use href="${icon}"/></svg>`;
    actions.append(btn);
  }
  el.append(title, actions);
  el.addEventListener("click", (e) => {
    const act = e.target.closest("button")?.dataset.act;
    if (act === "rename") renameChat(chat, el);
    else if (act === "delete") deleteChat(chat);
    else closeDrawer();
  });
  el.addEventListener("dblclick", () => renameChat(chat, el));
  return el;
}

function bucketOf(ts) {
  const now = new Date();
  const startOfToday = new Date(now.getFullYear(), now.getMonth(), now.getDate()).getTime() / 1000;
  if ((ts || 0) >= startOfToday) return "side.today";
  if ((ts || 0) >= startOfToday - 6 * 86400) return "side.week";
  return "side.older";
}

let renderedBusy = "";

export function renderSidebar() {
  const list = $("#chatList");
  const busy = busyChats();
  renderedBusy = [...busy].sort().join(",");
  const q = filterQuery.trim().toLowerCase();
  const shown = q ? state.chats.filter((c) => `${chatTitle(c.title)} ${c.video_title || ""}`.toLowerCase().includes(q))
    : state.chats;
  if (!shown.length) {
    const empty = document.createElement("div");
    empty.className = "empty-list";
    empty.textContent = t(q ? "projects.none" : "side.empty");
    list.replaceChildren(empty);
    return;
  }
  const nodes = [];
  let lastBucket = "";
  for (const chat of shown) {
    const b = bucketOf(chat.updated || chat.created);
    if (b !== lastBucket) {
      lastBucket = b;
      const head = document.createElement("div");
      head.className = "chat-bucket";
      head.textContent = t(b);
      nodes.push(head);
    }
    nodes.push(chatItem(chat, busy.has(chat.id)));
  }
  list.replaceChildren(...nodes);
}

function renameChat(chat, el) {
  const input = document.createElement("input");
  input.value = chat.title;
  input.maxLength = 120;
  input.setAttribute("aria-label", t("side.chatTitle"));
  el.querySelector(".t").replaceWith(input);
  input.focus();
  input.select();
  let done = false;
  const finish = async (save) => {
    if (done) return;
    done = true;
    const title = input.value.trim();
    if (save && title && title !== chat.title) {
      try { await api.renameChat(chat.id, title); } catch (err) { toast(t("side.renameFailed", { error: err.message })); }
    }
    await loadChats();
  };
  input.addEventListener("keydown", (e) => {
    if (e.key === "Enter") finish(true);
    if (e.key === "Escape") finish(false);
  });
  input.addEventListener("blur", () => finish(true));
  input.addEventListener("click", (e) => e.stopPropagation());
}

function releaseMediaHandles() {
  for (const video of document.querySelectorAll("#messages video")) {
    try {
      video.pause();
      video.removeAttribute("src");
      video.load();
    } catch {}
  }
}

async function deleteChat(chat) {
  let info = null;
  try { info = await api.chatStorage(chat.id); } catch { info = null; }
  const size = formatBytes(info?.total_freed_bytes || 0);
  const key = info?.running_job ? "side.confirmDeleteRunning" : "side.confirmDelete";
  const ok = confirm(t(key, { title: chatTitle(chat.title), size }));
  if (!ok) return;
  if (state.current === chat.id) {
    releaseMediaHandles();
    location.hash = "";
    await new Promise((r) => setTimeout(r, 40));
  }
  let res;
  try { res = await api.deleteChat(chat.id); } catch (err) { toast(t("side.deleteFailed", { error: err.message })); return; }
  await loadChats();
  if (res?.freed_bytes) toast(t("side.deletedFreed", { size: formatBytes(res.freed_bytes) }));
}

export function bindSidebarChrome() {
  const applyCollapsed = (on) => {
    $("#app").classList.toggle("side-collapsed", on);
    const exp = $("#expandSide");
    if (exp) exp.hidden = !on;
    store.set(SIDE_COLLAPSED_KEY, on ? "1" : "0");
  };
  applyCollapsed(store.get(SIDE_COLLAPSED_KEY) === "1");
  $("#toggleSide")?.addEventListener("click", () => applyCollapsed(true));
  $("#expandSide")?.addEventListener("click", () => applyCollapsed(false));
  $("#chatSearch")?.addEventListener("input", (e) => {
    filterQuery = e.target.value || "";
    renderSidebar();
  });
}

export function setWorker(status) {
  state.status = status;
  const current = status?.current;
  const queued = status?.queue?.length || 0;
  const parallel = Math.max(0, (status?.running?.length || 0) - 1);
  const more = (parallel ? t("worker.parallel", { n: parallel }) : "") + (queued ? t("worker.more", { n: queued }) : "");
  if (current?.percent != null) {
    const stage = stageName(current.stage_key, current.stage) || t("worker.working");
    showWorker(true, `${stage} ${Math.round(current.percent)}% · ${fmtEta(current.eta)}${more}`, current.percent);
  } else {
    const label = status?.busy ? tx(current?.label_t, current?.label || t("worker.working")) + more
      : (queued ? t("worker.queued", { n: queued }) : t("worker.idle"));
    showWorker(Boolean(status?.busy), label, 0);
  }
  if ([...busyChats()].sort().join(",") !== renderedBusy && !$("#chatList input")) renderSidebar();
}

export function showWorker(busy, label, percent) {
  const text = $("#workerText");
  $("#worker").classList.toggle("busy", busy);
  text.textContent = label;
  text.title = label;
  $("#workerBar").style.transform = `scaleX(${Math.max(2, percent) / 100})`;
}
