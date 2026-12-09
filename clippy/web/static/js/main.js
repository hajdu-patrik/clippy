import { api } from "./api.js";
import { openChat } from "./chat.js";
import { bindComposer } from "./composer.js";
import { bindDrawer, closeDrawer } from "./drawer.js";
import { applyStatic, loadCatalog } from "./i18n.js";
import { startLive } from "./live.js";
import { askOnce } from "./llm.js";
import { bindSettings, loadSettings } from "./settings.js";
import { bindPublish } from "./publish.js";
import { bindCampaigns } from "./campaigns.js";
import { bindSchedule } from "./schedule.js";
import { bindProjects } from "./projects.js";
import { showView, viewOf } from "./views.js";
import { bindViewport } from "./viewport.js";
import { bindNotify } from "./notify.js";
import { bindTabs } from "./tabs.js";
import { bindTheme } from "./theme.js";
import { bindVoice } from "./voice.js";
import { bindCopyDialog } from "./cards.js";
import { bindScroll } from "./messages.js";
import { bindSidebarChrome, loadChats, setWorker } from "./sidebar.js";
import { state } from "./state.js";
import { $ } from "./util.js";

const STATUS_POLL_MS = 4000;

function newChat() {
  location.hash = "";
  closeDrawer();
  $("#input").focus();
}

function route() {
  if (location.hash === "#settings") {
    history.replaceState(null, "", "#/settings");
  }
  const view = viewOf(location.hash);
  closeDrawer();
  if (view) {
    if (state.current) openChat(null);
    showView(view);
    return;
  }
  showView(null);
  const match = location.hash.match(/^#\/chat\/(\d+)/);
  openChat(match ? Number(match[1]) : null);
}

async function refreshStatus() {
  if (document.hidden) return;
  try { setWorker(await api.status()); } catch { return; }
}

function bindChrome() {
  $("#newChat").addEventListener("click", newChat);
  $("#newChatTop").addEventListener("click", newChat);
  document.addEventListener("keydown", (e) => {
    const typing = /^(INPUT|TEXTAREA)$/.test(document.activeElement?.tagName || "");
    if ((e.ctrlKey || e.metaKey) && e.shiftKey && e.key.toLowerCase() === "o") {
      e.preventDefault();
      newChat();
    } else if (e.key === "/" && !typing) {
      e.preventDefault();
      $("#input").focus();
    }
  });
  window.addEventListener("hashchange", route);
  document.addEventListener("visibilitychange", () => { if (!document.hidden) refreshStatus(); });
  bindDrawer();
  bindSidebarChrome();
  bindScroll();
  bindSettings();
  bindPublish();
  bindSchedule();
  bindCampaigns();
  bindProjects();
  bindTabs();
  bindViewport();
  bindNotify();
  bindVoice();
  bindCopyDialog();
}

bindTheme();
await loadCatalog(api.i18n);
applyStatic();
bindChrome();
bindComposer();
await loadChats();
await refreshStatus();
await loadSettings();
startLive();
setInterval(refreshStatus, STATUS_POLL_MS);
route();
await askOnce();
if (matchMedia("(pointer: fine)").matches) $("#input").focus();
