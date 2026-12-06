import { api } from "./api.js";
import { t, tx } from "./i18n.js";
import { bindLlm, loadLlm } from "./llm.js";
import { onLive } from "./live.js";
import { ListEditor } from "./listedit.js";
import { LABELS, platformIcon } from "./platforms.js";
import { loadAccounts } from "./publish.js";
import { state } from "./state.js";
import { bindKit, loadKit } from "./kit.js";
import { bindResults, loadResults } from "./results.js";
import { bindPicks, loadPicks } from "./picks.js";
import { bindWatches, loadWatches } from "./watches.js";
import { isActive, onView } from "./views.js";
import { formatBytes } from "./sidebar.js";
import { $, copyText, esc, toast } from "./util.js";
import { actions, blank, button } from "./ui.js";

let storageCache = null;
let glossary = null;
let profileLinks = null;

function showSettingsTab(tab) {
  document.querySelectorAll("#settingsTabs [data-stab]").forEach((btn) =>
    btn.setAttribute("aria-selected", btn.dataset.stab === tab ? "true" : "false"));
  document.querySelectorAll("#view-settings [data-spanel]").forEach((panel) => {
    panel.hidden = panel.dataset.spanel !== tab;
  });
  if (tab === "asr") loadGlossary();
  if (tab === "storage") loadStorage();
}

async function loadGlossary() {
  try {
    const res = await api.glossary();
    glossary ||= new ListEditor($("#glossary"), { label: t("asr.title"), placeholder: t("asr.placeholder"),
      max: res.max, maxLength: res.max_length, save: async (terms) => (await api.saveGlossary(terms)).terms });
    glossary.set(res.terms);
  } catch {}
}

function renderStorage(s) {
  storageCache = s;
  const grid = $("#storageKpis");
  if (!grid || !s) return;
  grid.innerHTML = [
    ["Active chats", formatBytes(s.chats_bytes)],
    ["Shared cache", formatBytes(s.cache_bytes)],
    ["Video library", formatBytes(s.library_bytes)],
    ["Reclaimable orphan cache", formatBytes(s.orphan_bytes)],
  ].map(([label, val]) => `<div class="kpi"><span>${esc(label)}</span><b>${esc(val)}</b></div>`).join("");
  const btn = $("#storageGcBtn");
  if (btn) btn.disabled = !(s.orphan_bytes > 0 || s.pending_deletes > 0);
}

async function loadStorage() {
  try { renderStorage(await api.storage()); } catch {}
}

async function runStorageGc() {
  const size = formatBytes(storageCache?.orphan_bytes || 0);
  if (!confirm(t("storage.confirmGc", { size }))) return;
  const btn = $("#storageGcBtn");
  const status = $("#storageStatus");
  btn.disabled = true;
  try {
    const protect = Boolean($("#storageProtectGolden")?.checked);
    const res = await api.storageGc(protect);
    const msg = t("storage.gcDone", { size: formatBytes(res.freed_bytes), n: res.removed || 0 });
    if (status) status.textContent = msg;
    toast(msg);
    await loadStorage();
  } catch (err) {
    if (status) status.textContent = tx(err.t, err.message);
  } finally {
    btn.disabled = false;
  }
}

export async function loadSettings() {
  try { state.settings = await api.settings(); } catch { return; }
}

function dateText(seconds) {
  return new Date(seconds * 1000).toLocaleDateString(document.documentElement.lang || undefined);
}

let opened = null;
let pasting = false;

const named = (key, a) => `aria-label="${esc(t(key, { platform: a.label }))}"`;

function accountActions(name, a) {
  const data = (account) => ({ account, platform: name });
  const keys = button(t("accounts.appKeys"), { data: data("setup"), attrs: named("accounts.appKeysFor", a) });
  if (a.connected) {
    return actions(keys, button(t("accounts.disconnect"), { variant: "ghost danger", data: data("disconnect"),
      attrs: named("accounts.disconnectFor", a) }));
  }
  if (a.configured) {
    return actions(keys, button(t("accounts.signIn"), { variant: "", data: data("signin"), attrs: named("accounts.signInFor", a) }));
  }
  return actions(button(t("accounts.setup"), { variant: "", data: data("setup"), attrs: named("accounts.setupFor", a) }));
}

function keyField(name, f) {
  const label = t(`accounts.field.${f.name}`) + (f.optional ? ` ${t("accounts.optional")}` : "");
  const id = `key-${name}-${f.name}`;
  return `<label class="setup-field" for="${id}"><span>${esc(label)}</span>
    <input class="field" id="${id}" name="${f.name}" type="${f.secret ? "password" : "text"}" autocomplete="off"
      autocapitalize="off" spellcheck="false" maxlength="300" data-required="${f.optional || f.set ? "" : "1"}"
      placeholder="${esc(f.set ? t("accounts.keepSaved") : "")}"></label>`;
}

function tokenForm(name) {
  return `<li class="account-setup" data-platform="${name}"><label for="igToken">${esc(t("accounts.tokenLabel"))}</label>
    <p class="hint" id="igTokenHint">${esc(t("accounts.tokenHint"))}</p>
    <input class="field" id="igToken" type="password" autocomplete="off" autocapitalize="off" spellcheck="false"
      maxlength="2000" placeholder="IGAA…" aria-describedby="igTokenHint">
    ${actions(button(t("accounts.back"), { data: { account: "back" } }),
      button(t("accounts.tokenSave"), { variant: "primary", data: { account: "token-save" } }))}</li>`;
}

function setupPanel(name, a) {
  if (pasting) return tokenForm(name);
  const paste = a.pasteable
    ? `<button type="button" class="link-btn" data-account="token">${esc(t("accounts.pasteInstead"))}</button>` : "";
  const forget = a.saved ? button(t("accounts.forget"), { variant: "ghost danger", data: { account: "forget", platform: name } }) : "";
  return `<li class="account-setup" data-platform="${name}"><ol class="setup-steps">
    <li><span>${esc(t(`accounts.app.${name}`))}</span>
      <a href="${esc(a.console)}" target="_blank" rel="noopener noreferrer">${esc(t("accounts.openConsole"))}</a></li>
    <li><span>${esc(t("accounts.redirectStep"))}</span>
      <div class="copy-row"><code>${esc(a.redirect).replaceAll("/", "/<wbr>")}</code>${button(t("accounts.copy"), { data: { account: "copy", value: a.redirect } })}</div></li>
    <li><span>${esc(t("accounts.keysStep"))}</span>
      <div class="setup-fields">${a.fields.map((f) => keyField(name, f)).join("")}</div></li></ol>
    ${paste}
    ${actions(forget, button(t("settings.cancel"), { data: { account: "cancel" } }),
      button(t("accounts.saveSignIn"), { variant: "primary", data: { account: "save", platform: name } }))}</li>`;
}

function accountRow(name, a, here) {
  const open = here && opened === name;
  const until = a.connected && a.expires && !a.lasting ? ` · ${t("accounts.until", { date: dateText(a.expires) })}` : "";
  const status = a.connected ? t("accounts.signedInAs", { name: a.name || a.label }) + until : t("accounts.off");
  const notice = state.accounts?.notices?.[name];
  return `<li class="account platform${a.connected ? " on" : ""}" data-platform="${name}">${platformIcon(name)}
    <div><b>${esc(a.label)}</b><span class="account-state">${esc(status)}</span>
    ${notice ? `<span class="account-error" role="alert">${esc(tx(notice, ""))}</span>` : ""}</div>
    ${here && !open ? accountActions(name, a) : ""}</li>${open ? setupPanel(name, a) : ""}`;
}

function accountGroup(title, hint, rows) {
  return rows.length ? `<h4 class="day">${esc(title)}</h4><ul class="account-list">${rows.join("")}</ul>${hint ? `<p class="hint">${esc(hint)}</p>` : ""}` : "";
}

function renderAccounts() {
  const data = state.accounts;
  const list = $("#accountList");
  if (!data) {
    list.innerHTML = blank(t("accounts.loading"));
    return;
  }
  const rows = (posting) => Object.entries(data.accounts).filter(([, a]) => Boolean(a.posting) === posting)
    .map(([name, a]) => accountRow(name, a, data.here));
  list.innerHTML = accountGroup(t("accounts.groupPost"), "", rows(true))
    + accountGroup(t("accounts.groupChannel"), t("accounts.channelHint"), rows(false));
  $("#accountsHere").hidden = data.here;
}

async function refreshAccounts() {
  await loadAccounts();
  if (isActive("settings")) renderAccounts();
}

function openSettings() {
  opened = null;
  pasting = false;
  renderAccounts();
  refreshAccounts();
  loadLlm();
  loadGlossary();
  loadStorage();
  document.dispatchEvent(new CustomEvent("clippy:settingsOpen"));
}

const SITE_OF = { "youtube.com": "YouTube", "youtu.be": "YouTube", "tiktok.com": "TikTok", "instagram.com": "Instagram",
  "facebook.com": "Facebook", "x.com": "X", "twitter.com": "X", "twitch.tv": "Twitch", "kick.com": "Kick", "threads.net": "Threads" };

function siteName(host) {
  const bare = host.replace(/^(www|m)\./, "");
  const known = Object.keys(SITE_OF).find((domain) => bare === domain || bare.endsWith(`.${domain}`));
  return known ? SITE_OF[known] : bare;
}

function parseLink(raw) {
  let url;
  try {
    url = new URL(raw);
  } catch {
    return { error: t("settings.linkBad") };
  }
  if (!/^https?:$/.test(url.protocol) || !url.hostname.includes(".")) return { error: t("settings.linkBad") };
  const value = `${siteName(url.hostname)}: ${url.href}`;
  const max = state.settings.limits?.line;
  return max && value.length > max ? { error: t("settings.linkLong", { max }) } : { value };
}

function splitLink(item) {
  const at = item.search(/https?:\/\//);
  return at < 0 ? { label: "", url: item } : { label: item.slice(0, at).replace(/:\s*$/, ""), url: item.slice(at) };
}

function showLink(item) {
  const { label, url } = splitLink(item);
  const platform = Object.keys(LABELS).find((name) => LABELS[name] === label);
  return `${platform ? platformIcon(platform, "sm") : ""}<span class="link-text"><b>${esc(label || url)}</b>${label ? `<small>${esc(url)}</small>` : ""}</span>`;
}

function openBrand() {
  const links = state.settings.profile_links || [];
  profileLinks ||= new ListEditor($("#profileLinks"), { type: "url", variant: "rows", label: t("settings.links"),
    placeholder: t("settings.linkPlaceholder"), max: state.settings.limits?.links, maxLength: state.settings.limits?.line,
    parse: parseLink, show: showLink, name: (item) => splitLink(item).url,
    save: async (items) => {
      state.settings = await api.saveProfileLinks(items.join("\n"));
      return state.settings.profile_links;
    } });
  profileLinks.max = state.settings.limits?.links;
  profileLinks.set(links);
  loadKit();
}

function openSetup(platform) {
  opened = platform;
  pasting = false;
  renderAccounts();
  $(`#accountList .account-setup[data-platform="${platform}"] input`)?.focus();
}

async function saveAndSignIn(button) {
  const card = button.closest(".account-setup");
  const inputs = [...card.querySelectorAll(".setup-fields input")];
  const missing = inputs.find((i) => i.dataset.required && !i.value.trim());
  inputs.forEach((i) => (i === missing ? i.setAttribute("aria-invalid", "true") : i.removeAttribute("aria-invalid")));
  if (missing) {
    toast(t("accounts.missingKeys"));
    missing.focus();
    return;
  }
  const values = Object.fromEntries(inputs.map((i) => [i.name, i.value.trim()]));
  const { platform } = card.dataset;
  button.disabled = true;
  try {
    const { configured } = await api.setupAccount(platform, values);
    if (!configured) throw new Error(t("accounts.missingKeys"));
    location.assign((await api.connectAccount(platform)).url);
  } catch (err) {
    toast(tx(err.t, err.message));
    button.disabled = false;
  }
}

async function saveToken(button) {
  const token = $("#igToken").value.trim();
  if (!token) {
    $("#igToken").focus();
    return;
  }
  button.disabled = true;
  try {
    await api.instagramToken(token);
    opened = null;
    pasting = false;
    toast(t("accounts.saved"));
    await refreshAccounts();
  } catch (err) {
    toast(tx(err.t, err.message));
    button.disabled = false;
  }
}

const LOCAL = {
  setup: (b) => openSetup(b.dataset.platform),
  cancel: () => { opened = null; renderAccounts(); },
  token: () => { pasting = true; renderAccounts(); $("#igToken").focus(); },
  back: () => { pasting = false; renderAccounts(); },
  copy: async (b) => toast(t(await copyText(b.dataset.value) ? "accounts.copied" : "copy.hint")),
  save: saveAndSignIn,
  "token-save": saveToken,
};

const REMOTE = {
  signin: async (platform) => location.assign((await api.connectAccount(platform)).url),
  disconnect: (platform) => api.disconnectAccount(platform),
  forget: async (platform) => { await api.forgetAccountApp(platform); opened = null; },
};

async function onAccount(event) {
  const button = event.target.closest("button[data-account]");
  if (!button) return;
  const { account, platform } = button.dataset;
  if (LOCAL[account]) {
    await LOCAL[account](button);
    return;
  }
  button.disabled = true;
  try {
    await REMOTE[account](platform);
    if (account !== "signin") await refreshAccounts();
  } catch (err) {
    toast(tx(err.t, err.message));
  } finally {
    button.disabled = false;
  }
}

export function bindSettings() {
  onView("settings", openSettings);
  onView("brand", openBrand);
  onView("daily", loadPicks);
  onView("watched", loadWatches);
  onView("results", loadResults);
  $("#settingsTabs")?.addEventListener("click", (e) => {
    const tab = e.target.closest("button[data-stab]")?.dataset.stab;
    if (tab) showSettingsTab(tab);
  });
  $("#storageRefresh")?.addEventListener("click", loadStorage);
  $("#storageGcBtn")?.addEventListener("click", runStorageGc);
  $("#accountList").addEventListener("click", onAccount);
  $("#accountList").addEventListener("keydown", (e) => {
    if (e.key !== "Enter" || e.target.tagName !== "INPUT") return;
    e.preventDefault();
    e.target.closest(".account-setup")?.querySelector('button[data-account="token-save"], button[data-account="save"]')?.click();
  });
  bindLlm();
  bindPicks();
  bindWatches();
  bindResults();
  bindKit();
  onLive((event) => {
    if (event.type === "settings") state.settings = event.settings;
    if (event.type === "accounts") refreshAccounts();
  });
}
