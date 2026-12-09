import { api } from "./api.js";
import { t, tx } from "./i18n.js";
import { onLive } from "./live.js";
import { state } from "./state.js";
import { $, esc, store, toast } from "./util.js";

const ASKED_KEY = "clippy-llm-asked";
const WITH_MODEL = ["ollama", "openrouter", "claude", "codex"];
const PILL_MODES = ["ollama", "codex", "openrouter", "claude"];
const CHAIN_MODES = ["codex", "openrouter", "claude", "ollama", "none"];
const ROLES = ["bulk", "editorial", "chat"];
const CUSTOM = "__custom";
const draft = { mode: "", models: {} };
const offered = {};
const pillStatus = {};
let chainState = null;
let chainDraft = { bulk: [], editorial: [], chat: [] };
let checking = 0;
let pillTicket = 0;

const current = () => state.llm?.modes.find((m) => m.id === draft.mode);

function fillDraft() {
  draft.mode = state.llm.mode;
  draft.models = Object.fromEntries(state.llm.modes.map((m) => [m.id, m.model]));
}

function modeCard(mode) {
  const on = mode.id === draft.mode;
  const readOnly = mode.id === "openai" || !state.llm.here;
  return `<li class="acct ${on ? "on" : ""}"><label class="llm-mode">
    <input type="radio" name="llmMode" value="${mode.id}" ${on ? "checked" : ""} ${readOnly ? "disabled" : ""}>
    <span class="acct-name"><b>${esc(t(`llm.mode.${mode.id}`))}</b>
    <span class="acct-tag">${esc(t(`llm.tag.${mode.id}`))}</span></span></label>
    <span class="acct-note">${esc(t(`llm.about.${mode.id}`))}</span></li>`;
}

function placeholderOf(mode) {
  return mode.default || t(`llm.placeholder.${mode.id}`);
}

function renderFields() {
  const mode = current();
  if (!mode) return;
  const here = state.llm.here;
  const hasModel = WITH_MODEL.includes(draft.mode);
  $("#llmModelBox").hidden = !hasModel;
  for (const id of ["llmKeyBox", "llmKeyHint", "llmModelHint"]) $(`#${id}`).hidden = draft.mode !== "openrouter";
  if (hasModel) renderModelPick(mode);
  $("#llmKey").value = "";
  $("#llmKey").placeholder = mode.key ? t("llm.keySaved", { key: mode.key }) : "sk-or-…";
  for (const id of ["llmModelPick", "llmModel", "llmKey", "llmTest", "llmSave"]) $(`#${id}`).disabled = !here || draft.mode === "openai";
}

function renderModelPick(mode) {
  const value = draft.models[draft.mode] || "";
  const list = (offered[draft.mode] || []).filter((m) => m !== mode.default);
  const custom = Boolean(value) && value !== mode.default && !list.includes(value);
  const label = mode.default ? t("llm.default", { model: mode.default }) : t("llm.defaultCli");
  $("#llmModelPick").innerHTML = [`<option value="">${esc(label)}</option>`,
    ...list.map((m) => `<option value="${esc(m)}">${esc(m)}</option>`),
    `<option value="${CUSTOM}">${esc(t("llm.other"))}</option>`].join("");
  $("#llmModelPick").value = custom ? CUSTOM : value === mode.default ? "" : value;
  $("#llmModel").hidden = !custom;
  $("#llmModel").value = custom ? value : "";
  $("#llmModel").placeholder = placeholderOf(mode);
}

async function loadModels(mode) {
  if (!WITH_MODEL.includes(mode) || offered[mode]) return;
  try { offered[mode] = (await api.llmModels(mode)).models; } catch { offered[mode] = []; }
  if (draft.mode === mode && current()) renderModelPick(current());
}

function pickModel() {
  const value = $("#llmModelPick").value;
  const custom = value === CUSTOM;
  $("#llmModel").hidden = !custom;
  draft.models[draft.mode] = custom ? $("#llmModel").value.trim() : value;
  if (custom) $("#llmModel").focus();
  else check();
}

function chainSig(chains) {
  return ROLES.map((r) => (chains?.[r] || []).map((s) => s.mode).join(",")).join("|");
}

function fullChainSig(chains) {
  return ROLES.map((r) => (chains?.[r] || []).map((s) => `${s.mode}:${(s.model || "").trim()}`).join(",")).join("|");
}

function syncRecipeAndDirty() {
  const sig = chainSig(chainDraft);
  const cards = [...document.querySelectorAll(".recipe-card[data-recipe]")];
  const checked = cards.map((el) => {
    const preset = chainState?.presets?.[el.dataset.recipe];
    return Boolean(preset && chainSig(preset) === sig);
  });
  const stop = checked.includes(true) ? checked.indexOf(true) : 0;
  cards.forEach((el, i) => {
    el.setAttribute("aria-checked", String(checked[i]));
    el.tabIndex = i === stop ? 0 : -1;
  });
  const dirty = Boolean(chainState?.chains && fullChainSig(chainDraft) !== fullChainSig(chainState.chains));
  const status = $("#llmChainStatus");
  if (status && dirty) {
    status.textContent = t("llm.chainsUnsaved");
    status.classList.remove("warn");
  } else if (status && status.textContent === t("llm.chainsUnsaved")) {
    status.textContent = "";
  }
}

function renderProviderPills() {
  const host = $("#llmProviderPills");
  if (!host) return;
  host.innerHTML = PILL_MODES.map((m) => {
    const st = pillStatus[m];
    const cls = st ? (st.ok ? "ok" : "warn") : "";
    const label = st ? (st.ok ? t("llm.pillReady") : t("llm.pillSetup")) : t("llm.pillChecking");
    return `<span class="provider-pill ${cls}"><i></i><span>${esc(t(`llm.mode.${m}`))}</span><b>${esc(label)}</b></span>`;
  }).join("");
}

async function probePills() {
  const ticket = ++pillTicket;
  renderProviderPills();
  await Promise.all(PILL_MODES.map(async (mode) => {
    try {
      const model = draft.models[mode] || "";
      const { problem } = await api.llmProblem({ mode, model, key: "" });
      if (ticket !== pillTicket) return;
      pillStatus[mode] = { ok: !problem };
    } catch {
      if (ticket !== pillTicket) return;
      pillStatus[mode] = { ok: false };
    }
    renderProviderPills();
  }));
}

function renderChainHealth() {
  const badge = $("#orQuotaBadge");
  const resetBtn = $("#llmHealthReset");
  const note = $("#llmHealthNote");
  if (!chainState) return;
  const q = chainState.openrouter_quota;
  if (badge) {
    badge.hidden = !q;
    if (q) {
      badge.className = "badge ok";
      badge.textContent = q.limit_remaining != null
        ? `OpenRouter: $${q.limit_remaining} left`
        : (q.is_free_tier ? `OpenRouter free · $${q.usage_daily} today` : `OpenRouter active`);
    }
  }
  const providers = Object.entries(chainState.health?.providers || {});
  const cooling = providers.filter(([, p]) => p.cooling);
  const fb = chainState.health?.last_fallback;
  if (resetBtn) resetBtn.hidden = !cooling.length;
  if (note) {
    const bits = [];
    for (const [name, p] of cooling) {
      bits.push(`${name} cooling down (${Math.ceil(p.remaining_s / 60)} min)`);
    }
    if (fb) bits.push(`Last fallback (${fb.role}): ${fb.from} → ${fb.to}`);
    note.hidden = !bits.length;
    note.textContent = bits.join(" · ");
  }
}

function renderChains() {
  const host = $("#llmChainRoles");
  if (!host) return;
  const here = chainState?.here !== false;
  host.innerHTML = ROLES.map((role) => {
    const steps = chainDraft[role] || [];
    const rows = steps.map((step, idx) => {
      const modeOpts = CHAIN_MODES.map((m) =>
        `<option value="${m}" ${m === step.mode ? "selected" : ""}>${esc(t(`llm.mode.${m}`))}</option>`).join("");
      return `<li class="chain-step" data-role="${role}" data-idx="${idx}">
        <span class="chain-num">${idx + 1}</span>
        <select class="chain-mode" aria-label="${esc(t(`llm.role.${role}`))} ${idx + 1}" ${here ? "" : "disabled"}>${modeOpts}</select>
        <input class="field chain-model" value="${esc(step.model || "")}" placeholder="${esc(t("llm.defaultModel"))}" aria-label="${esc(t("llm.model"))}" maxlength="100" ${here ? "" : "disabled"}>
        <div class="chain-step-btns">
          <button type="button" class="icon-btn chain-up" data-cact="up" ${idx === 0 || !here ? "disabled" : ""} aria-label="${esc(t("llm.moveUp"))}"><svg aria-hidden="true"><use href="#i-down"/></svg></button>
          <button type="button" class="icon-btn" data-cact="down" ${idx === steps.length - 1 || !here ? "disabled" : ""} aria-label="${esc(t("llm.moveDown"))}"><svg aria-hidden="true"><use href="#i-down"/></svg></button>
          <button type="button" class="icon-btn danger" data-cact="remove" ${steps.length <= 1 || !here ? "disabled" : ""} aria-label="${esc(t("llm.removeStep"))}"><svg aria-hidden="true"><use href="#i-trash"/></svg></button>
        </div></li>`;
    }).join("");
    return `<div class="chain-role" data-role="${role}">
      <div class="chain-role-head">
        <b>${esc(t(`llm.role.${role}`))}</b>
        <span>${esc(t(`llm.roleDesc.${role}`))}</span>
      </div>
      <ul class="chain-steps">${rows}</ul>
      <div><button type="button" class="btn sm" data-cact="add" data-role="${role}" ${steps.length >= 5 || !here ? "disabled" : ""}><svg aria-hidden="true"><use href="#i-plus"/></svg>${esc(t("llm.addStep"))}</button></div>
    </div>`;
  }).join("");
  if ($("#llmChainSave")) $("#llmChainSave").disabled = !here;
  if ($("#llmChainTest")) $("#llmChainTest").disabled = !here;
  syncRecipeAndDirty();
  renderChainHealth();
}

function render() {
  if (!state.llm) return;
  $("#llmModes").innerHTML = state.llm.modes.map(modeCard).join("");
  $("#llmHere").hidden = state.llm.here;
  $("#llmFirst").hidden = state.llm.chosen;
  renderFields();
  loadModels(draft.mode);
  renderChains();
}

function say(text, bad = false) {
  const line = $("#llmStatus");
  line.textContent = text;
  line.classList.toggle("warn", bad);
}

async function check() {
  const ticket = ++checking;
  if (draft.mode === "openai") return say("");
  say(t("llm.checking"));
  try {
    const { problem } = await api.llmProblem(body());
    if (ticket === checking) say(problem ? tx(problem, problem.message) : t("llm.ready"), Boolean(problem));
  } catch (err) {
    if (ticket === checking) say(tx(err.t, err.message), true);
  }
}

function body() {
  return { mode: draft.mode, model: draft.models[draft.mode] || "", key: $("#llmKey").value.trim() };
}

async function test() {
  const button = $("#llmTest");
  button.disabled = true;
  checking += 1;
  say(t("llm.testing"));
  try {
    const done = await api.testLlm(body());
    say(t("llm.testOk", { seconds: done.seconds, llm: done.llm }));
  } catch (err) {
    say(tx(err.t, err.message), true);
  } finally {
    button.disabled = false;
  }
}

async function save() {
  const button = $("#llmSave");
  button.disabled = true;
  try {
    state.llm = { ...(await api.saveLlm(body())), here: true };
    store.set(ASKED_KEY, "1");
    fillDraft();
    render();
    toast(t("llm.saved"));
    check();
    probePills();
  } catch (err) {
    say(tx(err.t, err.message), true);
  } finally {
    button.disabled = false;
  }
}

async function saveChains() {
  const btn = $("#llmChainSave");
  const status = $("#llmChainStatus");
  btn.disabled = true;
  try {
    const saved = await api.saveLlmChains({ chains: chainDraft });
    chainState = { ...saved, here: true };
    chainDraft = structuredClone(saved.chains);
    state.llm = { ...saved, here: true };
    fillDraft();
    render();
    if (status) status.textContent = t("llm.chainsSaved");
    toast(t("llm.chainsSaved"));
  } catch (err) {
    if (status) status.textContent = tx(err.t, err.message);
  } finally {
    btn.disabled = false;
  }
}

async function testChain() {
  const btn = $("#llmChainTest");
  const status = $("#llmChainStatus");
  btn.disabled = true;
  if (status) status.textContent = t("llm.testing");
  try {
    const res = await api.testLlmChain("editorial");
    const lines = (res.steps || []).map((s, i) =>
      `${i + 1}. ${s.mode}: ${s.ok ? `OK (${s.seconds}s)` : s.error}`);
    if (status) status.textContent = lines.join(" · ");
  } catch (err) {
    if (status) status.textContent = tx(err.t, err.message);
  } finally {
    btn.disabled = false;
  }
}

function pick(event) {
  if (event.target.name !== "llmMode") return;
  draft.mode = event.target.value;
  render();
  $("#llmModes input:checked").focus();
  check();
}

export async function loadLlm() {
  try {
    const [basic, chains] = await Promise.all([api.llm(), api.llmChains().catch(() => null)]);
    state.llm = basic;
    if (chains) {
      chainState = chains;
      chainDraft = structuredClone(chains.chains || { bulk: [], editorial: [], chat: [] });
    }
  } catch { return; }
  fillDraft();
  render();
  const panel = $("#llmChainPanel");
  if (panel && chainState && !document.querySelector('.recipe-card[aria-checked="true"]')) panel.open = true;
  check();
  probePills();
}

export async function askOnce() {
  if (store.get(ASKED_KEY)) return;
  await loadLlm();
  if (state.llm?.chosen) store.set(ASKED_KEY, "1");
}

export function bindLlm() {
  $("#llmModes").addEventListener("change", pick);
  $("#llmModelPick").addEventListener("change", pickModel);
  $("#llmModel").addEventListener("input", (e) => { draft.models[draft.mode] = e.target.value.trim(); });
  $("#llmModel").addEventListener("change", check);
  $("#llmKey").addEventListener("change", check);
  $("#llmTest").addEventListener("click", test);
  $("#llmSave").addEventListener("click", save);
  $("#llmChainSave")?.addEventListener("click", saveChains);
  $("#llmChainTest")?.addEventListener("click", testChain);
  $("#llmHealthReset")?.addEventListener("click", async () => {
    try {
      const res = await api.resetLlmHealth();
      if (chainState) chainState.health = res.health;
      renderChainHealth();
      toast(t("llm.cooldownsReset"));
    } catch (err) { toast(tx(err.t, err.message)); }
  });
  $("#llmRecipes")?.addEventListener("click", (e) => {
    const card = e.target.closest("button[data-recipe]");
    if (!card || !chainState?.presets?.[card.dataset.recipe]) return;
    chainDraft = structuredClone(chainState.presets[card.dataset.recipe]);
    renderChains();
  });
  $("#llmRecipes")?.addEventListener("keydown", (e) => {
    const step = { ArrowRight: 1, ArrowDown: 1, ArrowLeft: -1, ArrowUp: -1 }[e.key];
    const cards = [...document.querySelectorAll(".recipe-card[data-recipe]")];
    const at = cards.indexOf(document.activeElement);
    if (!step || at < 0) return;
    e.preventDefault();
    const next = cards[(at + step + cards.length) % cards.length];
    next.focus();
    next.click();
  });
  $("#llmChainRoles")?.addEventListener("click", (e) => {
    const btn = e.target.closest("button[data-cact]");
    if (!btn) return;
    const act = btn.dataset.cact;
    const row = btn.closest(".chain-step");
    const role = btn.dataset.role || row?.dataset.role;
    const idx = Number(row?.dataset.idx ?? -1);
    const list = chainDraft[role];
    if (!list) return;
    if (act === "add" && list.length < 5) list.push({ mode: "ollama", model: "" });
    else if (act === "remove" && list.length > 1 && idx >= 0) list.splice(idx, 1);
    else if (act === "up" && idx > 0) [list[idx - 1], list[idx]] = [list[idx], list[idx - 1]];
    else if (act === "down" && idx >= 0 && idx < list.length - 1) [list[idx], list[idx + 1]] = [list[idx + 1], list[idx]];
    renderChains();
  });
  $("#llmChainRoles")?.addEventListener("change", (e) => {
    const row = e.target.closest(".chain-step");
    if (!row) return;
    const step = chainDraft[row.dataset.role]?.[Number(row.dataset.idx)];
    if (!step) return;
    if (e.target.classList.contains("chain-mode")) step.mode = e.target.value;
    if (e.target.classList.contains("chain-model")) step.model = e.target.value.trim();
    syncRecipeAndDirty();
  });
  $("#llmChainRoles")?.addEventListener("input", (e) => {
    const row = e.target.closest(".chain-step");
    if (!row || !e.target.classList.contains("chain-model")) return;
    const step = chainDraft[row.dataset.role]?.[Number(row.dataset.idx)];
    if (step) {
      step.model = e.target.value.trim();
      syncRecipeAndDirty();
    }
  });
  onLive((event) => {
    if (event.type !== "llm" || !state.llm) return;
    state.llm = { ...event.llm, here: state.llm.here };
    if (event.llm.chains) {
      chainState = { ...event.llm, here: state.llm.here };
      chainDraft = structuredClone(event.llm.chains);
    }
    fillDraft();
    render();
  });
}
