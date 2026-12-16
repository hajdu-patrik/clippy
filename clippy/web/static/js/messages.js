import { appendCards, bindCards, cardHtml } from "./cards.js";
import { api } from "./api.js";
import { iconFor } from "./attachments.js";
import { t, tx } from "./i18n.js";
import { noteEta, patchProgress, progressHtml, trackProgress, updateTitle } from "./progress.js";
import { state } from "./state.js";
import { $, esc, md, toast } from "./util.js";

const AVATAR = '<svg class="avatar" aria-hidden="true"><use href="#mark"/></svg>';
const NEAR_BOTTOM = 240;

function distanceFromBottom() {
  const thread = $("#thread");
  return thread.scrollHeight - thread.scrollTop - thread.clientHeight;
}

export function scrollBottom(force = false, smooth = true) {
  if (!force && distanceFromBottom() > NEAR_BOTTOM) return;
  requestAnimationFrame(() => $("#thread").scrollTo({ top: $("#thread").scrollHeight, behavior: smooth ? "smooth" : "auto" }));
}

export function bindScroll() {
  const button = $("#toBottom");
  $("#thread").addEventListener("scroll", () => { button.hidden = distanceFromBottom() < NEAR_BOTTOM * 1.5; }, { passive: true });
  button.addEventListener("click", () => scrollBottom(true));
}

function attachmentsHtml(list) {
  if (!list?.length) return "";
  return `<div class="sent-attachments" role="list">${list.map((a) => `<span class="sent-attachment" role="listitem">
    ${a.kind === "image" ? `<img src="${esc(a.url)}" alt="">` : iconFor(a.kind)}<span>${esc(a.name)}</span></span>`).join("")}</div>`;
}

const SIGN = { added: "+", changed: "~", removed: "−" };

function changeText(c) {
  return t(`change.${c.action}`, { what: t(`what.${c.subject}`, c.params || {}) });
}

function changesHtml(m) {
  const d = m.data || {};
  const items = (d.changes || []).map((c) => `<li class="${esc(c.action)}"><span class="sign" aria-hidden="true">${SIGN[c.action] || "•"}</span>${esc(changeText(c))}</li>`).join("");
  return `<div class="changes">
    <div class="changes-head"><svg aria-hidden="true"><use href="#i-edit"/></svg>
      <b>${esc(t("changes.title", { n: d.number, v: d.version }))}</b>
      <button type="button" class="btn sm undo" data-number="${Number(d.number)}">
        <svg aria-hidden="true"><use href="#i-undo"/></svg>${esc(t("changes.undo"))}</button></div>
    ${m.content ? `<div class="text">${md(m.content)}</div>` : ""}
    <ul>${items}</ul>
  </div>`;
}

function audioPreviewHtml(m) {
  const d = m.data || {};
  const chosen = d.chosen || "";
  const rows = (d.samples || []).map((s) => {
    const picked = chosen === s.preset;
    const label = t(`audio.preset.${s.preset}`);
    const desc = t(`audio.preset.${s.preset}Desc`);
    const btnLabel = picked ? t("audio.applied") : t("audio.use", { id: s.id });
    return `<li class="audio-sample${picked ? " picked" : ""}">
      <div class="audio-sample-meta">
        <span class="audio-tag">${esc(s.id)}</span>
        <div class="audio-sample-text"><b>${esc(label)}</b><span>${esc(desc)}</span></div>
      </div>
      <div class="audio-sample-controls">
        <audio controls preload="metadata" src="${esc(s.url || "")}"></audio>
        <button type="button" class="btn sm${picked ? "" : " primary"} audio-pick" data-number="${Number(d.clip)}"
          data-preset="${esc(s.preset)}" data-mid="${Number(m.id)}" ${picked ? "disabled" : ""}>${esc(btnLabel)}</button>
      </div>
    </li>`;
  }).join("");
  return `<div class="audio-preview">
    <div class="audio-preview-head"><b>${esc(t("audio.previewTitle", { n: d.clip, s: d.duration || 5 }))}</b></div>
    ${m.content ? `<div class="text">${md(m.content)}</div>` : ""}
    <ul>${rows}</ul>
  </div>`;
}

function promoReportHtml(m) {
  const d = m.data || {};
  const rows = (d.items || []).map((item) => {
    const val = item.validation || {};
    const ok = val.passed !== false;
    const badge = `<span class="promo-badge ${ok ? "ok" : "warn"}">${esc(t(ok ? "promo.pass" : "promo.warn"))}</span>`;
    const stats = [
      item.duration != null ? `${Number(item.duration).toFixed(1)} s` : "",
      item.bpm ? `${Math.round(Number(item.bpm))} BPM` : "",
      val.lufs != null ? `${Number(val.lufs).toFixed(1)} LUFS` : "",
      val.peak_db != null ? `peak ${Number(val.peak_db).toFixed(1)} dB` : "",
      val.clipped_samples != null ? `${val.clipped_samples} clipped` : "",
    ].filter(Boolean).join(" · ");
    const issues = (val.issues || []).length
      ? `<div class="promo-issues">${esc(val.issues.join(", "))}</div>` : "";
    const sheet = item.sheet_url
      ? `<a class="promo-sheet-link" href="${esc(item.sheet_url)}" target="_blank" rel="noopener">
           <img class="promo-sheet" src="${esc(item.sheet_url)}" alt="Contact sheet"></a>` : "";
    return `<li class="promo-item">
      <div class="promo-item-head"><b>#${Number(item.clip)} · ${esc(String(item.platform || "").toUpperCase())}</b>${badge}</div>
      <div class="promo-item-stats">${esc(stats)}</div>
      ${issues}${sheet}
    </li>`;
  }).join("");
  const warns = (d.warnings || []).length
    ? `<ul class="promo-warns">${d.warnings.map((w) => `<li>${esc(w.message || w.code || "")}</li>`).join("")}</ul>` : "";
  return `<div class="promo-report">
    <div class="promo-report-head">
      <b>${esc(t("promo.reportTitle", { title: d.title || "Promo" }))}</b>
      <div class="promo-report-btns">
        <button type="button" class="btn sm promo-open">${esc(t("promo.openStudio"))}</button>
        <button type="button" class="btn sm primary promo-chat">${esc(t("promo.editInChat"))}</button>
      </div>
    </div>
    <ul>${rows}</ul>${warns}
  </div>`;
}

function renderMessage(m) {
  if (m.role === "user") return `<div class="bubble">${esc(m.content)}</div>${attachmentsHtml(m.data?.attachments)}`;
  let body;
  if (m.kind === "progress" || m.kind === "error") body = progressHtml(m);
  else if (m.kind === "clips") body = `<div class="clips">${(m.data?.clip_ids || []).map(cardHtml).join("")}</div>`;
  else if (m.kind === "changes") body = changesHtml(m);
  else if (m.kind === "audio_preview") body = audioPreviewHtml(m);
  else if (m.kind === "promo_report") body = promoReportHtml(m);
  else body = `<div class="text">${md(m.data?.t ? tx(m.data.t, m.content) : m.content)}</div>`;
  return `${AVATAR}<div class="body">${body}</div>`;
}

async function onAudioPreset(event) {
  const button = event.target.closest("button.audio-pick");
  if (!button || button.disabled || !state.current) return;
  button.disabled = true;
  try {
    await api.applyAudioPreset(state.current, Number(button.dataset.number), button.dataset.preset, Number(button.dataset.mid));
    toast(t("audio.applying"));
  } catch (err) {
    toast(t("composer.error", { error: tx(err.t, err.message) }));
    button.disabled = false;
  }
}

async function onUndo(event) {
  const button = event.target.closest("button.undo");
  if (!button || button.disabled || !state.current) return;
  button.disabled = true;
  try {
    await api.undo(state.current, Number(button.dataset.number));
    toast(t("changes.undoing"));
  } catch (err) {
    toast(t("composer.error", { error: tx(err.t, err.message) }));
    button.disabled = false;
  }
}

const PLACEHOLDERS = { user: "pending-user", assistant: "typing" };

function slotFor(m) {
  const held = document.getElementById(PLACEHOLDERS[m.role]);
  if (held) {
    held.id = `m${m.id}`;
    return held;
  }
  const el = document.createElement("div");
  el.id = `m${m.id}`;
  const list = $("#messages");
  const after = [...list.children].find((x) => /^m\d+$/.test(x.id) && Number(x.id.slice(1)) > m.id)
    || document.getElementById("typing");
  list.insertBefore(el, after || null);
  return el;
}

function announceFinish(previous, m) {
  const wasLive = previous && !previous.data?.done;
  if (!wasLive || !m.data?.done) return;
  const ok = !(m.kind === "error" || m.data?.error);
  toast(t(ok ? "toast.ready" : "toast.failed"));
  if (document.hidden) document.title = `${t(ok ? "title.ready" : "title.error")} · ${document.title.replace(/^\d+% · [^·]+ · /, "")}`;
}

export function upsertMessage(m) {
  const previous = state.messages.get(m.id);
  state.messages.set(m.id, m);
  let el = document.getElementById(`m${m.id}`);
  if (!el) el = slotFor(m);
  const grid = el.querySelector(".clips");
  const isProgress = m.kind === "progress" || m.kind === "error";
  if (previous?.kind === "clips" && m.kind === "clips" && grid) {
    appendCards(grid, m.data?.clip_ids || []);
  } else if (!(isProgress && previous && patchProgress(m, previous))) {
    el.classList.add("msg", m.role);
    el.innerHTML = renderMessage(m);
    if (isProgress) patchProgress(m, m);
  }
  bindCards(el);
  if (m.kind === "changes" && !el.dataset.undoBound) {
    el.dataset.undoBound = "1";
    el.addEventListener("click", onUndo);
  }
  if (m.kind === "audio_preview" && !el.dataset.audioBound) {
    el.dataset.audioBound = "1";
    el.addEventListener("click", onAudioPreset);
  }
  if (m.kind === "promo_report" && !el.dataset.promoBound) {
    el.dataset.promoBound = "1";
    el.addEventListener("click", (e) => {
      if (e.target.closest("button.promo-open")) {
        document.dispatchEvent(new CustomEvent("clippy:promo-open"));
      } else if (e.target.closest("button.promo-chat")) {
        document.dispatchEvent(new CustomEvent("clippy:compose", { detail: t("promo.editPrefix") }));
      }
    });
  }
  if (isProgress) {
    announceFinish(previous, m);
    trackProgress(m);
  }
}

export function updateProgress(id, data) {
  const m = state.messages.get(id);
  if (!m) return;
  const next = { ...m, data };
  upsertMessage(next);
  noteEta(next);
  updateTitle();
}

export function showPending(text, attachments = []) {
  const user = document.createElement("div");
  user.className = "msg user";
  user.id = "pending-user";
  user.innerHTML = `<div class="bubble">${esc(text)}</div>${attachmentsHtml(attachments)}`;
  $("#messages").append(user);
  showTyping();
}

export function showTyping() {
  if (document.getElementById("typing")) return;
  const typing = document.createElement("div");
  typing.className = "msg assistant";
  typing.id = "typing";
  typing.innerHTML = `${AVATAR}<div class="body"><span class="thinking" role="status"><span class="typing" aria-hidden="true">`
    + `<i></i><i></i><i></i></span><span class="think-text">${esc(t("thread.thinking"))}</span></span></div>`;
  $("#messages").append(typing);
  const started = Date.now();
  const label = typing.querySelector(".think-text");
  const timer = setInterval(() => {
    if (typing.id !== "typing" || !typing.isConnected) { clearInterval(timer); return; }
    const s = Math.round((Date.now() - started) / 1000);
    label.textContent = t(s < 4 ? "thread.thinking" : s < 20 ? "thread.thinkingSec" : "thread.thinkingLong", { s });
  }, 1000);
}

export function hideTyping() {
  document.getElementById("typing")?.remove();
}

export function clearPending() {
  hideTyping();
  document.getElementById("pending-user")?.remove();
}
