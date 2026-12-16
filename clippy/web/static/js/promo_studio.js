import { api } from "./api.js";
import { t, tx } from "./i18n.js";
import { $, esc, toast } from "./util.js";

let currentChatId = null;
let stateData = { plan: null, assets: [], captures: [], capture_available: false };
let activeTab = "basics";

const rgbToHex = (rgb, fallback) => {
  if (!Array.isArray(rgb) || rgb.length < 3) return fallback;
  return "#" + rgb.slice(0, 3).map((v) => Math.max(0, Math.min(255, Number(v) || 0)).toString(16).padStart(2, "0")).join("");
};

const hexToRgb = (hex) => {
  const m = String(hex || "").replace("#", "");
  if (m.length !== 6) return [21, 19, 19];
  return [parseInt(m.slice(0, 2), 16), parseInt(m.slice(2, 4), 16), parseInt(m.slice(4, 6), 16)];
};

function switchTab(tab) {
  activeTab = tab;
  document.querySelectorAll("#promoTabs button").forEach((b) => {
    const on = b.dataset.ptab === tab;
    b.classList.toggle("active", on);
    b.setAttribute("aria-selected", on ? "true" : "false");
  });
  document.querySelectorAll("#promoDialog .promo-panel").forEach((p) => {
    p.hidden = p.dataset.ppanel !== tab;
  });
  if (tab === "json") {
    $("#promoJson").value = JSON.stringify(collectPlan(), null, 2);
  }
}

function renderTakesList() {
  const box = $("#promoTakesList");
  const audios = stateData.assets.filter((a) => a.kind === "audio");
  const chosen = new Set((stateData.plan?.voice?.takes || []).map(String));
  if (!audios.length) {
    box.innerHTML = `<p class="hint">${esc(t("promo.noAudio"))}</p>`;
    return;
  }
  box.innerHTML = audios.map((a) => {
    const ref = `asset:${a.id}`;
    const checked = chosen.has(ref) || chosen.has(a.name);
    const dur = a.duration ? ` (${Number(a.duration).toFixed(1)} s)` : "";
    return `<label class="check promo-take-row"><input type="checkbox" value="${esc(ref)}" ${checked ? "checked" : ""}>
      <span>${esc(a.name)}${esc(dur)}</span></label>`;
  }).join("");
}

function renderMusicSelect() {
  const sel = $("#promoMusicAsset");
  const media = stateData.assets.filter((a) => a.kind === "audio" || a.kind === "video");
  const current = stateData.plan?.music?.asset || "";
  sel.innerHTML = `<option value="">${esc(t("promo.noMusic"))}</option>` + media.map((a) => {
    const ref = `asset:${a.id}`;
    const selected = current === ref || current === a.name ? "selected" : "";
    const dur = a.duration ? ` · ${Number(a.duration).toFixed(0)}s` : "";
    return `<option value="${esc(ref)}" ${selected}>${esc(a.name)}${esc(dur)}</option>`;
  }).join("");
}

function renderCapturesList() {
  const box = $("#promoCapturesList");
  const caps = stateData.captures || [];
  if (!caps.length) {
    box.innerHTML = "";
    return;
  }
  box.innerHTML = caps.map((c) =>
    `<div class="promo-cap-chip"><b>${esc(c.ref)}</b> <span>${esc(c.url)} (${Number(c.frame_count)} frames)</span></div>`
  ).join("");
}

function renderScenesList() {
  const box = $("#promoScenesList");
  const scenes = stateData.plan?.scenes || [];
  const capOpts = (stateData.captures || []).map((c) => c.ref);
  const imgOpts = stateData.assets.filter((a) => a.kind === "image").map((a) => ({ ref: `asset:${a.id}`, name: a.name }));
  box.innerHTML = scenes.map((s, idx) => {
    const vis = s.visual || {};
    const vtype = vis.type || "footage";
    const assetChoices = [
      `<option value="">—</option>`,
      ...imgOpts.map((x) => `<option value="${esc(x.ref)}" ${vis.asset === x.ref ? "selected" : ""}>${esc(x.name)}</option>`),
      ...capOpts.map((ref) => `<option value="${esc(ref)}" ${vis.capture === ref ? "selected" : ""}>${esc(ref)}</option>`),
    ].join("");
    return `<div class="promo-scene-row" data-idx="${idx}">
      <div class="promo-scene-top">
        <input class="field sc-id" type="text" value="${esc(s.id || `s${idx + 1}`)}" placeholder="id" maxlength="40">
        <select class="sc-type">
          ${["footage", "device", "still", "app_mockup", "safari_flow", "closing_card", "solid"]
            .map((tp) => `<option value="${tp}" ${vtype === tp ? "selected" : ""}>${tp}</option>`).join("")}
        </select>
        <input class="field sc-badge" type="text" value="${esc(s.step_badge || "")}" placeholder="Badge (1,2,+1)" maxlength="8">
        <button type="button" class="btn sm sc-del">${esc(t("promo.removeScene"))}</button>
      </div>
      <textarea class="field sc-say" rows="2" placeholder="Spoken script line (empty for silent closing card)…">${esc(s.say || "")}</textarea>
      <div class="promo-scene-meta">
        <label>Pad before <input class="field sm sc-pad-before" type="number" step="0.05" min="0" max="5" value="${Number(s.pad_before || 0)}"></label>
        <label>Pad after <input class="field sm sc-pad-after" type="number" step="0.05" min="0" max="5" value="${Number(s.pad_after || 0)}"></label>
        <label>Media/Capture <select class="sc-media">${assetChoices}</select></label>
        <label class="check inline"><input type="checkbox" class="sc-wipe" ${s.wipe_in ? "checked" : ""}><span>Wipe</span></label>
        <label class="check inline"><input type="checkbox" class="sc-nocap" ${s.suppress_captions ? "checked" : ""}><span>Hide captions</span></label>
      </div>
    </div>`;
  }).join("");
}

function populateForm(plan) {
  $("#promoPlanTitle").value = plan.title || "";
  $("#promoPlanDesc").value = plan.description || "";
  const plats = new Set(plan.platforms || ["youtube"]);
  document.querySelectorAll("#promoPlatforms input[type=checkbox]").forEach((el) => { el.checked = plats.has(el.value); });
  $("#promoFps").value = String(plan.fps || 50);
  $("#promoCrf").value = String(plan.crf || 14);
  const bs = plan.brand_style || {};
  $("#promoColorInk").value = rgbToHex(bs.ink, "#151313");
  $("#promoColorAccent").value = rgbToHex(bs.accent, "#f2c14e");
  $("#promoColorPaper").value = rgbToHex(bs.paper, "#f3ede2");
  $("#promoVignette").checked = bs.vignette !== false;
  $("#promoProgressBar").checked = Boolean(bs.progress_bar);
  $("#promoValidate").checked = plan.validate_output !== false;
  $("#promoDeadline").value = plan.deadline || "";
  $("#promoMinAge").value = plan.min_age != null ? String(plan.min_age) : "";
  $("#promoRulesUrl").value = plan.rules_url || "";
  $("#promoNotAffiliated").value = plan.not_affiliated_note || "";

  const v = plan.voice || {};
  $("#promoVoicePreset").value = v.preset || "clean";
  $("#promoVoiceLufs").value = String(v.target_lufs ?? -16);
  $("#promoMaxPause").value = String(v.max_pause ?? 0.2);
  $("#promoMatchTone").checked = v.match_tone !== false;
  $("#promoIsolateVocals").checked = Boolean(v.isolate_vocals);
  renderTakesList();

  const m = plan.music || {};
  renderMusicSelect();
  $("#promoInstrumental").checked = m.instrumental !== false;
  $("#promoMusicStart").value = String(m.start ?? "chorus");
  $("#promoMusicLufs").value = String(m.lufs ?? -14);
  $("#promoDuckThr").value = String(m.duck?.threshold ?? 0.05);
  $("#promoDuckRatio").value = String(m.duck?.ratio ?? 3);
  $("#promoVoiceCarve").value = String(m.voice_carve_db ?? 0);
  $("#promoMusicCredit").value = m.credit || "";
  $("#promoMusicAnalysis").textContent = "";

  renderScenesList();
  renderCapturesList();
  $("#promoCaptureMissing").hidden = Boolean(stateData.capture_available);
  $("#promoCaptureBtn").disabled = !stateData.capture_available;
  $("#promoJson").value = JSON.stringify(plan, null, 2);
}

function collectPlan() {
  if (activeTab === "json") {
    try {
      const parsed = JSON.parse($("#promoJson").value);
      if (parsed && typeof parsed === "object") return parsed;
    } catch {
      return stateData.plan;
    }
  }
  const base = structuredClone(stateData.plan || {});
  base.title = $("#promoPlanTitle").value.trim() || "Promo";
  base.description = $("#promoPlanDesc").value.trim();
  const plats = [...document.querySelectorAll("#promoPlatforms input:checked")].map((el) => el.value);
  base.platforms = plats.length ? plats : ["youtube"];
  base.fps = Number($("#promoFps").value) || 50;
  base.crf = Number($("#promoCrf").value) || 14;
  base.validate_output = $("#promoValidate").checked;
  base.brand_style = {
    ...(base.brand_style || {}),
    ink: hexToRgb($("#promoColorInk").value),
    accent: hexToRgb($("#promoColorAccent").value),
    paper: hexToRgb($("#promoColorPaper").value),
    vignette: $("#promoVignette").checked,
    progress_bar: $("#promoProgressBar").checked,
  };
  base.deadline = $("#promoDeadline").value.trim();
  const minAge = Number($("#promoMinAge").value);
  base.min_age = minAge >= 13 ? minAge : null;
  base.rules_url = $("#promoRulesUrl").value.trim();
  base.not_affiliated_note = $("#promoNotAffiliated").value.trim();

  const takes = [...document.querySelectorAll("#promoTakesList input:checked")].map((el) => el.value);
  base.voice = {
    ...(base.voice || {}),
    takes: takes.length ? takes : (base.voice?.takes || []),
    preset: $("#promoVoicePreset").value || "clean",
    target_lufs: Number($("#promoVoiceLufs").value) || -16,
    max_pause: Number($("#promoMaxPause").value) || 0.2,
    match_tone: $("#promoMatchTone").checked,
    isolate_vocals: $("#promoIsolateVocals").checked,
  };

  const musicRef = $("#promoMusicAsset").value;
  if (musicRef) {
    const startRaw = $("#promoMusicStart").value.trim();
    const startVal = startRaw === "" || startRaw.toLowerCase() === "chorus" ? "chorus" : Number(startRaw) || 0;
    base.music = {
      ...(base.music || {}),
      asset: musicRef,
      instrumental: $("#promoInstrumental").checked,
      start: startVal,
      lufs: Number($("#promoMusicLufs").value) || -14,
      duck: { threshold: Number($("#promoDuckThr").value) || 0.05, ratio: Number($("#promoDuckRatio").value) || 3 },
      voice_carve_db: Number($("#promoVoiceCarve").value) || 0,
      credit: $("#promoMusicCredit").value.trim(),
    };
  } else {
    base.music = null;
  }

  const prevScenes = base.scenes || [];
  const nextScenes = [];
  document.querySelectorAll("#promoScenesList .promo-scene-row").forEach((row, idx) => {
    const prev = prevScenes[idx] ? structuredClone(prevScenes[idx]) : {};
    const vtype = row.querySelector(".sc-type").value;
    const media = row.querySelector(".sc-media").value;
    const vis = { ...(prev.visual || {}), type: vtype };
    if (media.startsWith("capture:")) {
      vis.capture = media;
    } else if (media.startsWith("asset:")) {
      vis.asset = media;
    }
    const say = row.querySelector(".sc-say").value.trim();
    const scene = {
      ...prev,
      id: row.querySelector(".sc-id").value.trim() || `s${idx + 1}`,
      say,
      pad_before: Number(row.querySelector(".sc-pad-before").value) || 0,
      pad_after: Number(row.querySelector(".sc-pad-after").value) || 0,
      step_badge: row.querySelector(".sc-badge").value.trim(),
      wipe_in: row.querySelector(".sc-wipe").checked,
      suppress_captions: row.querySelector(".sc-nocap").checked,
      visual: vis,
    };
    if (!say && !scene.duration) scene.duration = 3.0;
    if (vtype === "closing_card" && !vis.closing) {
      vis.closing = { headline_lines: [base.title.toUpperCase().slice(0, 24)], url_text: base.rules_url || "LINK IN BIO",
                      cta_panel: base.deadline || "", legal_lines: [] };
    }
    nextScenes.push(scene);
  });
  if (nextScenes.length) base.scenes = nextScenes;
  return base;
}

async function uploadFilesToPromo(files, role) {
  if (!files?.length || !currentChatId) return;
  for (const file of files) {
    const asset = await api.upload(currentChatId, file);
    if (!stateData.assets.some((a) => a.id === asset.id)) stateData.assets.push(asset);
    const ref = `asset:${asset.id}`;
    if (role === "takes" && asset.kind === "audio") {
      stateData.plan.voice = stateData.plan.voice || { takes: [] };
      if (!stateData.plan.voice.takes.includes(ref)) stateData.plan.voice.takes.push(ref);
    } else if (role === "music" && (asset.kind === "audio" || asset.kind === "video")) {
      stateData.plan.music = { ...(stateData.plan.music || { instrumental: true, start: "chorus", lufs: -14 }),
                               asset: ref, credit: asset.name.replace(/\.[^.]+$/, "") };
    }
  }
  populateForm(stateData.plan);
}

export async function openPromoDialog(chatId) {
  currentChatId = chatId;
  stateData = await api.promo(chatId);
  populateForm(stateData.plan);
  switchTab("basics");
  $("#promoDialog").showModal();
}

export function bindPromoDialog() {
  const dlg = $("#promoDialog");
  if (!dlg || dlg.dataset.bound) return;
  dlg.dataset.bound = "1";

  $("#promoTabs").addEventListener("click", (e) => {
    const btn = e.target.closest("button[data-ptab]");
    if (!btn) return;
    stateData.plan = collectPlan();
    switchTab(btn.dataset.ptab);
  });

  $("#promoUploadTakes").addEventListener("change", async (e) => {
    try {
      await uploadFilesToPromo(e.target.files, "takes");
    } catch (err) {
      toast(tx(err.t, err.message));
    } finally {
      e.target.value = "";
    }
  });

  $("#promoUploadMusic").addEventListener("change", async (e) => {
    try {
      await uploadFilesToPromo(e.target.files, "music");
    } catch (err) {
      toast(tx(err.t, err.message));
    } finally {
      e.target.value = "";
    }
  });

  $("#promoAnalyzeBtn").addEventListener("click", async () => {
    const ref = $("#promoMusicAsset").value;
    if (!ref.startsWith("asset:") || !currentChatId) return;
    const slot = $("#promoMusicAnalysis");
    slot.textContent = t("promo.analyzing");
    try {
      const res = await api.analyzePromoMusic(currentChatId, ref.slice(6));
      const chor = (res.choruses || []).map((c) => `${c.start.toFixed(1)}-${c.end.toFixed(1)}s`).join(", ") || "—";
      slot.textContent = `${res.bpm} BPM · ${res.duration.toFixed(1)} s · Choruses: ${chor}`;
    } catch (err) {
      slot.textContent = tx(err.t, err.message);
    }
  });

  $("#promoAddScene").addEventListener("click", () => {
    stateData.plan = collectPlan();
    stateData.plan.scenes.push({
      id: `step_${stateData.plan.scenes.length + 1}`,
      say: "",
      pad_before: 0.14,
      pad_after: 0.35,
      wipe_in: true,
      visual: { type: "footage", darken: 0.2 },
    });
    renderScenesList();
  });

  $("#promoScenesList").addEventListener("click", (e) => {
    const del = e.target.closest(".sc-del");
    if (!del) return;
    const row = del.closest(".promo-scene-row");
    const idx = Number(row.dataset.idx);
    stateData.plan = collectPlan();
    if (stateData.plan.scenes.length > 1) {
      stateData.plan.scenes.splice(idx, 1);
      renderScenesList();
    }
  });

  $("#promoCaptureBtn").addEventListener("click", async () => {
    const url = $("#promoCaptureUrl").value.trim();
    if (!url || !currentChatId) return;
    const btn = $("#promoCaptureBtn");
    btn.disabled = true;
    const slot = $("#promoCaptureStatus");
    slot.textContent = t("promo.capturing");
    try {
      const cap = await api.capturePromoPage(currentChatId, {
        url,
        fixed_time: $("#promoCaptureClock").value.trim() || null,
      });
      stateData.captures = [...(stateData.captures || []).filter((c) => c.name !== cap.name), cap];
      renderCapturesList();
      renderScenesList();
      slot.textContent = `${cap.ref} (${cap.frame_count} frames)`;
    } catch (err) {
      slot.textContent = tx(err.t, err.message);
    } finally {
      btn.disabled = !stateData.capture_available;
    }
  });

  $("#promoImportFile").addEventListener("change", async (e) => {
    const file = e.target.files?.[0];
    if (!file) return;
    try {
      const parsed = JSON.parse(await file.text());
      stateData.plan = parsed;
      populateForm(parsed);
      toast(t("promo.saved"));
    } catch (err) {
      toast(String(err.message || err));
    } finally {
      e.target.value = "";
    }
  });

  $("#promoExportBtn").addEventListener("click", () => {
    const plan = collectPlan();
    const blob = new Blob([JSON.stringify(plan, null, 2)], { type: "application/json" });
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = "promo-plan.json";
    a.click();
    URL.revokeObjectURL(a.href);
  });

  $("#promoSaveBtn").addEventListener("click", async () => {
    if (!currentChatId) return;
    try {
      const plan = collectPlan();
      stateData = await api.savePromo(currentChatId, plan);
      toast(t("promo.saved"));
    } catch (err) {
      toast(tx(err.t, err.message));
    }
  });

  $("#promoCancel").addEventListener("click", () => dlg.close());

  $("#promoForm").addEventListener("submit", async (e) => {
    e.preventDefault();
    if (!currentChatId) return;
    const btn = $("#promoRenderBtn");
    btn.disabled = true;
    try {
      const plan = collectPlan();
      await api.renderPromo(currentChatId, plan, plan.platforms);
      toast(t("promo.rendering"));
      dlg.close();
    } catch (err) {
      toast(tx(err.t, err.message));
    } finally {
      btn.disabled = false;
    }
  });
}
