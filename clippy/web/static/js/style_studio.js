import { api } from "./api.js";
import { t, tx } from "./i18n.js";
import { bindRange } from "./listedit.js";
import { state } from "./state.js";
import { $, esc, toast } from "./util.js";

const POS_PRESETS = [
  ["top", 0.25],
  ["middle", 0.50],
  ["lower", 0.71],
  ["bottom", 0.80],
];
const TEXT_SWATCHES = ["#FFFFFF", "#FFF000", "#FF8C00", "#FF3C3C", "#5AFF00", "#00E0FF", "#2A7AFF", "#B455FF", "#000000"];

let activeClip = null;
let data = null;
let capState = null;
let textStates = [];
let groups = [];
let rafId = 0;
let sliders = {};
let bound = false;

function setVar(el, name, value) {
  el.style.setProperty(name, value);
}

function groupWords(words, maxWords = 3, maxChars = 18, gap = 0.5) {
  const out = [];
  let cur = [];
  for (const w of words || []) {
    if (cur.length) {
      const chars = cur.reduce((sum, x) => sum + x.word.length + 1, 0) + w.word.length;
      const prev = cur[cur.length - 1];
      if (cur.length >= maxWords || chars > maxChars || w.start - prev.end > gap || /[.!?,;:]$/.test(prev.word)) {
        out.push(cur);
        cur = [];
      }
    }
    cur.push(w);
  }
  if (cur.length) out.push(cur);
  return out;
}

function activeWordGroup(now) {
  if (!groups.length) return null;
  for (let i = 0; i < groups.length; i += 1) {
    const g = groups[i];
    const start = g[0].start;
    const nextStart = i + 1 < groups.length ? groups[i + 1][0].start : g[g.length - 1].end + 0.5;
    const end = Math.min(nextStart, g[g.length - 1].end + 0.4);
    if (now >= start - 0.05 && now <= end) {
      let hi = 0;
      for (let k = 0; k < g.length; k += 1) {
        if (now >= g[k].start - 0.04) hi = k;
      }
      return { words: g, active: hi };
    }
  }
  return { words: groups[0], active: Math.min(1, groups[0].length - 1) };
}

function resolveHex(val) {
  if (!val) return "#FFF000";
  if (/^#[0-9a-f]{6}$/i.test(val)) return val.toUpperCase();
  return (data?.colors?.[val] || "#FFF000").toUpperCase();
}

function paintCaptionOverlay() {
  const stage = $("#styleStage");
  const capEl = $("#styleLiveCap");
  if (!stage || !capEl || !capState || !data) return;
  const [frameW, frameH] = data.frame || [1080, 1920];
  const px = frameW / 100;
  const font = (data.fonts || []).find((f) => f.name === capState.font) || { name: capState.font || "Arial Black", em: 0.72 };
  setVar(stage, "--sc-font", `"${font.name.replace(/["\\]/g, "")}", var(--font)`);
  setVar(stage, "--sc-size", `${(capState.size * font.em) / px}cqw`);
  setVar(stage, "--sc-line", `${(capState.size * 1.05) / px}cqw`);
  setVar(stage, "--sc-bottom", `${((1 - capState.position) * frameH) / px}cqw`);
  setVar(stage, "--sc-case", capState.uppercase ? "uppercase" : "none");
  setVar(stage, "--sc-color", capState.color || "#FFFFFF");
  setVar(stage, "--sc-hl", resolveHex(capState.highlight));
  setVar(stage, "--sc-outline-color", capState.outline_color || "#000000");
  setVar(stage, "--sc-outline-w", `${(capState.outline_width * 0.18).toFixed(2)}cqw`);
  setVar(stage, "--sc-box-color", capState.box_color || "#000000");
  capEl.hidden = !capState.visible;
  capEl.classList.toggle("boxed", Boolean(capState.box));

  const video = $("#styleVideo");
  const cur = activeWordGroup(video ? video.currentTime : 0);
  if (cur) {
    capEl.innerHTML = cur.words.map((w, idx) => (idx === cur.active
      ? `<mark>${esc(w.word)}</mark>` : `<span>${esc(w.word)}</span>`)).join(" ");
  } else {
    const sample = t("kit.sample").split(/\s+/);
    capEl.innerHTML = `<span>${esc(sample[0] || "This")}</span> <mark>${esc(sample[1] || "part")}</mark> <span>${esc(sample.slice(2).join(" ") || "lands")}</span>`;
  }
}

function paintTextOverlays() {
  const host = $("#styleLiveTexts");
  if (!host || !data) return;
  const [frameW] = data.frame || [1080, 1920];
  const px = frameW / 100;
  host.innerHTML = textStates.map((layer) => `<div class="studio-text-layer${layer.box ? " boxed" : ""}" data-lid="${esc(layer.id)}">${esc(layer.text)}</div>`).join("");
  for (const layer of textStates) {
    const el = host.querySelector(`[data-lid="${CSS.escape(layer.id)}"]`);
    if (!el) continue;
    setVar(el, "--tl-x", `${(layer.x ?? 0.5) * 100}%`);
    setVar(el, "--tl-y", `${(layer.y ?? 0.2) * 100}%`);
    setVar(el, "--tl-size", `${(layer.size * 0.72) / px}cqw`);
    setVar(el, "--tl-color", layer.color || "#FFFFFF");
    setVar(el, "--tl-box", layer.box_color || "#000000");
    setVar(el, "--tl-case", layer.uppercase ? "uppercase" : "none");
  }
}

function paintAll() {
  paintCaptionOverlay();
  paintTextOverlays();
}

function tick() {
  const dlg = $("#styleDialog");
  const video = $("#styleVideo");
  if (!dlg?.open || !video || video.paused) {
    rafId = 0;
    return;
  }
  paintCaptionOverlay();
  rafId = requestAnimationFrame(tick);
}

function syncSwatches(container, activeHex) {
  const norm = (activeHex || "").toUpperCase();
  for (const btn of container.querySelectorAll("button")) {
    const on = (btn.dataset.hex || "").toUpperCase() === norm;
    btn.classList.toggle("on", on);
    btn.setAttribute("aria-pressed", String(on));
  }
}

function renderSwatches(container, entries, currentHex, onPick) {
  container.innerHTML = entries.map(([label, hex, value]) =>
    `<button type="button" class="swatch" data-value="${esc(value)}" data-hex="${esc(hex)}" aria-label="${esc(label)}" title="${esc(label)}"><i></i></button>`).join("");
  for (const btn of container.querySelectorAll("button")) {
    setVar(btn.querySelector("i"), "--sw", btn.dataset.hex);
  }
  syncSwatches(container, currentHex);
  container.onclick = (e) => {
    const btn = e.target.closest("button.swatch");
    if (!btn) return;
    onPick(btn.dataset.value, btn.dataset.hex);
    syncSwatches(container, btn.dataset.hex);
  };
}

function syncPosPresets() {
  const host = $("#stylePosPresets");
  if (!host || !capState) return;
  for (const btn of host.querySelectorAll("button")) {
    const target = Number(btn.dataset.pos);
    btn.classList.toggle("on", Math.abs(capState.position - target) <= 0.03);
  }
}

function renderTextControls() {
  const box = $("#styleTextsBox");
  const list = $("#styleTextsList");
  if (!box || !list) return;
  box.hidden = !textStates.length;
  if (!textStates.length) {
    list.innerHTML = "";
    return;
  }
  list.innerHTML = textStates.map((layer, idx) => `<div class="studio-text-card" data-idx="${idx}">
    <div class="studio-text-head"><b>${esc(layer.role.toUpperCase())}</b><span>${esc(layer.text)}</span></div>
    <div class="studio-text-grid">
      <label>${esc(t("style.textColor"))}<input type="color" data-field="color" value="${esc(layer.color)}"></label>
      <label>${esc(t("style.boxColor"))}<input type="color" data-field="box_color" value="${esc(layer.box_color)}"></label>
      <label>${esc(t("style.size"))}<input class="field" type="number" min="24" max="160" data-field="size" value="${Number(layer.size)}"></label>
      <label class="check inline"><input type="checkbox" data-field="box"${layer.box ? " checked" : ""}><span>${esc(t("style.box"))}</span></label>
    </div>
  </div>`).join("");
}

function renderControls() {
  const fontSel = $("#styleFont");
  const fonts = data.fonts || [];
  const names = new Set(fonts.map((f) => f.name));
  const options = [...fonts];
  if (capState.font && !names.has(capState.font)) options.unshift({ name: capState.font, em: 0.72 });
  fontSel.innerHTML = options.map((f) => `<option value="${esc(f.name)}">${esc(f.name)}</option>`).join("");
  fontSel.value = capState.font || options[0]?.name || "Arial Black";

  $("#styleVisible").checked = Boolean(capState.visible);
  $("#styleUppercase").checked = Boolean(capState.uppercase);
  $("#styleBox").checked = Boolean(capState.box);
  $("#styleSpeakerColors").checked = Boolean(capState.speaker_colors);

  sliders.size.min = String(data.limits?.caption_size?.[0] ?? 56);
  sliders.size.max = String(data.limits?.caption_size?.[1] ?? 100);
  sliders.size.value = String(capState.size);
  sliders.size.sync();

  sliders.pos.min = "10";
  sliders.pos.max = "92";
  sliders.pos.value = String(Math.round(capState.position * 100));
  sliders.pos.sync();

  sliders.outline.min = "0";
  sliders.outline.max = "16";
  sliders.outline.value = String(capState.outline_width);
  sliders.outline.sync();

  const hlHex = resolveHex(capState.highlight);
  $("#styleHlPicker").value = hlHex;
  const hlEntries = (data.highlights || []).map((name) => [t(`kit.color.${name}`) || name, (data.colors[name] || "#FFF000").toUpperCase(), name]);
  renderSwatches($("#styleHlSwatches"), hlEntries, hlHex, (val, hex) => {
    capState.highlight = val;
    $("#styleHlPicker").value = hex;
    paintCaptionOverlay();
  });

  const textHex = (capState.color || "#FFFFFF").toUpperCase();
  $("#styleTextPicker").value = textHex;
  renderSwatches($("#styleTextSwatches"), TEXT_SWATCHES.map((hex) => [hex, hex, hex]), textHex, (val, hex) => {
    capState.color = hex;
    $("#styleTextPicker").value = hex;
    paintCaptionOverlay();
  });

  $("#styleOutlinePicker").value = (capState.outline_color || "#000000").toUpperCase();
  $("#styleBoxPicker").value = (capState.box_color || "#000000").toUpperCase();
  $("#styleOutlineWrap").hidden = Boolean(capState.box);
  $("#styleBoxWrap").hidden = !capState.box;

  $("#stylePosPresets").innerHTML = POS_PRESETS.map(([key, val]) =>
    `<button type="button" class="btn sm" data-pos="${val}">${esc(t(`style.pos.${key}`))}</button>`).join("");
  syncPosPresets();
  renderTextControls();
  paintAll();
}

export async function openStyleDialog(clip) {
  if (!bound) bindStyleDialog();
  activeClip = clip;
  $("#styleTitle").textContent = t("style.title", { n: clip.number });
  $("#styleNote").textContent = t("style.loading");
  $("#styleApply").disabled = true;
  $("#styleDialog").showModal();
  try {
    data = await api.clipAppearance(state.current, clip.number);
  } catch (err) {
    $("#styleDialog").close();
    toast(tx(err.t, err.message));
    return;
  }
  if (activeClip !== clip) return;
  capState = { ...data.captions };
  textStates = (data.texts || []).map((x) => ({ ...x }));
  groups = groupWords(data.words || [], 3, (data.frame?.[0] || 1080) > (data.frame?.[1] || 1920) ? 28 : 18);

  const stage = $("#styleStage");
  const [w, h] = data.frame || [1080, 1920];
  setVar(stage, "--stage-ratio", `${w} / ${h}`);
  const video = $("#styleVideo");
  const cleanSrc = data.preview_url || data.mp4 || "";
  video.src = cleanSrc;
  video.poster = data.jpg || "";
  video.currentTime = 0;
  $("#styleNote").textContent = data.preview_url ? t("style.hintClean") : t("style.hintFallback");
  $("#styleApply").disabled = false;
  renderControls();
}

async function applyStyle(event) {
  event.preventDefault();
  if (!activeClip || !capState) return;
  const btn = $("#styleApply");
  btn.disabled = true;
  try {
    const payload = {
      captions: {
        visible: Boolean(capState.visible),
        font: capState.font,
        size: Number(capState.size),
        highlight: capState.highlight,
        color: capState.color,
        outline_color: capState.outline_color,
        outline_width: Number(capState.outline_width),
        box: Boolean(capState.box),
        box_color: capState.box_color,
        speaker_colors: Boolean(capState.speaker_colors),
        uppercase: Boolean(capState.uppercase),
        position: Math.round(Number(capState.position) * 100) / 100,
      },
      texts: textStates.map((l) => ({
        layer: l.id,
        color: l.color,
        box: Boolean(l.box),
        box_color: l.box_color,
        size: Number(l.size),
      })),
    };
    await api.applyAppearance(state.current, activeClip.number, payload);
    $("#styleDialog").close();
    toast(t("style.started"));
  } catch (err) {
    toast(tx(err.t, err.message));
  } finally {
    btn.disabled = false;
  }
}

async function saveToKit() {
  if (!capState) return;
  try {
    const kit = await api.kit();
    const hl = (data?.highlights || []).includes(capState.highlight) ? capState.highlight : kit.highlight;
    await api.saveKit({
      font: capState.font,
      highlight: hl,
      uppercase: Boolean(capState.uppercase),
      caption_size: Number(capState.size),
      caption_position: Math.round(Number(capState.position) * 100) / 100,
      position: kit.position,
      width: kit.width,
      opacity: kit.opacity,
    });
    toast(t("style.savedKit"));
  } catch (err) {
    toast(tx(err.t, err.message));
  }
}

export function bindStyleDialog() {
  if (bound) return;
  bound = true;
  const spec = {
    size: ["#styleSize", (v) => `${v} px`],
    pos: ["#stylePos", (v) => `${v}%`],
    outline: ["#styleOutline", (v) => `${v} px`],
  };
  for (const [key, [sel, fmt]] of Object.entries(spec)) {
    const input = $(sel);
    input.sync = bindRange(input, input.nextElementSibling, fmt);
    sliders[key] = input;
  }

  sliders.size.addEventListener("input", () => {
    capState.size = Number(sliders.size.value);
    paintCaptionOverlay();
  });
  sliders.pos.addEventListener("input", () => {
    capState.position = Number(sliders.pos.value) / 100;
    syncPosPresets();
    paintCaptionOverlay();
  });
  sliders.outline.addEventListener("input", () => {
    capState.outline_width = Number(sliders.outline.value);
    paintCaptionOverlay();
  });
  $("#styleFont").addEventListener("change", () => {
    capState.font = $("#styleFont").value;
    paintCaptionOverlay();
  });
  $("#styleVisible").addEventListener("change", () => {
    capState.visible = $("#styleVisible").checked;
    paintCaptionOverlay();
  });
  $("#styleUppercase").addEventListener("change", () => {
    capState.uppercase = $("#styleUppercase").checked;
    paintCaptionOverlay();
  });
  $("#styleSpeakerColors").addEventListener("change", () => {
    capState.speaker_colors = $("#styleSpeakerColors").checked;
  });
  $("#styleBox").addEventListener("change", () => {
    capState.box = $("#styleBox").checked;
    $("#styleOutlineWrap").hidden = capState.box;
    $("#styleBoxWrap").hidden = !capState.box;
    paintCaptionOverlay();
  });
  $("#styleSafeToggle").addEventListener("change", () => {
    $("#styleSafeZone").hidden = !$("#styleSafeToggle").checked;
  });
  $("#styleHlPicker").addEventListener("input", (e) => {
    capState.highlight = e.target.value.toUpperCase();
    syncSwatches($("#styleHlSwatches"), capState.highlight);
    paintCaptionOverlay();
  });
  $("#styleTextPicker").addEventListener("input", (e) => {
    capState.color = e.target.value.toUpperCase();
    syncSwatches($("#styleTextSwatches"), capState.color);
    paintCaptionOverlay();
  });
  $("#styleOutlinePicker").addEventListener("input", (e) => {
    capState.outline_color = e.target.value.toUpperCase();
    paintCaptionOverlay();
  });
  $("#styleBoxPicker").addEventListener("input", (e) => {
    capState.box_color = e.target.value.toUpperCase();
    paintCaptionOverlay();
  });
  $("#stylePosPresets").addEventListener("click", (e) => {
    const btn = e.target.closest("button[data-pos]");
    if (!btn || !capState) return;
    capState.position = Number(btn.dataset.pos);
    sliders.pos.value = String(Math.round(capState.position * 100));
    sliders.pos.sync();
    syncPosPresets();
    paintCaptionOverlay();
  });
  $("#styleTextsList").addEventListener("input", (e) => {
    const card = e.target.closest(".studio-text-card");
    const field = e.target.dataset.field;
    if (!card || !field) return;
    const layer = textStates[Number(card.dataset.idx)];
    if (!layer) return;
    if (field === "box") layer.box = e.target.checked;
    else if (field === "size") layer.size = Math.max(24, Math.min(160, Number(e.target.value) || layer.size));
    else layer[field] = e.target.value.toUpperCase();
    paintTextOverlays();
  });

  const video = $("#styleVideo");
  video.addEventListener("play", () => { if (!rafId) rafId = requestAnimationFrame(tick); });
  video.addEventListener("timeupdate", () => paintCaptionOverlay());
  video.addEventListener("seeked", () => paintCaptionOverlay());
  $("#styleDialog").addEventListener("close", () => {
    if (rafId) { cancelAnimationFrame(rafId); rafId = 0; }
    video.pause();
    video.removeAttribute("src");
    video.load();
  });
  $("#styleCancel").addEventListener("click", () => $("#styleDialog").close());
  $("#styleSaveKit").addEventListener("click", saveToKit);
  $("#styleForm").addEventListener("submit", applyStyle);
}
