import { api } from "./api.js";
import { t, tx } from "./i18n.js";
import { $, esc, toast } from "./util.js";

const SLOTS = ["logo", "intro", "outro"];
const COLOR_HEX = { "": "#ffe800", yellow: "#ffe800", green: "#45ff73", cyan: "#00e0ff", red: "#ff4545", white: "#ffffff" };
let kit = null;

function options(select, values, current, label) {
  select.innerHTML = [`<option value="">${esc(t("kit.default"))}</option>`,
    ...values.map((v) => `<option value="${esc(v)}" ${v === current ? "selected" : ""}>${esc(label(v))}</option>`)].join("");
}

function updatePreview() {
  const frame = $("#kitPreview");
  if (!frame) return;
  const font = $("#kitFont")?.value || "Arial Black";
  const hl = $("#kitHighlight")?.value || "";
  const upper = $("#kitUpper")?.value;
  const pos = $("#kitPosition")?.value || "top-right";
  const widthPct = Number($("#kitWidth")?.value || 22);
  frame.dataset.pos = pos;
  frame.style.setProperty("--kit-font", `"${font}", var(--font)`);
  frame.style.setProperty("--kit-hl", COLOR_HEX[hl] || "#ffe800");
  frame.style.setProperty("--kit-case", upper === "false" ? "none" : "uppercase");
  frame.style.setProperty("--kit-logo-w", `${widthPct}%`);
  const valEl = $("#kitWidthVal");
  if (valEl) valEl.textContent = `${widthPct}%`;
  const logoEl = $("#kitPreviewLogo");
  if (logoEl) {
    if (kit?.logo_url) {
      logoEl.classList.add("has-img");
      logoEl.innerHTML = `<img src="${esc(kit.logo_url)}" alt="Logo preview">`;
    } else {
      logoEl.classList.remove("has-img");
      const logoName = kit?.logo?.name;
      logoEl.textContent = logoName ? logoName.replace(/\.[^.]+$/, "").slice(0, 12) : "LOGO";
    }
  }
}

function renderSwatches() {
  const row = $("#kitSwatches");
  if (!row || !kit) return;
  const cur = $("#kitHighlight").value;
  const items = ["", ...kit.highlights];
  row.innerHTML = items.map((v) => {
    const label = v ? t(`kit.color.${v}`) : t("kit.default");
    return `<button type="button" class="swatch" role="radio" data-color="${esc(v)}" aria-checked="${v === cur ? "true" : "false"}">
      <i aria-hidden="true"></i><span>${esc(label)}</span></button>`;
  }).join("");
}

function renderCorners() {
  const grid = $("#kitCorners");
  if (!grid || !kit) return;
  const cur = $("#kitPosition").value;
  grid.innerHTML = kit.positions.map((v) =>
    `<button type="button" class="corner-btn" role="radio" data-pos="${esc(v)}" aria-checked="${v === cur ? "true" : "false"}">${esc(t(`kit.pos.${v}`))}</button>`).join("");
}

function render() {
  if (!kit) return;
  options($("#kitFont"), kit.fonts, kit.font, (v) => v);
  options($("#kitHighlight"), kit.highlights, kit.highlight, (v) => t(`kit.color.${v}`));
  $("#kitPosition").innerHTML = kit.positions.map((v) =>
    `<option value="${v}" ${v === kit.position ? "selected" : ""}>${esc(t(`kit.pos.${v}`))}</option>`).join("");
  $("#kitUpper").value = kit.uppercase === null ? "" : String(kit.uppercase);
  const widthPct = Math.round(Number(kit.width || 0.22) * 100);
  if ($("#kitWidth")) $("#kitWidth").value = String(Math.min(40, Math.max(8, widthPct)));
  for (const slot of SLOTS) {
    const name = kit[slot]?.name;
    $(`#kit-${slot}-name`).textContent = name || t("kit.none");
    $(`#kit-${slot}-remove`).hidden = !name;
  }
  renderSwatches();
  renderCorners();
  updatePreview();
}

export async function loadKit() {
  try { kit = await api.kit(); } catch { return; }
  render();
}

async function save() {
  const button = $("#kitSave");
  button.disabled = true;
  try {
    const upper = $("#kitUpper").value;
    const width = Number($("#kitWidth")?.value || 22) / 100;
    kit = await api.saveKit({
      font: $("#kitFont").value, highlight: $("#kitHighlight").value, position: $("#kitPosition").value,
      uppercase: upper === "" ? null : upper === "true", width,
    });
    render();
    toast(t("kit.saved"));
  } catch (err) {
    toast(tx(err.t, err.message));
  } finally {
    button.disabled = false;
  }
}

async function upload(slot, input) {
  const file = input.files?.[0];
  if (!file) return;
  try {
    kit = await api.kitFile(slot, file);
    render();
    toast(t("kit.uploaded", { name: file.name }));
  } catch (err) {
    toast(tx(err.t, err.message));
  } finally {
    input.value = "";
  }
}

async function remove(slot) {
  try {
    kit = await api.removeKitFile(slot);
    render();
  } catch (err) {
    toast(tx(err.t, err.message));
  }
}

export function bindKit() {
  $("#kitSave").addEventListener("click", save);
  $("#kitFont").addEventListener("change", updatePreview);
  $("#kitUpper").addEventListener("change", updatePreview);
  $("#kitWidth")?.addEventListener("input", updatePreview);
  $("#kitSwatches")?.addEventListener("click", (e) => {
    const btn = e.target.closest("button[data-color]");
    if (!btn) return;
    $("#kitHighlight").value = btn.dataset.color;
    renderSwatches();
    updatePreview();
  });
  $("#kitCorners")?.addEventListener("click", (e) => {
    const btn = e.target.closest("button[data-pos]");
    if (!btn) return;
    $("#kitPosition").value = btn.dataset.pos;
    renderCorners();
    updatePreview();
  });
  for (const slot of SLOTS) {
    $(`#kit-${slot}-file`).addEventListener("change", (e) => upload(slot, e.target));
    $(`#kit-${slot}-remove`).addEventListener("click", () => remove(slot));
  }
}
