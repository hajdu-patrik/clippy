import { api } from "./api.js";
import { t, tx } from "./i18n.js";
import { bindRange } from "./listedit.js";
import { $, esc } from "./util.js";

const SLOTS = ["logo", "intro", "outro"];
const SAVE_DELAY = 400;
const STATUS_SECONDS = 2500;
const LETTERS = [["", "kit.auto"], ["true", "kit.capitals"], ["false", "kit.asSpoken"]];
const sliders = {};
let kit = null;
let timer = 0;
let statusTimer = 0;
let queue = Promise.resolve();

function percent(fraction) {
  return Math.round(fraction * 100);
}

function chosen() {
  const [, , sizeDefault] = kit.limits.caption_size;
  const [, , heightDefault] = kit.limits.caption_position;
  const size = Number(sliders.size.value);
  const position = Math.round((1 - Number(sliders.height.value) / 100) * 100) / 100;
  const letters = $("#kitLetters .on")?.dataset.value ?? "";
  return {
    font: $("#kitFont").value,
    highlight: $("#kitColors .on")?.dataset.value ?? "",
    uppercase: letters === "" ? null : letters === "true",
    caption_size: size === sizeDefault ? null : size,
    caption_position: position === heightDefault ? null : position,
    position: $("#kitCorners .on")?.dataset.value ?? "top-right",
    width: Number(sliders.logoSize.value) / 100,
    opacity: Number(sliders.opacity.value) / 100,
  };
}

function setVar(el, name, value) {
  el.style.setProperty(name, value);
}

function paint() {
  const frame = $("#kitPreview");
  const [width] = kit.frame;
  const px = width / 100;
  const look = chosen();
  const font = kit.fonts.find((f) => f.name === (look.font || kit.auto_font)) ?? { name: look.font || kit.auto_font, em: 0.7 };
  const size = look.caption_size ?? kit.limits.caption_size[2];
  const position = look.caption_position ?? kit.limits.caption_position[2];
  const color = kit.colors[look.highlight || "yellow"];
  setVar(frame, "--cap-font", `"${font.name.replace(/["\\]/g, "")}", var(--font)`);
  setVar(frame, "--cap-size", `${(size * font.em) / px}cqw`);
  setVar(frame, "--cap-line", `${size / px}cqw`);
  setVar(frame, "--cap-bottom", `${((1 - position) * kit.frame[1]) / px}cqw`);
  setVar(frame, "--cap-case", look.uppercase === false ? "none" : "uppercase");
  setVar(frame, "--cap-color", color);
  const [x, y] = kit.anchors[look.position];
  setVar(frame, "--logo-x", `${x * 100}%`);
  setVar(frame, "--logo-y", `${y * 100}%`);
  setVar(frame, "--logo-w", `${look.width * 100}cqw`);
  setVar(frame, "--logo-opacity", String(look.opacity));
  const words = t("kit.sample").split(/\s+/);
  const [before, mark, after] = $("#kitPreviewCap").children;
  before.textContent = words[0] ?? "";
  mark.textContent = words[1] ?? "";
  after.textContent = words.slice(2).join(" ");
}

function paintLogo() {
  const holder = $("#kitPreviewLogo");
  const url = kit.logo_url ?? "";
  if (holder.dataset.src === url) return;
  holder.dataset.src = url;
  holder.classList.toggle("placeholder", !url);
  if (!url) {
    holder.textContent = t("kit.logo");
    return;
  }
  const image = new Image();
  image.alt = "";
  image.src = url;
  holder.replaceChildren(image);
}

function radioButton(value, attrs = "", inner = "") {
  return `<button type="button" role="radio" data-value="${esc(value)}" ${attrs}>${inner}</button>`;
}

function check(host, value) {
  const buttons = [...host.querySelectorAll("[role=radio]")];
  const current = buttons.find((b) => b.dataset.value === String(value)) ?? buttons[0];
  for (const button of buttons) {
    const on = button === current;
    button.classList.toggle("on", on);
    button.setAttribute("aria-checked", String(on));
    button.tabIndex = on ? 0 : -1;
  }
}

function bindRadios(host, columns = 1) {
  const pick = (button) => {
    check(host, button.dataset.value);
    button.focus();
    changed();
  };
  host.addEventListener("click", (e) => {
    const button = e.target.closest("[role=radio]");
    if (button) pick(button);
  });
  host.addEventListener("keydown", (e) => {
    const steps = { ArrowRight: 1, ArrowLeft: -1, ArrowDown: columns, ArrowUp: -columns };
    const buttons = [...host.querySelectorAll("[role=radio]")];
    const at = buttons.indexOf(e.target.closest("[role=radio]"));
    if (at < 0 || !(e.key in steps)) return;
    e.preventDefault();
    const next = at + steps[e.key];
    const target = columns === 1 ? (next + buttons.length) % buttons.length : next;
    if (buttons[target]) pick(buttons[target]);
  });
}

function renderChoices() {
  $("#kitLetters").innerHTML = LETTERS.map(([value, key]) => radioButton(value, "", esc(t(key)))).join("");
  const names = ["", ...kit.highlights];
  $("#kitColors").innerHTML = names.map((name) => radioButton(name, "", `<i data-color="${esc(name)}"></i>${esc(
    name ? t(`kit.color.${name}`) : t("kit.auto"))}`)).join("");
  for (const dot of $("#kitColors").querySelectorAll("i")) {
    setVar(dot, "--dot", dot.dataset.color ? kit.colors[dot.dataset.color] : `conic-gradient(${Object.values(kit.colors).join(", ")})`);
  }
  $("#kitCorners").innerHTML = kit.positions.map((name) => radioButton(name,
    `aria-label="${esc(t(`kit.pos.${name}`))}" title="${esc(t(`kit.pos.${name}`))}"`, "<i></i>")).join("");
}

function setSlider(slider, value, [min, max]) {
  slider.min = String(min);
  slider.max = String(max);
  slider.step = "1";
  slider.value = String(Math.min(max, Math.max(min, value)));
  slider.sync();
}

function render() {
  const { limits } = kit;
  $("#kitFont").innerHTML = [`<option value="">${esc(t("kit.auto"))}</option>`, ...kit.fonts.map((f) =>
    `<option value="${esc(f.name)}">${esc(f.name)}</option>`)].join("");
  $("#kitFont").value = kit.font;
  if ($("#kitFont").selectedIndex < 0) $("#kitFont").value = "";
  renderChoices();
  check($("#kitLetters"), kit.uppercase === null ? "" : String(kit.uppercase));
  check($("#kitColors"), kit.highlight);
  check($("#kitCorners"), kit.position);
  setSlider(sliders.size, kit.caption_size ?? limits.caption_size[2], limits.caption_size);
  const [low, high, normal] = limits.caption_position;
  setSlider(sliders.height, percent(1 - (kit.caption_position ?? normal)), [percent(1 - high), percent(1 - low)]);
  setSlider(sliders.logoSize, percent(kit.width), limits.width.slice(0, 2).map(percent));
  setSlider(sliders.opacity, percent(kit.opacity), limits.opacity.slice(0, 2).map(percent));
  renderFiles();
  paintLogo();
  paint();
}

function renderFiles() {
  for (const slot of SLOTS) {
    const name = kit[slot]?.name;
    $(`#kit-${slot}-name`).textContent = name || t("kit.none");
    $(`#kit-${slot}-remove`).hidden = !name;
  }
}

function say(message) {
  const status = $("#kitStatus");
  status.textContent = message;
  clearTimeout(statusTimer);
  if (message) statusTimer = setTimeout(() => { status.textContent = ""; }, STATUS_SECONDS);
}

export async function loadKit() {
  try { kit = await api.kit(); } catch { return; }
  render();
}

function persist() {
  const run = async () => {
    try {
      const saved = await api.saveKit(chosen());
      kit = { ...saved };
      say(t("kit.saved"));
    } catch (err) {
      say(tx(err.t, err.message));
    }
  };
  queue = queue.then(run);
  return queue;
}

async function flush() {
  if (timer) {
    clearTimeout(timer);
    timer = 0;
    await persist();
  }
  await queue;
}

function changed() {
  if (!kit) return;
  paint();
  say("");
  clearTimeout(timer);
  timer = setTimeout(() => { timer = 0; persist(); }, SAVE_DELAY);
}

async function upload(slot, input) {
  const file = input.files?.[0];
  if (!file) return;
  try {
    await flush();
    kit = await api.kitFile(slot, file);
    render();
    say(t("kit.saved"));
  } catch (err) {
    say(tx(err.t, err.message));
  } finally {
    input.value = "";
  }
}

async function remove(slot) {
  try {
    await flush();
    kit = await api.removeKitFile(slot);
    render();
    say(t("kit.saved"));
  } catch (err) {
    say(tx(err.t, err.message));
  }
}

export function bindKit() {
  const formats = { size: (v) => String(v), height: (v) => `${v}%`, logoSize: (v) => `${v}%`, opacity: (v) => `${v}%` };
  const inputs = { size: "#kitSize", height: "#kitHeight", logoSize: "#kitLogoSize", opacity: "#kitOpacity" };
  for (const [name, selector] of Object.entries(inputs)) {
    const input = $(selector);
    input.sync = bindRange(input, input.nextElementSibling, formats[name]);
    input.addEventListener("input", changed);
    sliders[name] = input;
  }
  $("#kitFont").addEventListener("change", changed);
  bindRadios($("#kitLetters"));
  bindRadios($("#kitColors"));
  bindRadios($("#kitCorners"), 2);
  for (const slot of SLOTS) {
    $(`#kit-${slot}-file`).addEventListener("change", (e) => upload(slot, e.target));
    $(`#kit-${slot}-remove`).addEventListener("click", () => remove(slot));
  }
}
