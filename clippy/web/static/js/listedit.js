import { t, tx } from "./i18n.js";
import { esc } from "./util.js";

export function bindRange(input, output, format = (v) => v) {
  const sync = () => {
    const min = Number(input.min || 0), max = Number(input.max || 100);
    input.style.setProperty("--fill", `${(100 * (Number(input.value) - min)) / (max - min)}%`);
    if (output) output.textContent = format(Number(input.value));
  };
  input.addEventListener("input", sync);
  sync();
  return sync;
}

export class ListEditor {
  constructor(host, { type = "text", variant = "chips", label, placeholder = "", max = 0, maxLength = 200,
    parse = (value) => ({ value }), show = (item) => esc(item), name = (item) => String(item), save }) {
    Object.assign(this, { host, type, variant, label, placeholder, max, maxLength, parse, show, name, save });
    this.items = [];
    this.locked = false;
    host.classList.add("list-edit");
    host.classList.toggle("rows", variant === "rows");
    host.classList.toggle("time-list", type === "time");
    host.addEventListener("click", (e) => {
      const remove = e.target.closest("button[data-remove]");
      if (remove) this.commit(this.items.filter((_, i) => i !== Number(remove.dataset.remove)));
      else if (e.target.closest("button[data-add]")) this.add();
    });
    host.addEventListener("keydown", (e) => {
      if (e.key !== "Enter" || !e.target.matches(".list-edit-add input")) return;
      e.preventDefault();
      this.add();
    });
    host.addEventListener("input", (e) => {
      if (e.target.matches(".list-edit-add input")) this.fail("");
    });
  }

  set(items, { locked = false } = {}) {
    this.items = [...items];
    this.locked = locked;
    this.render();
  }

  render(draft = "", error = "") {
    const full = this.max > 0 && this.items.length >= this.max;
    const rows = this.items.map((item, i) => `<li><span>${this.show(item)}</span>${this.locked ? "" : `<button type="button"
      class="icon-btn" data-remove="${i}" aria-label="${esc(t("list.remove", { item: this.name(item) }))}"
      title="${esc(t("list.remove", { item: this.name(item) }))}"><svg aria-hidden="true"><use href="#i-close"/></svg></button>`}</li>`).join("");
    const adder = this.locked ? "" : full ? `<p class="hint">${esc(t("list.full", { max: this.max }))}</p>`
      : `<div class="token-row list-edit-add"><input class="field" type="${this.type}" maxlength="${this.maxLength}" autocomplete="off"
        spellcheck="false" value="${esc(draft)}" placeholder="${esc(this.placeholder)}" aria-label="${esc(this.label)}">
        <button type="button" class="btn" data-add>${esc(t("list.add"))}</button></div>`;
    this.host.innerHTML = `<ul class="list-edit-items" aria-label="${esc(this.label)}">${rows}</ul>${adder}
      <p class="list-edit-error" role="alert" ${error ? "" : "hidden"}>${esc(error)}</p>`;
    const input = this.host.querySelector(".list-edit-add input");
    if (input && error) input.setAttribute("aria-invalid", "true");
  }

  fail(message) {
    const note = this.host.querySelector(".list-edit-error");
    note.textContent = message;
    note.hidden = !message;
    const input = this.host.querySelector(".list-edit-add input");
    if (input) message ? input.setAttribute("aria-invalid", "true") : input.removeAttribute("aria-invalid");
  }

  add() {
    const input = this.host.querySelector(".list-edit-add input");
    const raw = input.value.trim();
    if (!raw) return input.focus();
    const parsed = this.parse(raw, this.items);
    if (parsed.error) {
      this.fail(parsed.error);
      return input.focus();
    }
    if (this.items.some((item) => this.name(item) === this.name(parsed.value))) {
      this.fail(t("list.duplicate"));
      return input.focus();
    }
    return this.commit([...this.items, parsed.value], raw);
  }

  async flush() {
    if (!this.host.querySelector(".list-edit-add input")?.value.trim()) return true;
    await this.add();
    return this.host.querySelector(".list-edit-error").hidden;
  }

  async commit(next, draft = "") {
    this.host.setAttribute("aria-busy", "true");
    try {
      const saved = await this.save(next);
      this.items = [...(saved ?? next)];
      this.render();
      if (draft) this.host.querySelector(".list-edit-add input")?.focus();
    } catch (err) {
      this.render(draft, tx(err.t, err.message));
    } finally {
      this.host.removeAttribute("aria-busy");
    }
  }
}
