class Tabs {
  constructor(list) {
    this.tabs = [...list.querySelectorAll('[role="tab"]')];
    this.tabs.forEach((tab, index) => {
      tab.addEventListener("click", () => this.select(tab));
      tab.addEventListener("keydown", (event) => this.onKey(event, index));
    });
  }

  select(tab) {
    for (const other of this.tabs) {
      const selected = other === tab;
      other.setAttribute("aria-selected", String(selected));
      other.tabIndex = selected ? 0 : -1;
      document.getElementById(other.getAttribute("aria-controls")).hidden = !selected;
    }
  }

  onKey(event, index) {
    const step = { ArrowRight: 1, ArrowLeft: -1 }[event.key];
    if (!step) return;
    const next = this.tabs[(index + step + this.tabs.length) % this.tabs.length];
    this.select(next);
    next.focus();
  }

  selectById(id) {
    const tab = this.tabs.find((t) => t.id === id);
    if (tab) this.select(tab);
  }
}

class CopyButton {
  static RESET_MS = 1600;

  constructor(block) {
    this.source = block.querySelector("code");
    this.button = Object.assign(document.createElement("button"), { type: "button", textContent: "Copy" });
    this.button.addEventListener("click", () => this.copy());
    const shell = block.closest("#os-win") ? "PowerShell" : "Terminal";
    const bar = Object.assign(document.createElement("div"), { className: "cmd-bar" });
    bar.append(Object.assign(document.createElement("span"), { textContent: shell }), this.button);
    block.prepend(bar);
  }

  async copy() {
    const text = this.source.textContent;
    try {
      await navigator.clipboard.writeText(text);
    } catch {
      const area = Object.assign(document.createElement("textarea"), { value: text });
      document.body.append(area);
      area.select();
      document.execCommand("copy");
      area.remove();
    }
    this.button.textContent = "Copied";
    this.button.classList.add("done");
    setTimeout(() => {
      this.button.textContent = "Copy";
      this.button.classList.remove("done");
    }, CopyButton.RESET_MS);
  }
}

function visitorSystem() {
  const platform = (navigator.userAgentData?.platform || navigator.platform || "").toLowerCase();
  if (platform.includes("mac")) return "tab-mac";
  if (platform.includes("linux") && !/android/i.test(navigator.userAgent)) return "tab-linux";
  return "tab-win";
}

for (const list of document.querySelectorAll('[role="tablist"]')) new Tabs(list).selectById(visitorSystem());
for (const block of document.querySelectorAll(".cmd")) new CopyButton(block);

class Viewer {
  constructor(shots) {
    if (!shots.length || typeof HTMLDialogElement !== "function") return;
    this.dialog = Object.assign(document.createElement("dialog"), { className: "viewer" });
    this.dialog.innerHTML = '<form method="dialog"><button type="submit">Close</button></form><img alt="">';
    this.image = this.dialog.querySelector("img");
    const close = this.dialog.querySelector("button");
    this.dialog.addEventListener("click", (event) => { if (event.target !== close) this.dialog.close(); });
    document.body.append(this.dialog);
    for (const shot of shots) shot.addEventListener("click", () => this.open(shot));
  }

  open(shot) {
    const small = shot.querySelector("img");
    this.image.src = shot.dataset.full || small.getAttribute("src");
    this.image.alt = small.alt;
    this.dialog.showModal();
  }
}

new Viewer([...document.querySelectorAll(".shot")]);

class Reveal {
  static SELECTOR = "main section > h2, main section > .intro, .steps > li, .demo video, .rows > div, #faq details";

  constructor(root) {
    const nodes = [...root.querySelectorAll(Reveal.SELECTOR)];
    if (!("IntersectionObserver" in window) || matchMedia("(prefers-reduced-motion: reduce)").matches) return;
    document.documentElement.classList.add("js");
    const observer = new IntersectionObserver((entries) => {
      for (const entry of entries) {
        if (!entry.isIntersecting) continue;
        entry.target.classList.add("seen");
        observer.unobserve(entry.target);
      }
    }, { rootMargin: "0px 0px -8% 0px" });
    for (const node of nodes) {
      node.classList.add("reveal");
      observer.observe(node);
    }
  }
}

new Reveal(document);
