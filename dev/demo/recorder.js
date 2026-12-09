const fs = require('fs');
const path = require('path');
const { chromium } = require(process.env.CLIPPY_DEMO_PLAYWRIGHT || 'playwright-core');

const WORK = path.resolve(process.env.CLIPPY_DEMO_WORK || path.join(__dirname, '..', '..', 'data', 'demo'));
const APP = process.env.CLIPPY_DEMO_URL || 'http://127.0.0.1:7871';
const FPS = 60;
const FRAME = 1000 / FPS;

const ease = (x) => (x < 0.5 ? 4 * x * x * x : 1 - Math.pow(-2 * x + 2, 3) / 2);

class Recorder {
  constructor({ name, url, width = 1280, height = 720, scale = 4, cursor = true }) {
    Object.assign(this, { url, width, height, scale });
    this.out = path.join(WORK, 'seg', name);
    this.n = 0;
    this.time = 0;
    this.step = FRAME;
    this.frames = [];
    this.marks = {};
    this.probes = {};
    this.cursor = { x: width * 0.62, y: height * 0.55, show: cursor };
    this.clickAt = -100;
    fs.rmSync(this.out, { recursive: true, force: true });
    fs.mkdirSync(this.out, { recursive: true });
  }

  async start() {
    this.browser = await chromium.launch({
      executablePath: process.env.CLIPPY_DEMO_SHELL || undefined,
      args: ['--enable-begin-frame-control', '--run-all-compositor-stages-before-draw', '--disable-threaded-animation',
        '--disable-threaded-scrolling', '--disable-checker-imaging', '--disable-image-animation-resync',
        '--disable-new-content-rendering-timeout', '--hide-scrollbars', `--force-device-scale-factor=${this.scale}`,
        `--window-size=${this.width},${this.height}`],
    });
    const context = await this.browser.newContext({ viewport: null, colorScheme: 'dark' });
    this.page = await context.newPage();
    this.page.on('console', (m) => { if (m.type() === 'error') console.log('  [page]', m.text().slice(0, 160)); });
    this.cdp = await context.newCDPSession(this.page);
    this.expired = null;
    this.cdp.on('Emulation.virtualTimeBudgetExpired', () => { const done = this.expired; this.expired = null; if (done) done(); });
    await this.cdp.send('Emulation.setVirtualTimePolicy', { policy: 'pause' });
    await this.page.goto(this.url, { waitUntil: 'commit' });
    await this.alignClock();
    await this.skip(150);
    const gap = await this.clockGap();
    if (Math.abs(gap) > 40) throw new Error(`the page clock and the frame clock are ${Math.round(gap)} ms apart`);
  }

  advance(ms) {
    return new Promise((done) => { this.expired = done; this.cdp.send('Emulation.setVirtualTimePolicy', { policy: 'advance', budget: ms }); });
  }

  beginFrame(extra) {
    return this.cdp.send('HeadlessExperimental.beginFrame', { frameTimeTicks: this.time, interval: FRAME, ...extra });
  }

  async alignClock() {
    const stampAt = async (ticks) => {
      await this.page.evaluate(() => { window.__stamp = null; requestAnimationFrame((ts) => { window.__stamp = ts; }); });
      for (let i = 0; i < 4; i++) {
        await this.advance(1);
        await this.cdp.send('HeadlessExperimental.beginFrame', { frameTimeTicks: ticks, interval: FRAME, noDisplayUpdates: true });
        const stamp = await this.page.evaluate(() => window.__stamp);
        if (stamp !== null) return stamp;
      }
      return 0;
    };
    let ticks = Number(process.hrtime.bigint() / 1000000n) - 20000;
    for (let i = 0; i < 400; i++, ticks += 400) {
      const first = await stampAt(ticks);
      if (first <= 0) continue;
      const stamp = await stampAt(ticks + 64);
      if (Math.abs(stamp - first - 64) > 4) continue;
      const now = await this.page.evaluate(() => performance.now());
      this.time = ticks + 64;
      if (stamp > now) await this.advance(stamp - now);
      else this.time += now - stamp;
      this.sync = [this.time, await this.page.evaluate(() => performance.now())];
      return;
    }
    throw new Error('could not find the time base of the frame clock');
  }

  async clockGap() {
    await this.page.evaluate(() => { window.__gap = null; requestAnimationFrame((ts) => { window.__gap = performance.now() - ts; }); });
    for (let i = 0; i < 20; i++) {
      await this.skip(1);
      const gap = await this.page.evaluate(() => window.__gap);
      if (gap !== null) return gap;
    }
    throw new Error('no animation frame arrived');
  }

  async tick(ms = this.step) {
    await this.advance(ms);
    this.time += ms;
    const now = await this.page.evaluate(() => performance.now());
    this.time = Math.max(this.time, this.sync[0] + now - this.sync[1]);
  }

  async catchUp() {
    const behind = Date.now() - await this.page.evaluate(() => Date.now());
    if (behind > 0) await this.tick(behind);
  }

  async skip(frames) {
    for (let i = 0; i < frames; i++) {
      await this.tick();
      await this.beginFrame({ noDisplayUpdates: true });
    }
  }

  async frame() {
    await this.tick();
    let shot = null;
    for (let attempt = 0; attempt < 3 && !shot; attempt++) {
      shot = (await this.beginFrame({ screenshot: { format: 'png', optimizeForSpeed: true } })).screenshotData;
    }
    const file = (n) => path.join(this.out, `f${String(n).padStart(5, '0')}.png`);
    if (shot) fs.writeFileSync(file(this.n), Buffer.from(shot, 'base64'));
    else fs.copyFileSync(file(this.n - 1), file(this.n));
    this.frames.push({ i: this.n, cur: [this.cursor.x, this.cursor.y, this.cursor.show ? 1 : 0], click: this.n - this.clickAt, real: Date.now() });
    this.n++;
    if (this.n % 200 === 0) this.save();
  }

  async hold(seconds) {
    for (let i = 0; i < Math.round(seconds * FPS); i++) await this.frame();
  }

  mark(name) {
    this.marks[name] = this.n;
    console.log(`${name} at ${(this.n / FPS).toFixed(2)} s`);
  }

  evaluate(fn, arg) {
    return this.page.evaluate(fn, arg);
  }

  rect(selector, index = 0) {
    return this.evaluate(([s, i]) => {
      const list = document.querySelectorAll(s);
      const element = list[i < 0 ? list.length + i : i];
      if (!element) return null;
      const r = element.getBoundingClientRect();
      return { x: r.x, y: r.y, w: r.width, h: r.height };
    }, [selector, index]);
  }

  async probe(name, selector, index = 0) {
    const rect = await this.rect(selector, index);
    if (!rect) throw new Error(`nothing matches ${selector}`);
    this.probes[name] = rect;
    return rect;
  }

  async input(method, params, framesFirst = 0) {
    let done = false;
    const sent = this.cdp.send(method, params).then(() => { done = true; });
    const wait = (ms) => Promise.race([sent, new Promise((r) => setTimeout(r, ms))]);
    for (let i = 0; i < framesFirst; i++) await this.frame();
    if (!done) await wait(40);
    for (let i = 0; i < 30 && !done; i++) {
      await this.frame();
      await wait(15);
    }
    if (!done) throw new Error(`${method} was not taken by the page`);
  }

  mouse(type, extra = {}, framesFirst = 0) {
    return this.input('Input.dispatchMouseEvent', { type, x: this.cursor.x, y: this.cursor.y, button: 'none', ...extra }, framesFirst);
  }

  async moveTo(x, y, seconds = 0.7) {
    const frames = Math.max(1, Math.round(seconds * FPS));
    const [x0, y0] = [this.cursor.x, this.cursor.y];
    const bend = Math.min(40, Math.hypot(x - x0, y - y0) * 0.12);
    for (let i = 1; i <= frames; i++) {
      const k = ease(i / frames);
      this.cursor.x = x0 + (x - x0) * k;
      this.cursor.y = y0 + (y - y0) * k - Math.sin(Math.PI * (i / frames)) * bend;
      await this.mouse('mouseMoved', {}, 1);
    }
  }

  async moveToElement(selector, seconds = 0.7, { index = 0, dx = 0.5, dy = 0.5 } = {}) {
    const r = await this.rect(selector, index);
    if (!r) throw new Error(`nothing matches ${selector}`);
    await this.moveTo(r.x + r.w * dx, r.y + r.h * dy, seconds);
    return r;
  }

  async press() {
    this.clickAt = this.n;
    await this.mouse('mousePressed', { button: 'left', buttons: 1, clickCount: 1 }, 3);
  }

  async drag(x, frames) {
    const x0 = this.cursor.x;
    for (let i = 1; i <= frames; i++) {
      const k = i / frames;
      this.cursor.x = x0 + (x - x0) * (k < 0.5 ? 2 * k * k : 1 - 2 * (1 - k) * (1 - k));
      await this.mouse('mouseMoved', { button: 'left', buttons: 1 }, 1);
    }
  }

  release() {
    return this.mouse('mouseReleased', { button: 'left', buttons: 0, clickCount: 1 }, 1);
  }

  async click() {
    await this.press();
    await this.hold(2 / FPS);
    await this.release();
  }

  async type(text, charsPerSecond = 24) {
    let owed = 0;
    for (const char of text) {
      await this.input('Input.insertText', { text: char });
      owed += (FPS / charsPerSecond) * (1 + Math.sin(this.n * 12.9898 + char.charCodeAt(0)) * 0.35);
      for (; owed >= 1; owed -= 1) await this.frame();
    }
    await this.frame();
  }

  paste(text) {
    return this.input('Input.insertText', { text }, 1);
  }

  async scroll(selector, to, seconds = 1.0) {
    const frames = Math.max(1, Math.round(seconds * FPS));
    const from = await this.evaluate((s) => document.querySelector(s).scrollTop, selector);
    for (let i = 1; i <= frames; i++) {
      await this.evaluate(([s, y]) => { const e = document.querySelector(s); e.style.scrollBehavior = 'auto'; e.scrollTop = y; }, [selector, from + (to - from) * ease(i / frames)]);
      await this.frame();
    }
  }

  async timelapse(done, everyMs = 600, maxMs = 3600000) {
    const start = Date.now();
    await this.catchUp();
    for (let last = start, next = start; Date.now() - start < maxMs;) {
      const now = Date.now();
      this.step = Math.max(1, now - last);
      last = now;
      await this.frame();
      if (await done()) break;
      next += everyMs;
      if (next > Date.now()) await new Promise((r) => setTimeout(r, next - Date.now()));
    }
    this.step = FRAME;
    return (Date.now() - start) / 1000;
  }

  save(extra = {}) {
    fs.writeFileSync(path.join(this.out, 'meta.json'), JSON.stringify({ fps: FPS, width: this.width, height: this.height, scale: this.scale,
      marks: this.marks, probes: this.probes, frames: this.frames, ...extra }));
  }

  async finish(extra = {}) {
    this.save(extra);
    await this.browser.close();
    console.log(`${this.n} frames (${(this.n / FPS).toFixed(1)} s) in ${this.out}`);
  }
}

async function busy() {
  const status = await (await fetch(`${APP}/api/status`)).json();
  return status.busy;
}

async function untilJobEnds(recorder, everyMs) {
  const began = Date.now();
  let seen = false;
  let idleSince = null;
  return recorder.timelapse(async () => {
    const running = await busy();
    seen = seen || running;
    idleSince = running ? null : idleSince ?? Date.now();
    return (seen && !running && Date.now() - idleSince > 15000) || (!seen && Date.now() - began > 300000);
  }, everyMs);
}

function run(scene) {
  scene().catch((error) => { console.error(error); process.exit(1); });
}

module.exports = { Recorder, APP, WORK, untilJobEnds, run };
