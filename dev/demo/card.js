const path = require('path');
const { pathToFileURL } = require('url');
const { Recorder, WORK, run } = require('./recorder.js');

run(async () => {
  const [name, seconds] = process.argv.slice(2);
  const r = new Recorder({ name: `card-${name}`, url: pathToFileURL(path.join(__dirname, 'cards', `${name}.html`)).href, scale: 3, cursor: false });
  await r.start();
  const backdrop = pathToFileURL(path.join(WORK, 'backdrop.png')).href;
  const screen = await r.rect('.screen');
  await r.evaluate((image) => { document.body.style.backgroundImage = `url("${image}")`; }, backdrop);
  await r.skip(30);
  await r.evaluate(() => document.body.classList.replace('wait', 'go'));
  await r.hold(Number(seconds));
  await r.finish({ screen });
});
