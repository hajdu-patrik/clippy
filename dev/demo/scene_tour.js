const { Recorder, APP, run } = require('./recorder.js');

run(async () => {
  const r = new Recorder({ name: 'tour', url: `${APP}/#/chat/${process.argv[2]}` });
  await r.start();
  r.cursor.x = 700;
  r.cursor.y = 380;
  await r.hold(0.4);

  r.mark('brand');
  await r.moveToElement('a[href="#/brand"]', 0.7);
  await r.click();
  await r.hold(0.7);
  const size = await r.evaluate(() => { const e = document.getElementById('kitSize'); return (e.value - e.min) / (e.max - e.min); });
  const slider = await r.moveToElement('#kitSize', 0.7, { dx: size });
  await r.hold(0.15);
  await r.press();
  await r.drag(slider.x + slider.w * 0.985, 34);
  await r.release();
  await r.hold(0.45);
  await r.moveToElement('#kitColors button', 0.55, { index: 3 });
  await r.click();
  await r.hold(0.55);
  await r.moveToElement('#kitColors button', 0.4, { index: 1 });
  await r.click();
  await r.hold(0.7);

  for (const [name, link, move, stay] of [['calendar', '#/calendar', 0.7, 1.5], ['automate', '#/daily', 0.45, 1.4], ['results', '#/results', 0.5, 1.4],
    ['projects', '#/projects', 0.5, 1.9]]) {
    r.mark(name);
    await r.moveToElement(`a[href="${link}"]`, move);
    await r.click();
    await r.hold(stay);
  }
  await r.finish();
});
