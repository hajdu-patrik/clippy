const { Recorder, APP, run } = require('./recorder.js');

run(async () => {
  const r = new Recorder({ name: 'clips', url: `${APP}/#/chat/${process.argv[2]}` });
  await r.start();
  const [top, bottom] = await r.evaluate(() => {
    const thread = document.getElementById('thread');
    thread.style.scrollBehavior = 'auto';
    thread.scrollTop += document.querySelector('article.card').getBoundingClientRect().top - thread.getBoundingClientRect().top - 96;
    return [thread.scrollTop, thread.scrollHeight - thread.clientHeight];
  });
  r.cursor.x = 1010;
  r.cursor.y = 560;
  await r.skip(20);
  await r.probe('first', 'article.card', 0);
  await r.probe('last', 'article.card', 2);
  await r.hold(1.0);
  await r.moveToElement('article.card .hook', 0.8, { index: 1, dy: 0.6 });
  await r.hold(0.5);
  r.mark('scroll');
  await r.scroll('#thread', bottom, 1.7);
  r.mark('texts');
  await r.hold(0.5);
  await r.moveToElement('article.card summary', 0.7, { dx: 0.3 });
  await r.click();
  r.mark('why');
  await r.hold(0.4);
  const lower = await r.evaluate(() => { const thread = document.getElementById('thread'); return thread.scrollHeight - thread.clientHeight; });
  if (lower > bottom + 4) await r.scroll('#thread', Math.min(lower, bottom + 260), 1.2);
  await r.probe('why', 'article.card details', 0);
  await r.hold(1.8);
  await r.finish({ top });
});
