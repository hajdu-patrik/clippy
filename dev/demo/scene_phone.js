const { Recorder, APP, run } = require('./recorder.js');

run(async () => {
  const r = new Recorder({ name: 'phone', url: `${APP}/#/chat/${process.argv[2]}`, width: 390, height: 844, scale: 3, cursor: false });
  await r.start();
  const [top, bottom] = await r.evaluate(() => {
    const thread = document.getElementById('thread');
    const cards = document.querySelectorAll('article.card');
    thread.style.scrollBehavior = 'auto';
    thread.scrollTop += cards[cards.length - 1].getBoundingClientRect().top - thread.getBoundingClientRect().top - 24;
    return [thread.scrollTop, thread.scrollHeight - thread.clientHeight];
  });
  await r.skip(20);
  await r.hold(2.2);
  await r.scroll('#thread', Math.min(bottom, top + 520), 1.6);
  await r.hold(1.2);
  await r.scroll('#thread', bottom, 1.2);
  await r.hold(1.6);
  await r.finish();
});
