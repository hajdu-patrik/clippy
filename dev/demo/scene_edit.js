const { Recorder, APP, untilJobEnds, run } = require('./recorder.js');

const ASK = 'Put an opening text on clip 1';

run(async () => {
  const r = new Recorder({ name: 'edit', url: `${APP}/#/chat/${process.argv[2]}` });
  await r.start();
  await r.evaluate(() => { const thread = document.getElementById('thread'); thread.style.scrollBehavior = 'auto'; thread.scrollTop = thread.scrollHeight; });
  r.cursor.x = 620;
  r.cursor.y = 420;
  await r.skip(20);
  await r.probe('composer', '#composer');
  await r.hold(0.6);
  await r.moveToElement('#input', 0.8, { dx: 0.8 });
  await r.click();
  await r.hold(0.2);
  r.mark('type');
  await r.type(ASK, 25);
  await r.hold(0.5);
  await r.moveToElement('#send', 0.5);
  await r.hold(0.1);
  await r.catchUp();
  await r.click();
  r.mark('sent');
  const seconds = await untilJobEnds(r, 500);
  r.mark('done');
  await r.hold(2.2);
  const y = await r.evaluate(() => {
    const thread = document.getElementById('thread');
    const cards = document.querySelectorAll('article.card');
    const gap = cards[cards.length - 1].getBoundingClientRect().top - thread.getBoundingClientRect().top - 60;
    return Math.min(thread.scrollHeight - thread.clientHeight, thread.scrollTop + gap);
  });
  r.mark('show');
  await r.scroll('#thread', y, 1.3);
  await r.probe('video', 'article.card video', -1);
  await r.hold(3.0);
  await r.finish({ editSeconds: seconds });
});
