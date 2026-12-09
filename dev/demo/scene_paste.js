const { Recorder, APP, untilJobEnds, run } = require('./recorder.js');

const ASK = 'Make 3 short clips from this: ';
const VIDEO = 'https://images-assets.nasa.gov/video/MostMemorableDownlinkMoments_2021_Final_v2/MostMemorableDownlinkMoments_2021_Final_v2~orig.mp4';

run(async () => {
  const r = new Recorder({ name: 'paste', url: `${APP}/#/` });
  await r.start();
  r.cursor.x = 880;
  r.cursor.y = 420;
  r.mark('home');
  await r.hold(1.8);
  await r.moveToElement('#input', 0.9, { dx: 0.74 });
  await r.click();
  await r.hold(0.25);
  r.mark('type');
  await r.type(ASK, 21);
  await r.hold(0.3);
  await r.paste(VIDEO);
  await r.probe('composer', '#composer');
  await r.hold(0.9);
  await r.moveToElement('#send', 0.55);
  await r.hold(0.12);
  await r.catchUp();
  await r.click();
  r.mark('sent');
  const seconds = await untilJobEnds(r, 600);
  r.mark('done');
  await r.hold(5);
  await r.finish({ jobSeconds: seconds });
});
