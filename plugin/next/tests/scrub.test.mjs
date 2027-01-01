import test from 'node:test';
import assert from 'node:assert/strict';
import { parseVtt, frameAt, sheetSize, frameStyle, clock, scrubDuration, configureScrub, scrubFor } from '../scrub.js';
import { isStashAsset } from '../util.js';

const VTT = `WEBVTT

00:00:00.000 --> 00:01:00.000
0123456789abcdef_sprite.jpg#xywh=0,0,160,90

00:01:00.000 --> 00:02:00.000
0123456789abcdef_sprite.jpg#xywh=160,0,160,90

00:02:00.000 --> 00:03:30.500
0123456789abcdef_sprite.jpg#xywh=0,90,160,90
`;

test('parseVtt reads time ranges and frame boxes', () => {
  const cues = parseVtt(VTT);
  assert.equal(cues.length, 3);
  assert.deepEqual(cues[1], { start: 60, end: 120, x: 160, y: 0, w: 160, h: 90 });
  assert.equal(scrubDuration(cues), 210.5);
  assert.deepEqual(sheetSize(cues), { w: 320, h: 180 });
  assert.deepEqual(parseVtt(''), []);
  assert.deepEqual(parseVtt('WEBVTT\n\n00:00:00.000 --> 00:00:05.000\nno-box-here.jpg\n'), []);
  assert.equal(parseVtt('WEBVTT\r\n\r\n01:02:03.500 --> 01:02:04.000\r\na.jpg#xywh=1,2,3,4\r\n')[0].start, 3723.5);
});

test('frameAt maps a position along the strip to the right frame and time', () => {
  const cues = parseVtt(VTT);
  assert.equal(frameAt(cues, 0).cue.x, 0);
  assert.equal(frameAt(cues, 0.3).cue.x, 160);            // 0.3 * 210.5 = 63 s -> second frame
  assert.deepEqual([frameAt(cues, 0.99).cue.x, frameAt(cues, 0.99).cue.y], [0, 90]);
  assert.equal(frameAt(cues, 1).cue.y, 90);                // the very end stays on the last frame
  assert.equal(frameAt(cues, -5).time, 0);                 // clamped
  assert.equal(frameAt(cues, NaN).time, 0);
  assert.equal(frameAt([], 0.5), null);
});

test('frameStyle fits the frame inside the box without cropping', () => {
  const sheet = { w: 320, h: 180 }; const cue = { x: 160, y: 0, w: 160, h: 90 };
  assert.equal(frameStyle(cue, sheet, 320, 180), 'width:320px;height:180px;background-size:640px 360px;background-position:-320px 0px');
  // wider box than the frame: limited by height, so the frame is narrower than the box
  assert.match(frameStyle(cue, sheet, 800, 180), /^width:320px;height:180px;/);
  // portrait frame in a landscape box
  assert.match(frameStyle({ x: 0, y: 0, w: 90, h: 160 }, { w: 90, h: 160 }, 320, 180), /^width:101.25px;height:180px;/);
  assert.equal(frameStyle(null, sheet, 10, 10), '');
  assert.equal(frameStyle(cue, sheet, 0, 10), '');
});

test('clock formats minutes and hours', () => {
  assert.equal(clock(0), '0:00'); assert.equal(clock(75.9), '1:15'); assert.equal(clock(3723), '1:02:03'); assert.equal(clock(-4), '0:00');
});

test('Stash sprite and index URLs count as Stash media, other sites do not', () => {
  assert.equal(isStashAsset('http://lan.example:9999/scene/0123456789abcdef_sprite.jpg'), true);
  assert.equal(isStashAsset('http://lan.example:9999/scene/0123456789abcdef_thumbs.vtt'), true);
  assert.equal(isStashAsset('http://lan.example:9999/scene/short_sprite.jpg'), false);
  assert.equal(isStashAsset('http://lan.example:9999/scene/0123456789abcdef_sprite.jpg.evil'), false);
});

test('scrubFor loads lazily, once per scene, relative URLs, and yields null when there is no sprite', async () => {
  let gq = 0; const fetched = [];
  configureScrub(async (q, v) => { gq++; return v.id === '7' ? { findScene: { paths: { sprite: 'http://lan.example:9999/scene/0123456789abcdef_sprite.jpg', vtt: 'http://lan.example:9999/scene/0123456789abcdef_thumbs.vtt' } } } : { findScene: { paths: { sprite: null, vtt: null } } }; });
  const fetchText = async (u) => { fetched.push(u); return VTT; };
  const load = scrubFor(7, fetchText);
  assert.equal(gq, 0);                                   // nothing happens until asked
  const a = await load(); const b = await load();
  assert.equal(gq, 1); assert.equal(a, b);               // cached
  assert.equal(a.sprite, '/scene/0123456789abcdef_sprite.jpg');
  assert.deepEqual(fetched, ['/scene/0123456789abcdef_thumbs.vtt']);
  assert.equal(a.cues.length, 3); assert.equal(a.duration, 210.5);
  assert.equal(scrubFor(7, fetchText), load);            // same loader for the same scene
  assert.equal(await scrubFor(8, fetchText)(), null);    // no sprite generated
  assert.equal(scrubFor(null), null);
  configureScrub(async () => { throw new Error('down'); });
  assert.equal(await scrubFor(9, fetchText)(), null);    // errors just mean "no scrubbing"
});
