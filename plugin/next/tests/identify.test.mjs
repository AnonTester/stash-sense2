import test from 'node:test';
import assert from 'node:assert/strict';
import { parseImageUrl, sourceTitle, summarize, faceCropStyle, faceBoxStyle, formatBytes, createMemoryStore, openHistory, bestMatch } from '../identifyhistory.js';
import { fitWithin } from '../imageprep.js';
import { JOB_GROUPS, ALL_ORDER, typesForGroups, planRun, queueTypes, activeTypes, FULL_SCAN_TYPES } from '../jobs.js';

test('parseImageUrl accepts http(s) and Stash paths only', () => {
  assert.equal(parseImageUrl('https://img.example/a/b.jpg'), 'https://img.example/a/b.jpg');
  assert.equal(parseImageUrl('  https://img.example/a.jpg  trailing words'), 'https://img.example/a.jpg');
  assert.equal(parseImageUrl('/image/12/image', 'https://stash.example'), 'https://stash.example/image/12/image');
  assert.equal(parseImageUrl('javascript:alert(1)'), null);
  assert.equal(parseImageUrl('data:image/png;base64,AAAA'), null);
  assert.equal(parseImageUrl('file:///etc/passwd'), null);
  assert.equal(parseImageUrl('not a url'), null);
  assert.equal(parseImageUrl(''), null);
});

test('sourceTitle shows the file name for uploads and file plus host for links', () => {
  assert.equal(sourceTitle({ source: { kind: 'upload', name: 'holiday.jpg' } }), 'holiday.jpg');
  assert.equal(sourceTitle({ source: { kind: 'paste' } }), 'Pasted image');
  assert.equal(sourceTitle({ source: { kind: 'url', url: 'https://www.img.example/p/face.jpg?x=1' } }), 'face.jpg · img.example');
  assert.equal(sourceTitle({ source: { kind: 'url', url: 'https://img.example/' } }), 'img.example');
});

test('summarize covers every state', () => {
  const f = (name, conf) => ({ matches: [{ name, confidence: conf }] });
  assert.equal(summarize({ status: 'queued' }), 'Waiting…');
  assert.equal(summarize({ status: 'running' }), 'Identifying…');
  assert.equal(summarize({ status: 'error', error: 'Boom' }), 'Boom');
  assert.equal(summarize({ status: 'done', result: { faces: [] } }), 'No faces found');
  assert.equal(summarize({ status: 'done', result: { faces: [{ matches: [] }] } }), '1 face · no match');
  assert.equal(summarize({ status: 'done', result: { faces: [f('A', 0.5), f('B', 0.91)] } }), '2 faces · B 91% +1');
  assert.equal(bestMatch({ matches: [{ confidence: 0.2, name: 'x' }, { confidence: 0.7, name: 'y' }] }).name, 'y');
});

test('face geometry helpers', () => {
  assert.equal(faceBoxStyle({ x: 50, y: 25, width: 100, height: 50 }, 200, 100), 'left:25%;top:25%;width:50%;height:50%');
  assert.equal(faceBoxStyle(null, 200, 100), 'display:none');
  const css = faceCropStyle({ x: 100, y: 100, width: 100, height: 100 }, 400, 300, 64, 0);
  assert.match(css, /width:64px;height:64px/);
  assert.match(css, /background-size:256px 192px/);   // 400x300 scaled by 64/100
  assert.match(css, /background-position:-64px -64px/);
  assert.equal(faceCropStyle(null, 1, 1), '');
});

test('fitWithin only shrinks', () => {
  assert.deepEqual(fitWithin(800, 600, 1800), { width: 800, height: 600, scale: 1 });
  const r = fitWithin(4000, 3000, 2000);
  assert.equal(r.width, 2000); assert.equal(r.height, 1500);
});

test('formatBytes', () => { assert.equal(formatBytes(0), '0 KB'); assert.equal(formatBytes(1500), '1 KB'); assert.equal(formatBytes(3 * 1024 * 1024), '3.0 MB'); });

test('memory store: save, list newest first, image, remove, clear', async () => {
  const s = createMemoryStore();
  const blob = { size: 3 };
  await s.save({ id: 'a', createdAt: 1, status: 'done' }, blob);
  await s.save({ id: 'b', createdAt: 2, status: 'done' });
  assert.deepEqual((await s.list()).map((e) => e.id), ['b', 'a']);
  assert.equal(await s.image('a'), blob);
  assert.equal(await s.image('b'), null);
  await s.save({ id: 'a', createdAt: 1, status: 'error' });       // update keeps the stored image
  assert.equal(await s.image('a'), blob);
  await s.remove('a');
  assert.equal(await s.image('a'), null);
  assert.equal((await s.list()).length, 1);
  await s.clear();
  assert.equal((await s.list()).length, 0);
});

test('openHistory falls back to memory when IndexedDB is missing or broken', async () => {
  assert.equal((await openHistory(null)).persistent, false);
  const broken = { open() { const r = {}; setTimeout(() => r.onerror && r.onerror(), 0); Object.defineProperty(r, 'error', { value: new Error('denied') }); return r; } };
  assert.equal((await openHistory(broken)).persistent, false);
});

test('job groups cover each type once and "update all" starts with the database', () => {
  const all = JOB_GROUPS.flatMap((g) => g.types);
  assert.equal(new Set(all).size, all.length);
  assert.equal(all.length, 13);
  const order = typesForGroups(ALL_ORDER);
  assert.equal(order.length, 13);
  assert.equal(order[0], 'database_update');
  assert.ok(order.indexOf('fingerprint_generation') < order.indexOf('scene_face_match'));
});

test('planRun skips active and unknown types', () => {
  const plan = planRun(['a', 'b', 'c'], new Set(['a', 'b']), new Set(['b']));
  assert.deepEqual(plan, { toRun: ['a'], busy: ['b'], unknown: ['c'] });
  assert.deepEqual(planRun(['a'], new Set(), new Set()).toRun, ['a']); // types not loaded yet: try anyway
});

test('queueTypes submits in order, full-scan cursor where needed, tolerates 409', async () => {
  const sent = [];
  const submit = async (body) => { sent.push(body); if (body.type === 'dup') { const e = new Error('already'); e.status = 409; throw e; } if (body.type === 'bad') throw new Error('nope'); };
  const res = await queueTypes(['one', 'scene_face_match', 'dup', 'bad'], submit);
  assert.deepEqual(sent.map((b) => b.type), ['one', 'scene_face_match', 'dup', 'bad']);
  assert.equal(sent[0].cursor, undefined);
  assert.equal(sent[1].cursor, '__full__');
  assert.ok(FULL_SCAN_TYPES.has('scene_face_match'));
  assert.deepEqual(res.queued, ['one', 'scene_face_match']);
  assert.deepEqual(res.already, ['dup']);
  assert.equal(res.failed.length, 1);
});

test('activeTypes merges running and queued', () => {
  const s = activeTypes({ running_jobs: [{ type: 'a' }] }, { jobs: [{ type: 'b' }] });
  assert.deepEqual([...s].sort(), ['a', 'b']);
  assert.equal(activeTypes(undefined, undefined).size, 0);
});
