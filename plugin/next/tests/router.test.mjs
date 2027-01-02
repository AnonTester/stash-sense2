import test from 'node:test';
import assert from 'node:assert/strict';
import { parseRoute, buildSearch, defaultRoute } from '../router.js';

test('defaults to home', () => {
  assert.equal(parseRoute('').tab, 'home');
});

test('classic deep links map to review', () => {
  const r = parseRoute('?type=scene_face_match&rec=42');
  assert.equal(r.tab, 'review');
  assert.equal(r.type, 'scene_face_match');
  assert.equal(r.rec, 42);
});

test('legacy tab names', () => {
  assert.equal(parseRoute('?tab=operations').tab, 'activity');
  assert.equal(parseRoute('?tab=recommendations&type=duplicate_scenes').tab, 'review');
  assert.equal(parseRoute('?tab=settings').tab, 'settings');
});

test('review params are dropped on other tabs', () => {
  const r = parseRoute('?tab=activity&type=x_y&rec=3&q=abc');
  assert.equal(r.type, null);
  assert.equal(r.rec, null);
  assert.equal(r.q, '');
});

test('round trip keeps only non-defaults and unrelated params', () => {
  const route = { ...defaultRoute(), tab: 'review', type: 'scene_face_match', status: 'dismissed', q: 'jane', sort: 'newest' };
  const search = buildSearch(route, '?mock=1');
  assert.match(search, /mock=1/);
  const back = parseRoute(search);
  assert.equal(back.tab, 'review');
  assert.equal(back.type, 'scene_face_match');
  assert.equal(back.status, 'dismissed');
  assert.equal(back.q, 'jane');
  assert.equal(back.sort, 'newest');
  assert.equal(buildSearch(defaultRoute(), ''), '');
  assert.equal(buildSearch({ ...defaultRoute(), tab: 'review' }, ''), '?tab=review');
});

test('rejects junk', () => {
  const r = parseRoute('?tab=review&type=../../etc&status=bogus&rec=-5&sort=zzz');
  assert.equal(r.type, null);
  assert.equal(r.status, 'pending');
  assert.equal(r.rec, null);
  assert.equal(r.sort, 'confidence');
});

test('activity keeps its section (fingerprint jobs filter) and other tabs drop it', () => {
  const r = parseRoute('?tab=activity&section=fingerprints');
  assert.equal(r.section, 'fingerprints');
  assert.equal(buildSearch(r), '?tab=activity&section=fingerprints');
  assert.equal(parseRoute('?tab=review&section=fingerprints').section, null);
});
