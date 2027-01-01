import test, { beforeEach } from 'node:test';
import assert from 'node:assert/strict';
import { api, get, configure, invalidate, resetForTests, ApiError, qs } from '../api.js';

beforeEach(() => resetForTests());

function fakeRunOp(log, handler) {
  return async (mode, args) => {
    log.push({ mode, args });
    if (mode === 'api') return handler(args);
    return { results: args.requests.map((r) => handler(r)) };
  };
}

test('single call uses api mode', async () => {
  const log = [];
  configure({ runOp: fakeRunOp(log, () => ({ status: 200, data: { ok: 1 } })), sidecarUrl: 'http://x:5000', directProbe: false });
  assert.deepEqual(await api('GET', '/health'), { ok: 1 });
  assert.equal(log.length, 1);
  assert.equal(log[0].mode, 'api');
});

test('calls in the same tick are batched into one round trip', async () => {
  const log = [];
  configure({ runOp: fakeRunOp(log, (r) => ({ status: 200, data: { path: r.path } })), sidecarUrl: 'http://x:5000', directProbe: false });
  const [a, b, c] = await Promise.all([api('GET', '/a'), api('GET', '/b'), api('POST', '/c', { z: 1 })]);
  assert.equal(log.length, 1);
  assert.equal(log[0].mode, 'api_batch');
  assert.deepEqual([a.path, b.path, c.path], ['/a', '/b', '/c']);
});

test('non-2xx becomes ApiError with the sidecar detail', async () => {
  configure({ runOp: fakeRunOp([], () => ({ status: 409, data: { detail: 'already exists' } })), sidecarUrl: 'http://x', directProbe: false });
  await assert.rejects(api('POST', '/stash/create-performer', {}), (e) => e instanceof ApiError && e.status === 409 && e.message === 'already exists');
});

test('get() caches, dedupes in flight, and a write invalidates its prefix', async () => {
  const log = [];
  configure({ runOp: fakeRunOp(log, () => ({ status: 200, data: { n: log.length } })), sidecarUrl: 'http://x', directProbe: false });
  const [p1, p2] = await Promise.all([get('/recommendations/counts'), get('/recommendations/counts')]);
  assert.equal(p1, p2);
  assert.equal(log.length, 1);
  await get('/recommendations/counts');
  assert.equal(log.length, 1, 'served from cache');
  await api('POST', '/recommendations/1/dismiss', {});
  await get('/recommendations/counts');
  assert.equal(log.length, 3, 'write then refetch');
  await get('/queue/status');
  invalidate('/queue');
  await get('/queue/status');
  assert.equal(log.length, 5);
});

test('mock transport short-circuits everything', async () => {
  configure({ mock: async (m, p) => ({ m, p }) });
  assert.deepEqual(await api('GET', '/x'), { m: 'GET', p: '/x' });
});

test('qs skips empty values', () => {
  assert.equal(qs({ a: 1, b: '', c: null, d: 'x y' }), '?a=1&d=x+y');
  assert.equal(qs({}), '');
});
