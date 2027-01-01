// Sidecar transport for the Next UI.
//
// Every call is `api(method, path, body)`. Under the hood (in order of preference):
//   1. mock    -- ?mock=1 development mode, an in-memory fake sidecar (mock.js); nothing leaves the browser.
//   2. direct  -- a plain fetch() to the sidecar when the browser can reach it (probed once). Fast path on a LAN.
//   3. proxy   -- Stash's runPluginOperation -> stash_sense_backend.py -> sidecar. Works from anywhere Stash works
//                 (remote access, mixed content, CSP), but every call is a full Stash round trip, so calls made in
//                 the same tick are batched into one.
// GETs are cached (stale-while-revalidate friendly) and de-duplicated while in flight; any write invalidates the
// cache entries whose path prefix it names.

export class ApiError extends Error {
  constructor(status, detail, path) {
    super(typeof detail === 'string' ? detail : `Request failed (${status})`);
    this.name = 'ApiError';
    this.status = status;
    this.detail = detail;
    this.path = path;
  }
}

const state = {
  runOp: null,          // (mode, args) => Promise<output>, StashSense.runPluginOperation
  sidecarUrl: '',
  mock: null,           // (method, path, body) => Promise<data>
  direct: null,         // null = not probed yet, true/false after the probe
  probe: null,
  batchMs: 6,
};

export function configure(opts = {}) {
  const { runOp, sidecarUrl, mock, directProbe } = opts;
  if (runOp) state.runOp = runOp;
  if (sidecarUrl != null) state.sidecarUrl = String(sidecarUrl).replace(/\/+$/, '');
  if ('mock' in opts) state.mock = mock || null;
  if (directProbe === false) state.direct = false;
}

export function resetForTests() {
  state.runOp = null; state.sidecarUrl = ''; state.mock = null; state.direct = null; state.probe = null;
  cache.clear(); inflight.clear(); pending.length = 0;
}

// ---------- direct-path probe ----------

async function probeDirect() {
  if (state.direct !== null) return state.direct;
  if (!state.probe) {
    state.probe = (async () => {
      if (!state.sidecarUrl || typeof fetch !== 'function') return false;
      // An https Stash page cannot call an http sidecar (mixed content); don't even try.
      if (typeof location !== 'undefined' && location.protocol === 'https:' && state.sidecarUrl.startsWith('http:')) return false;
      try {
        const ctl = typeof AbortController === 'function' ? new AbortController() : null;
        const timer = ctl ? setTimeout(() => ctl.abort(), 1500) : null;
        const res = await fetch(`${state.sidecarUrl}/health`, { signal: ctl?.signal });
        if (timer) clearTimeout(timer);
        return res.ok;
      } catch {
        return false;
      }
    })().then((ok) => { state.direct = ok; return ok; });
  }
  return state.probe;
}

// ---------- transports ----------

async function viaDirect(method, path, body) {
  const res = await fetch(`${state.sidecarUrl}${path}`, {
    method,
    headers: body !== undefined ? { 'Content-Type': 'application/json' } : undefined,
    body: body !== undefined ? JSON.stringify(body) : undefined,
  });
  let data = null;
  try { data = await res.json(); } catch { /* empty or non-JSON body */ }
  return { status: res.status, data };
}

const pending = []; // proxy calls waiting for the batch window: { method, path, body, resolve, reject }
let flushTimer = null;

function viaProxy(method, path, body) {
  return new Promise((resolve, reject) => {
    pending.push({ method, path, body, resolve, reject });
    if (!flushTimer) flushTimer = setTimeout(flush, state.batchMs);
  });
}

async function flush() {
  flushTimer = null;
  const batch = pending.splice(0, pending.length);
  if (!batch.length) return;
  if (!state.runOp) {
    batch.forEach((b) => b.reject(new ApiError(0, 'Stash Sense core is not loaded', b.path)));
    return;
  }
  try {
    let results;
    if (batch.length === 1) {
      const { method, path, body } = batch[0];
      results = [await state.runOp('api', { sidecar_url: state.sidecarUrl, method, path, body })];
    } else {
      const out = await state.runOp('api_batch', {
        sidecar_url: state.sidecarUrl,
        requests: batch.map(({ method, path, body }) => ({ method, path, body })),
      });
      results = out && out.results;
      if (!Array.isArray(results)) throw new ApiError(0, (out && out.error) || 'Malformed batch response');
    }
    batch.forEach((b, i) => b.resolve(results[i] || { status: 0, data: { detail: 'No response' } }));
  } catch (err) {
    batch.forEach((b) => b.reject(err));
  }
}

async function transport(method, path, body) {
  if (state.mock) {
    try {
      return { status: 200, data: await state.mock(method, path, body) };
    } catch (err) {
      if (err instanceof ApiError) return { status: err.status, data: { detail: err.detail } };
      throw err;
    }
  }
  if (await probeDirect()) {
    try {
      return await viaDirect(method, path, body);
    } catch (err) {
      // Network-level failure: the sidecar stopped being directly reachable. Fall back to the proxy,
      // but only replay requests that are safe to send twice.
      state.direct = false;
      if (method !== 'GET') throw new ApiError(0, 'Could not reach the sidecar', path);
    }
  }
  return viaProxy(method, path, body);
}

// ---------- public API ----------

const cache = new Map();   // path -> { at, data }
const inflight = new Map(); // path -> Promise

export function invalidate(prefix = '') {
  for (const key of [...cache.keys()]) if (key.startsWith(prefix)) cache.delete(key);
}

export async function api(method, path, body) {
  const { status, data } = await transport(method, path, body);
  if (status >= 200 && status < 300) {
    if (method !== 'GET') invalidateAfterWrite(path);
    return data;
  }
  const detail = data && (data.detail ?? data.error ?? data.message);
  throw new ApiError(status, typeof detail === 'string' ? detail : detail ? JSON.stringify(detail) : null, path);
}

// A write to /recommendations/... changes list and count results; a write to /queue changes job lists, etc.
function invalidateAfterWrite(path) {
  const top = '/' + String(path).split('?')[0].split('/').filter(Boolean)[0];
  invalidate(top);
  if (top === '/recommendations') invalidate('/recommendations');
}

// Cached GET. ttl in ms; `force` bypasses the cache (and refreshes it).
export function get(path, { ttl = 15000, force = false } = {}) {
  const hit = cache.get(path);
  if (!force && hit && Date.now() - hit.at < ttl) return Promise.resolve(hit.data);
  if (inflight.has(path)) return inflight.get(path);
  const p = api('GET', path)
    .then((data) => { cache.set(path, { at: Date.now(), data }); return data; })
    .finally(() => inflight.delete(path));
  inflight.set(path, p);
  return p;
}

// Last cached value for a path, without triggering a request (for instant renders while revalidating).
export function peek(path) {
  return cache.get(path)?.data;
}

export const post = (path, body) => api('POST', path, body === undefined ? {} : body);
export const put = (path, body) => api('PUT', path, body);
export const del = (path) => api('DELETE', path);

export function qs(params) {
  const p = new URLSearchParams();
  for (const [k, v] of Object.entries(params || {})) {
    if (v === null || v === undefined || v === '') continue;
    p.set(k, String(v));
  }
  const s = p.toString();
  return s ? `?${s}` : '';
}
