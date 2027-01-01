// Identify history: every photo that was identified, where it came from, and what the result was.
//
// Preferred home is the sidecar (identify_history.db), so the history is the same on every device. Older sidecars
// have no such endpoint; then it is kept in this browser (IndexedDB), and when the browser refuses that too
// (some private windows) in memory. Entries hold small metadata, a thumbnail and the result; the picture is kept
// separately so listing stays cheap. Anything found in this browser's own store is moved to the server once.

const DB_NAME = 'ss2-identify';
const DB_VERSION = 1;

// ---------- pure helpers ----------

export function hostOf(url) {
  try { return new URL(url).hostname.replace(/^www\./, ''); } catch { return ''; }
}

export const SOURCE_KINDS = { upload: 'Upload', paste: 'Pasted image', camera: 'Camera', url: 'Link' };

// Accepts a pasted or typed address: absolute http(s) URLs, or a path on this Stash ("/image/12/image").
// Returns the normalised URL or null.
export function parseImageUrl(text, base = 'http://localhost/') {
  const raw = String(text == null ? '' : text).trim().split(/\s+/)[0];
  if (!raw) return null;
  let u;
  try { u = new URL(raw, raw.startsWith('/') ? base : undefined); } catch { return null; }
  return u.protocol === 'http:' || u.protocol === 'https:' ? u.toString() : null;
}

// A readable title for an entry: the file name for uploads, the address for links.
export function sourceTitle(entry) {
  const s = (entry && entry.source) || {};
  if (s.kind === 'url') {
    try { const u = new URL(s.url); const last = decodeURIComponent(u.pathname.split('/').filter(Boolean).pop() || ''); return last ? `${last} · ${hostOf(s.url)}` : hostOf(s.url) || s.url; } catch { return s.url || 'Link'; }
  }
  return s.name || SOURCE_KINDS[s.kind] || 'Image';
}

export function sourceLabel(entry) {
  const k = entry && entry.source && entry.source.kind;
  return SOURCE_KINDS[k] || 'Image';
}

export function bestMatch(face) {
  const m = (face && face.matches) || [];
  return m.length ? m.reduce((a, b) => ((b.confidence || 0) > (a.confidence || 0) ? b : a)) : null;
}

// "2 faces · Alex Rivera 86%" for the history list.
export function summarize(entry) {
  if (!entry) return '';
  if (entry.status === 'queued') return 'Waiting…';
  if (entry.status === 'running') return 'Identifying…';
  if (entry.status === 'error') return entry.error || 'Failed';
  const faces = (entry.result && entry.result.faces) || [];
  if (!faces.length) return 'No faces found';
  const names = faces.map(bestMatch).filter(Boolean).sort((a, b) => b.confidence - a.confidence);
  const head = `${faces.length} face${faces.length === 1 ? '' : 's'}`;
  if (!names.length) return `${head} · no match`;
  const top = names[0];
  return `${head} · ${top.name} ${Math.round(top.confidence * 100)}%${names.length > 1 ? ` +${names.length - 1}` : ''}`;
}

// CSS for a square crop around a detected face, shown with the picture as a background. `box` is in the picture's
// own pixels. The crop is widened so hair and chin are not cut off.
export function faceCropStyle(box, width, height, size = 64, margin = 0.35) {
  if (!box || !width || !height) return '';
  const cx = box.x + box.width / 2; const cy = box.y + box.height / 2;
  const side = Math.max(box.width, box.height) * (1 + margin * 2);
  const k = size / side;
  const round = (n) => Math.round(n * 100) / 100;
  return `width:${size}px;height:${size}px;background-size:${round(width * k)}px ${round(height * k)}px;background-position:${round(-(cx - side / 2) * k)}px ${round(-(cy - side / 2) * k)}px`;
}

// Outline of a detected face over the picture, in percent of the picture's size.
export function faceBoxStyle(box, width, height) {
  if (!box || !width || !height) return 'display:none';
  const p = (n, d) => `${Math.round((n / d) * 10000) / 100}%`;
  return `left:${p(box.x, width)};top:${p(box.y, height)};width:${p(box.width, width)};height:${p(box.height, height)}`;
}

export function formatBytes(n) {
  if (!n) return '0 KB';
  if (n < 1024 * 1024) return `${Math.max(1, Math.round(n / 1024))} KB`;
  return `${(n / 1024 / 1024).toFixed(n < 10 * 1024 * 1024 ? 1 : 0)} MB`;
}

export function newId() {
  return `${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 8)}`;
}

// ---------- stores ----------
// Interface: list() -> entries newest first; image(id) -> Blob|null; save(entry, blob?) ; remove(id) ; clear() ; persistent

export function createMemoryStore() {
  const entries = new Map(); const images = new Map();
  return {
    persistent: false,
    async list() { return [...entries.values()].sort((a, b) => b.createdAt - a.createdAt); },
    async image(id) { return images.get(id) || null; },
    async save(entry, blob) { entries.set(entry.id, { ...entry }); if (blob) images.set(entry.id, blob); },
    async remove(id) { entries.delete(id); images.delete(id); },
    async clear() { entries.clear(); images.clear(); },
  };
}

const req = (r) => new Promise((resolve, reject) => { r.onsuccess = () => resolve(r.result); r.onerror = () => reject(r.error); });
const done = (tx) => new Promise((resolve, reject) => { tx.oncomplete = () => resolve(); tx.onerror = () => reject(tx.error); tx.onabort = () => reject(tx.error); });

export function createIdbStore(idb) {
  const opened = new Promise((resolve, reject) => {
    const open = idb.open(DB_NAME, DB_VERSION);
    open.onupgradeneeded = () => {
      const db = open.result;
      if (!db.objectStoreNames.contains('entries')) db.createObjectStore('entries', { keyPath: 'id' });
      if (!db.objectStoreNames.contains('images')) db.createObjectStore('images', { keyPath: 'id' });
    };
    open.onsuccess = () => resolve(open.result);
    open.onerror = () => reject(open.error);
    open.onblocked = () => reject(new Error('IndexedDB is blocked'));
  });
  return {
    persistent: true,
    ready: opened,
    async list() {
      const db = await opened;
      const all = await req(db.transaction('entries').objectStore('entries').getAll());
      return all.sort((a, b) => b.createdAt - a.createdAt);
    },
    async image(id) {
      const db = await opened;
      const row = await req(db.transaction('images').objectStore('images').get(id));
      return row ? row.blob : null;
    },
    async save(entry, blob) {
      const db = await opened;
      const tx = db.transaction(['entries', 'images'], 'readwrite');
      tx.objectStore('entries').put(entry);
      if (blob) tx.objectStore('images').put({ id: entry.id, blob });
      await done(tx);
    },
    async remove(id) {
      const db = await opened;
      const tx = db.transaction(['entries', 'images'], 'readwrite');
      tx.objectStore('entries').delete(id); tx.objectStore('images').delete(id);
      await done(tx);
    },
    async clear() {
      const db = await opened;
      const tx = db.transaction(['entries', 'images'], 'readwrite');
      tx.objectStore('entries').clear(); tx.objectStore('images').clear();
      await done(tx);
    },
  };
}

// ---------- server store ----------
// `remote` is { get(path), put(path, body), del(path) }, each returning parsed JSON (api.js).

const SERVER_ONLY = ['storedBytes', 'updatedAt'];

export function b64ToBlob(b64, type = 'image/jpeg') {
  const bin = atob(b64); const bytes = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
  return new Blob([bytes], { type });
}

async function blobToB64(blob) {
  const buf = new Uint8Array(await blob.arrayBuffer());
  let bin = ''; for (let i = 0; i < buf.length; i += 0x8000) bin += String.fromCharCode.apply(null, buf.subarray(i, i + 0x8000));
  return btoa(bin);
}

export function createServerStore(remote) {
  const blobs = new Map(); // pictures already fetched, so re-selecting an entry costs nothing
  return {
    persistent: true, remote: true,
    async list() { const r = await remote.get('/identify/history'); return r.entries || []; },
    async image(id) {
      if (blobs.has(id)) return blobs.get(id);
      try {
        const r = await remote.get(`/identify/history/${encodeURIComponent(id)}/image`);
        const blob = b64ToBlob(r.image_base64, r.content_type);
        blobs.set(id, blob); return blob;
      } catch (e) { if (e && e.status === 404) return null; throw e; }
    },
    async save(entry, blob) {
      const clean = { ...entry }; for (const k of SERVER_ONLY) delete clean[k];
      const body = { entry: clean };
      if (blob) { body.image_base64 = await blobToB64(blob); body.image_type = blob.type || 'image/jpeg'; blobs.set(entry.id, blob); }
      await remote.put(`/identify/history/${encodeURIComponent(entry.id)}`, body);
    },
    async remove(id) { blobs.delete(id); await remote.del(`/identify/history/${encodeURIComponent(id)}`); },
    async clear() { blobs.clear(); await remote.del('/identify/history'); },
  };
}

// Newest-first list combining what the server has with what this page is doing.
//  - `active`: ids this page is processing right now (its own copy is newer than the server's)
//  - `synced`: ids known to exist on the server; one of these that the server no longer lists was deleted elsewhere
// Entries this page has not managed to save yet are kept.
export function mergeRemote(local, remote, synced, active) {
  const byId = new Map(remote.map((e) => [e.id, e]));
  const out = [];
  for (const e of local) {
    if (active.has(e.id)) { out.push(e); byId.delete(e.id); }
    else if (!byId.has(e.id) && !synced.has(e.id)) out.push(e);
  }
  for (const e of byId.values()) out.push(e);
  return out.sort((a, b) => b.createdAt - a.createdAt);
}

const BUSY = new Set(['queued', 'running']);
export const STALE_MS = 15 * 60 * 1000;

// Which busy entries can no longer finish: this device's own (its page was closed) or anyone's after STALE_MS.
export function isOrphaned(entry, deviceId, now = Date.now()) {
  if (!BUSY.has(entry.status)) return false;
  if (entry.device && entry.device === deviceId) return true;
  return now - (entry.updatedAt || entry.createdAt || 0) > STALE_MS;
}

// Move everything in a browser-local store to the server, removing each local copy once it is saved there.
export async function migrateLocal(local, server, deviceId) {
  const have = new Set((await server.list()).map((e) => e.id));
  let moved = 0;
  for (const e of await local.list()) {
    try {
      if (!have.has(e.id)) {
        const entry = BUSY.has(e.status) ? { ...e, status: 'error', error: 'Interrupted: the page was closed before this finished.' } : e;
        await server.save({ device: deviceId, ...entry }, (await local.image(e.id)) || undefined);
        moved++;
      }
      await local.remove(e.id);
    } catch { /* leave it in the browser store; tried again next time */ }
  }
  return moved;
}

// Server history when the sidecar supports it, else this browser's, else memory.
// Returns { store, mode: 'server' | 'browser' | 'memory', moved }.
export async function openSyncedHistory({ remote, idb = typeof indexedDB !== 'undefined' ? indexedDB : null, deviceId } = {}) {
  let local = null;
  if (idb) { try { local = createIdbStore(idb); await local.ready; await local.list(); } catch { local = null; } }
  if (remote) {
    const server = createServerStore(remote);
    try {
      await server.list();
      const moved = local ? await migrateLocal(local, server, deviceId) : 0;
      return { store: server, mode: 'server', moved };
    } catch { /* no server history (older sidecar, sidecar down): use what the browser has */ }
  }
  return local ? { store: local, mode: 'browser', moved: 0 } : { store: createMemoryStore(), mode: 'memory', moved: 0 };
}

// The persistent store when the browser allows it, otherwise memory.
export async function openHistory(idb = typeof indexedDB !== 'undefined' ? indexedDB : null) {
  if (idb) {
    try {
      const store = createIdbStore(idb);
      await store.ready;
      await store.list(); // some browsers only fail on first use
      return store;
    } catch { /* fall through */ }
  }
  return createMemoryStore();
}
