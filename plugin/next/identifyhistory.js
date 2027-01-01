// Identify history: every photo that was identified, where it came from, and what the result was.
//
// It is kept in this browser (IndexedDB) because the sidecar has nowhere to store it. Entries hold only small
// metadata, a thumbnail and the result; the picture itself is kept separately so listing stays cheap. When the
// browser refuses IndexedDB (some private windows), an in-memory store is used and the page says so.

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
