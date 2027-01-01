// Sprite scrubbing for scene covers (Stash's own "move over the bottom of a scene card to seek" behaviour).
// Stash keeps one sprite sheet per scene plus a WebVTT file that maps time ranges to frames in that sheet:
//   00:00:00.000 --> 00:01:06.638
//   <sheet>.jpg#xywh=0,0,160,90
// Both URLs come from the scene's `paths.sprite` / `paths.vtt` in Stash's API; they are keyed by file hash, so they
// cannot be derived from the scene id. Everything here is loaded only when someone actually hovers a cover.
import { relativeUrl, isStashAsset } from './util.js';

function seconds(stamp) {
  const m = String(stamp).trim().match(/^(?:(\d+):)?(\d+):(\d+(?:\.\d+)?)$/);
  return m ? (Number(m[1] || 0) * 3600 + Number(m[2]) * 60 + Number(m[3])) : NaN;
}

// -> [{ start, end, x, y, w, h }] sorted by start; cues that do not carry a frame box are skipped.
export function parseVtt(text) {
  const cues = [];
  const lines = String(text || '').split(/\r?\n/);
  for (let i = 0; i < lines.length; i++) {
    const t = lines[i].match(/^\s*([\d:.]+)\s*-->\s*([\d:.]+)/);
    if (!t) continue;
    const start = seconds(t[1]); const end = seconds(t[2]);
    const box = (lines[i + 1] || '').match(/#xywh=(\d+),(\d+),(\d+),(\d+)/);
    if (box && Number.isFinite(start) && Number.isFinite(end)) cues.push({ start, end, x: +box[1], y: +box[2], w: +box[3], h: +box[4] });
  }
  return cues.sort((a, b) => a.start - b.start);
}

export const scrubDuration = (cues) => (cues.length ? cues[cues.length - 1].end : 0);

// Size of the whole sheet, from the furthest frame edges.
export function sheetSize(cues) {
  let w = 0; let h = 0;
  for (const c of cues) { w = Math.max(w, c.x + c.w); h = Math.max(h, c.y + c.h); }
  return { w, h };
}

// The frame for a position along the strip (0..1).
export function frameAt(cues, fraction) {
  if (!cues.length) return null;
  const f = Math.min(1, Math.max(0, Number.isFinite(fraction) ? fraction : 0));
  const t = f * scrubDuration(cues);
  let lo = 0; let hi = cues.length - 1;
  while (lo < hi) { const mid = (lo + hi + 1) >> 1; if (cues[mid].start <= t) lo = mid; else hi = mid - 1; }
  return { cue: cues[lo], time: t };
}

// CSS for showing `cue` inside a box of boxW x boxH: the frame is fitted (never cropped) and centred.
export function frameStyle(cue, sheet, boxW, boxH) {
  if (!cue || !sheet.w || !boxW || !boxH) return '';
  const k = Math.min(boxW / cue.w, boxH / cue.h);
  const r = (n) => Math.round(n * 100) / 100;
  return `width:${r(cue.w * k)}px;height:${r(cue.h * k)}px;background-size:${r(sheet.w * k)}px ${r(sheet.h * k)}px;background-position:${r(-cue.x * k)}px ${r(-cue.y * k)}px`;
}

export function clock(seconds_) {
  const s = Math.max(0, Math.floor(seconds_));
  const h = Math.floor(s / 3600); const m = Math.floor((s % 3600) / 60); const sec = s % 60;
  const two = (n) => String(n).padStart(2, '0');
  return h ? `${h}:${two(m)}:${two(sec)}` : `${m}:${two(sec)}`;
}

// ---------- loading (lazy, cached per scene) ----------

let graphql = null;
const loaders = new Map();
export function configureScrub(stashGraphql) { graphql = stashGraphql || null; loaders.clear(); }

const QUERY = 'query($id:ID!){findScene(id:$id){paths{sprite vtt}}}';

async function load(sceneId, fetchText) {
  if (!graphql) return null;
  const data = await graphql(QUERY, { id: String(sceneId) });
  const paths = data && data.findScene && data.findScene.paths;
  if (!paths || !paths.sprite || !paths.vtt) return null;
  const local = (u) => (isStashAsset(u) ? relativeUrl(u) : u);
  const vtt = local(paths.vtt);
  const text = await fetchText(vtt);
  const cues = parseVtt(text);
  if (!cues.length) return null;
  return { sprite: local(paths.sprite), cues, sheet: sheetSize(cues), duration: scrubDuration(cues) };
}

const defaultFetch = async (url) => { const r = await fetch(url, { credentials: 'same-origin' }); if (!r.ok) throw new Error(`HTTP ${r.status}`); return r.text(); };

// A function that resolves to { sprite, cues, sheet, duration } or null (no sprite for this scene). Safe to call often.
export function scrubFor(sceneId, fetchText = defaultFetch) {
  if (sceneId == null || sceneId === '') return null;
  const key = String(sceneId);
  if (!loaders.has(key)) {
    let p = null;
    loaders.set(key, () => { if (!p) p = load(key, fetchText).catch(() => null); return p; });
  }
  return loaders.get(key);
}
