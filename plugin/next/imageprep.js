// Browser-side image handling for Identify: normalise a photo (orientation, size), make a thumbnail, and encode it
// for the sidecar. Large phone photos are scaled down first; face detection does not need 12 megapixels, and the
// request and the stored copy stay small.

export const MAX_SIDE = 1800;
export const THUMB_SIDE = 160;

export function fitWithin(width, height, max) {
  const longest = Math.max(width, height);
  if (longest <= max) return { width, height, scale: 1 };
  const scale = max / longest;
  return { width: Math.max(1, Math.round(width * scale)), height: Math.max(1, Math.round(height * scale)), scale };
}

async function decode(blob) {
  if (typeof createImageBitmap === 'function') {
    try { return await createImageBitmap(blob, { imageOrientation: 'from-image' }); } catch { /* fall back */ }
  }
  const url = URL.createObjectURL(blob);
  try {
    const img = new Image();
    img.decoding = 'async';
    await new Promise((resolve, reject) => { img.onload = resolve; img.onerror = () => reject(new Error('This file is not an image the browser can read')); img.src = url; });
    return img;
  } finally { URL.revokeObjectURL(url); }
}

const toBlob = (canvas, type, quality) => new Promise((resolve, reject) => canvas.toBlob((b) => (b ? resolve(b) : reject(new Error('Could not encode the image'))), type, quality));

function draw(source, w, h) {
  const canvas = document.createElement('canvas');
  canvas.width = w; canvas.height = h;
  const ctx = canvas.getContext('2d');
  ctx.fillStyle = '#fff'; ctx.fillRect(0, 0, w, h); // transparent PNGs become white, not black
  ctx.drawImage(source, 0, 0, w, h);
  return canvas;
}

export async function prepareImage(blob, { maxSide = MAX_SIDE, thumbSide = THUMB_SIDE } = {}) {
  if (!blob || (blob.type && !blob.type.startsWith('image/'))) throw new Error('That is not an image file');
  const src = await decode(blob);
  const sw = src.width || src.naturalWidth; const sh = src.height || src.naturalHeight;
  if (!sw || !sh) throw new Error('The image has no size');
  const full = fitWithin(sw, sh, maxSide);
  const image = await toBlob(draw(src, full.width, full.height), 'image/jpeg', 0.88);
  const t = fitWithin(sw, sh, thumbSide);
  const thumb = draw(src, t.width, t.height).toDataURL('image/jpeg', 0.7);
  if (src.close) src.close();
  return { blob: image, width: full.width, height: full.height, thumb, bytes: image.size };
}

export function blobToBase64(blob) {
  return new Promise((resolve, reject) => {
    const r = new FileReader();
    r.onload = () => { const s = String(r.result); resolve(s.slice(s.indexOf(',') + 1)); };
    r.onerror = () => reject(new Error('Could not read the image'));
    r.readAsDataURL(blob);
  });
}

// Download an image from a link in the browser. Works only when the other site allows it (CORS); returns null
// otherwise, and the sidecar is asked to fetch the link instead.
export async function fetchImageBlob(url, timeoutMs = 15000) {
  try {
    const ctl = typeof AbortController === 'function' ? new AbortController() : null;
    const timer = ctl ? setTimeout(() => ctl.abort(), timeoutMs) : null;
    const res = await fetch(url, { mode: 'cors', credentials: 'same-origin', signal: ctl ? ctl.signal : undefined });
    if (timer) clearTimeout(timer);
    if (!res.ok) return null;
    const blob = await res.blob();
    return blob.type.startsWith('image/') ? blob : null;
  } catch { return null; }
}
