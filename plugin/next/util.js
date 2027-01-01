// Small DOM-free helpers used across views.

export function relativeUrl(url) {
  if (!url) return url;
  try { return new URL(url).pathname + new URL(url).search; } catch { return url; }
}

// Stash's own media (performer/scene/studio/tag/gallery images). The sidecar stores these with ITS OWN idea of Stash's
// address (often a LAN one), which the browser may not reach, so they must be made relative; stash-box images are external.
export function isStashAsset(url) {
  try {
    const path = new URL(url, 'http://x').pathname;
    // Exact Stash media routes only: other sites also use /performer/<n>/... paths (e.g. CDNs), which must stay external.
    return /^\/(performer|studio|tag|group|movie)\/\d+\/(image|frontimage|backimage)$/.test(path)
      || /^\/scene\/\d+\/(screenshot|preview|webp|stream[^/]*|vtt\/[^/]+|sprite|caption)$/.test(path)
      || /^\/scene\/[0-9a-f]{8,}_(sprite\.jpg|thumbs\.vtt)$/.test(path) // sprite sheet + index, keyed by file hash
      || /^\/image\/\d+\/(thumbnail|preview|image)$/.test(path)
      || /^\/gallery\/\d+\/(cover|preview)$/.test(path);
  } catch { return false; }
}

// Any image URL from a recommendation: Stash media goes relative, external images get their thumbnail variant.
export function displayImage(url) {
  if (!url) return null;
  return isStashAsset(url) ? relativeUrl(url) : thumbnailUrl(url);
}

// External performer photo -> a smaller, source-specific variant (display only; never send this back to the sidecar).
export function thumbnailUrl(url) {
  if (!url) return url;
  try {
    const u = new URL(url);
    const host = u.hostname.replace(/^www\./, '');
    if (host === 'stashdb.org' && u.pathname.startsWith('/images/')) { u.searchParams.set('size', '600'); return u.toString(); }
    if (host === 'media.seekfans.com') return `https://seekfans.com/_next/image?url=${encodeURIComponent(url)}&w=256&q=75`;
    return url;
  } catch { return url; }
}

// Stash-relative links. The sidecar's own STASH_URL can differ from the URL the browser used, so assets
// that point at Stash are reduced to same-origin paths.
export const stashLink = {
  scene: (id) => `/scenes/${id}`,
  performer: (id) => `/performers/${id}`,
  studio: (id) => `/studios/${id}`,
  tag: (id) => `/tags/${id}`,
};

export function endpointLabel(domain) {
  const map = { 'stashdb.org': 'StashDB', 'theporndb.net': 'TPDB', 'javstash.org': 'JAVStash', 'fansdb.cc': 'FansDB' };
  return map[domain] || domain || '';
}

export function clamp(n, lo, hi) { return Math.min(hi, Math.max(lo, n)); }

export function safeGet(key, fallback = null) {
  try { const v = localStorage.getItem(key); return v === null ? fallback : v; } catch { return fallback; }
}
export function safeSet(key, value) {
  try { localStorage.setItem(key, value); } catch { /* private mode or blocked storage: the preference just isn't remembered */ }
}
