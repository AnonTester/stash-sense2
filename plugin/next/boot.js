// Classic (non-module) loader for the Next UI. Loaded by Stash as a normal plugin script, after
// stash-sense-core.js. It owns exactly three things:
//   1. the per-browser toggle between the classic dashboard and the Next UI (localStorage),
//   2. a small "Try the new UI" pill on the classic dashboard,
//   3. lazily importing the ES-module app and mounting it on the plugin page when the toggle is on.
// Nothing here runs unless the user is on /plugins/<id>; the classic files are untouched apart from one
// early return in injectPluginPage() when isNextUiActive() is true.
(function () {
  'use strict';
  const SS = window.StashSense;
  if (!SS) return;

  const KEY = 'ss2.ui';
  const base = `/plugin/${SS.PLUGIN_ID}/assets/next/`;
  let mounted = null;

  // ?ui=classic (used by "Apply in classic layout" deep links) keeps THIS page load classic without changing the
  // saved preference; it is read once so in-app navigation inside the classic UI stays classic until a reload.
  const forceClassic = new URLSearchParams(location.search).get('ui') === 'classic';
  function isActive() {
    if (forceClassic) return false;
    try { return localStorage.getItem(KEY) === 'next' || new URLSearchParams(location.search).get('ui') === 'next'; } catch { return false; }
  }
  function setUi(value) {
    try { localStorage.setItem(KEY, value); } catch { /* storage blocked: the toggle then lasts for this page load only */ }
    const url = new URL(location.href); url.searchParams.delete('ui');
    location.href = url.toString(); // full reload: the classic and next UIs each mount cleanly from scratch
  }

  // Exposed for the classic code's guard.
  SS.isNextUiActive = isActive;

  function onPluginPage() { return SS.getRoute().type === 'plugin'; }

  // Stash serves these files without cache headers, so browsers may keep a stale copy of an individual module. modules.json
  // carries a content hash per file; an import map makes every module (and stylesheet) load as <path>?v=<hash>.
  let hashes = {};
  async function loadHashes() {
    try {
      const r = await fetch(base + 'modules.json', { cache: 'no-store' });
      if (r.ok) hashes = await r.json();
    } catch { /* unstamped: fall back to whatever the browser cached */ }
    const imports = {};
    for (const [path, h] of Object.entries(hashes)) imports[base + path] = `${base}${path}?v=${h}`;
    if (Object.keys(imports).length && !document.querySelector('script[data-ss2-importmap]')) {
      const tag = document.createElement('script');
      tag.type = 'importmap'; tag.dataset.ss2Importmap = '1'; tag.textContent = JSON.stringify({ imports });
      document.head.appendChild(tag);
    }
  }

  function addStylesheet(name) {
    if (document.querySelector(`link[data-ss2="${name}"]`)) return;
    const link = document.createElement('link');
    link.rel = 'stylesheet'; link.href = base + name + (hashes[name] ? `?v=${hashes[name]}` : ''); link.dataset.ss2 = name;
    document.head.appendChild(link);
  }

  // A failure is shown, not hidden: silently flipping the saved preference back to classic made the problem invisible.
  function showLoadError(err) {
    const box = document.createElement('div');
    box.id = 'ss2-load-error';
    box.style.cssText = 'position:fixed;inset:0;z-index:2000;display:flex;align-items:center;justify-content:center;padding:20px;background:#0d1117;color:#e6edf3;font:15px/1.5 system-ui,sans-serif';
    const card = document.createElement('div');
    card.style.cssText = 'max-width:520px;width:100%;background:#161b22;border:1px solid #30363d;border-radius:14px;padding:22px';
    const h = document.createElement('h2'); h.textContent = 'The new UI could not load'; h.style.cssText = 'margin:0 0 8px;font-size:1.2rem';
    const p = document.createElement('pre'); p.textContent = String(err && (err.stack || err.message) || err).slice(0, 600); p.style.cssText = 'white-space:pre-wrap;overflow-wrap:anywhere;font-size:12px;color:#8b949e;margin:0 0 16px';
    const row = document.createElement('div'); row.style.cssText = 'display:flex;gap:10px;flex-wrap:wrap';
    const mk = (label, primary, fn) => { const b = document.createElement('button'); b.type = 'button'; b.textContent = label; b.style.cssText = `padding:10px 16px;border-radius:10px;border:1px solid #30363d;cursor:pointer;font-weight:600;background:${primary ? '#6d7dff' : 'transparent'};color:${primary ? '#fff' : '#e6edf3'}`; b.addEventListener('click', fn); return b; };
    row.append(mk('Retry', true, () => location.reload()), mk('Use the classic layout', false, () => setUi('classic')));
    card.append(h, p, row); box.append(card); document.body.appendChild(box);
  }

  function showPill() {
    if (document.getElementById('ss2-try-next')) return;
    const b = document.createElement('button');
    b.id = 'ss2-try-next'; b.type = 'button'; b.textContent = '✨ Try the new UI';
    b.style.cssText = 'position:fixed;right:16px;bottom:16px;z-index:1900;padding:10px 16px;border-radius:999px;border:0;cursor:pointer;font-weight:600;background:#6d7dff;color:#fff;box-shadow:0 4px 16px rgba(0,0,0,.4)';
    b.addEventListener('click', () => setUi('next'));
    document.body.appendChild(b);
  }
  function hidePill() { const b = document.getElementById('ss2-try-next'); if (b) b.remove(); }

  async function mountNext() {
    if (mounted) return;
    mounted = 'loading';
    try {
      await loadHashes();
      addStylesheet('ui/tokens.css'); addStylesheet('ui/app.css');
      const app = await import(base + 'app.js');
      if (!onPluginPage()) { mounted = null; return; }
      const host = document.createElement('div');
      host.id = 'ss2-next-root';
      document.body.appendChild(host);
      const settings = await SS.getSettings();
      const mock = new URLSearchParams(location.search).get('mock') === '1' ? (await import(base + 'mock.js')).createMock() : null;
      const branding = await Promise.resolve(window.__ss2Branding || 'Stash');
      app.mount(host, {
        runOp: SS.runPluginOperation,
        sidecarUrl: settings.sidecarUrl,
        mock,
        branding,
        pluginVersion: SS.PLUGIN_VERSION,
        minSidecarVersion: SS.MIN_SIDECAR_VERSION,
        compareVersions: SS.compareVersions,
        logoUrl: SS.LOGO_SVG_URL,
        stashGraphql: async (query, variables) => {
          const r = await fetch('/graphql', { method: 'POST', headers: { 'Content-Type': 'application/json' }, credentials: 'same-origin', body: JSON.stringify({ query, variables }) });
          const j = await r.json();
          if (j.errors && j.errors.length) throw new Error(j.errors[0].message);
          return j.data;
        },
        switchToClassic: () => setUi('classic'),
      });
      mounted = { app, host };
    } catch (err) {
      console.error('[Stash Sense 2] Next UI failed to load:', err);
      mounted = null;
      // A browser never retries a module that failed once in this page, so one automatic reload is the only real retry
      // (it also renews an expired session of a reverse proxy, which answers module requests with a redirect).
      try {
        const last = Number(sessionStorage.getItem('ss2.autoretry') || 0);
        if (Date.now() - last > 60000) { sessionStorage.setItem('ss2.autoretry', String(Date.now())); location.reload(); return; }
      } catch (e) { /* storage unavailable: show the panel */ }
      showLoadError(err);
    }
  }

  function unmountNext() {
    const e = document.getElementById('ss2-load-error'); if (e) e.remove();
    if (mounted && mounted !== 'loading') { mounted.app.unmount(); mounted.host.remove(); }
    mounted = null;
  }

  function sync() {
    if (!onPluginPage()) { unmountNext(); hidePill(); return; }
    if (isActive()) { hidePill(); mountNext(); } else { unmountNext(); showPill(); }
  }

  SS.onNavigate(() => setTimeout(sync, 0));
  SS.onLeavePlugin(() => { unmountNext(); hidePill(); });
  setTimeout(sync, 350); // after core/recommendations have initialised (classic mounts at 300ms)
})();
