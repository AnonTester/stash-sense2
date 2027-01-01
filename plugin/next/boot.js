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

  function addStylesheet(name) {
    if (document.querySelector(`link[data-ss2="${name}"]`)) return;
    const link = document.createElement('link');
    link.rel = 'stylesheet'; link.href = base + name; link.dataset.ss2 = name;
    document.head.appendChild(link);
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
      console.error('[Stash Sense 2] Next UI failed to load, falling back to the classic layout:', err);
      mounted = null;
      try { localStorage.setItem(KEY, 'classic'); } catch { /* ignore */ }
      location.reload();
    }
  }

  function unmountNext() {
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
