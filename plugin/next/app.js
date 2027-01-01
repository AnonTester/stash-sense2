// Next UI entry: mount(root, env) renders the shell (navigation, routing, banners, overlays) into `root`.
import { html, render, useState, useEffect, useCallback, useMemo, useContext } from './vendor/index.js';
import { AppContext, STORAGE_KEYS } from './env.js';
import { parseRoute, buildSearch, sameRoute, defaultRoute } from './router.js';
import { configure, get } from './api.js';
import { useApi } from './ui/hooks.js';
import { Icon } from './ui/icons.js';
import { ModalHost, ToastHost, openModal } from './ui/overlay.js';
import { Button, Badge, IconButton } from './ui/kit.js';
import { loadPrefs, savePref } from './prefs.js';
import { stashTokens } from './ui/stashtheme.js';
import { Home } from './views/home.js';
import { Review } from './views/review.js';
import { Identify } from './views/identify.js';
import { Activity } from './views/activity.js';
import { Library } from './views/library.js';
import { Settings } from './views/settings.js';
import { configureScrub } from './scrub.js';

const NAV = [
  { tab: 'home', label: 'Home', icon: 'home' },
  { tab: 'review', label: 'Review', icon: 'inbox' },
  { tab: 'identify', label: 'Identify', icon: 'identify' },
  { tab: 'activity', label: 'Activity', icon: 'activity' },
  { tab: 'library', label: 'Library', icon: 'library' },
  { tab: 'settings', label: 'Settings', icon: 'settings' },
];
const MOBILE_PRIMARY = ['home', 'review', 'identify', 'activity'];

export function useAppContext() { return useContext(AppContext); }

/**
 * Room for Stash's own navigation bar when the user wants it kept: it is one element (`nav.top-nav`) that Stash puts at
 * the top on wide screens and at the bottom on phones, so it is measured rather than assumed. Returns the space to leave,
 * plus `want` (the setting asks for the bar at this screen size) and `settled` (the bar was found, or given up on after a
 * few seconds), so the rest of the UI can avoid showing something that is about to be hidden.
 */
const wantsBar = (showWide, showNarrow) => (window.matchMedia('(min-width: 820px)').matches ? showWide : showNarrow);
function useStashInsets(showWide, showNarrow) {
  const [insets, setInsets] = useState(() => { const want = !!wantsBar(showWide, showNarrow); return { top: 0, bottom: 0, want, settled: !want }; });
  useEffect(() => {
    const mq = window.matchMedia('(min-width: 820px)'); // the same switch as this app's own rail/bottom bar
    let ro = null; let observed = null; let timers = [];
    const measure = () => {
      const nav = document.querySelector('nav.top-nav, .navbar.fixed-top, .navbar.fixed-bottom');
      if (nav && nav !== observed && window.ResizeObserver) { if (ro) ro.disconnect(); ro = new ResizeObserver(measure); ro.observe(nav); observed = nav; }
      const show = mq.matches ? showWide : showNarrow;
      let next = { top: 0, bottom: 0 };
      if (show && nav) {
        const r = nav.getBoundingClientRect();
        if (r.height > 0) next = r.top > window.innerHeight / 2 ? { top: 0, bottom: Math.max(0, Math.round(window.innerHeight - r.top)) } : { top: Math.max(0, Math.round(r.bottom)), bottom: 0 };
      }
      const want = !!show;
      const found = next.top > 0 || next.bottom > 0;
      setInsets((cur) => {
        const settled = !want || found || gaveUp;
        const n = { ...next, want, settled };
        return cur.top === n.top && cur.bottom === n.bottom && cur.want === n.want && cur.settled === n.settled ? cur : n;
      });
    };
    let gaveUp = false;
    measure();
    // Stash draws its bar after the page has loaded; if it still is not there after a few seconds, stop waiting for it.
    timers = [setTimeout(measure, 500), setTimeout(() => { gaveUp = true; measure(); }, 2500)];
    window.addEventListener('resize', measure);
    if (mq.addEventListener) mq.addEventListener('change', measure);
    return () => { timers.forEach(clearTimeout); window.removeEventListener('resize', measure); if (mq.removeEventListener) mq.removeEventListener('change', measure); if (ro) ro.disconnect(); };
  }, [showWide, showNarrow]);
  return insets;
}

function App({ env }) {
  const [route, setRoute] = useState(() => parseRoute(location.search));
  const [prefs, setPrefsState] = useState(loadPrefs);
  const [seen, setSeen] = useState(0); // bumped when the tab regains focus, so the Stash theme is re-read if it was changed meanwhile

  // Navigation: pushes a history entry (or replaces it) and updates state; Back/Forward re-parse the URL.
  const navigate = useCallback((patch, { replace = false } = {}) => {
    setRoute((current) => {
      const next = { ...(patch.tab && patch.tab !== current.tab ? defaultRoute() : current), ...patch };
      if (sameRoute(next, current)) return current;
      const url = location.pathname + buildSearch(next, location.search) + location.hash;
      if (replace) history.replaceState(history.state, '', url); else history.pushState({ ss2: true }, '', url);
      return next;
    });
  }, []);

  useEffect(() => {
    const onPop = () => setRoute(parseRoute(location.search));
    window.addEventListener('popstate', onPop);
    return () => window.removeEventListener('popstate', onPop);
  }, []);

  useEffect(() => { document.title = `Stash Sense 2 | ${env.branding || 'Stash'}`; }, []);

  const setPref = useCallback((key, value) => { savePref(key, value); setPrefsState((p) => ({ ...p, [key]: value })); }, []);
  useEffect(() => {
    const bump = () => setSeen((n) => n + 1);
    window.addEventListener('focus', bump); document.addEventListener('visibilitychange', bump);
    return () => { window.removeEventListener('focus', bump); document.removeEventListener('visibilitychange', bump); };
  }, []);
  const stash = useMemo(() => (prefs.theme === 'stash' ? stashTokens() : null), [prefs.theme, seen]);
  const insets = useStashInsets(prefs.barDesktop, prefs.barPhone);
  const rootStyle = [
    ...(stash ? Object.entries(stash.vars).map(([k, v]) => `${k}:${v}`) : []),
    stash ? `color-scheme:${stash.scheme}` : '',
    `--ss2-inset-top:${insets.top}px`, `--ss2-inset-bottom:${insets.bottom}px`,
  ].filter(Boolean).join(';');
  const themeAttr = prefs.theme === 'stash' ? (stash ? 'stash' : 'dark') : prefs.theme; // unreadable Stash look falls back to the built-in dark

  // Shared, polled data: sidecar health (banners) and recommendation counts (nav badge, Home, Review).
  const health = useApi('/health', { ttl: 30000, poll: 60000 });
  const counts = useApi('/recommendations/counts', { ttl: 10000, poll: 45000 });

  // Stash's own bar is on screen (for the current screen size): it already has the way back, so "Back to Stash" is redundant.
  const stashBar = insets.want && (!insets.settled || insets.top > 0 || insets.bottom > 0);
  const ctx = useMemo(() => ({ env, route, navigate, health, counts, prefs, setPref, stashBar }), [env, route, navigate, health, counts, prefs, setPref, stashBar]);
  const totalPending = counts.data ? counts.data.total_pending : null;

  const View = { home: Home, review: Review, identify: Identify, activity: Activity, library: Library, settings: Settings }[route.tab] || Home;
  const activeNav = MOBILE_PRIMARY.includes(route.tab) ? route.tab : 'more';

  return html`<${AppContext.Provider} value=${ctx}>
    <div class="ss2-root" data-theme=${themeAttr} style=${rootStyle}>
      <nav class="ss2-rail" aria-label="Main">
        <div class="ss2-brand"><img src=${env.logoUrl} alt="" /><span>Stash Sense 2</span></div>
        ${NAV.map((n) => html`<button class=${`ss2-nav-item ${route.tab === n.tab ? 'is-active' : ''}`} aria-current=${route.tab === n.tab ? 'page' : null}
            onClick=${() => navigate({ tab: n.tab })}>
          <${Icon} name=${n.icon} /><span>${n.label}</span>
          ${n.tab === 'review' && totalPending ? html`<span class="ss2-nav-badge">${totalPending}</span>` : null}
        </button>`)}
        <div class="ss2-rail-foot">
          ${stashBar ? null : html`<a class="ss2-nav-item" href="/"><${Icon} name="arrow-left" /><span>Back to Stash</span></a>`}
          <button class="ss2-nav-item" onClick=${env.switchToClassic}><${Icon} name="undo" /><span>Classic layout</span></button>
          <div class="ss2-rail-meta">Plugin ${env.pluginVersion}${health.data ? ` · sidecar ${health.data.version}` : ''}</div>
        </div>
      </nav>
      <main class="ss2-main" id="ss2-main" tabindex="-1">
        <${Banners} />
        <${View} key=${route.tab} />
      </main>
      <nav class="ss2-bottombar" aria-label="Main">
        ${NAV.filter((n) => MOBILE_PRIMARY.includes(n.tab)).map((n) => html`<button class=${`ss2-nav-item ${activeNav === n.tab ? 'is-active' : ''}`}
            aria-current=${activeNav === n.tab ? 'page' : null} onClick=${() => navigate({ tab: n.tab })}>
          <${Icon} name=${n.icon} /><span>${n.label}</span>
          ${n.tab === 'review' && totalPending ? html`<span class="ss2-nav-badge">${totalPending}</span>` : null}
        </button>`)}
        <button class=${`ss2-nav-item ${activeNav === 'more' ? 'is-active' : ''}`} onClick=${() => openMore(ctx)}><${Icon} name="more" /><span>More</span></button>
      </nav>
      <${ModalHost} />
      <${ToastHost} />
    </div>
  <//>`;
}

function openMore(ctx) {
  const { navigate, env, stashBar } = ctx;
  openModal({
    title: 'More', size: 'sm',
    render: (close) => html`<div class="ss2-stack" style="padding-bottom:16px">
      <${MoreItem} icon="library" label="Library" sub="Database, models, coverage" onClick=${() => { close(); navigate({ tab: 'library' }); }} />
      <${MoreItem} icon="settings" label="Settings" sub="Matching, endpoints, appearance" onClick=${() => { close(); navigate({ tab: 'settings' }); }} />
      ${stashBar ? null : html`<${MoreItem} icon="arrow-left" label="Back to Stash" sub="Leave the dashboard" onClick=${() => { location.href = '/'; }} />`}
      <${MoreItem} icon="undo" label="Use classic layout" sub="Switch back to the original dashboard" onClick=${() => { close(); env.switchToClassic(); }} />
    </div>`,
  });
}

function MoreItem({ icon, label, sub, onClick }) {
  return html`<button class="ss2-nav-item" style="padding:12px 10px" onClick=${onClick}><${Icon} name=${icon} />
    <span class="ss2-grow"><span style="display:block;color:var(--ss2-text)">${label}</span><span class="ss2-muted" style="font-size:.82rem;font-weight:450">${sub}</span></span>
    <${Icon} name="chevron-right" size=${16} /></button>`;
}

// Non-blocking notices. (The classic UI covered the whole page when versions mismatched.)
function Banners() {
  const { health, env } = useAppContext();
  const h = health.data;
  const notes = [];
  if (health.error && !h) notes.push({ tone: 'error', icon: 'alert', text: 'Cannot reach the Stash Sense sidecar. Check that it is running and the API URL in the plugin settings is right.' });
  if (h) {
    const cmp = env.compareVersions;
    if (h.min_plugin_version && cmp(env.pluginVersion, h.min_plugin_version) < 0) notes.push({ tone: 'warn', icon: 'alert', text: `This plugin (${env.pluginVersion}) is older than the sidecar needs (${h.min_plugin_version}). Update it in Stash under Settings > Plugins.` });
    if (h.version && cmp(h.version, env.minSidecarVersion) < 0) notes.push({ tone: 'warn', icon: 'alert', text: `The sidecar (${h.version}) is older than this plugin needs (${env.minSidecarVersion}). Some screens may not work until it is updated.` });
    if (h.face_recognition_loading) notes.push({ tone: 'info', icon: 'info', text: 'Face recognition models are loading. Identification will be available in a moment.' });
  }
  return html`${notes.map((n, i) => html`<div class=${`ss2-banner ss2-banner-${n.tone}`} key=${i} role="status"><${Icon} name=${n.icon} size=${18} /><span class="ss2-grow">${n.text}</span></div>`)}`;
}

let rootEl = null;

export function mount(host, env) {
  unmount();
  rootEl = host;
  configure({ runOp: env.runOp, sidecarUrl: env.sidecarUrl, mock: env.mock || null });
  configureScrub(env.stashGraphql);
  render(html`<${App} env=${env} />`, host);
}

export function unmount() {
  if (rootEl) { render(null, rootEl); rootEl = null; }
}
