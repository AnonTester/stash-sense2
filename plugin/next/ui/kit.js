// Shared presentational components. Purely visual: no data fetching in here.
import { html, useState, useRef, useEffect, render, createContext, useContext } from '../vendor/index.js';
import { Icon } from './icons.js';
import { isStashAsset, relativeUrl } from '../util.js';
import { frameAt, frameStyle, clock } from '../scrub.js';

/** The detail pane provides its footer element here; ActionBar renders into it. */
export const FooterContext = createContext(null);

/** Primary actions of a detail view. Lives in a footer below the scrolling content, so it never covers anything. */
export function ActionBar({ children }) {
  const slot = useContext(FooterContext);
  useEffect(() => { if (slot) render(html`<div class="ss2-actionbar">${children}</div>`, slot); });
  useEffect(() => () => { if (slot) render(null, slot); }, [slot]);
  return slot === null ? html`<div class="ss2-actionbar ss2-actionbar-inline">${children}</div>` : null;
}

export const cx = (...parts) => parts.filter(Boolean).join(' ');

export function Button({ variant = 'secondary', size = 'md', busy = false, icon, children, class: cls, disabled, ...rest }) {
  return html`<button class=${cx('ss2-btn', `ss2-btn-${variant}`, size === 'sm' && 'ss2-btn-sm', busy && 'is-busy', cls)}
      disabled=${disabled || busy} aria-busy=${busy ? 'true' : null} ...${rest}>
    ${busy ? html`<span class="ss2-spinner ss2-spinner-sm" aria-hidden="true"></span>` : icon ? html`<${Icon} name=${icon} size=${size === 'sm' ? 16 : 18} />` : null}
    ${children != null && children !== false ? html`<span class="ss2-btn-label">${children}</span>` : null}
  </button>`;
}

export function IconButton({ icon, label, class: cls, ...rest }) {
  return html`<button class=${cx('ss2-icon-btn', cls)} aria-label=${label} title=${label} ...${rest}><${Icon} name=${icon} /></button>`;
}

export function Badge({ tone = 'neutral', children, class: cls, title }) {
  return html`<span class=${cx('ss2-badge', `ss2-badge-${tone}`, cls)} title=${title}>${children}</span>`;
}

export function Chip({ active, count, children, onClick, class: cls, ...rest }) {
  return html`<button class=${cx('ss2-chip', active && 'is-active', cls)} aria-pressed=${active ? 'true' : 'false'} onClick=${onClick} ...${rest}>
    ${children}${count != null ? html`<span class="ss2-chip-count">${count}</span>` : null}
  </button>`;
}

// Segmented control: options = [{ value, label, count? }]
export function Segmented({ value, options, onChange, label }) {
  return html`<div class="ss2-seg" role="tablist" aria-label=${label}>
    ${options.map((o) => html`<button role="tab" aria-selected=${o.value === value ? 'true' : 'false'}
        class=${cx('ss2-seg-item', o.value === value && 'is-active')} onClick=${() => onChange(o.value)}>
      ${o.label}${o.count != null ? html`<span class="ss2-seg-count">${o.count}</span>` : null}
    </button>`)}
  </div>`;
}

export function Card({ children, class: cls, as = 'div', ...rest }) {
  const Tag = as;
  return html`<${Tag} class=${cx('ss2-card', cls)} ...${rest}>${children}<//>`;
}

export function Section({ title, hint, action, children, class: cls }) {
  return html`<section class=${cx('ss2-section', cls)}>
    ${title || action ? html`<header class="ss2-section-head">
      <div><h2>${title}</h2>${hint ? html`<p class="ss2-muted">${hint}</p>` : null}</div>
      ${action ? html`<div class="ss2-section-action">${action}</div>` : null}
    </header>` : null}
    ${children}
  </section>`;
}

export function Skeleton({ h = 16, w = '100%', r, class: cls }) {
  return html`<span class=${cx('ss2-skel', cls)} style=${{ height: typeof h === 'number' ? `${h}px` : h, width: typeof w === 'number' ? `${w}px` : w, borderRadius: r }}></span>`;
}

export function ListSkeleton({ rows = 6 }) {
  return html`<div class="ss2-list-skel" aria-hidden="true">${Array.from({ length: rows }, (_, i) => html`
    <div class="ss2-skel-row" key=${i}><${Skeleton} h=${44} w=${44} r="10px" /><div class="ss2-skel-lines"><${Skeleton} h=${14} w="60%" /><${Skeleton} h=${12} w="35%" /></div></div>`)}</div>`;
}

export function Spinner({ size = 'md' }) {
  return html`<span class=${cx('ss2-spinner', size === 'sm' && 'ss2-spinner-sm')} role="progressbar" aria-label="Loading"></span>`;
}

export function Empty({ icon = 'check', title, children, action }) {
  return html`<div class="ss2-empty"><div class="ss2-empty-icon"><${Icon} name=${icon} size=${28} /></div>
    <h3>${title}</h3>${children ? html`<p class="ss2-muted">${children}</p>` : null}${action || null}</div>`;
}

export function ErrorState({ error, onRetry, title = 'Something went wrong' }) {
  return html`<div class="ss2-empty ss2-empty-error"><div class="ss2-empty-icon"><${Icon} name="alert" size=${28} /></div>
    <h3>${title}</h3><p class="ss2-muted">${(error && error.message) || String(error || 'Unknown error')}</p>
    ${onRetry ? html`<${Button} icon="refresh" onClick=${onRetry}>Try again<//>` : null}</div>`;
}

export function ProgressBar({ value, max = 100, label, tone = 'accent', indeterminate = false }) {
  const pct = max > 0 ? Math.min(100, Math.max(0, (value / max) * 100)) : 0;
  return html`<div class=${cx('ss2-progress', `ss2-progress-${tone}`, indeterminate && 'is-indeterminate')} role="progressbar"
      aria-valuenow=${indeterminate ? null : Math.round(pct)} aria-valuemin="0" aria-valuemax="100" aria-label=${label}>
    <div class="ss2-progress-bar" style=${indeterminate ? null : { width: `${pct}%` }}></div></div>`;
}

// `label` is shown next to the switch; `ariaLabel` names it for assistive tech when the label is shown elsewhere.
export function Switch({ checked, onChange, label, ariaLabel, description, disabled }) {
  return html`<label class=${cx('ss2-switch', disabled && 'is-disabled')}>
    ${label || description ? html`<span class="ss2-switch-text"><span class="ss2-switch-label">${label}</span>${description ? html`<span class="ss2-muted ss2-switch-desc">${description}</span>` : null}</span>` : null}
    <input type="checkbox" role="switch" aria-label=${ariaLabel || undefined} checked=${!!checked} disabled=${disabled} onChange=${(e) => onChange(e.currentTarget.checked)} />
    <span class="ss2-switch-track" aria-hidden="true"><span class="ss2-switch-thumb"></span></span>
  </label>`;
}

export function Checkbox({ checked, onChange, children, disabled, indeterminate }) {
  const ref = useRef(null);
  useEffect(() => { if (ref.current) ref.current.indeterminate = !!indeterminate; }, [indeterminate]);
  return html`<label class=${cx('ss2-check', disabled && 'is-disabled')}>
    <input type="checkbox" ref=${ref} checked=${!!checked} disabled=${disabled} onChange=${(e) => onChange(e.currentTarget.checked)} />
    <span class="ss2-check-box" aria-hidden="true"><${Icon} name="check" size=${14} /></span>
    ${children != null ? html`<span class="ss2-check-label">${children}</span>` : null}
  </label>`;
}

export function Field({ label, hint, children }) {
  return html`<label class="ss2-field"><span class="ss2-field-label">${label}</span>${children}${hint ? html`<span class="ss2-muted ss2-field-hint">${hint}</span>` : null}</label>`;
}

// Image with a graceful fallback glyph instead of a broken-image icon.
// Only one preview plays at a time.
let playingPreview = null; // { token, stop } of the preview that is playing

export function Thumb({ src: rawSrc, alt = '', ratio = '1 / 1', round = false, fallback = 'image', class: cls, size, preview: rawPreview, scrub }) {
  const src = rawSrc && isStashAsset(rawSrc) ? relativeUrl(rawSrc) : rawSrc; // Stash media must never keep a LAN address
  const preview = rawPreview && isStashAsset(rawPreview) ? relativeUrl(rawPreview) : rawPreview;
  const [failed, setFailed] = useState(false);
  const [previewFailed, setPreviewFailed] = useState(false);
  const [playing, setPlaying] = useState(false);
  const video = useRef(null);
  const box = useRef(null);
  // Sprite scrubbing: `scrub` is a lazy loader (scrub.js); nothing is fetched until the cover is touched.
  const [sc, setSc] = useState({ status: 'idle', data: null });
  const scRef = useRef('idle');
  const [pos, setPos] = useState(null); // fraction 0..1 along the strip while scrubbing
  const resumeAfter = useRef(false);
  const hideTimer = useRef(null);
  const token = useRef({}).current; // identifies this thumb among all of them
  useEffect(() => setFailed(false), [src]);
  useEffect(() => { setPreviewFailed(false); setPlaying(false); }, [preview]);
  useEffect(() => { scRef.current = 'idle'; setSc({ status: 'idle', data: null }); setPos(null); }, [scrub]);
  useEffect(() => () => { clearTimeout(hideTimer.current); if (playingPreview && playingPreview.token === token) playingPreview = null; }, []);
  const style = { aspectRatio: ratio, ...(size ? { width: typeof size === 'number' ? `${size}px` : size } : null) };

  const ensure = () => {
    if (!scrub || scRef.current !== 'idle') return;
    scRef.current = 'loading'; setSc({ status: 'loading', data: null });
    scrub().then((d) => { scRef.current = d ? 'ready' : 'none'; setSc(d ? { status: 'ready', data: d } : { status: 'none', data: null }); });
  };
  const scrubTo = (fraction) => {
    ensure(); clearTimeout(hideTimer.current);
    const v = video.current;
    if (v && !v.paused) { resumeAfter.current = true; v.pause(); }
    setPos(Math.min(1, Math.max(0, fraction)));
  };
  const endScrub = (delay = 0) => {
    clearTimeout(hideTimer.current);
    const done = () => {
      setPos(null);
      const v = video.current;
      if (resumeAfter.current && v) { resumeAfter.current = false; const p = v.play(); if (p && p.catch) p.catch(() => {}); }
      resumeAfter.current = false;
    };
    if (delay) hideTimer.current = setTimeout(done, delay); else done();
  };
  const fractionOf = (e) => { const r = e.currentTarget.getBoundingClientRect(); return r.width ? (e.clientX - r.left) / r.width : 0; };
  const strip = scrub && sc.status !== 'none' ? {
    onPointerEnter: (e) => { if (e.pointerType === 'mouse') scrubTo(fractionOf(e)); },
    onPointerMove: (e) => { if (e.pointerType === 'mouse' || e.buttons) scrubTo(fractionOf(e)); },
    onPointerLeave: (e) => { if (e.pointerType === 'mouse') endScrub(); },
    onPointerDown: (e) => { if (e.pointerType !== 'mouse') { try { e.currentTarget.setPointerCapture(e.pointerId); } catch { /* not supported */ } scrubTo(fractionOf(e)); } },
    onPointerUp: (e) => { if (e.pointerType !== 'mouse') endScrub(900); },
    onPointerCancel: () => endScrub(),
    onClick: (e) => e.stopPropagation(), // dragging along the strip must not also start or stop the preview
  } : null;

  function stop() {
    const v = video.current; if (v) { v.pause(); try { v.currentTime = 0; } catch { /* not loaded yet */ } }
    setPlaying(false); if (playingPreview && playingPreview.token === token) playingPreview = null;
  }
  const start = () => {
    const v = video.current; if (!v) return;
    if (playingPreview && playingPreview.token !== token) playingPreview.stop();
    if (!v.getAttribute('src')) v.setAttribute('src', preview); // loaded on first use, not with the list
    playingPreview = { token, stop }; setPlaying(true);
    const p = v.play(); if (p && p.catch) p.catch(() => { setPlaying(false); });
  };
  const canPreview = !!preview && !previewFailed && !failed;
  const canScrub = !!scrub && sc.status !== 'none' && !failed;
  const reduceMotion = typeof matchMedia === 'function' && matchMedia('(prefers-reduced-motion: reduce)').matches;
  const toggle = () => { if (playing) stop(); else start(); };
  const interactive = canPreview || canScrub ? {
    tabIndex: 0,
    ...(canPreview ? { role: 'button', 'aria-pressed': playing ? 'true' : 'false' } : { role: 'img' }),
    'aria-label': canPreview ? (playing ? 'Stop preview' : 'Play preview') : (alt || 'Scene cover') + ' (arrow keys scrub through the scene)',
    'aria-keyshortcuts': canScrub ? 'ArrowLeft ArrowRight' : undefined,
    onPointerEnter: (e) => { if (e.pointerType === 'mouse') { ensure(); if (canPreview && !reduceMotion) start(); } },
    onPointerLeave: (e) => { if (e.pointerType === 'mouse') { stop(); endScrub(); } },
    onClick: () => { if (canPreview) toggle(); },
    onKeyDown: (e) => {
      if (canPreview && (e.key === 'Enter' || e.key === ' ')) { e.preventDefault(); toggle(); }
      else if (canScrub && (e.key === 'ArrowRight' || e.key === 'ArrowLeft')) { e.preventDefault(); scrubTo((pos == null ? 0 : pos) + (e.key === 'ArrowRight' ? 0.05 : -0.05)); }
      else if (e.key === 'Escape' && pos != null) { e.stopPropagation(); endScrub(); } // only closes the scrubber, not the pane behind it
    },
    onBlur: () => { stop(); endScrub(); },
  } : null;

  const ready = sc.status === 'ready' ? sc.data : null;
  let overlay = null;
  if (ready && pos != null) {
    const hit = frameAt(ready.cues, pos);
    const r = box.current ? box.current.getBoundingClientRect() : { width: 0, height: 0 };
    overlay = html`<div class="ss2-scrub-view" aria-hidden="true">
      <div class="ss2-scrub-frame" style=${`background-image:url("${ready.sprite}");${frameStyle(hit.cue, ready.sheet, r.width, r.height)}`}></div>
      <span class="ss2-scrub-time" style=${`left:${Math.min(88, Math.max(12, pos * 100))}%`}>${clock(hit.time)}</span>
    </div>
    <div class="ss2-scrub-bar" aria-hidden="true"><i style=${`width:${(pos * 100).toFixed(2)}%`}></i></div>`;
  }

  return html`<div ref=${box} class=${cx('ss2-thumb', round && 'is-round', canPreview && 'has-preview', canScrub && 'has-scrub', playing && 'is-playing', pos != null && 'is-scrubbing', cls)} style=${style} ...${interactive}>
    ${src && !failed ? html`<img src=${src} alt=${alt} loading="lazy" decoding="async" onError=${() => setFailed(true)} />`
      : html`<span class="ss2-thumb-fallback"><${Icon} name=${fallback} size=${22} /></span>`}
    ${canPreview ? html`<video ref=${video} class="ss2-thumb-video" muted loop playsinline preload="none" aria-hidden="true" onError=${() => { setPreviewFailed(true); setPlaying(false); }}></video>
      <span class="ss2-thumb-play" aria-hidden="true"><${Icon} name=${playing ? 'pause' : 'play'} size=${14} /></span>` : null}
    ${overlay}
    ${strip ? html`<div class="ss2-scrub-strip" ...${strip}></div>` : null}
  </div>`;
}

export function Stat({ label, value, tone, hint, onClick, icon }) {
  const Tag = onClick ? 'button' : 'div';
  return html`<${Tag} class=${cx('ss2-stat', onClick && 'is-clickable', tone && `ss2-stat-${tone}`)} onClick=${onClick}>
    ${icon ? html`<span class="ss2-stat-icon"><${Icon} name=${icon} /></span>` : null}
    <span class="ss2-stat-value">${value}</span><span class="ss2-stat-label">${label}</span>${hint ? html`<span class="ss2-muted ss2-stat-hint">${hint}</span>` : null}
  <//>`;
}

export function Kbd({ children }) { return html`<kbd class="ss2-kbd">${children}</kbd>`; }

// Small dropdown menu anchored to its trigger: items = [{ label, icon, onClick, danger }]
export function Menu({ label = 'More actions', icon = 'more', items, align = 'end' }) {
  const [open, setOpen] = useState(false);
  const ref = useRef(null);
  useEffect(() => {
    if (!open) return undefined;
    const close = (e) => { if (!ref.current || !ref.current.contains(e.target)) setOpen(false); };
    const esc = (e) => { if (e.key === 'Escape') setOpen(false); };
    document.addEventListener('mousedown', close); document.addEventListener('keydown', esc);
    return () => { document.removeEventListener('mousedown', close); document.removeEventListener('keydown', esc); };
  }, [open]);
  return html`<div class="ss2-menu" ref=${ref}>
    <${IconButton} icon=${icon} label=${label} aria-haspopup="menu" aria-expanded=${open ? 'true' : 'false'} onClick=${() => setOpen(!open)} />
    ${open ? html`<div class=${cx('ss2-menu-pop', align === 'start' && 'is-start')} role="menu">
      ${items.filter(Boolean).map((it) => html`<button role="menuitem" class=${cx('ss2-menu-item', it.danger && 'is-danger')} disabled=${it.disabled}
          onClick=${() => { setOpen(false); it.onClick(); }}>${it.icon ? html`<${Icon} name=${it.icon} size=${16} />` : null}${it.label}</button>`)}
    </div>` : null}
  </div>`;
}
