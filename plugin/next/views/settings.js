// Settings: sub-navigation instead of one long scroll. Sidecar settings are rendered from /settings, so new
// settings appear without a UI change. Every edit saves on its own (debounced for numbers) and can be reset.
import { html, useState, useEffect, useRef } from '../vendor/index.js';
import { useAppContext } from '../app.js';
import { useApi } from '../ui/hooks.js';
import { get, put, post, del, invalidate } from '../api.js';
import { Icon } from '../ui/icons.js';
import { Button, Card, Switch, Field, Skeleton, ErrorState, Chip, Badge, IconButton } from '../ui/kit.js';
import { toast, toastError } from '../ui/overlay.js';
import { bytes, duration } from '../format.js';


function SettingRow({ id, s, pluginVersion, onSaved }) {
  const [value, setValue] = useState(s.value);
  const [state, setState] = useState('idle'); // idle | saving | saved | error
  const timer = useRef(null);
  useEffect(() => setValue(s.value), [s.value]);

  const save = async (v) => {
    setState('saving');
    try {
      await put(`/settings/${id}`, { value: v, plugin_version: pluginVersion });
      invalidate('/settings'); setState('saved'); onSaved(); setTimeout(() => setState('idle'), 1500);
    } catch (e) { setState('error'); toastError(e, `${s.label}: `); setValue(s.value); }
  };
  const reset = async () => { try { await del(`/settings/${id}`); invalidate('/settings'); toast(`${s.label} reset to default`); onSaved(); } catch (e) { toastError(e); } };
  const onNum = (raw) => {
    setValue(raw); clearTimeout(timer.current);
    const n = s.type === 'int' ? parseInt(raw, 10) : parseFloat(raw);
    if (Number.isNaN(n) || (s.min != null && n < s.min) || (s.max != null && n > s.max)) return;
    timer.current = setTimeout(() => save(n), 700);
  };
  const invalid = s.type !== 'bool' && value !== '' && (Number.isNaN(Number(value)) || (s.min != null && Number(value) < s.min) || (s.max != null && Number(value) > s.max));

  return html`<div class="ss2-setting">
    <div class="ss2-setting-body">
      <div class="ss2-setting-title">${s.label}${s.is_override ? html` <${Badge} tone="accent">Changed<//>` : null}</div>
      <div class="ss2-muted ss2-small">${s.description}</div>
      ${s.type !== 'bool' && (s.min != null || s.max != null) ? html`<div class="ss2-faint-text">Allowed ${s.min ?? '…'} to ${s.max ?? '…'} · default ${String(s.default)}</div>` : null}
    </div>
    <div class="ss2-setting-control">
      ${s.type === 'bool' ? html`<${Switch} checked=${!!value} onChange=${(on) => { setValue(on); save(on); }} ariaLabel=${s.label} />`
        : html`<input class=${`ss2-input ss2-input-num ${invalid ? 'is-invalid' : ''}`} type="number" inputmode="decimal" aria-label=${s.label} value=${value} min=${s.min} max=${s.max} step=${s.type === 'int' ? 1 : 'any'}
            onInput=${(e) => onNum(e.currentTarget.value)} />`}
      <span class="ss2-save-state" aria-live="polite">${state === 'saving' ? 'Saving…' : state === 'saved' ? 'Saved' : ''}</span>
      ${s.is_override ? html`<${IconButton} icon="refresh" label="Reset to default" onClick=${reset} />` : null}
    </div>
  </div>`;
}

function EndpointPriority() {
  const res = useApi('/settings/endpoint-priorities', { ttl: 0 });
  const [order, setOrder] = useState(null);
  useEffect(() => { if (res.data) setOrder(res.data.endpoints || []); }, [res.data]);
  const disabled = (res.data && res.data.disabled) || [];
  const move = async (i, d) => {
    const next = [...order]; const j = i + d; if (j < 0 || j >= next.length) return;
    [next[i], next[j]] = [next[j], next[i]]; setOrder(next);
    try { await post('/settings/endpoint-priorities', { endpoints: next.map((e) => e.endpoint) }); toast('Priority saved'); } catch (e) { toastError(e); res.reload(); }
  };
  if (res.loading && !order) return html`<${Skeleton} h=${120} r="14px" />`;
  if (res.error && !order) return html`<${ErrorState} error=${res.error} onRetry=${res.reload} />`;
  return html`<${Card}><h3 class="ss2-card-title">Stash-box priority</h3>
    <p class="ss2-muted ss2-small">Higher entries are checked first for upstream changes.</p>
    <ol class="ss2-priority">${(order || []).map((ep, i) => html`<li key=${ep.endpoint}><span class="ss2-priority-n">${i + 1}</span><span class="ss2-grow"><strong>${ep.name || ep.domain}</strong> <span class="ss2-muted ss2-small">${ep.domain}</span></span>
      <${IconButton} icon="chevron-up" label=${`Move ${ep.name || ep.domain} up`} disabled=${i === 0} onClick=${() => move(i, -1)} />
      <${IconButton} icon="chevron-down" label=${`Move ${ep.name || ep.domain} down`} disabled=${i === order.length - 1} onClick=${() => move(i, 1)} /></li>`)}</ol>
    ${disabled.length ? html`<p class="ss2-muted ss2-small">Disabled: ${disabled.map((e) => e.name || e.domain || e.endpoint || e).join(', ')}. Enabling or disabling endpoints is done in the classic layout.</p>` : null}<//>`;
}

function Diagnostics() {
  const info = useApi('/system/info', { ttl: 30000 });
  const logs = useApi('/settings/logs', { ttl: 0 });
  const hw = info.data && info.data.hardware;
  return html`<div class="ss2-stack">
    <${Card}><h3 class="ss2-card-title">System</h3>
      ${info.loading && !info.data ? html`<${Skeleton} h=${80} />` : hw ? html`<dl class="ss2-kv"><dt>Sidecar</dt><dd>${info.data.version}</dd><dt>Uptime</dt><dd>${duration(info.data.uptime_seconds)}</dd>
        <dt>Hardware</dt><dd>${hw.summary}</dd><dt>Tier</dt><dd>${hw.tier}</dd><dt>Free disk</dt><dd>${bytes((hw.storage_free_mb || 0) * 1048576)}</dd></dl>` : html`<p class="ss2-muted">Not available.</p>`}<//>
    <${Card}><h3 class="ss2-card-title">Debug log files</h3>
      ${(logs.data && logs.data.files || []).length ? html`<ul class="ss2-plain-list">${logs.data.files.map((f) => html`<li key=${f.name || f}>${f.name || f} ${f.size ? html`<span class="ss2-muted">(${bytes(f.size)})</span>` : null}</li>`)}</ul><p class="ss2-muted ss2-small">Download or delete log files in the classic layout.</p>`
        : html`<p class="ss2-muted">No log files. Turn on debug logging under Diagnostics settings to create one.</p>`}<//>
  </div>`;
}

function DisplayExtras() {
  const res = useApi('/recommendations/settings', { ttl: 0 });
  const on = !(res.data && res.data.settings && res.data.settings.normalize_enum_display === false);
  const set = async (v) => { try { await post('/recommendations/settings/normalize_enum_display', { value: v }); invalidate('/recommendations/settings'); res.reload(); toast('Saved'); } catch (e) { toastError(e); } };
  return html`<${Card}><div class="ss2-setting"><div class="ss2-setting-body"><div class="ss2-setting-title">Tidy enum values in comparisons</div>
    <div class="ss2-muted ss2-small">Shows values such as FEMALE or BROWN in a friendlier form when comparing upstream changes.</div></div>
    <div class="ss2-setting-control"><${Switch} checked=${on} onChange=${set} ariaLabel="Tidy enum values" /></div></div><//>`;
}

const THEME_CHOICES = [
  { value: 'stash', title: 'Stash theme', desc: 'Uses the colours Stash is showing, including a custom theme.', swatch: ['#202b33', '#30404d', '#137cbd'] },
  { value: 'auto', title: 'Auto', desc: "Follows your device's light or dark setting.", swatch: ['#0d1117', '#f4f6fa', '#6d7dff'] },
  { value: 'dark', title: 'Dark', desc: 'Always dark.', swatch: ['#0d1117', '#151b23', '#6d7dff'] },
  { value: 'light', title: 'Light', desc: 'Always light.', swatch: ['#f4f6fa', '#ffffff', '#2f41d4'] },
];

/** Screen preferences kept in this browser (not sidecar settings). */
function Appearance() {
  const { prefs, setPref } = useAppContext();
  return html`<${Card}>
      <h3 class="ss2-card-title">Theme</h3>
      <p class="ss2-muted ss2-small">Stash theme is the default: the dashboard takes its colours from Stash, so it matches whatever theme you use there.</p>
      <div class="ss2-theme-opts" role="radiogroup" aria-label="Theme">
        ${THEME_CHOICES.map((t) => html`<button key=${t.value} type="button" role="radio" aria-checked=${prefs.theme === t.value ? 'true' : 'false'} class="ss2-theme-opt" onClick=${() => setPref('theme', t.value)}>
          <span class="ss2-theme-opt-title">${t.title}${prefs.theme === t.value ? html`<${Icon} name="check" size=${16} />` : null}</span>
          <span class="ss2-muted ss2-small">${t.desc}</span>
          <span class="ss2-theme-swatch" aria-hidden="true">${t.swatch.map((c) => html`<i style=${`background:${c}`}></i>`)}</span>
        </button>`)}
      </div>
    <//>
    <${Card}>
      <h3 class="ss2-card-title">Stash navigation bar</h3>
      <p class="ss2-muted ss2-small">Keep Stash's own bar visible above or below this dashboard, or hide it for more room and use "Back to Stash" in the menu instead. Set separately for wide screens and for phones.</p>
      <div class="ss2-setting"><div class="ss2-setting-body"><div class="ss2-setting-title">Show Stash's top bar on desktop</div>
        <div class="ss2-muted ss2-small">Wide screens (820 px and up).</div></div>
        <div class="ss2-setting-control"><${Switch} checked=${prefs.barDesktop} onChange=${(v) => setPref('barDesktop', v)} ariaLabel="Show Stash's top bar on desktop" /></div></div>
      <div class="ss2-setting"><div class="ss2-setting-body"><div class="ss2-setting-title">Show Stash's bottom bar on mobile</div>
        <div class="ss2-muted ss2-small">Phones and other narrow screens.</div></div>
        <div class="ss2-setting-control"><${Switch} checked=${prefs.barPhone} onChange=${(v) => setPref('barPhone', v)} ariaLabel="Show Stash's bottom bar on mobile" /></div></div>
    <//>
    <p class="ss2-muted ss2-small">Appearance settings apply to this browser only.</p>`;
}

export function Settings() {
  const { env, route, navigate } = useAppContext();
  const res = useApi('/settings', { ttl: 0 });
  const cats = (res.data && res.data.categories) || {};
  const ordered = Object.entries(cats).sort((a, b) => (a[1].order ?? 0) - (b[1].order ?? 0));
  const sections = [...ordered.map(([id, c]) => ({ id, label: c.label })), { id: 'appearance', label: 'Appearance' }, { id: 'endpoints', label: 'Stash-box priority' }, { id: 'system', label: 'System and logs' }];
  const current = route.section && sections.some((s) => s.id === route.section) ? route.section : (sections[0] && sections[0].id);
  const cat = cats[current];
  return html`<div class="ss2-page"><div class="ss2-page-head"><div><h1>Settings</h1>
      <p class="ss2-muted">Saved as you change them.${res.data && res.data.hardware_tier ? ` Hardware tier: ${res.data.hardware_tier}.` : ''}</p></div></div>
    ${res.loading && !res.data ? html`<${Skeleton} h=${260} r="14px" />` : res.error && !res.data ? html`<${ErrorState} error=${res.error} onRetry=${res.reload} /><${Appearance} />` : html`
    <div class="ss2-settings-layout">
      <nav class="ss2-subnav" aria-label="Settings sections">${sections.map((s) => html`<${Chip} key=${s.id} active=${current === s.id} onClick=${() => navigate({ section: s.id }, { replace: true })}>${s.label}<//>`)}</nav>
      <div class="ss2-settings-main">
        ${cat ? html`<${Card}><h3 class="ss2-card-title">${cat.label}</h3>${Object.entries(cat.settings).map(([id, s]) => html`<${SettingRow} key=${id} id=${id} s=${s} pluginVersion=${env.pluginVersion} onSaved=${res.reload} />`)}<//>` : null}
        ${current === 'display' ? html`<${DisplayExtras} />` : null}
        ${current === 'appearance' ? html`<${Appearance} />` : null}
        ${current === 'endpoints' ? html`<${EndpointPriority} />` : null}
        ${current === 'system' ? html`<${Diagnostics} />` : null}
        <p class="ss2-muted ss2-small">The sidecar address is set in Stash under Settings, Plugins. Upstream field monitoring and endpoint enable/disable are still in the classic layout.</p>
      </div>
    </div>`}
  </div>`;
}
