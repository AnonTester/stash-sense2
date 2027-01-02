// Library: what the recognition engine knows and runs on: database, fingerprints, models, local performers.
import { html, useState, useEffect, useRef } from '../vendor/index.js';
import { useAppContext } from '../app.js';
import { useApi } from '../ui/hooks.js';
import { queueTypes, activeTypes } from '../jobs.js';
import { get, post, invalidate, qs } from '../api.js';
import { Button, Card, Badge, Stat, ProgressBar, Skeleton, ErrorState } from '../ui/kit.js';
import { toast, toastError, confirm } from '../ui/overlay.js';
import { bytes } from '../format.js';

function DatabaseCard() {
  const info = useApi('/database/info', { ttl: 60000 });
  const upd = useApi('/database/check-update', { ttl: 300000 });
  const status = useApi('/database/update/status', { ttl: 0, poll: 0 });
  const [busy, setBusy] = useState(false);
  const [running, setRunning] = useState(false);
  const st = status.data;
  const updating = running || (st && ['downloading', 'extracting', 'installing', 'running', 'loading'].includes(st.status));

  useEffect(() => {
    if (!updating) return undefined;
    const t = setInterval(async () => {
      try {
        const s = await get('/database/update/status', { ttl: 0, force: true });
        if (s && (s.status === 'complete' || s.status === 'error' || s.status === 'idle')) { setRunning(false); invalidate('/database'); info.reload(); upd.reload(); status.reload(); if (s.status === 'complete') toast({ tone: 'ok', message: 'Database updated' }); if (s.error) toastError(s.error); }
      } catch { /* transient: keep polling */ }
    }, 2500);
    return () => clearInterval(t);
  }, [updating]);

  const check = async () => { setBusy(true); try { invalidate('/database/check-update'); const r = await get('/database/check-update?force=true', { ttl: 0, force: true }); upd.reload(); toast(r.update_available ? `Update ${r.latest_version} available` : 'You have the latest database'); } catch (e) { toastError(e); } finally { setBusy(false); } };
  const update = async () => {
    const u = upd.data; if (!u) return;
    const ok = await confirm({ title: `Update to ${u.latest_version}?`, body: `${u.delta_available ? `A smaller incremental update (about ${u.delta_download_size_mb} MB) will be used.` : `This downloads about ${u.download_size_mb} MB.`} Identification keeps working while it installs.`, confirmLabel: 'Update' });
    if (!ok) return;
    try { await post('/database/update'); setRunning(true); status.reload(); } catch (e) { toastError(e); }
  };
  const d = info.data; const u = upd.data;
  return html`<${Card}><div class="ss2-card-head"><h3 class="ss2-card-title">Performer database</h3>
      <${Button} size="sm" variant="ghost" icon="refresh" busy=${busy} onClick=${check}>Check for update<//></div>
    ${info.loading && !d ? html`<${Skeleton} h=${60} />` : info.error && !d ? html`<${ErrorState} error=${info.error} onRetry=${info.reload} />` : html`
      <div class="ss2-stats"><${Stat} label="Version" value=${d.version} /><${Stat} label="Performers" value=${Number(d.performer_count).toLocaleString()} /><${Stat} label="Faces" value=${Number(d.face_count).toLocaleString()} /></div>
      <div class="ss2-row-wrap" style="margin-top:10px">${(d.sources || []).map((s) => html`<${Badge} key=${s}>${s}<//>`)}</div>`}
    ${updating ? html`<div style="margin-top:14px"><${ProgressBar} value=${(st && st.progress_pct) || 0} indeterminate=${!(st && st.progress_pct)} label=${`Updating${st && st.target_version ? ` to ${st.target_version}` : ''}…`} /></div>` : null}
    ${u && u.update_available && !updating ? html`<div class="ss2-note" style="margin-top:14px"><div class="ss2-row-wrap"><strong>Version ${u.latest_version} is available</strong>${u.sidecar_compatible === false ? html`<${Badge} tone="warn">Needs sidecar ${u.min_sidecar_version}<//>` : null}</div>
      <div style="margin-top:10px"><${Button} variant="primary" disabled=${u.sidecar_compatible === false} onClick=${update}>Update database<//></div></div>` : u && !u.update_available && !updating ? html`<p class="ss2-muted ss2-small" style="margin-top:12px">Up to date.</p>` : null}
  <//>`;
}

function FingerprintCard() {
  const { navigate } = useAppContext();
  const res = useApi('/recommendations/fingerprints/status', { ttl: 20000 });
  const queue = useApi('/queue/status', { ttl: 3000, poll: 4000 });
  const queued = useApi(`/queue${qs({ status: 'queued', limit: 100 })}`, { ttl: 0, poll: 4000 });
  const [started, setStarted] = useState(() => new Set()); // queued from here, before the queue status has caught up
  const f = res.data;
  const active = activeTypes(queue.data, queued.data);
  const isActive = (t) => active.has(t) || started.has(t);
  const wasActive = useRef(false);
  const anyActive = isActive('fingerprint_generation') || isActive('fingerprint_refresh_outdated');
  // Counts change while the job runs; re-read them when it finishes.
  useEffect(() => { if (wasActive.current && !anyActive) { invalidate('/recommendations/fingerprints'); res.reload(); } wasActive.current = anyActive; }, [anyActive]);

  const run = async (type, what) => {
    const out = await queueTypes([type]);
    if (out.failed.length) { toastError(out.failed[0].error, 'Could not start: '); return; }
    setStarted((s) => new Set(s).add(type)); setTimeout(() => setStarted((s) => { const n = new Set(s); n.delete(type); return n; }), 6000);
    queue.reload(); queued.reload();
    toast({ tone: 'ok', message: out.already.length ? `${what} is already queued or running` : `${what} queued` });
  };
  const num = (n) => Number(n || 0).toLocaleString();
  const missing = f ? Math.max(0, (f.total_scenes || 0) - (f.complete_fingerprints || 0)) : 0;
  const stale = f ? (f.outdated_count != null ? f.outdated_count : (f.needs_refresh_count || 0)) : 0;
  const errors = f ? Number(f.error_fingerprints || 0) : 0;
  const genBusy = isActive('fingerprint_generation'); const refBusy = isActive('fingerprint_refresh_outdated');
  return html`<${Card}><div class="ss2-card-head"><h3 class="ss2-card-title">Scene fingerprints</h3><${Button} size="sm" variant="ghost" onClick=${() => navigate({ tab: 'activity' })}>Run from Activity<//></div>
    ${res.loading && !f ? html`<${Skeleton} h=${60} />` : res.error && !f ? html`<${ErrorState} error=${res.error} onRetry=${res.reload} />` : html`
      <div class="ss2-stats"><${Stat} label="Scenes analysed" value=${`${num(f.complete_fingerprints)} / ${num(f.total_scenes)}`}
          hint=${genBusy ? 'Analysing…' : missing ? `Analyse the ${num(missing)} remaining` : undefined} onClick=${missing && !genBusy ? () => run('fingerprint_generation', 'Analysis of new scenes') : undefined} />
        <${Stat} label="Need refresh" value=${num(f.needs_refresh_count)} tone=${f.needs_refresh_count ? 'warn' : undefined}
          hint=${refBusy ? 'Refreshing…' : stale ? 'Refresh those analysed with an older database' : 'Analysed with an older database'} onClick=${stale && !refBusy ? () => run('fingerprint_refresh_outdated', 'Refresh of outdated scenes') : undefined} />
        <${Stat} label="Errors" value=${num(errors)} tone=${errors ? 'danger' : undefined}
          hint=${errors ? 'See the fingerprint jobs' : undefined} onClick=${errors ? () => navigate({ tab: 'activity', section: 'fingerprints' }) : undefined} /></div>
      <div style="margin-top:12px"><${ProgressBar} value=${f.complete_fingerprints} max=${f.total_scenes || 1} tone="ok" /></div>`}<//>`;
}

function ModelsCard() {
  const res = useApi('/models/status', { ttl: 30000 });
  const models = res.data && res.data.models ? Object.entries(res.data.models) : [];
  const get1 = async (name) => { try { await post(`/models/download/${name}`); invalidate('/models'); res.reload(); toast('Model downloaded'); } catch (e) { toastError(e, 'Download failed: '); } };
  return html`<${Card}><h3 class="ss2-card-title">Models</h3>
    ${res.loading && !models.length ? html`<${Skeleton} h=${80} />` : res.error && !models.length ? html`<${ErrorState} error=${res.error} onRetry=${res.reload} />` : html`<div class="ss2-models">${models.filter(([, m]) => !(m.deprecated && m.status !== 'installed')).map(([name, m]) => html`<div key=${name} class="ss2-model">
      <div class="ss2-model-body"><strong class="ss2-mono ss2-small">${name}</strong><div class="ss2-muted ss2-small">${String(m.description || '').split(' -- ')[0]}</div></div>
      ${m.status === 'installed' ? html`<${Badge} tone="ok">Installed · ${bytes(m.size)}<//>` : html`<${Button} size="sm" variant="primary" onClick=${() => get1(name)}>Download<//>`}</div>`)}</div>`}<//>`;
}

function LocalPerformersCard() {
  const res = useApi('/recommendations/local-performers/stats', { ttl: 60000 });
  return html`<${Card}><h3 class="ss2-card-title">Your performers</h3>
    ${res.loading && !res.data ? html`<${Skeleton} h=${48} />` : res.error && !res.data ? html`<p class="ss2-muted">Not available.</p>` : html`<div class="ss2-stats"><${Stat} label="Indexed for matching" value=${Number(res.data.performer_count || 0).toLocaleString()} hint="Performers from your Stash that can be recognised" /></div>`}<//>`;
}

export function Library() {
  return html`<div class="ss2-page"><div class="ss2-page-head"><div><h1>Library</h1><p class="ss2-muted">What face recognition knows and runs on.</p></div></div>
    <div class="ss2-library-grid"><${DatabaseCard} /><${FingerprintCard} /><${LocalPerformersCard} /><${ModelsCard} /></div></div>`;
}
