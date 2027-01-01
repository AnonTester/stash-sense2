import { html } from '../vendor/index.js';
import { useAppContext } from '../app.js';
import { useState } from '../vendor/index.js';
import { useApi } from '../ui/hooks.js';
import { qs } from '../api.js';
import { Section, Stat, Card, Button, Badge, ProgressBar, Skeleton, Empty } from '../ui/kit.js';
import { toast, toastError } from '../ui/overlay.js';
import { JOB_GROUPS, ALL_ORDER, typesForGroups, planRun, queueTypes, activeTypes } from '../jobs.js';
import { Icon } from '../ui/icons.js';
import { WORKFLOWS, typeMeta } from './registry.js';
import { plural, eta, timeAgo } from '../format.js';

// One-tap runs of whole groups of analysis jobs. Jobs that are already queued or running are left alone.
export function QuickRun({ status, queued, types, onStarted }) {
  const [busy, setBusy] = useState(null);
  const known = new Set(((types.data && types.data.types) || []).map((t) => t.type_id));
  const active = activeTypes(status, queued);
  const runningIds = new Set(((status && status.running_jobs) || []).map((j) => j.type));
  const names = Object.fromEntries(((types.data && types.data.types) || []).map((t) => [t.type_id, t.display_name]));

  const start = async (key, ids, label) => {
    const plan = planRun(ids, known, active);
    if (!plan.toRun.length) { toast(plan.busy.length ? `${label}: already queued or running` : `${label}: nothing to run`); return; }
    setBusy(key);
    try {
      const res = await queueTypes(plan.toRun);
      const n = res.queued.length;
      if (n) toast({ tone: 'ok', message: `${label}: ${n} job${n === 1 ? '' : 's'} queued${plan.busy.length + res.already.length ? `, ${plan.busy.length + res.already.length} already active` : ''}` });
      if (res.failed.length) toastError(res.failed[0].error, `${label}: could not queue ${res.failed.length} job(s): `);
      onStarted();
    } finally { setBusy(null); }
  };

  const groupState = (g) => {
    const ids = g.types.filter((t) => !known.size || known.has(t));
    const run = ids.filter((t) => runningIds.has(t)).length;
    const wait = ids.filter((t) => active.has(t) && !runningIds.has(t)).length;
    return { ids, run, wait, all: ids.length > 0 && ids.every((t) => active.has(t)) };
  };
  const allIds = typesForGroups(ALL_ORDER).filter((t) => !known.size || known.has(t));
  const allActive = allIds.length > 0 && allIds.every((t) => active.has(t));

  return html`<${Section} title="Run analysis" hint="Creates the items you review. Jobs already active are skipped."
      action=${html`<${Button} size="sm" variant="primary" icon="zap" busy=${busy === 'all'} disabled=${!known.size || allActive} onClick=${() => start('all', allIds, 'Update all')}>Update all<//>`}>
    <div class="ss2-quick">${JOB_GROUPS.map((g) => {
      const st = groupState(g);
      const label = st.run || st.wait ? `${st.run ? `${st.run} running` : ''}${st.run && st.wait ? ', ' : ''}${st.wait ? `${st.wait} waiting` : ''}` : `${st.ids.length} job${st.ids.length === 1 ? '' : 's'}`;
      return html`<${Card} class="ss2-quick-card" key=${g.id}>
        <div class="ss2-row"><${Icon} name=${g.icon} /><h3 class="ss2-grow">${g.label}</h3></div>
        <p class="ss2-muted ss2-small ss2-quick-blurb">${g.blurb}</p>
        <div class="ss2-muted ss2-small ss2-quick-jobs" title=${st.ids.map((t) => names[t] || t).join(', ')}>${st.ids.map((t) => names[t] || t).join(' · ')}</div>
        <div class="ss2-quick-foot"><span class=${`ss2-small ${st.run || st.wait ? 'ss2-accent-text' : 'ss2-muted'}`} aria-live="polite">${label}</span>
          <${Button} size="sm" variant="secondary" icon="play" busy=${busy === g.id} disabled=${!st.ids.length || st.all} onClick=${() => start(g.id, st.ids, g.label)}>${st.all ? 'Active' : 'Run'}<//></div>
      <//>`;
    })}</div>
  <//>`;
}

export function Home() {
  const { counts, health, navigate, env } = useAppContext();
  const queue = useApi('/queue/status', { ttl: 3000, poll: 4000 });
  const db = useApi('/database/info', { ttl: 60000 });
  const queued = useApi(`/queue${qs({ status: 'queued', limit: 100 })}`, { ttl: 0, poll: 4000 });
  const jobTypes = useApi('/queue/types', { ttl: 300000 });
  const pending = (counts.data && counts.data.counts) || {};
  const total = counts.data ? counts.data.total_pending : null;

  const byWorkflow = WORKFLOWS.map((w) => ({
    ...w, pending: w.types.reduce((n, t) => n + ((pending[t] && pending[t].pending) || 0), 0),
    types: w.types.map((t) => ({ type: t, meta: typeMeta(t), n: (pending[t] && pending[t].pending) || 0 })).filter((x) => x.n > 0),
  }));
  const running = (queue.data && queue.data.running_jobs) || [];

  return html`<div class="ss2-page">
    <div class="ss2-page-head"><div><h1>Home</h1>
      <div class="ss2-sub">${total == null ? 'Loading…' : total === 0 ? 'Nothing is waiting for your review.' : `${plural(total, 'item')} waiting for your review.`}</div></div>
      <${Button} icon="refresh" variant="ghost" onClick=${() => { counts.reload(); queue.reload(); queued.reload(); db.reload(); health.reload(); }}>Refresh<//></div>

    <${QuickRun} status=${queue.data} queued=${queued.data} types=${jobTypes} onStarted=${() => { queue.reload(); queued.reload(); }} />

    <${Section} title="Needs your attention">
      ${counts.loading && !counts.data ? html`<div class="ss2-grid"><${Skeleton} h=${96} r="14px" /><${Skeleton} h=${96} r="14px" /><${Skeleton} h=${96} r="14px" /></div>`
        : total === 0 ? html`<${Card}><${Empty} title="All caught up">New items show up here after analysis jobs run.<//><//>`
        : html`<div class="ss2-grid">${byWorkflow.filter((w) => w.pending > 0).map((w) => html`
            <${Card} class="ss2-home-flow" key=${w.id}>
              <div class="ss2-row" style="margin-bottom:10px"><${Icon} name=${w.icon} /><h3 class="ss2-grow">${w.label}</h3><${Badge} tone="accent">${w.pending}<//></div>
              <div class="ss2-stack" style="gap:4px">${w.types.map((t) => html`<button class="ss2-nav-item" style="min-height:40px" key=${t.type}
                    onClick=${() => navigate({ tab: 'review', type: t.type })}>
                  <${Icon} name=${t.meta.icon} size=${18} /><span class="ss2-grow">${t.meta.label}</span><span class="ss2-muted">${t.n}</span></button>`)}</div>
            <//>`)}</div>`}
    <//>

    <${Section} title="Activity" action=${html`<${Button} size="sm" variant="ghost" onClick=${() => navigate({ tab: 'activity' })}>All jobs<//>`}>
      ${running.length === 0 && queue.data ? html`<${Card}><div class="ss2-row"><${Icon} name="check" /><span class="ss2-muted">No jobs running${queue.data.queued ? ` · ${queue.data.queued} queued` : ''}.</span></div><//>`
        : html`<div class="ss2-stack">${running.map((j) => html`<${Card} key=${j.id}>
            <div class="ss2-row" style="margin-bottom:8px"><strong class="ss2-grow">${j.progress_label || j.type}</strong>
              <span class="ss2-muted">${j.items_total ? `${j.items_processed}/${j.items_total}` : ''}</span></div>
            <${ProgressBar} value=${j.items_processed || 0} max=${j.items_total || 0} indeterminate=${!j.items_total} label=${j.type} /><//>`)}</div>`}
    <//>

    <${Section} title="System">
      <div class="ss2-grid">
        <${Stat} icon="library" label="Performers in database" value=${db.data ? db.data.performer_count.toLocaleString() : '…'} hint=${db.data ? `Version ${db.data.version}` : ''} onClick=${() => navigate({ tab: 'library' })} />
        <${Stat} icon="identify" label="Faces indexed" value=${db.data ? db.data.face_count.toLocaleString() : '…'} />
        <${Stat} icon="cpu" label="Sidecar" value=${health.data ? health.data.version : '…'} tone=${health.error ? 'warn' : 'ok'}
          hint=${health.data && health.data.latest_sidecar_version && env.compareVersions(health.data.latest_sidecar_version, health.data.version) > 0 ? `Update available: ${health.data.latest_sidecar_version}` : 'Up to date'} />
      </div>
    <//>
  </div>`;
}
