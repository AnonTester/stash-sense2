import { html } from '../vendor/index.js';
import { useAppContext } from '../app.js';
import { useApi } from '../ui/hooks.js';
import { Section, Stat, Card, Button, Badge, ProgressBar, Skeleton, Empty } from '../ui/kit.js';
import { Icon } from '../ui/icons.js';
import { WORKFLOWS, typeMeta } from './registry.js';
import { plural, eta, timeAgo } from '../format.js';

export function Home() {
  const { counts, health, navigate, env } = useAppContext();
  const queue = useApi('/queue/status', { ttl: 3000, poll: 4000 });
  const db = useApi('/database/info', { ttl: 60000 });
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
      <${Button} icon="refresh" variant="ghost" onClick=${() => { counts.reload(); queue.reload(); db.reload(); health.reload(); }}>Refresh<//></div>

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
