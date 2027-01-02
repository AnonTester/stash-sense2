// Activity: start analyses, see what is running or waiting, history, and schedules, all in one place.
import { html, useState, useMemo } from '../vendor/index.js';
import { useApi, useAction } from '../ui/hooks.js';
import { useAppContext } from '../app.js';
import { post, put, del, invalidate, qs } from '../api.js';
import { Icon } from '../ui/icons.js';
import { Button, Badge, Card, Section, ProgressBar, Switch, Empty, ErrorState, Skeleton, Segmented } from '../ui/kit.js';
import { toast, toastError, confirm } from '../ui/overlay.js';
import { timeAgo, plural } from '../format.js';
import { typeMeta } from './registry.js';
import { FULL_SCAN_TYPES } from '../jobs.js';

const STATUS_TONE = { completed: 'ok', running: 'accent', queued: 'neutral', failed: 'danger', cancelled: 'neutral', stopped: 'warn' };
const RESOURCE_LABEL = { gpu: 'GPU', cpu: 'CPU', network: 'Network', light: 'Light' };

const localTime = (s) => { const d = new Date(String(s).includes('T') ? s : String(s).replace(' ', 'T') + 'Z'); return Number.isNaN(d.getTime()) ? String(s) : d.toLocaleString([], { dateStyle: 'medium', timeStyle: 'short' }); };

function nameFor(types, id) { const t = types.find((x) => x.type_id === id); return (t && t.display_name) || id; }

function TypeCard({ t, schedule, active, onRun, onSchedule }) {
  const [busy, setBusy] = useState(false);
  const enabled = !!(schedule && schedule.enabled);
  const interval = schedule ? schedule.interval_hours : t.default_interval_hours;
  const apply = async (patch) => { setBusy(true); try { await onSchedule(t, { enabled, interval_hours: interval, ...patch }); } finally { setBusy(false); } };
  return html`<${Card} class="ss2-jobtype">
    <div class="ss2-jobtype-head"><div><div class="ss2-jobtype-name">${t.display_name}</div><div class="ss2-muted ss2-small">${t.description}</div></div>
      <${Badge} title="Main resource this job uses">${RESOURCE_LABEL[t.effective_resource] || t.effective_resource}<//></div>
    <div class="ss2-jobtype-foot">
      <${Button} variant="primary" size="sm" icon="play" disabled=${active} onClick=${() => onRun(t)}>${active ? 'Queued or running' : 'Run now'}<//>
      ${t.schedulable ? html`<div class="ss2-schedule">
        <${Switch} checked=${enabled} disabled=${busy} onChange=${(on) => apply({ enabled: on })} label="Schedule" />
        ${enabled || (t.allowed_intervals || []).length ? html`<select class="ss2-select ss2-select-compact" aria-label="Repeat interval" value=${String(interval)} disabled=${busy || !enabled}
          onChange=${(e) => apply({ interval_hours: Number(e.currentTarget.value) })}>
          ${(t.allowed_intervals || []).map((o) => html`<option key=${o.hours} value=${String(o.hours)}>${o.label}</option>`)}</select>` : null}
      </div>` : null}
    </div>
    ${enabled && schedule.next_run_at ? html`<div class="ss2-faint-text">${`Next run ${localTime(schedule.next_run_at)}${schedule.last_run_at ? ` · last ${timeAgo(schedule.last_run_at)}` : ''}`}</div>` : null}
  <//>`;
}

function JobRow({ job, types, onStop, onCancel, onRetry }) {
  const total = job.items_total || 0; const done = job.items_processed || 0;
  const running = job.status === 'running';
  return html`<div class="ss2-job">
    <div class="ss2-job-main">
      <div class="ss2-row-wrap"><strong>${nameFor(types, job.type)}</strong><${Badge} tone=${STATUS_TONE[job.status] || 'neutral'}>${job.status}<//>
        ${job.triggered_by && job.triggered_by !== 'user' ? html`<${Badge}>${job.triggered_by}<//>` : null}</div>
      ${running ? html`<${ProgressBar} value=${done} max=${total || 100} indeterminate=${!total} label=${job.progress_label || (total ? `${done}/${total}` : 'Working…')} />` : null}
      ${job.status === 'failed' && job.error_message ? html`<div class="ss2-job-error ss2-small">${job.error_message}</div>` : null}
      ${!running ? html`<div class="ss2-faint-text">${job.status === 'queued' ? `Queued ${timeAgo(job.created_at)}` : `${job.completed_at ? timeAgo(job.completed_at) : timeAgo(job.created_at)}${total ? ` · ${plural(done, 'item')}` : ''}${job.result_summary ? ` · ${job.result_summary}` : ''}`}</div>` : null}
    </div>
    <div class="ss2-job-actions">
      ${running ? html`<${Button} size="sm" variant="secondary" icon="stop" onClick=${() => onStop(job)}>Stop<//>` : null}
      ${job.status === 'queued' ? html`<${Button} size="sm" variant="secondary" icon="x" onClick=${() => onCancel(job)}>Cancel<//>` : null}
      ${job.status === 'failed' || job.status === 'stopped' || job.status === 'cancelled' ? html`<${Button} size="sm" variant="secondary" icon="refresh" onClick=${() => onRetry(job)}>Retry<//>` : null}
    </div>
  </div>`;
}

const HISTORY_PAGE = 15;

const FINGERPRINT_JOBS = ['fingerprint_generation', 'fingerprint_refresh_outdated'];

export function Activity() {
  const { route, navigate } = useAppContext();
  const onlyFingerprints = route.section === 'fingerprints';
  const fpStatus = useApi(onlyFingerprints ? '/recommendations/fingerprints/status' : null, { ttl: 20000 });
  const status = useApi('/queue/status', { ttl: 0, poll: 3000 });
  const jobsRes = useApi(`/queue${qs({ limit: 1000 })}`, { ttl: 0, poll: 5000 });
  const typesRes = useApi('/queue/types', { ttl: 300000 });
  const schedRes = useApi('/queue/schedules', { ttl: 30000 });
  const [tab, setTab] = useState('jobs');
  const types = (typesRes.data && typesRes.data.types) || [];
  const schedules = useMemo(() => Object.fromEntries(((schedRes.data && schedRes.data.schedules) || []).map((s) => [s.type, s])), [schedRes.data]);
  const allJobs = (jobsRes.data && jobsRes.data.jobs) || [];
  const jobs = onlyFingerprints ? allJobs.filter((j) => FINGERPRINT_JOBS.includes(j.type)) : allJobs;
  const running = jobs.filter((j) => j.status === 'running');
  const queued = jobs.filter((j) => j.status === 'queued');
  const history = jobs.filter((j) => j.status !== 'running' && j.status !== 'queued');
  const [page, setPage] = useState(0);
  const pages = Math.max(1, Math.ceil(history.length / HISTORY_PAGE));
  const pageNo = Math.min(page, pages - 1); // the list can shrink (clear, or a job starting) while a later page is open
  const goPage = (e, n) => { const list = e.currentTarget.closest('nav').previousElementSibling; setPage(n); setTimeout(() => list && list.scrollIntoView({ block: 'start' }), 0); };
  const pageJobs = history.slice(pageNo * HISTORY_PAGE, (pageNo + 1) * HISTORY_PAGE);
  // Types just started from here count as active right away, before the job list has refreshed.
  const [justStarted, setJustStarted] = useState(() => new Set());
  const activeTypes = new Set([...running, ...queued].map((j) => j.type));
  const isActive = (id) => activeTypes.has(id) || justStarted.has(id);

  const refresh = () => { invalidate('/queue'); status.reload(); jobsRes.reload(); };

  const run = async (t) => {
    try {
      const body = { type: t.type_id, triggered_by: 'user' };
      if (FULL_SCAN_TYPES.has(t.type_id)) body.cursor = '__full__';
      await post('/queue', body);
      setJustStarted((s) => new Set(s).add(t.type_id));
      setTimeout(() => setJustStarted((s) => { const n = new Set(s); n.delete(t.type_id); return n; }), 6000);
      toast({ tone: 'ok', message: `${t.display_name} queued` }); refresh();
    } catch (e) { toastError(e, 'Could not start: '); }
  };
  const act = (fn, okMsg) => async (job) => { try { await fn(job); if (okMsg) toast(okMsg); refresh(); } catch (e) { toastError(e); } };
  const stop = act((j) => post(`/queue/${j.id}/stop`), 'Stopping…');
  const cancel = act((j) => del(`/queue/${j.id}`), 'Cancelled');
  const retry = act((j) => post(`/queue/${j.id}/retry`), 'Queued again');
  const [clearHistory, clearing] = useAction(async () => {
    const ok = await confirm({ title: 'Clear job history?', body: 'Finished, failed and cancelled jobs are removed from this list. Running and queued jobs are kept.', confirmLabel: 'Clear', danger: true });
    if (!ok) return;
    try { await del('/queue/history'); toast('History cleared'); refresh(); } catch (e) { toastError(e); }
  });
  const saveSchedule = async (t, patch) => {
    try { await put(`/queue/schedules/${t.type_id}`, { enabled: !!patch.enabled, interval_hours: Number(patch.interval_hours) }); invalidate('/queue/schedules'); schedRes.reload(); toast(patch.enabled ? `${t.display_name} scheduled` : `${t.display_name} schedule off`); }
    catch (e) { toastError(e, 'Could not save schedule: '); }
  };

  const busyCount = (status.data && (status.data.running + status.data.queued)) || 0;
  return html`<div class="ss2-page"><div class="ss2-page-head"><div><h1>Activity</h1><p class="ss2-muted">${busyCount ? `${plural(running.length, 'job')} running, ${queued.length} waiting` : 'Nothing running right now.'}</p></div>
      <${Button} variant="ghost" icon="refresh" onClick=${refresh}>Refresh<//></div>
    <div style="margin-bottom:16px"><${Segmented} label="View" value=${tab} onChange=${setTab} options=${[{ value: 'jobs', label: 'Jobs', count: busyCount || undefined }, { value: 'run', label: 'Run and schedule' }]} /></div>

    ${tab === 'run' && busyCount ? html`<div class="ss2-note ss2-row-wrap" style="margin-bottom:12px"><${Icon} name="activity" size=${18} /><span class="ss2-grow">${plural(running.length, 'job')} running, ${queued.length} waiting</span>
        <${Button} size="sm" variant="ghost" onClick=${() => setTab('jobs')}>View jobs<//></div>` : null}
    ${tab === 'run' ? html`<div class="ss2-jobtypes">
        ${typesRes.loading && !types.length ? [1, 2, 3, 4].map((i) => html`<${Skeleton} key=${i} h=${130} r="14px" />`) : null}
        ${typesRes.error && !types.length ? html`<${ErrorState} error=${typesRes.error} onRetry=${typesRes.reload} />` : null}
        ${types.map((t) => html`<${TypeCard} key=${t.type_id} t=${t} schedule=${schedules[t.type_id]} active=${isActive(t.type_id)} onRun=${run} onSchedule=${saveSchedule} />`)}
      </div>`
    : html`<div class="ss2-stack">
        ${onlyFingerprints ? html`<div class="ss2-note"><div class="ss2-row-wrap"><${Icon} name="activity" size=${18} /><strong class="ss2-grow">Fingerprint jobs only${fpStatus.data && fpStatus.data.error_fingerprints ? ` \u00b7 ${plural(fpStatus.data.error_fingerprints, 'scene')} could not be analysed` : ''}</strong>
            <${Button} size="sm" variant="ghost" onClick=${() => navigate({ section: null })}>Show all jobs<//></div>
          <p class="ss2-muted ss2-small" style="margin:6px 0 0">Each run below shows how far it got and why it failed, if it did. Scenes that fail to analyse are tried again by a new run. The per-scene reason is in the sidecar log; turn on debug logging under Settings \u203a System to keep it as a downloadable file.</p></div>` : null}
        <${Section} title="Running and waiting">
          ${!running.length && !queued.length ? html`<${Empty} icon="check" title="All quiet">Start an analysis from “Run and schedule”.<//>`
            : html`<div class="ss2-joblist">${[...running, ...queued].map((j) => html`<${JobRow} key=${j.id} job=${j} types=${types} onStop=${stop} onCancel=${cancel} onRetry=${retry} />`)}</div>`}
        <//>
        <${Section} title="History" action=${history.length ? html`<${Button} size="sm" variant="ghost" icon="trash" busy=${clearing} onClick=${clearHistory}>Clear<//>` : null}>
          ${jobsRes.loading && !jobs.length ? html`<${Skeleton} h=${80} r="14px" />`
            : !history.length ? html`<p class="ss2-muted">No finished jobs yet.</p>`
            : html`<div class="ss2-joblist">${pageJobs.map((j) => html`<${JobRow} key=${j.id} job=${j} types=${types} onStop=${stop} onCancel=${cancel} onRetry=${retry} />`)}</div>
              ${pages > 1 ? html`<nav class="ss2-pager" aria-label="History pages">
                <${Button} size="sm" variant="secondary" icon="chevron-left" disabled=${pageNo === 0} onClick=${(e) => goPage(e, pageNo - 1)}>Newer<//>
                <span class="ss2-muted ss2-small" aria-live="polite">${pageNo * HISTORY_PAGE + 1}\u2013${Math.min(history.length, (pageNo + 1) * HISTORY_PAGE)} of ${history.length}</span>
                <${Button} size="sm" variant="secondary" disabled=${pageNo >= pages - 1} onClick=${(e) => goPage(e, pageNo + 1)}>Older <${Icon} name="chevron-right" size=${16} /><//>
              </nav>` : null}`}
        <//>
      </div>`}
  </div>`;
}
