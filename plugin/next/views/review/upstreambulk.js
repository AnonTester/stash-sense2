// Bulk accept for upstream changes. Pick which kinds of change are acceptable; every pending item whose changes are
// all within that selection is applied with the default choices (upstream preferred, alias and URL lists merged).
// Same rule, endpoints and payloads as the classic "Custom bulk accept".
import { html, useState, useEffect, useMemo, useRef } from '../../vendor/index.js';
import { api, get, post, invalidate, qs } from '../../api.js';
import { Button, Checkbox, ProgressBar, Skeleton } from '../../ui/kit.js';
import { openModal } from '../../ui/overlay.js';
import { plural } from '../../format.js';
import { resolveRec } from './actions.js';
import { AmbiguousChooser } from './facematch.js';
import { Notice } from './upstreamui.js';
import { filterRealChanges, applyWesternPreference, preferWesternFrom, batchFields, recFieldSet, selectRecsForFields, summarizeFields } from './upstreamlogic.js';

const A = '/recommendations/actions';
const CAP = 3000;

const UPDATE = {
  upstream_performer_changes: { id: (d) => d.performer_id, name: (d) => d.performer_name, run: (d, f) => post(`${A}/update-performer`, { performer_id: d.performer_id, fields: f }) },
  upstream_tag_changes: { id: (d) => d.tag_id, name: (d) => d.tag_name, run: (d, f) => post(`${A}/update-tag`, { tag_id: d.tag_id, fields: f }) },
  upstream_studio_changes: { id: (d) => d.studio_id, name: (d) => d.studio_name, run: (d, f) => post(`${A}/update-studio`, { studio_id: d.studio_id, fields: f, endpoint: d.endpoint }) },
};

async function loadAll(type, onCount) {
  const out = []; let offset = 0; let total = Infinity;
  while (offset < total && out.length < CAP) {
    const r = await api('GET', `/recommendations${qs({ type, status: 'pending', limit: 200, offset })}`);
    const items = r.recommendations || r.items || [];
    total = r.total ?? items.length; out.push(...items); offset += items.length; onCount(out.length, total);
    if (!items.length) break;
  }
  return out;
}

export async function runBulk(type, recs, { onProgress, cancelled }) {
  const res = { accepted: 0, inSync: 0, failed: [], cleaned: 0, created: 0, pending: 0 };
  if (type === 'upstream_scene_changes') {
    const review = [];
    for (let i = 0; i < recs.length; i++) {
      if (cancelled()) { res.pending += recs.length - i; break; }
      onProgress(i, recs.length, 'Accepting scene changes');
      try {
        const r = await post(`${A}/accept-scene-change`, { rec_id: recs[i].id, resolutions: {} });
        if (r && r.success === false && r.ambiguous) review.push({ recId: recs[i].id, ambiguous: r.ambiguous });
        else if (r && r.action === 'deleted_stale_scene') res.cleaned += 1;
        else { res.accepted += 1; res.created += (r && r.ensured_performers_count) || 0; }
      } catch (e) { res.failed.push(`${recs[i].details.scene_name || recs[i].id}: ${e.message}`); }
    }
    if (review.length) {
      // Several scenes hit a performer name matching more than one existing performer: decide them together.
      const flat = review.flatMap((r) => r.ambiguous.map((a) => ({ ...a, recommendation_id: `${r.recId}:${a.stashbox_id}` })));
      const map = await openModal({ title: 'Choose the right performers', size: 'lg', dismissible: false, render: (close) => html`<${AmbiguousChooser} items=${flat} close=${close} />` });
      if (!map) res.pending += review.length;
      else for (const { recId, ambiguous } of review) {
        const resolutions = {};
        for (const a of ambiguous) { const c = map.get(`${recId}:${a.stashbox_id}`); if (c) resolutions[a.stashbox_id] = c.resolvedPerformerId ? { action: 'link', performer_id: c.resolvedPerformerId } : { action: 'create' }; }
        try { const r = await post(`${A}/accept-scene-change`, { rec_id: recId, resolutions }); if (r && r.action === 'deleted_stale_scene') res.cleaned += 1; else res.accepted += 1; }
        catch (e) { res.failed.push(`${recId}: ${e.message}`); }
      }
    }
    return res;
  }
  const u = UPDATE[type];
  let preferWestern = false;
  if (type === 'upstream_performer_changes') { try { preferWestern = preferWesternFrom(await get('/settings')); } catch { /* setting unknown: behave as off */ } }
  for (let i = 0; i < recs.length; i++) {
    if (cancelled()) { res.pending += recs.length - i; break; }
    const rec = recs[i]; const d = rec.details || {};
    onProgress(i, recs.length, u.name(d) || 'Applying');
    const plan = batchFields(applyWesternPreference(filterRealChanges(d.changes), preferWestern));
    try {
      if (!plan) { await resolveRec(rec, 'accepted_no_changes', { note: 'Upstream had no additional information over the local value', batch: true }); res.inSync += 1; continue; }
      await u.run(d, plan.fields);
      await resolveRec(rec, 'accepted', { batch: true });
      res.accepted += 1;
    } catch (e) { res.failed.push(`${u.name(d) || rec.id}: ${e.message}`); }
  }
  return res;
}

function BulkAccept({ type, label, close }) {
  const [state, setState] = useState({ loading: true, recs: [], progress: '', error: null });
  const [picked, setPicked] = useState(() => new Set());
  const [run, setRun] = useState(null); // {done, total, label} while running, {result} afterwards
  const stop = useRef(false);
  useEffect(() => {
    let live = true;
    loadAll(type, (n, t) => live && setState((s) => ({ ...s, progress: `Loading ${n} of ${t}…` })))
      .then((recs) => live && setState({ loading: false, recs, progress: '', error: null })).catch((error) => live && setState({ loading: false, recs: [], progress: '', error }));
    return () => { live = false; };
  }, []);
  const entries = useMemo(() => state.recs.map((rec) => ({ rec, fields: recFieldSet(rec) })).filter((e) => e.fields.size), [state.recs]);
  const summary = useMemo(() => summarizeFields(entries), [entries]);
  const matched = useMemo(() => selectRecsForFields(entries, picked), [entries, picked]);
  const toggle = (k, on) => setPicked((s) => { const n = new Set(s); on ? n.add(k) : n.delete(k); return n; });

  const start = async () => {
    stop.current = false;
    setRun({ done: 0, total: matched.length, label: '' });
    const result = await runBulk(type, matched.map((e) => e.rec), { onProgress: (done, total, l) => setRun({ done, total, label: l }), cancelled: () => stop.current });
    invalidate('/recommendations');
    setRun({ result });
  };

  if (run && run.result) {
    const r = run.result;
    return html`<div class="ss2-modal-body ss2-stack">
      <p><strong>${plural(r.accepted, 'item')} applied.</strong></p>
      ${r.inSync ? html`<p class="ss2-muted">${r.inSync} already in sync.</p>` : null}${r.cleaned ? html`<p class="ss2-muted">${r.cleaned} stale removed.</p>` : null}${r.created ? html`<p class="ss2-muted">${r.created} performers created.</p>` : null}
      ${r.pending ? html`<p class="ss2-muted">${r.pending} left pending.</p>` : null}
      ${r.failed.length ? html`<${Notice} tone="danger"><strong>${r.failed.length} failed</strong>${r.failed.slice(0, 8).map((f, i) => html`<div key=${i} class="ss2-small">${f}</div>`)}${r.failed.length > 8 ? html`<div class="ss2-small">and ${r.failed.length - 8} more</div>` : null}<//>` : null}
      <div class="ss2-modal-actions"><${Button} variant="primary" onClick=${() => close(true)}>Done<//></div></div>`;
  }
  if (run) return html`<div class="ss2-modal-body ss2-stack"><${ProgressBar} value=${run.done} max=${run.total || 1} label=${`${Math.min(run.done + 1, run.total)} of ${run.total}${run.label ? ` · ${run.label}` : ''}`} />
    <div class="ss2-modal-actions"><${Button} variant="secondary" onClick=${() => { stop.current = true; }}>Stop after this item<//></div></div>`;
  if (state.loading) return html`<div class="ss2-modal-body ss2-stack"><${Skeleton} h=${48} /><${Skeleton} h=${48} /><p class="ss2-muted">${state.progress}</p></div>`;
  if (state.error) return html`<div class="ss2-modal-body"><${Notice} tone="danger">${state.error.message}<//></div>`;
  return html`<div class="ss2-modal-body ss2-stack">
    <p>Tick the kinds of change you are happy to accept. Every pending item whose changes are <em>all</em> ticked is applied: upstream values win (unless empty) and alias and URL lists are merged. Items that also change something unticked are left for you to review.</p>
    ${!summary.length ? html`<p class="ss2-muted">No pending items with changes.</p>` : html`
      <div class="ss2-row-wrap"><${Button} size="sm" variant="ghost" onClick=${() => setPicked(new Set(summary.map((s) => s.key)))}>Select all<//><${Button} size="sm" variant="ghost" onClick=${() => setPicked(new Set())}>Clear<//></div>
      <div class="ss2-bulkfields">${summary.map((s) => html`<${Checkbox} key=${s.key} checked=${picked.has(s.key)} onChange=${(on) => toggle(s.key, on)}>${s.label} <span class="ss2-muted">in ${s.count}</span><//>`)}</div>`}
    <div class="ss2-modal-actions"><${Button} variant="ghost" onClick=${() => close(false)}>Cancel<//>
      <${Button} variant="primary" icon="check" disabled=${!matched.length} onClick=${start}>Accept ${matched.length ? plural(matched.length, 'item') : ''}<//></div></div>`;
}

/** Opens the bulk-accept dialog; resolves true when anything may have changed (so the list should reload). */
export const openBulkAccept = (type, label) => openModal({ title: `Bulk accept: ${label}`, size: 'md', dismissible: false, render: (close) => html`<${BulkAccept} type=${type} label=${label} close=${close} />` });
