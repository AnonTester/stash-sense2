// upstream_performer/tag/studio_changes: pick, per field, what to keep (yours or upstream), edit the result, apply.
// Same endpoints and payloads as the classic layout. upstream_scene_changes lives in upstreamscene.js.
import { html, useState, useEffect, useMemo } from '../../vendor/index.js';
import { useAppContext } from '../../app.js';
import { useApi } from '../../ui/hooks.js';
import { post } from '../../api.js';
import { Card, Button, Badge, Menu, Thumb, Skeleton, ActionBar } from '../../ui/kit.js';
import { toast, toastError } from '../../ui/overlay.js';
import { relativeUrl } from '../../util.js';
import { registerDetail } from '../registry.js';
import { ExtLink, stashboxBase } from './common.js';
import { resolveRec, dismissRec } from './actions.js';
import { filterRealChanges, applyWesternPreference, preferWesternFrom, initialRows, collectFields, quickSelect, checkAliases, isRealNameConflict, friendlyApplyError } from './upstreamlogic.js';
import { FieldList, QuickBar, Notice, askNameConflict } from './upstreamui.js';

const KINDS = {
  upstream_performer_changes: { noun: 'performer', idKey: 'performer_id', nameKey: 'performer_name', route: 'performers', aliasOnName: true,
    update: (id, fields) => post('/recommendations/actions/update-performer', { performer_id: id, fields }) },
  upstream_tag_changes: { noun: 'tag', idKey: 'tag_id', nameKey: 'tag_name', route: 'tags', aliasOnName: true,
    update: (id, fields) => post('/recommendations/actions/update-tag', { tag_id: id, fields }) },
  upstream_studio_changes: { noun: 'studio', idKey: 'studio_id', nameKey: 'studio_name', route: 'studios', aliasOnName: false,
    update: (id, fields, d) => post('/recommendations/actions/update-studio', { studio_id: id, fields, endpoint: d.endpoint }) },
};

const FIND_BY_NAME = 'query($name:String!){findPerformers(performer_filter:{name:{value:$name,modifier:EQUALS}}){performers{id name disambiguation image_path scene_count}}}';
const FIND_ONE = 'query($id:ID!){findPerformer(id:$id){id}}';

export function EntityHeader({ rec, kind, localHref, image }) {
  const d = rec.details || {};
  const base = stashboxBase(d.endpoint);
  const remoteId = d.stash_box_id || d.stashbox_id;
  const status = d.upstream_status;
  return html`<div class="ss2-stack">
    <div class="ss2-row">
      ${image !== undefined ? html`<${Thumb} src=${image ? relativeUrl(image) : null} size=${56} ratio="3 / 4" fallback="user" />` : null}
      <div class="ss2-grow"><a class="ss2-title-link" href=${localHref} target="_blank" rel="noopener">${d[kind.nameKey] || `Item ${rec.target_id}`}</a>
        <div class="ss2-row-wrap">${d.endpoint_name ? html`<${Badge}>${d.endpoint_name}<//>` : null}
          ${status && status !== 'active' ? html`<${Badge} tone="warn">${status === 'merged' ? 'Merged upstream' : status === 'deleted' ? 'Deleted upstream' : status}<//>` : null}
          ${base && remoteId ? html`<${ExtLink} href=${`${base}/${kind.route}/${remoteId}`}>Open on ${d.endpoint_name || 'stash-box'}<//>` : null}</div></div>
    </div></div>`;
}

export function DismissMenu({ rec, label, onDone, busy }) {
  const [working, setWorking] = useState(false);
  const run = async (permanent) => {
    setWorking(true);
    try { await dismissRec(rec, { permanent }); toast(permanent ? 'Will not be shown again' : 'Dismissed'); onDone(rec.id); }
    catch (e) { toastError(e); setWorking(false); }
  };
  return html`<${Button} variant="secondary" icon="x" busy=${working} disabled=${busy} onClick=${() => run(false)}>Dismiss<//>
    <${Menu} label="More dismiss options" icon="more" items=${[{ label, icon: 'x', onClick: () => run(true) }]} />`;
}

function Editor({ rec, kind, normalize, preferWestern, onDone }) {
  const { env } = useAppContext();
  const d = rec.details || {};
  const pending = rec.status === 'pending';
  const entityId = d[kind.idKey];
  const status = d.upstream_status || 'active';
  const relink = d.relink || null;
  const needsRelink = status === 'merged' && Array.isArray(relink && relink.stash_ids_after_relink) && relink.stash_ids_after_relink.length > 0;
  const changes = useMemo(() => applyWesternPreference(filterRealChanges(d.changes), preferWestern && kind.noun === 'performer'), [rec.id]);
  const [rows, setRows] = useState(() => initialRows(changes, normalize));
  const [errors, setErrors] = useState([]);
  const [working, setWorking] = useState('');
  const [gone, setGone] = useState(false);

  // A performer deleted from Stash can no longer be updated: offer to clear it. (Read-only check.)
  useEffect(() => {
    if (kind.noun !== 'performer' || !env.stashGraphql) return;
    let live = true;
    env.stashGraphql(FIND_ONE, { id: String(entityId) }).then((r) => { if (live && r && r.findPerformer === null) setGone(true); }).catch(() => {});
    return () => { live = false; };
  }, [rec.id]);

  const finish = (msg) => { toast({ tone: 'ok', message: msg }); onDone(rec.id); };
  const fail = (e) => { setErrors([friendlyApplyError(e && e.message ? e.message : e)]); setWorking(''); };
  const resolve = (action, details) => resolveRec(rec, action, details);

  const apply = async () => {
    setErrors([]);
    const fields = collectFields(changes, rows, { aliasOnName: kind.aliasOnName });
    if (needsRelink) fields.stash_ids = relink.stash_ids_after_relink;
    try {
      if (!Object.keys(fields).length) {
        setWorking('Resolving');
        await resolve('accepted_no_changes', {});
        return finish(status === 'deleted' ? 'Marked as reviewed' : 'Done, nothing to change');
      }
      const editable = Object.keys(fields).some((k) => k !== 'stash_ids');
      if (!editable && needsRelink) {
        setWorking('Relinking');
        await kind.update(entityId, fields, d);
        await resolve('relinked', { stash_ids: fields.stash_ids });
        return finish('Relinked');
      }
      if (kind.noun !== 'performer') {
        setWorking('Applying');
        await kind.update(entityId, fields, d);
        await resolve('applied', { fields });
        return finish('Applied');
      }

      // Performers: check the name is not taken before renaming.
      setWorking('Checking');
      const name = fields.name || d.performer_name;
      const disambig = fields.disambiguation || ((changes.find((c) => c.field === 'disambiguation') || {}).local_value) || d.performer_disambiguation || null;
      const aliasList = fields.aliases || fields._alias_add || [];
      const aliasErrors = checkAliases(name, aliasList);
      if (aliasErrors.length) { setErrors(aliasErrors); setWorking(''); return; }
      let conflict = null;
      if (name) {
        try {
          const res = await env.stashGraphql(FIND_BY_NAME, { name });
          const others = ((res && res.findPerformers && res.findPerformers.performers) || []).filter((p) => String(p.id) !== String(entityId));
          if (others.length && isRealNameConflict(others[0], disambig)) conflict = others[0];
        } catch { /* the sidecar validates again on apply */ }
      }
      if (conflict) {
        setWorking('');
        const choice = await askNameConflict({ id: entityId, name: d.performer_name, disambiguation: disambig, scene_count: null }, conflict);
        if (!choice || choice === 'skip') return;
        if (choice === 'merge') {
          setWorking('Merging and applying');
          try { await post('/recommendations/actions/merge-performers', { destination_id: entityId, source_ids: [conflict.id] }); }
          catch (e) {
            const m = String((e && e.message) || e);
            if (!(m.includes('not found') || m.includes('does not exist') || m.includes('404'))) { setErrors([`Merge failed: ${m}`]); setWorking(''); return; }
          }
          await kind.update(entityId, fields, d);
          await resolve('applied', { fields, auto_merged: conflict.id });
          return finish('Merged and applied');
        }
        // Update fields only: leave out the name and disambiguation, and any alias that another performer already has.
        setWorking('Applying');
        const safe = { ...fields }; delete safe.name; delete safe.disambiguation;
        const skipped = [];
        if (safe._alias_add) {
          const keep = [];
          for (const a of safe._alias_add) {
            let taken = false;
            try { const r = await env.stashGraphql(FIND_BY_NAME, { name: a }); taken = ((r && r.findPerformers && r.findPerformers.performers) || []).some((p) => String(p.id) !== String(entityId)); } catch { /* keep */ }
            (taken ? skipped : keep).push(a);
          }
          if (keep.length) safe._alias_add = keep; else delete safe._alias_add;
        }
        if (skipped.length) toast({ tone: 'warn', message: `Skipped alias${skipped.length > 1 ? 'es' : ''} matching existing performers: ${skipped.join(', ')}` });
        if (!Object.keys(safe).length) { await resolve('applied', { skipped_name: true, no_other_fields: true }); return finish('Resolved (name skipped)'); }
        await kind.update(entityId, safe, d);
        await resolve('applied', { fields: safe, skipped_name: true });
        return finish('Applied');
      }
      setWorking('Applying');
      const result = await kind.update(entityId, fields, d);
      await resolve('applied', { fields });
      finish(result && result.auto_merged ? 'Merged and applied' : 'Applied');
    } catch (e) { fail(e); }
  };

  const markDone = async (action, note, msg) => {
    setWorking('Resolving');
    try { await resolve(action, { note }); finish(msg); } catch (e) { fail(e); }
  };

  const localHref = `/${kind.route}/${entityId}`;
  const busy = !!working;
  return html`<div class="ss2-stack">
    <${EntityHeader} rec=${rec} kind=${kind} localHref=${localHref} image=${kind.noun === 'performer' ? d.performer_image_path : undefined} />
    ${status === 'merged' && relink ? html`<${Notice} tone="info">Merged upstream: the stash-box ID changed from <code>${relink.old_stashbox_id || d.stash_box_id || ''}</code> to <code>${relink.new_stashbox_id || ''}</code>. Applying relinks this ${kind.noun}.<//>` : null}
    ${status === 'deleted' ? html`<${Notice}>This ${kind.noun} no longer exists upstream. Review it here, then mark it reviewed or dismiss.<//>` : null}
    ${gone ? html`<${Notice}>This performer no longer exists in Stash, so the change cannot be applied.
      <div style="margin-top:8px"><${Button} size="sm" variant="secondary" busy=${busy} onClick=${() => markDone('auto_resolved', 'Performer was deleted from Stash', 'Removed from the list')}>Remove from list<//></div><//>` : null}
    ${!changes.length ? html`<${Card}><p>${status === 'active' ? 'Only cosmetic differences (capitalisation, spacing). Nothing to apply.' : 'No field differences.'}</p>
      ${pending && status === 'active' ? html`<${Button} variant="primary" busy=${busy} onClick=${() => markDone('accepted_no_changes', 'All differences were cosmetic', 'Marked as reviewed')}>Mark as reviewed<//>` : null}<//>` : null}
    ${changes.length && pending ? html`<${QuickBar} onKeep=${() => setRows((r) => quickSelect(changes, r, 'local', normalize))} onAccept=${() => setRows((r) => quickSelect(changes, r, 'upstream', normalize))} />` : null}
    ${changes.length ? (pending ? html`<${FieldList} changes=${changes} rows=${rows} setRows=${setRows} normalize=${normalize} aliasOnName=${kind.aliasOnName} />`
      : html`<${Card}><p class="ss2-muted">This item is ${rec.status}.</p><//>`) : null}
    ${errors.length ? html`<${Notice} tone="danger">${errors.map((e, i) => html`<div key=${i}>${e}</div>`)}<//>` : null}
    ${pending ? html`<${ActionBar}>
      <${Button} variant="primary" icon="check" busy=${busy} disabled=${gone || (!changes.length && !needsRelink)} onClick=${apply}>${working || (status === 'deleted' ? 'Mark reviewed' : needsRelink ? 'Apply and relink' : 'Apply changes')}<//>
      <${DismissMenu} rec=${rec} label=${`Never show for this ${kind.noun}`} onDone=${onDone} busy=${busy} /><//>` : null}
  </div>`;
}

function UpstreamDetail({ rec, onDone }) {
  const kind = KINDS[rec.type];
  const settings = useApi('/recommendations/settings', { ttl: 300000 });
  const main = useApi('/settings', { ttl: 300000 });
  const normalize = !(settings.data && settings.data.settings && settings.data.settings.normalize_enum_display === false);
  const preferWestern = preferWesternFrom(main.data);
  const ready = (!settings.loading || !!settings.data || !!settings.error) && (!main.loading || !!main.data || !!main.error);
  if (!ready) return html`<div class="ss2-stack"><${Skeleton} h=${60} /><${Skeleton} h=${160} /><${Skeleton} h=${160} /></div>`;
  return html`<${Editor} key=${rec.id} rec=${rec} kind=${kind} normalize=${normalize} preferWestern=${preferWestern} onDone=${onDone} />`;
}

for (const t of Object.keys(KINDS)) registerDetail(t, UpstreamDetail);
