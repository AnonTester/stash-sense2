// upstream_scene_changes: apply a stash-box scene's updated metadata to the local scene.
// Field diffs work like the other upstream views; performers, tags and the studio that do not exist locally yet can be
// linked to an existing one or created first. Same endpoints and payloads as the classic layout.
import { html, useState, useEffect, useMemo } from '../../vendor/index.js';
import { useApi } from '../../ui/hooks.js';
import { post } from '../../api.js';
import { Card, Button, Badge, Thumb, Skeleton, Checkbox, ActionBar } from '../../ui/kit.js';
import { Icon } from '../../ui/icons.js';
import { toast, toastError, openModal } from '../../ui/overlay.js';
import { relativeUrl } from '../../util.js';
import { duration as fmtDuration } from '../../format.js';
import { registerDetail } from '../registry.js';
import { ExtLink, stashboxBase, scenePreview } from './common.js';
import { scrubFor } from '../../scrub.js';
import { resolveRec } from './actions.js';
import { AmbiguousChooser } from './facematch.js';
import { filterRealChanges, initialRows, collectFields, quickSelect, STALE_SCENE } from './upstreamlogic.js';
import { FieldList, QuickBar, Notice } from './upstreamui.js';
import { DismissMenu } from './upstream.js';

// Local ids of stash-box entities linked or created during this session, keyed "endpoint|stashboxId".
export const entityCache = new Map();
const A = '/recommendations/actions';
const norm = (v) => String(v || '').trim().toLowerCase();
const nodeEndpoint = (e) => { let v = norm(e).replace(/\/+$/, ''); v = v.replace(/^https?:\/\//, ''); return v.endsWith('/graphql') ? v.slice(0, -8) : v; };

/** Search local entities and link one to the stash-box entity. Resolves to {id, name} or null. */
function LinkPicker({ type, endpoint, stashboxId, initial, close }) {
  const [q, setQ] = useState(initial || '');
  const [state, setState] = useState({ loading: false, results: null, error: null });
  const [linking, setLinking] = useState('');
  useEffect(() => {
    const text = q.trim(); if (text.length < 2) { setState({ loading: false, results: null, error: null }); return; }
    let live = true; setState((s) => ({ ...s, loading: true }));
    const t = setTimeout(() => post(`${A}/search-entities`, { entity_type: type, query: text, endpoint })
      .then((r) => live && setState({ loading: false, results: r.results || [], error: null })).catch((error) => live && setState({ loading: false, results: null, error })), 300);
    return () => { live = false; clearTimeout(t); };
  }, [q]);
  const link = async (r) => {
    setLinking(String(r.id));
    try { await post(`${A}/link-entity`, { entity_type: type, entity_id: r.id, endpoint, stashbox_id: stashboxId }); close({ id: r.id, name: r.name }); }
    catch (e) { setLinking(''); toastError(e, 'Could not link: '); }
  };
  return html`<div class="ss2-modal-body ss2-stack">
    <input class="ss2-input" type="search" autofocus placeholder=${`Search your ${type}s`} value=${q} onInput=${(e) => setQ(e.currentTarget.value)} />
    ${state.loading ? html`<${Skeleton} h=${44} />` : state.error ? html`<${Notice} tone="danger">${state.error.message}<//>`
      : state.results && !state.results.length ? html`<p class="ss2-muted">No ${type}s found.</p>`
      : html`<div class="ss2-stack" style="gap:6px">${(state.results || []).map((r) => html`<button key=${r.id} type="button" class="ss2-picker-item" disabled=${!!linking} onClick=${() => link(r)}>
          <span class="ss2-grow">${r.name}${r.disambiguation ? html` <span class="ss2-muted ss2-small">(${r.disambiguation})</span>` : ''}</span>
          ${r.linked ? html`<${Badge}>already linked<//>` : null}${linking === String(r.id) ? html`<span class="ss2-muted ss2-small">Linking…</span>` : null}</button>`)}</div>`}
    <div class="ss2-modal-actions"><${Button} variant="ghost" onClick=${() => close(null)}>Cancel<//></div></div>`;
}

const pickLink = (type, endpoint, stashboxId, initial) => openModal({ title: `Link to an existing ${type}`, size: 'md', render: (close) => html`<${LinkPicker} type=${type} endpoint=${endpoint} stashboxId=${stashboxId} initial=${initial} close=${close} />` });

/** One stash-box performer/tag/studio: shows how it maps to a local one and lets the user link or create it. */
function EntityRow({ type, endpoint, item, linked, setLinked, checked, setChecked, note }) {
  const key = `${endpoint}|${item.id}`;
  const [busy, setBusy] = useState('');
  const [suggest, setSuggest] = useState(null);

  // Not linked yet: see if the sidecar knows a local one, else suggest an exact name match (nothing is written until tapped).
  useEffect(() => {
    if (linked) return; let live = true;
    (async () => {
      try {
        const r = await post(`${A}/find-linked-entity`, { entity_type: type, endpoint, stashbox_id: item.id });
        if (live && r && r.result && r.result.id != null) { setLinked(key, { id: r.result.id, name: r.result.name || null }); return; }
      } catch { /* manual linking stays available */ }
      const q = String(item.name || '').trim(); if (!live || q.length < 2) return;
      try {
        const res = (await post(`${A}/search-entities`, { entity_type: type, query: q, endpoint })).results || [];
        const same = (r) => norm(r.name) === norm(q) || (r.aliases || []).some((a) => norm(a) === norm(q));
        const exact = res.find((r) => same(r) && (r.stash_ids || []).some((s) => nodeEndpoint(s.endpoint) === nodeEndpoint(endpoint) && String(s.stash_id) === String(item.id)));
        if (live && exact) { setLinked(key, { id: exact.id, name: exact.name }); return; }
        const open = res.filter((r) => !r.linked && same(r));
        if (live && open.length === 1) setSuggest({ id: open[0].id, name: open[0].name });
      } catch { /* ignore */ }
    })();
    return () => { live = false; };
  }, [key, !!linked]);

  const doLink = async (r) => {
    setBusy('Linking');
    try { await post(`${A}/link-entity`, { entity_type: type, entity_id: r.id, endpoint, stashbox_id: item.id }); setLinked(key, { id: r.id, name: r.name }); setChecked(key, true); }
    catch (e) { toastError(e, 'Could not link: '); } finally { setBusy(''); }
  };
  const search = async () => { const r = await pickLink(type, endpoint, item.id, item.name); if (r) { setLinked(key, r); setChecked(key, true); } };
  const create = async () => {
    setBusy('Creating');
    try {
      let res;
      if (type === 'performer') {
        const payload = { name: item.name };
        if (Array.isArray(item.aliases) && item.aliases.length) payload.aliases = item.aliases;
        if (item.gender) payload.gender = item.gender;
        res = await post(`${A}/create-performer`, { stashbox_data: payload, endpoint, stashbox_id: item.id, resolved_performer_id: undefined, force_create: false });
        if (res.success === false && res.ambiguous) {
          const map = await openModal({ title: 'Choose the right performer', size: 'lg', render: (close) => html`<${AmbiguousChooser}
            items=${[{ recommendation_id: 'only', name: item.name, candidates: res.candidates, image_url: res.image_url, profile_url: res.profile_url, source: res.source }]} close=${close} />` });
          if (!map) { setBusy(''); return; }
          const choice = map.get('only');
          res = await post(`${A}/create-performer`, { stashbox_data: payload, endpoint, stashbox_id: item.id, resolved_performer_id: choice.resolvedPerformerId, force_create: !!choice.forceCreate });
        }
        setLinked(key, { id: res.performer.id, name: res.performer.name || item.name });
      } else {
        res = await post(`${A}/create-${type}`, { stashbox_data: { name: item.name }, endpoint, stashbox_id: item.id });
        setLinked(key, { id: res[type].id, name: item.name });
      }
      setChecked(key, true);
    } catch (e) { toastError(e, 'Could not create: '); } finally { setBusy(''); }
  };

  return html`<div class="ss2-ent">
    <${Checkbox} checked=${checked} onChange=${(on) => setChecked(key, on)}><span class="ss2-ent-name">${item.name || item.id}${item.as ? html` <span class="ss2-muted">(as "${item.as}")</span>` : ''}</span><//>
    ${linked ? html`<${Badge} tone="ok">${linked.name ? `Linked: ${linked.name}` : 'Linked'}<//>`
      : html`<div class="ss2-ent-actions">
          ${suggest ? html`<${Button} size="sm" variant="secondary" busy=${busy === 'Linking'} onClick=${() => doLink(suggest)}>Link to “${suggest.name}”<//>` : null}
          <${Button} size="sm" variant="ghost" disabled=${!!busy} onClick=${search}>Find…<//>
          <${Button} size="sm" variant="secondary" busy=${busy === 'Creating'} disabled=${!!busy} onClick=${create}>Create<//></div>`}
    ${note || null}</div>`;
}

const SceneBox = ({ label, img, preview, scrub, title, href, lines }) => html`<div class="ss2-scenebox"><div class="ss2-muted ss2-small">${label}</div>
  <${Thumb} src=${img} preview=${preview} scrub=${scrub} ratio="16 / 9" fallback="film" class="ss2-scenebox-img" />
  <div class="ss2-scenebox-title">${href ? html`<${ExtLink} href=${href}>${title || 'Unknown'}<//>` : (title || 'Unknown')}</div>
  ${lines.filter(Boolean).map((l, i) => html`<div key=${i} class="ss2-small ss2-muted">${l}</div>`)}</div>`;

function SceneEditor({ rec, onDone }) {
  const d = rec.details || {};
  const sceneId = d.scene_id; const endpoint = d.endpoint;
  const changes = useMemo(() => filterRealChanges(d.changes), [rec.id]);
  const studioChange = d.studio_change == null ? null : d.studio_change;
  const perf = d.performer_changes || { added: [], removed: [] };
  const tags = d.tag_changes || { added: [], removed: [] };
  const [rows, setRows] = useState(() => initialRows(changes, false));
  const [links, setLinks] = useState(() => {
    const m = {};
    const seed = (list) => (list || []).forEach((x) => { const k = `${endpoint}|${x.id}`; const id = x.local_match ? x.local_match.id : entityCache.get(k); if (id != null) m[k] = { id, name: (x.local_match && x.local_match.name) || null }; });
    seed(perf.added); seed(tags.added); if (studioChange && studioChange.upstream) seed([studioChange.upstream]);
    return m;
  });
  const [checked, setCheckedMap] = useState(() => {
    const m = {};
    const on = (x) => { m[`${endpoint}|${x.id}`] = !!(x.local_match || entityCache.get(`${endpoint}|${x.id}`)); };
    perf.added.forEach(on); tags.added.forEach(on);
    if (studioChange && studioChange.upstream) m[`${endpoint}|${studioChange.upstream.id}`] = true;
    return m;
  });
  const setLinked = (k, v) => { entityCache.set(k, v.id); setLinks((l) => ({ ...l, [k]: v })); setCheckedMap((c) => ({ ...c, [k]: true })); };
  const setChecked = (k, v) => setCheckedMap((c) => ({ ...c, [k]: v }));
  // A link found after opening (already linked in Stash) ticks the box, as in the classic layout.

  const local = useApi(sceneId ? `/recommendations/scene/${sceneId}` : null, { ttl: 60000 });
  const [up, setUp] = useState(null);
  useEffect(() => { let live = true; post(`${A}/upstream-scene-preview`, { endpoint, stashbox_id: d.stash_box_id }).then((r) => live && setUp(r)).catch(() => {}); return () => { live = false; }; }, [rec.id]);
  const [cover, setCover] = useState(true);
  const [errors, setErrors] = useState([]);
  const [working, setWorking] = useState('');
  const base = stashboxBase(endpoint);
  const sc = local.data || {};

  const finish = (msg) => { toast({ tone: 'ok', message: msg }); onDone(rec.id); };
  const stale = (m) => { toast({ tone: 'warn', message: 'Removed: the scene no longer exists.' }); onDone(rec.id); return m; };
  const apply = async () => {
    setErrors([]);
    const fields = collectFields(changes, rows, { aliasOnName: false });
    if (cover && up && up.cover_url) fields.cover_image = up.cover_url;
    const missing = []; let performerIds = null; let tagIds = null; let studioId = null;
    const added = perf.added.filter((p) => checked[`${endpoint}|${p.id}`]);
    const ids = added.map((p) => { const l = links[`${endpoint}|${p.id}`]; if (!l) missing.push(`Performer: ${p.name || p.id}`); return l && l.id; }).filter((x) => x != null);
    if (ids.length) performerIds = [...new Set([...(d.current_performer_ids || []), ...ids])];
    const addedTags = tags.added.filter((t) => checked[`${endpoint}|${t.id}`]);
    const tids = addedTags.map((t) => { const l = links[`${endpoint}|${t.id}`]; if (!l) missing.push(`Tag: ${t.name || t.id}`); return l && l.id; }).filter((x) => x != null);
    if (tids.length) tagIds = [...new Set([...(d.current_tag_ids || []), ...tids])];
    if (studioChange && studioChange.upstream && checked[`${endpoint}|${studioChange.upstream.id}`]) {
      const l = links[`${endpoint}|${studioChange.upstream.id}`];
      if (l) studioId = l.id; else missing.push(`Studio: ${studioChange.upstream.name || studioChange.upstream.id}`);
    }
    if (missing.length) { setErrors(['Link or create these first:', ...missing]); return; }
    try {
      if (!Object.keys(fields).length && !performerIds && !tagIds && !studioId) {
        setWorking('Resolving'); await resolveRec(rec, 'accepted_no_changes', {}); return finish('Done, nothing to change');
      }
      setWorking('Applying');
      await post(`${A}/update-scene`, { scene_id: String(sceneId), fields, performer_ids: performerIds, tag_ids: tagIds, studio_id: studioId });
      await resolveRec(rec, 'applied', { fields });
      finish('Applied');
    } catch (e) {
      const m = String((e && e.message) || e || '');
      if (STALE_SCENE.test(m)) { stale(m); return; }
      setErrors([m]); setWorking('');
    }
  };

  const hasRel = studioChange || perf.added.length || perf.removed.length || tags.added.length || tags.removed.length;
  const busy = !!working; const pending = rec.status === 'pending';
  const upPerformers = (up && up.performers) || [];
  return html`<div class="ss2-stack">
    <div class="ss2-row-wrap"><a class="ss2-title-link" href=${`/scenes/${sceneId}`} target="_blank" rel="noopener">${d.scene_name || `Scene ${sceneId}`}</a>
      ${d.endpoint_name ? html`<${Badge}>${d.endpoint_name}<//>` : null}
      ${base && d.stash_box_id ? html`<${ExtLink} href=${`${base}/scenes/${d.stash_box_id}`}>Open on ${d.endpoint_name || 'stash-box'}<//>` : null}</div>
    <div class="ss2-scenepair">
      <${SceneBox} label="Your scene" img=${relativeUrl(sc.paths && sc.paths.screenshot)} preview=${scenePreview(sc)} scrub=${scrubFor(d.scene_id)} title=${sc.title || d.scene_name} href=${null}
        lines=${[sc.studio && sc.studio.name && `Studio: ${sc.studio.name}`, (sc.performers || []).length ? `Performers: ${sc.performers.map((p) => p.name).join(', ')}` : null, sc.date && `Date: ${sc.date}`]} />
      <${SceneBox} label="Stash-box" img=${up && up.cover_url} title=${up && up.title} href=${base && d.stash_box_id ? `${base}/scenes/${d.stash_box_id}` : null}
        lines=${[up && up.studio && `Studio: ${up.studio.name}`, upPerformers.length ? `Performers: ${upPerformers.map((p) => p.name || '').join(', ')}` : null, up && up.date && `Date: ${up.date}`, up && up.duration && `Duration: ${fmtDuration(up.duration)}`]} /></div>
    ${pending && up && up.cover_url ? html`<${Checkbox} checked=${cover} onChange=${setCover}>Update the scene cover<//>` : null}

    ${changes.length ? html`<h3 class="ss2-h3">Details</h3>${pending ? html`<${QuickBar} onKeep=${() => setRows((r) => quickSelect(changes, r, 'local', false))} onAccept=${() => setRows((r) => quickSelect(changes, r, 'upstream', false))} />` : null}
      <${FieldList} changes=${changes} rows=${rows} setRows=${setRows} normalize=${false} aliasOnName=${false} />` : null}

    ${studioChange ? html`<h3 class="ss2-h3">Studio</h3><${Card}>
      <div class="ss2-row-wrap"><span class="ss2-muted">${(studioChange.local || d.current_studio) ? (studioChange.local || d.current_studio).name : '(none)'}</span><${Icon} name="chevron-right" size=${16} /><strong>${studioChange.upstream ? studioChange.upstream.name : '(none)'}</strong></div>
      ${studioChange.upstream ? html`<${EntityRow} type="studio" endpoint=${endpoint} item=${studioChange.upstream} linked=${links[`${endpoint}|${studioChange.upstream.id}`]} setLinked=${setLinked}
        checked=${!!checked[`${endpoint}|${studioChange.upstream.id}`]} setChecked=${setChecked} />` : null}<//>` : null}

    ${perf.added.length || perf.removed.length ? html`<h3 class="ss2-h3">Performers</h3><${Card}><div class="ss2-stack" style="gap:8px">
      ${perf.added.map((p) => html`<${EntityRow} key=${p.id} type="performer" endpoint=${endpoint} item=${p} linked=${links[`${endpoint}|${p.id}`]} setLinked=${setLinked}
        checked=${!!checked[`${endpoint}|${p.id}`]} setChecked=${setChecked} />`)}
      ${perf.removed.length ? html`<div class="ss2-muted ss2-small">Removed upstream (not changed here): ${perf.removed.map((p) => p.name || p.id).join(', ')}</div>` : null}</div><//>` : null}

    ${tags.added.length || tags.removed.length ? html`<h3 class="ss2-h3">Tags</h3><${Card}><div class="ss2-stack" style="gap:8px">
      ${tags.added.map((t) => html`<${EntityRow} key=${t.id} type="tag" endpoint=${endpoint} item=${t} linked=${links[`${endpoint}|${t.id}`]} setLinked=${setLinked}
        checked=${!!checked[`${endpoint}|${t.id}`]} setChecked=${setChecked} />`)}
      ${tags.removed.length ? html`<div class="ss2-muted ss2-small">Removed upstream (not changed here): ${tags.removed.map((t) => t.name).join(', ')}</div>` : null}</div><//>` : null}

    ${!changes.length && !hasRel ? html`<${Card}><p>Only cosmetic differences. Nothing to apply.</p><//>` : null}
    ${errors.length ? html`<${Notice} tone="danger">${errors.map((e, i) => html`<div key=${i}>${e}</div>`)}<//>` : null}
    ${pending ? html`<${ActionBar}><${Button} variant="primary" icon="check" busy=${busy} onClick=${apply}>${working || 'Apply changes'}<//>
      <${DismissMenu} rec=${rec} label="Never show for this scene" onDone=${onDone} busy=${busy} /><//>` : html`<${Card}><p class="ss2-muted">This item is ${rec.status}.</p><//>`}
  </div>`;
}

const SceneDetail = ({ rec, onDone }) => html`<${SceneEditor} key=${rec.id} rec=${rec} onDone=${onDone} />`;
registerDetail('upstream_scene_changes', SceneDetail);
