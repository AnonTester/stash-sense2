// duplicate_scenes: one source scene with one or more possible duplicates (grouped server side).
// Actions: keep source + merge selected, keep one match + merge source into it, delete source / a match, or "not duplicates".
import { html, useState, useEffect, useMemo } from '../../vendor/index.js';
import { useAction } from '../../ui/hooks.js';
import { get, post } from '../../api.js';
import { Card, Button, Badge, Thumb, Checkbox, Skeleton, ActionBar } from '../../ui/kit.js';
import { toast, toastError, confirm } from '../../ui/overlay.js';
import { relativeUrl } from '../../util.js';
import { duration as fmtDuration, bytes } from '../../format.js';
import { registerDetail } from '../registry.js';
import { ExtLink, List, Fact, scenePreview } from './common.js';
import { scrubFor } from '../../scrub.js';

const pctOf = (v) => { const n = Number(v || 0); return n <= 1 ? n * 100 : n; };
const tone = (p) => (p >= 80 ? 'ok' : p >= 60 ? 'warn' : 'neutral');

function useScenes(ids) {
  const key = ids.join(',');
  const [scenes, setScenes] = useState({ map: {}, loading: true });
  useEffect(() => {
    let live = true;
    setScenes((s) => ({ ...s, loading: true }));
    Promise.allSettled(ids.map((id) => get(`/recommendations/scene/${id}`, { ttl: 60000 }))).then((res) => {
      if (!live) return;
      const map = {}; ids.forEach((id, i) => { if (res[i].status === 'fulfilled') map[id] = res[i].value; });
      setScenes({ map, loading: false });
    });
    return () => { live = false; };
  }, [key]);
  return scenes;
}

function SceneCard({ id, scene, fallback, match, children, isSource, checkbox }) {
  const file = scene && scene.files && scene.files[0];
  const fb = fallback || {};
  const title = (scene && scene.title) || fb.title || `Scene ${id}`;
  const conf = match ? pctOf(match.confidence) : null;
  return html`<div class=${`ss2-scene-card ${isSource ? 'is-source' : ''}`}>
    <${Thumb} src=${relativeUrl(scene && scene.paths && scene.paths.screenshot)} preview=${scenePreview(scene)} scrub=${scrubFor(id)} ratio="16 / 9" fallback="film" class="ss2-compare-thumb" />
    <div class="ss2-scene-card-head"><a class="ss2-compare-name" href=${`/scenes/${id}`} target="_blank" rel="noopener">${title}</a>${checkbox || null}</div>
    ${match ? html`<div class="ss2-row-wrap"><${Badge} tone=${tone(conf)}>${Math.round(conf)}% confidence<//>${match.reasoning && match.reasoning[0] ? html`<${Badge}>${match.reasoning[0]}<//>` : null}</div>` : null}
    <div class="ss2-facts">
      <${Fact} label="Studio">${scene && scene.studio ? html`<${ExtLink} href=${`/studios/${scene.studio.id}`}>${scene.studio.name}<//>` : fb.studio}<//>
      <${Fact} label="Performers">${scene && (scene.performers || []).length ? html`<${List} items=${scene.performers.map((p) => html`<${ExtLink} href=${`/performers/${p.id}`}>${p.name}<//>`)} />` : (fb.performers || []).join(', ')}<//>
      <${Fact} label="Date">${(scene && scene.date) || fb.date}<//>
      <${Fact} label="Duration">${fmtDuration((file && file.duration) || fb.duration) || 'N/A'}<//>
      <${Fact} label="File">${file ? `${file.width}×${file.height} · ${file.video_codec || 'N/A'} · ${bytes(file.size)}` : null}<//>
    </div>
    ${children}
  </div>`;
}

function DuplicateScenesDetail({ rec, busy, onDone }) {
  const d = rec.details || {};
  const sourceId = String(d.source_scene_id || d.scene_a_id || '');
  const sourceSummary = d.source_summary || d.scene_a_summary || {};
  const initial = useMemo(() => {
    const raw = Array.isArray(d.duplicate_matches) && d.duplicate_matches.length ? d.duplicate_matches : [{
      recommendation_id: rec.id, match_scene_id: String(d.scene_b_id || ''), confidence: d.confidence ?? rec.confidence, reasoning: d.reasoning || [], match_summary: d.match_summary || d.scene_b_summary || {} }];
    return raw.filter((m) => m && m.match_scene_id).map((m) => ({ ...m, recommendation_id: Number(m.recommendation_id), match_scene_id: String(m.match_scene_id), confidence: pctOf(m.confidence) }))
      .sort((a, b) => (b.confidence - a.confidence) || (b.recommendation_id - a.recommendation_id));
  }, [rec.id]);
  const [matches, setMatches] = useState(initial);
  const [selected, setSelected] = useState(() => new Set());
  const scenes = useScenes([sourceId, ...initial.map((m) => m.match_scene_id)]);
  const pending = rec.status === 'pending';
  const multiple = matches.length > 1;
  const chosen = multiple ? matches.filter((m) => selected.has(m.recommendation_id)) : matches;
  const top = matches[0];
  const titleOf = (id, summary) => ((scenes.map[id] && scenes.map[id].title) || (summary && summary.title) || `Scene ${id}`);
  const recIds = () => matches.map((m) => m.recommendation_id);
  const quoted = (t) => html`<p class="ss2-quote">“${t}”</p>`;

  const [keepMerge, merging] = useAction(async () => {
    if (!chosen.length) return;
    const ok = await confirm({ title: 'Merge into the source scene?', body: `Keep “${titleOf(sourceId, sourceSummary)}” and merge ${chosen.length} selected scene${chosen.length === 1 ? '' : 's'} into it. Unselected matches are marked not duplicates.`, confirmLabel: 'Keep and merge' });
    if (!ok) return;
    const selIds = chosen.map((m) => m.recommendation_id);
    try {
      await post('/recommendations/actions/merge-duplicate-scene-group', { source_scene_id: sourceId, selected_match_scene_ids: chosen.map((m) => m.match_scene_id), selected_recommendation_ids: selIds, unselected_recommendation_ids: recIds().filter((i) => !selIds.includes(i)) });
      toast({ tone: 'ok', message: 'Merged' }); onDone(rec.id);
    } catch (e) { toastError(e, 'Merge failed: '); }
  });
  const [deleteSource, deletingSource] = useAction(async () => {
    const ok = await confirm({ title: 'Permanently delete the source scene?', body: html`${quoted(titleOf(sourceId, sourceSummary))}<p>The scene and its file are deleted and all current duplicate matches for it are closed. This cannot be undone.</p>`, confirmLabel: 'Delete scene and file', danger: true });
    if (!ok) return;
    try { await post('/recommendations/actions/delete-duplicate-scene-group', { source_scene_id: sourceId, recommendation_ids: recIds(), delete_file: true }); toast({ tone: 'ok', message: 'Source scene deleted' }); onDone(rec.id); }
    catch (e) { toastError(e, 'Delete failed: '); }
  });
  const [deleteMatch, deletingMatch] = useAction(async (m) => {
    const ok = await confirm({ title: 'Permanently delete the matched scene?', body: html`${quoted(titleOf(m.match_scene_id, m.match_summary))}<p>The scene and its file are deleted. This cannot be undone.</p>`, confirmLabel: 'Delete scene and file', danger: true });
    if (!ok) return;
    try {
      const r = await post('/recommendations/actions/delete-duplicate-scene-match', { source_scene_id: sourceId, match_scene_id: m.match_scene_id, recommendation_id: m.recommendation_id, delete_file: true });
      if (!r || r.success !== true) throw new Error('Delete failed');
      const rest = matches.filter((x) => x.recommendation_id !== m.recommendation_id);
      toast({ tone: 'ok', message: rest.length ? 'Matched scene and its file deleted' : 'Matched scene deleted. No duplicate matches remain.' });
      if (!rest.length) onDone(rec.id); else { setMatches(rest); setSelected((s) => { const n = new Set(s); n.delete(m.recommendation_id); return n; }); }
    } catch (e) { toastError(e, 'Delete failed: '); }
  });
  const [keepMatch, keepingMatch] = useAction(async (m) => {
    const others = matches.filter((x) => x.recommendation_id !== m.recommendation_id);
    const ok = await confirm({ title: 'Keep this match and merge the source into it?', body: html`<p>Keep “${titleOf(m.match_scene_id, m.match_summary)}” and merge “${titleOf(sourceId, sourceSummary)}” into it.${others.length ? ' Any other matched scenes in this review will be deleted.' : ''}</p>`, confirmLabel: 'Keep match and merge', danger: others.length > 0 });
    if (!ok) return;
    try {
      const r = await post('/recommendations/actions/merge-source-into-duplicate-scene-match', { source_scene_id: sourceId, keeper_match_scene_id: m.match_scene_id, keeper_recommendation_id: m.recommendation_id, other_matches: others.map((o) => ({ recommendation_id: o.recommendation_id, scene_id: o.match_scene_id })) });
      if (!r || r.success !== true) throw new Error('Merge failed');
      const fails = Array.isArray(r.delete_failures) ? r.delete_failures : [];
      toast(fails.length ? { tone: 'warn', message: `Merged, but some other matches could not be deleted: ${fails.map((f) => `${titleOf(f.scene_id)}: ${f.error}`).join('; ')}` } : { tone: 'ok', message: 'Merged' });
      onDone(rec.id);
    } catch (e) { toastError(e, 'Merge failed: '); }
  });
  const [notDuplicates, dismissing] = useAction(async () => {
    try { await post('/recommendations/actions/dismiss-duplicate-scene-group', { recommendation_ids: recIds(), reason: 'Marked not duplicates' }); toast('Marked not duplicates'); onDone(rec.id); }
    catch (e) { toastError(e); }
  });
  const working = merging || deletingSource || deletingMatch || keepingMatch || dismissing || busy;

  const topConf = top ? top.confidence : pctOf(d.confidence ?? rec.confidence);
  const reasons = (top && Array.isArray(top.reasoning) && top.reasoning.length ? top.reasoning : d.reasoning) || [];
  return html`<div class="ss2-stack">
    <div class="ss2-row-wrap"><${Badge} tone=${tone(topConf)}>${Math.round(topConf)}% confidence<//>${reasons.map((r, i) => html`<${Badge} key=${i}>${r}<//>`)}
      <span class="ss2-muted ss2-small">${matches.length} possible duplicate${matches.length === 1 ? '' : 's'}</span></div>
    ${scenes.loading ? html`<${Skeleton} h=${200} r="14px" />` : null}
    <div class="ss2-dup-grid">
      <div class="ss2-dup-source"><h4 class="ss2-compare-title">Source scene</h4>
        <${SceneCard} id=${sourceId} scene=${scenes.map[sourceId]} fallback=${sourceSummary} isSource=${true}>
          ${pending ? html`<div class="ss2-card-actions"><${Button} variant="primary" icon="merge" busy=${merging} disabled=${working || (multiple && !chosen.length)} onClick=${keepMerge}>${multiple ? 'Keep + merge selected' : 'Keep + merge'}<//>
            <${Button} variant="danger" icon="trash" busy=${deletingSource} disabled=${working} onClick=${deleteSource}>Delete source<//></div>` : null}
        <//></div>
      <div class="ss2-dup-matches"><h4 class="ss2-compare-title">Possible matches</h4>
        ${matches.map((m) => html`<${SceneCard} key=${m.recommendation_id} id=${m.match_scene_id} scene=${scenes.map[m.match_scene_id]} fallback=${m.match_summary} match=${m}
          checkbox=${pending && multiple ? html`<${Checkbox} checked=${selected.has(m.recommendation_id)} onChange=${(on) => setSelected((s) => { const n = new Set(s); on ? n.add(m.recommendation_id) : n.delete(m.recommendation_id); return n; })}>Select<//>` : null}>
          ${pending ? html`<div class="ss2-card-actions"><${Button} variant="primary" size="sm" disabled=${working} onClick=${() => keepMatch(m)}>Keep match + merge source<//>
            <${Button} variant="danger" size="sm" disabled=${working} onClick=${() => deleteMatch(m)}>Delete match<//></div>` : null}
        <//>`)}</div>
    </div>
    ${pending ? html`<${ActionBar}><${Button} variant="secondary" icon="x" busy=${dismissing} disabled=${working} onClick=${notDuplicates}>Not duplicates<//><//>` : html`<${Card}>Status: <strong>${rec.status}</strong><//>`}
  </div>`;
}

registerDetail('duplicate_scenes', DuplicateScenesDetail);
