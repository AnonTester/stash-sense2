// scene_fingerprint_match ("Scene Stash-Box Tagger"): link a local scene to the stash-box scene it matches.
import { html } from '../../vendor/index.js';
import { useApi, useAction } from '../../ui/hooks.js';
import { post } from '../../api.js';
import { Card, Button, Badge, Thumb, Skeleton, ActionBar } from '../../ui/kit.js';
import { toast, toastError } from '../../ui/overlay.js';
import { duration as fmtDuration } from '../../format.js';
import { registerDetail } from '../registry.js';
import { dismissRec } from './actions.js';
import { scrubFor } from '../../scrub.js';
import { ExtLink, List, Fact, stashboxBase, sceneImg, scenePreview } from './common.js';

function Side({ title, img, preview, scrub, scene, children }) {
  return html`<div class="ss2-compare-side"><h4 class="ss2-compare-title">${title}</h4>
    <${Thumb} src=${img} preview=${preview} scrub=${scrub} ratio="16 / 9" fallback="film" class="ss2-compare-thumb" />
    ${scene}<div class="ss2-facts">${children}</div></div>`;
}

function FingerprintDetail({ rec, busy, onDismiss, onDone }) {
  const d = rec.details || {};
  const pending = rec.status === 'pending';
  const sceneId = String(d.local_scene_id || '');
  const local = useApi(sceneId ? `/recommendations/scene/${sceneId}` : null, { ttl: 60000 });
  const ls = local.data;
  const base = stashboxBase(d.endpoint);
  const entity = (type, id) => (base && id ? `${base}/${type}/${encodeURIComponent(String(id))}` : '');
  const upPerformers = Array.isArray(d.stashbox_performer_links) ? d.stashbox_performer_links : (d.stashbox_performers || []).map((name) => ({ id: null, name }));
  const remoteDuration = d.canonical_duration_remote
    ? html`${fmtDuration(d.canonical_duration_remote)} ${d.canonical_duration_submissions ? html`<span class="ss2-muted">(most submitted, ${d.canonical_duration_submissions} submissions)</span>` : null}`
    : (d.duration_remote ? fmtDuration(d.duration_remote) : 'N/A');

  const [accept, accepting] = useAction(async () => {
    try {
      const result = await post('/recommendations/actions/accept-fingerprint-match', {
        recommendation_id: rec.id, scene_id: d.local_scene_id, endpoint: d.endpoint, stash_id: d.stashbox_scene_id,
      });
      toast({ tone: result && result.metadata_applied === false ? 'warn' : 'ok',
        message: result && result.metadata_applied === false ? 'Linked. Metadata needs manual review in Upstream scene changes.' : 'Match accepted' });
      onDone(rec.id, (result && result.auto_dismissed_rec_ids) || []);
    } catch (e) { toastError(e, 'Could not accept: '); }
  });

  const fps = d.matching_fingerprints || [];
  return html`<div class="ss2-stack">
    <div class="ss2-row-wrap">
      <${Badge} tone=${d.high_confidence ? 'ok' : 'warn'}>${d.high_confidence ? 'High confidence' : 'Review recommended'}<//>
      ${d.duration_mismatch ? html`<${Badge} tone="warn">Duration mismatch<//>` : null}
      ${!pending ? html`<${Badge}>${rec.status}${rec.resolution_action ? ` (${rec.resolution_action})` : ''}<//>` : null}
    </div>
    ${d.duration_mismatch ? html`<div class="ss2-note ss2-note-warn">${`The local file is ${d.duration_local ? fmtDuration(d.duration_local) : 'unknown'}, but this scene's typical duration is ${d.canonical_duration_remote ? fmtDuration(d.canonical_duration_remote) : 'unknown'}${d.canonical_duration_submissions ? ` (${d.canonical_duration_submissions} submissions)` : ''}. It may be a different cut of the same scene.`}</div>` : null}

    <div class="ss2-compare">
      <${Side} title="Your scene" img=${sceneImg(ls)} preview=${scenePreview(ls)} scrub=${scrubFor(sceneId)} scene=${html`<a class="ss2-compare-name" href=${`/scenes/${sceneId}`} target="_blank" rel="noopener">${d.local_scene_title || 'Unknown'}</a>`}>
        ${local.loading && !ls ? html`<${Skeleton} h=${14} />` : null}
        <${Fact} label="Studio">${ls && ls.studio ? html`<${ExtLink} href=${`/studios/${ls.studio.id}`}>${ls.studio.name}<//>` : null}<//>
        <${Fact} label="Performers">${ls && (ls.performers || []).length ? html`<${List} items=${ls.performers.map((p) => html`<${ExtLink} href=${`/performers/${p.id}`}>${p.name}<//>`)} />` : null}<//>
        <${Fact} label="Date">${ls && ls.date}<//>
        <${Fact} label="Duration">${d.duration_local ? fmtDuration(d.duration_local) : 'N/A'}<//>
        <${Fact} label="Fingerprints">${d.total_local_fingerprints}<//>
      <//>
      <${Side} title="Stash-box match" img=${d.stashbox_cover_url} scene=${html`<${ExtLink} href=${`${base}/scenes/${d.stashbox_scene_id}`}>${d.stashbox_scene_title || 'Unknown'}<//>`}>
        <${Fact} label="Studio">${d.stashbox_studio ? html`<${ExtLink} href=${entity('studios', d.stashbox_studio_id)}>${d.stashbox_studio}<//>` : null}<//>
        <${Fact} label="Performers">${upPerformers.length ? html`<${List} items=${upPerformers.map((p) => html`<${ExtLink} href=${entity('performers', p.id)}>${p.name}<//>`)} />` : null}<//>
        <${Fact} label="Date">${d.stashbox_date}<//>
        <${Fact} label="Duration">${remoteDuration}<//>
        <${Fact} label="Endpoint"><${ExtLink} href=${`${base}/scenes/${d.stashbox_scene_id}`}>${d.endpoint_name || d.endpoint}<//><//>
      <//>
    </div>

    <${Card}>
      <h4 class="ss2-card-title">Fingerprint comparison</h4>
      <div class="ss2-table-wrap"><table class="ss2-table"><thead><tr><th>Type</th><th>Hash</th><th>Duration</th><th>Submissions</th></tr></thead>
        <tbody>${fps.map((fp, i) => html`<tr key=${i}><td><${Badge} tone=${fp.algorithm === 'PHASH' ? 'warn' : 'ok'}>${fp.algorithm}<//></td><td class="ss2-mono ss2-hash">${fp.hash}</td>
          <td>${fp.duration ? fmtDuration(fp.duration) : 'N/A'}</td><td>${fp.submissions || 0}</td></tr>`)}</tbody></table></div>
      <p class="ss2-muted ss2-small"><strong>${d.match_count}/${d.total_local_fingerprints}</strong> fingerprints match (${d.match_percentage}%)
        · ${d.duration_agreement ? 'duration agrees' : html`<span class="ss2-warn-text">duration differs</span>`}</p>
    <//>

    ${pending ? html`<${ActionBar}>
      <${Button} variant="primary" icon="check" busy=${accepting} disabled=${busy} onClick=${accept}>Accept match<//>
      <${Button} variant="secondary" icon="x" disabled=${accepting} busy=${busy} onClick=${() => onDismiss()}>Dismiss<//>
    <//>` : null}
  </div>`;
}

registerDetail('scene_fingerprint_match', FingerprintDetail);
