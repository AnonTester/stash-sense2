// duplicate_performer: pick the performer to keep and merge the others into it.
import { html, useState } from '../../vendor/index.js';
import { useAction } from '../../ui/hooks.js';
import { post } from '../../api.js';
import { Card, Button, Badge, Thumb } from '../../ui/kit.js';
import { toast, toastError, confirm } from '../../ui/overlay.js';
import { relativeUrl } from '../../util.js';
import { registerDetail } from '../registry.js';
import { ExtLink } from './common.js';

function DuplicatePerformerDetail({ rec, busy, onDismiss, onDone }) {
  const d = rec.details || {};
  const performers = d.performers || [];
  const pending = rec.status === 'pending';
  const suggested = performers.find((p) => p.is_suggested_keeper);
  const [keeper, setKeeper] = useState(String((suggested || performers[0] || {}).id || ''));

  const [merge, merging] = useAction(async () => {
    const others = performers.filter((p) => String(p.id) !== keeper);
    const keep = performers.find((p) => String(p.id) === keeper);
    const ok = await confirm({
      title: 'Merge performers?',
      body: `Everything from ${others.map((p) => p.name).join(', ')} moves to ${keep ? keep.name : 'the keeper'}, then the duplicate${others.length > 1 ? 's are' : ' is'} deleted. This cannot be undone.`,
      confirmLabel: 'Merge', danger: true,
    });
    if (!ok) return;
    try {
      await post('/recommendations/actions/merge-performers', { destination_id: keeper, source_ids: others.map((p) => String(p.id)) });
      try { await post(`/recommendations/${rec.id}/resolve`, { action: 'merged', details: { keeper_id: keeper } }); }
      catch (e) {
        // Stash's destroy hook can remove the recommendation before this lands; the merge itself succeeded.
        if (!/not found|404/i.test(String(e.message || e))) throw e;
      }
      toast({ tone: 'ok', message: 'Performers merged' });
      onDone(rec.id);
    } catch (e) { toastError(e, 'Merge failed: '); }
  });

  return html`<div class="ss2-stack">
    <p class="ss2-muted">These performers share the StashDB ID
      <${ExtLink} href=${`https://stashdb.org/performers/${d.stash_id}`}><span class="ss2-mono">${String(d.stash_id || '').slice(0, 8)}…</span><//>.
      The one with the most content is suggested as the keeper.</p>
    <div class="ss2-keepers" role="radiogroup" aria-label="Performer to keep">
      ${performers.map((p) => html`<label key=${p.id} class=${`ss2-keeper ${String(p.id) === keeper ? 'is-selected' : ''}`}>
        <input type="radio" name="keeper" value=${String(p.id)} checked=${String(p.id) === keeper} disabled=${!pending} onChange=${() => setKeeper(String(p.id))} />
        <${Thumb} src=${p.image_path ? relativeUrl(p.image_path) : null} ratio="3 / 4" fallback="user" />
        <div class="ss2-keeper-body">
          <div class="ss2-keeper-name"><a href=${`/performers/${p.id}`} target="_blank" rel="noopener" onClick=${(e) => e.stopPropagation()}>${p.name || 'Unknown'}</a>
            ${p.is_suggested_keeper ? html`<${Badge} tone="ok">Suggested<//>` : null}</div>
          <div class="ss2-muted ss2-small">${p.scene_count} scenes · ${p.image_count} images · ${p.gallery_count} galleries</div>
          <div class="ss2-keeper-pick">${String(p.id) === keeper ? 'Keep this one' : 'Merge into the keeper'}</div>
        </div></label>`)}
    </div>
    ${pending ? html`<div class="ss2-actionbar">
      <${Button} variant="primary" icon="merge" busy=${merging} disabled=${busy || !keeper} onClick=${merge}>Merge performers<//>
      <${Button} variant="secondary" icon="x" disabled=${merging} busy=${busy} onClick=${() => onDismiss()}>Dismiss<//>
    </div>` : html`<${Card}>Status: <strong>${rec.status}</strong><//>`}
  </div>`;
}

registerDetail('duplicate_performer', DuplicatePerformerDetail);
