// duplicate_scene_files: one scene with several files; keep one and delete the rest.
import { html, useState } from '../../vendor/index.js';
import { useAction } from '../../ui/hooks.js';
import { post } from '../../api.js';
import { Card, Button, Badge } from '../../ui/kit.js';
import { toast, toastError, confirm } from '../../ui/overlay.js';
import { registerDetail } from '../registry.js';

function DuplicateFilesDetail({ rec, busy, onDismiss, onDone }) {
  const d = rec.details || {};
  const files = d.files || [];
  const pending = rec.status === 'pending';
  const suggested = files.find((f) => f.is_suggested_keeper) || files[0];
  const [keeper, setKeeper] = useState(String(suggested ? suggested.id : ''));

  const [del, deleting] = useAction(async () => {
    const toDelete = files.filter((f) => String(f.id) !== keeper).map((f) => String(f.id));
    if (!keeper || !toDelete.length) return;
    const ok = await confirm({
      title: `Delete ${toDelete.length} file${toDelete.length === 1 ? '' : 's'}?`,
      body: html`<p>The selected file is kept; the others are removed from disk and cannot be restored.</p>
        <ul class="ss2-plain-list">${files.filter((f) => String(f.id) !== keeper).map((f) => html`<li key=${f.id} class="ss2-mono ss2-small">${f.path}</li>`)}</ul>`,
      confirmLabel: 'Delete files', danger: true,
    });
    if (!ok) return;
    const resolveDetails = { kept_file_id: keeper, deleted_file_ids: toDelete };
    try {
      await post('/recommendations/actions/delete-scene-files', { scene_id: rec.target_id, file_ids_to_delete: toDelete, keep_file_id: keeper, all_file_ids: files.map((f) => String(f.id)) });
      await post(`/recommendations/${rec.id}/resolve`, { action: 'deleted', details: resolveDetails });
      toast({ tone: 'ok', message: 'Files deleted' });
      onDone(rec.id);
    } catch (e) {
      const msg = String(e.message || '');
      if (msg.includes('no rows in result set') || msg.includes('not found')) {
        try {
          await post(`/recommendations/${rec.id}/resolve`, { action: 'deleted', details: { ...resolveDetails, note: 'Files already deleted' } });
          toast({ tone: 'ok', message: 'Already deleted, marked as resolved' });
          onDone(rec.id);
          return;
        } catch { /* fall through to the error toast */ }
      }
      toastError(e, 'Delete failed: ');
    }
  });

  return html`<div class="ss2-stack">
    <div class="ss2-row-wrap"><a class="ss2-link" href=${`/scenes/${rec.target_id}`} target="_blank" rel="noopener">Open scene in Stash</a>
      ${d.studio && d.studio.name ? html`<span class="ss2-muted">· ${d.studio.name}</span>` : null}</div>
    <div class="ss2-row-wrap"><${Badge}>Total ${d.total_size_formatted}<//><${Badge} tone="ok">Potential savings ${d.potential_savings_formatted}<//></div>
    <div class="ss2-keepers ss2-keepers-wide" role="radiogroup" aria-label="File to keep">
      ${files.map((f) => html`<label key=${f.id} class=${`ss2-keeper ss2-keeper-file ${String(f.id) === keeper ? 'is-selected' : ''}`}>
        <input type="radio" name="keeper-file" value=${String(f.id)} checked=${String(f.id) === keeper} disabled=${!pending} onChange=${() => setKeeper(String(f.id))} />
        <div class="ss2-keeper-body">
          <div class="ss2-keeper-name">${f.basename} ${f.is_suggested_keeper ? html`<${Badge} tone="ok">Best quality<//>` : null}</div>
          <div class="ss2-row-wrap ss2-muted ss2-small"><span>${f.resolution}</span><span>${f.video_codec}</span><span>${f.size_formatted}</span><span>${f.duration_formatted}</span></div>
          <div class="ss2-mono ss2-small ss2-faint-text ss2-path">${f.path}</div>
          <div class="ss2-keeper-pick">${String(f.id) === keeper ? 'Keep this file' : 'Delete'}</div>
        </div></label>`)}
    </div>
    ${pending ? html`<div class="ss2-actionbar">
      <${Button} variant="danger" icon="trash" busy=${deleting} disabled=${busy || files.length < 2} onClick=${del}>Delete other files<//>
      <${Button} variant="secondary" icon="x" disabled=${deleting} busy=${busy} onClick=${() => onDismiss()}>Dismiss<//>
    </div>` : html`<${Card}>Status: <strong>${rec.status}</strong><//>`}
  </div>`;
}

registerDetail('duplicate_scene_files', DuplicateFilesDetail);
