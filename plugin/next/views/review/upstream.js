// upstream_* recommendations (performer, tag, studio, scene changes).
// This view shows what changed upstream and supports dismissing. Applying a change (alias merging, name
// conflicts, relinking, creating missing performers/tags/studios) still lives in the classic layout and is
// one click away via "Apply in classic layout", which opens the same item.
import { html } from '../../vendor/index.js';
import { useAction } from '../../ui/hooks.js';
import { post } from '../../api.js';
import { Card, Button, Badge, Menu } from '../../ui/kit.js';
import { toast, toastError } from '../../ui/overlay.js';
import { registerDetail } from '../registry.js';
import { ExtLink, stashboxBase } from './common.js';

const show = (v) => {
  if (v == null || v === '') return html`<span class="ss2-muted">(empty)</span>`;
  if (Array.isArray(v)) return v.length ? v.map((x) => (typeof x === 'object' ? JSON.stringify(x) : String(x))).join(', ') : html`<span class="ss2-muted">(empty)</span>`;
  if (typeof v === 'object') return JSON.stringify(v);
  return String(v);
};

export function classicUrl(rec) {
  const u = new URL(location.href);
  u.search = '';
  u.searchParams.set('ui', 'classic');
  u.searchParams.set('tab', 'recommendations');
  u.searchParams.set('type', rec.type);
  u.searchParams.set('rec', String(rec.id));
  return u.toString();
}

function UpstreamDetail({ rec, busy, onDone }) {
  const d = rec.details || {};
  const pending = rec.status === 'pending';
  const changes = Array.isArray(d.changes) ? d.changes : [];
  const name = d.performer_name || d.tag_name || d.studio_name || d.scene_title || d.title || `Item ${rec.target_id}`;
  const base = stashboxBase(d.endpoint);
  const remoteId = d.stash_box_id || d.stashbox_id || d.stashbox_scene_id;
  const entityPath = rec.type === 'upstream_performer_changes' ? 'performers' : rec.type === 'upstream_tag_changes' ? 'tags' : rec.type === 'upstream_studio_changes' ? 'studios' : 'scenes';

  const [dismiss, dismissing] = useAction(async (permanent) => {
    try { await post(`/recommendations/${rec.id}/dismiss-upstream`, { reason: 'User dismissed', permanent: !!permanent }); toast(permanent ? 'Will not be shown again' : 'Dismissed'); onDone(rec.id); }
    catch (e) { toastError(e); }
  });

  return html`<div class="ss2-stack">
    <div class="ss2-row-wrap">
      ${d.endpoint_name ? html`<${Badge}>${d.endpoint_name}<//>` : null}
      ${d.upstream_status && d.upstream_status !== 'active' ? html`<${Badge} tone="warn">${d.upstream_status === 'merged' ? 'Merged upstream' : d.upstream_status === 'deleted' ? 'Deleted upstream' : d.upstream_status}<//>` : null}
      ${base && remoteId ? html`<${ExtLink} href=${`${base}/${entityPath}/${remoteId}`}>Open on ${d.endpoint_name || 'stash-box'}<//>` : null}
    </div>
    ${changes.length ? html`<${Card}><h4 class="ss2-card-title">What changed upstream</h4>
      <div class="ss2-table-wrap"><table class="ss2-table ss2-diff"><thead><tr><th>Field</th><th>Yours (local)</th><th>Upstream</th></tr></thead>
        <tbody>${changes.map((c, i) => html`<tr key=${i}><td><strong>${c.field_label || c.field}</strong></td><td>${show(c.local_value)}</td><td>${show(c.upstream_value)}</td></tr>`)}</tbody></table></div><//>`
      : html`<${Card}><p class="ss2-muted">Open this item in the classic layout to see the full comparison.</p><//>`}
    ${pending ? html`<div class="ss2-note">Choosing which fields to apply is done in the classic layout for now. It opens this same item.</div>
      <div class="ss2-actionbar">
        <a class="ss2-btn ss2-btn-primary" href=${classicUrl(rec)}><span class="ss2-btn-label">Apply in classic layout</span></a>
        <${Button} variant="secondary" icon="x" busy=${dismissing} disabled=${busy} onClick=${() => dismiss(false)}>Dismiss<//>
        <${Menu} label="More dismiss options" icon="more" items=${[{ label: 'Never show for this item', icon: 'x', onClick: () => dismiss(true) }]} />
      </div>` : html`<${Card}>Status: <strong>${rec.status}</strong><//>`}
  </div>`;
}

for (const t of ['upstream_performer_changes', 'upstream_tag_changes', 'upstream_studio_changes', 'upstream_scene_changes']) registerDetail(t, UpstreamDetail);
