// Shared building blocks for the upstream-change detail views: per-field choice cards, list (alias/URL) merging,
// the quick-select bar and the name-conflict dialog.
import { html, useState } from '../../vendor/index.js';
import { Icon } from '../../ui/icons.js';
import { Button, Badge, Card, Checkbox } from '../../ui/kit.js';
import { openModal } from '../../ui/overlay.js';
import { applyChoice, displayText, formatFieldValue } from './upstreamlogic.js';

const Empty = () => html`<span class="ss2-muted">(empty)</span>`;
const SOURCE_LABEL = { both: 'both', 'local-only': 'yours', 'upstream-only': 'upstream' };
const SOURCE_TONE = { both: 'neutral', 'local-only': 'info', 'upstream-only': 'accent' };

export function CompareField({ change, row, onChange, normalize, aliasOption }) {
  const type = change.merge_type || 'simple';
  const label = change.field_label || change.field;
  const readonly = type === 'readonly';
  const shown = (side) => { const v = change[`${side}_display`] || change[`${side}_value`]; return formatFieldValue(v) === '(empty)' ? null : displayText(v, change.field, normalize); };
  const hasDisplay = !!(change.local_display || change.upstream_display);
  const pick = (choice) => onChange(applyChoice(change, row, choice, normalize));
  const Opt = ({ side, name }) => html`<button type="button" class=${`ss2-fd-opt ${row.choice === side ? 'is-selected' : ''}`} disabled=${readonly} aria-pressed=${row.choice === side} onClick=${() => pick(side)}>
    <span class="ss2-fd-opt-k"><span class="ss2-fd-radio" aria-hidden="true">${row.choice === side ? html`<${Icon} name="check" size=${14} />` : null}</span>${name}</span>
    <span class="ss2-fd-opt-v">${shown(side) || html`<${Empty} />`}</span></button>`;
  return html`<section class="ss2-fd" aria-label=${label}>
    <h4 class="ss2-fd-label">${label}${readonly ? html` <${Badge}>read only<//>` : null}</h4>
    <div class="ss2-fd-choices"><${Opt} side="local" name="Yours" /><${Opt} side="upstream" name="Upstream" /></div>
    ${change.prefer_local ? html`<p class="ss2-muted ss2-small ss2-fd-note">Prefer Western Names is on: keeping "${shown('local')}" as the name and adding "${shown('upstream')}" as an alias. Choose Upstream to override.</p>` : null}
    ${readonly ? null : html`<label class="ss2-fd-result"><span class="ss2-fd-opt-k">Result${row.choice === 'custom' ? ' (edited)' : ''}</span>
      ${type === 'text' && !hasDisplay
        ? html`<textarea class="ss2-input ss2-textarea" rows="3" value=${row.text} onInput=${(e) => onChange({ ...row, choice: 'custom', text: e.currentTarget.value })}></textarea>`
        : html`<input class="ss2-input" type="text" value=${row.text} readOnly=${hasDisplay} onInput=${(e) => onChange({ ...row, choice: 'custom', text: e.currentTarget.value })} />`}</label>`}
    ${aliasOption ? html`<${Checkbox} checked=${row.addAlias} onChange=${(on) => onChange({ ...row, addAlias: on })}>Keep the other name as an alias<//>` : null}
  </section>`;
}

export function ListField({ change, row, onChange }) {
  const label = change.field_label || change.field;
  const isUrl = change.field === 'urls';
  const [adding, setAdding] = useState(false);
  const [draft, setDraft] = useState('');
  const toggle = (i, on) => onChange({ ...row, items: row.items.map((it, k) => (k === i ? { ...it, checked: on } : it)) });
  const add = () => {
    const v = draft.trim(); if (!v) return;
    if (!row.items.some((it) => it.value.toLowerCase() === v.toLowerCase())) onChange({ ...row, items: [...row.items, { value: v, source: 'both', custom: true, checked: true }] });
    setDraft(''); setAdding(false);
  };
  const count = row.items.filter((it) => it.checked).length;
  return html`<section class="ss2-fd" aria-label=${label}>
    <h4 class="ss2-fd-label">${label} <span class="ss2-muted ss2-small">${count} of ${row.items.length} kept</span></h4>
    <ul class="ss2-fd-list">${row.items.map((it, i) => html`<li key=${it.value} class="ss2-fd-item"><${Checkbox} checked=${it.checked} onChange=${(on) => toggle(i, on)}><span class="ss2-fd-item-v">${it.value}</span><//>
      <${Badge} tone=${it.custom ? 'ok' : SOURCE_TONE[it.source]}>${it.custom ? 'added' : SOURCE_LABEL[it.source]}<//></li>`)}</ul>
    ${adding ? html`<div class="ss2-row"><input class="ss2-input" type="text" autofocus placeholder=${isUrl ? 'https://…' : 'New alias'} value=${draft} onInput=${(e) => setDraft(e.currentTarget.value)}
        onKeyDown=${(e) => { if (e.key === 'Enter') { e.preventDefault(); add(); } else if (e.key === 'Escape') setAdding(false); }} />
      <${Button} variant="primary" size="sm" onClick=${add}>Add<//><${Button} variant="ghost" size="sm" onClick=${() => { setAdding(false); setDraft(''); }}>Cancel<//></div>`
      : html`<${Button} variant="ghost" size="sm" icon="plus" onClick=${() => setAdding(true)}>${isUrl ? 'Add a URL' : 'Add an alias'}<//>`}
  </section>`;
}

export function FieldList({ changes, rows, setRows, normalize, aliasOnName = true }) {
  const set = (i, row) => setRows((rs) => rs.map((r, k) => (k === i ? row : r)));
  return html`<div class="ss2-stack">${changes.map((c, i) => (rows[i].kind === 'list'
    ? html`<${ListField} key=${c.field} change=${c} row=${rows[i]} onChange=${(r) => set(i, r)} />`
    : html`<${CompareField} key=${c.field} change=${c} row=${rows[i]} normalize=${normalize} aliasOption=${aliasOnName && (c.merge_type || 'simple') === 'name' && c.field === 'name'} onChange=${(r) => set(i, r)} />`))}</div>`;
}

export function QuickBar({ onKeep, onAccept }) {
  return html`<div class="ss2-row-wrap ss2-quickbar"><span class="ss2-muted ss2-small">For every field:</span>
    <${Button} size="sm" variant="secondary" onClick=${onKeep}>Keep mine<//><${Button} size="sm" variant="secondary" onClick=${onAccept}>Take upstream<//></div>`;
}

/** Same-named performer found: skip, merge it into this one, or update the other fields only. */
export function NameConflict({ current, conflict, close }) {
  const Card1 = ({ label, p, id }) => html`<div class="ss2-conflict-card"><div class="ss2-muted ss2-small">${label}</div><strong>${p.name || 'Unknown'}</strong>
    ${p.disambiguation ? html`<div class="ss2-muted ss2-small">${p.disambiguation}</div>` : null}
    <div class="ss2-muted ss2-small">ID ${id}${p.scene_count != null ? ` · ${p.scene_count} scenes` : ''}</div>
    <a class="ss2-link" href=${`/performers/${id}`} target="_blank" rel="noopener">View in Stash</a></div>`;
  return html`<div class="ss2-modal-body ss2-stack">
    <p>A performer with this name already exists. You can update the other fields without merging, merge that performer into this one (its scenes move here and it is deleted), or skip.</p>
    <div class="ss2-conflict"><${Card1} label="This performer" p=${current} id=${current.id} /><${Card1} label="Existing performer" p=${conflict} id=${conflict.id} /></div>
    <div class="ss2-modal-actions"><${Button} variant="ghost" onClick=${() => close('skip')}>Skip<//>
      <${Button} variant="danger" onClick=${() => close('merge')}>Merge and continue<//>
      <${Button} variant="primary" onClick=${() => close('update')}>Update fields only<//></div></div>`;
}

export const askNameConflict = (current, conflict) => openModal({ title: 'Name conflict', size: 'md', render: (close) => html`<${NameConflict} current=${current} conflict=${conflict} close=${close} />` });

export function Notice({ tone = 'warn', children }) { return html`<div class=${`ss2-note ss2-note-${tone}`} role="status">${children}</div>`; }
export { Card };
