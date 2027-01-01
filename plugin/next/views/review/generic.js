// Fallback detail view for a recommendation type without its own module yet: the key facts plus Dismiss.
import { html } from '../../vendor/index.js';
import { Card, Button, Badge } from '../../ui/kit.js';
import { typeMeta } from '../registry.js';
import { titleCase } from '../../format.js';

function Value({ v }) {
  if (v == null || v === '') return html`<span class="ss2-muted">—</span>`;
  if (typeof v === 'boolean') return html`<span>${v ? 'Yes' : 'No'}</span>`;
  if (typeof v === 'object') return html`<pre class="ss2-mono ss2-pre">${JSON.stringify(v, null, 2)}</pre>`;
  return html`<span>${String(v)}</span>`;
}

export function GenericDetail({ rec, onDismiss, busy }) {
  const meta = typeMeta(rec.type);
  const d = rec.details || {};
  const entries = Object.entries(d).filter(([, v]) => v != null && v !== '').slice(0, 40);
  return html`<div class="ss2-stack">
    <${Card}><p class="ss2-muted">${meta.blurb}</p><//>
    <${Card}><dl class="ss2-kv">${entries.map(([k, v]) => html`<dt key=${k}>${titleCase(k)}</dt><dd key=${k + 'v'}><${Value} v=${v} /></dd>`)}</dl><//>
    <div class="ss2-row-wrap"><${Button} variant="danger" icon="x" busy=${busy} onClick=${onDismiss}>Dismiss<//></div>
  </div>`;
}
