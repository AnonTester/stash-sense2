// One modal manager for the whole app (the classic UI had three incompatible ones): a stack with focus
// trapping, Esc/backdrop to close, and a bottom-sheet presentation on phones (pure CSS). Plus toasts.
import { html, useState, useEffect, useRef } from '../vendor/index.js';
import { Icon } from './icons.js';

// ---------- modal stack ----------

let modals = [];           // { id, render(close), title, size, dismissible, resolve }
const listeners = new Set();
let nextId = 1;
const emit = () => listeners.forEach((l) => l());

export function openModal({ title, size = 'md', dismissible = true, render }) {
  return new Promise((resolve) => {
    const id = nextId++;
    const close = (value) => {
      modals = modals.filter((m) => m.id !== id);
      emit();
      resolve(value);
    };
    modals = [...modals, { id, title, size, dismissible, render, close }];
    emit();
  });
}

export function closeAllModals() {
  modals.forEach((m) => m.close(undefined));
}

// confirm({title, body, confirmLabel, danger}) -> Promise<boolean>
export function confirm({ title, body, confirmLabel = 'Confirm', cancelLabel = 'Cancel', danger = false }) {
  return openModal({
    title, size: 'sm',
    render: (close) => html`
      <div class="ss2-modal-body">${typeof body === 'string' ? html`<p>${body}</p>` : body}</div>
      <div class="ss2-modal-actions">
        <button class="ss2-btn ss2-btn-ghost" onClick=${() => close(false)}>${cancelLabel}</button>
        <button class=${`ss2-btn ${danger ? 'ss2-btn-danger' : 'ss2-btn-primary'}`} autofocus onClick=${() => close(true)}>${confirmLabel}</button>
      </div>`,
  }).then((v) => v === true);
}

function Modal({ modal, top }) {
  const ref = useRef(null);
  useEffect(() => {
    const prev = document.activeElement;
    const el = ref.current;
    const focusable = () => [...el.querySelectorAll('button, [href], input, select, textarea, [tabindex]:not([tabindex="-1"])')].filter((n) => !n.disabled);
    const first = el.querySelector('[autofocus]') || focusable()[0] || el;
    first.focus({ preventScroll: true });
    const onKey = (e) => {
      if (!top) return;
      if (e.key === 'Escape' && modal.dismissible) { e.stopPropagation(); modal.close(undefined); }
      if (e.key === 'Tab') {
        const f = focusable();
        if (!f.length) return;
        const a = f[0], z = f[f.length - 1];
        if (e.shiftKey && document.activeElement === a) { e.preventDefault(); z.focus(); }
        else if (!e.shiftKey && document.activeElement === z) { e.preventDefault(); a.focus(); }
      }
    };
    document.addEventListener('keydown', onKey, true);
    return () => { document.removeEventListener('keydown', onKey, true); if (prev && prev.focus) prev.focus({ preventScroll: true }); };
  }, []);
  return html`
    <div class="ss2-backdrop" onMouseDown=${(e) => { if (e.target === e.currentTarget && modal.dismissible) modal.close(undefined); }}>
      <div class=${`ss2-modal ss2-modal-${modal.size}`} role="dialog" aria-modal="true" aria-label=${modal.title || 'Dialog'} tabindex="-1" ref=${ref}>
        <div class="ss2-modal-head">
          <h2>${modal.title}</h2>
          ${modal.dismissible ? html`<button class="ss2-icon-btn" aria-label="Close" onClick=${() => modal.close(undefined)}><${Icon} name="x" /></button>` : null}
        </div>
        <div class="ss2-modal-scroll">${modal.render(modal.close)}</div>
      </div>
    </div>`;
}

export function ModalHost() {
  const [, force] = useState(0);
  useEffect(() => { const l = () => force((n) => n + 1); listeners.add(l); return () => listeners.delete(l); }, []);
  return html`${modals.map((m, i) => html`<${Modal} key=${m.id} modal=${m} top=${i === modals.length - 1} />`)}`;
}

// ---------- toasts ----------

let toasts = [];
const toastListeners = new Set();
let toastId = 1;
const emitToasts = () => toastListeners.forEach((l) => l());

// toast('Saved') | toast({ message, tone: 'ok'|'error'|'info', action: { label, onClick }, timeout })
export function toast(input) {
  const t = typeof input === 'string' ? { message: input } : input;
  const id = toastId++;
  const item = { id, tone: 'info', timeout: t.tone === 'error' ? 8000 : 4500, ...t };
  toasts = [...toasts.slice(-3), item];
  emitToasts();
  if (item.timeout > 0) setTimeout(() => dismissToast(id), item.timeout);
  return id;
}
export const toastError = (err, prefix = '') => toast({ tone: 'error', message: `${prefix}${err && err.message ? err.message : err}` });
export function dismissToast(id) { toasts = toasts.filter((t) => t.id !== id); emitToasts(); }

export function ToastHost() {
  const [, force] = useState(0);
  useEffect(() => { const l = () => force((n) => n + 1); toastListeners.add(l); return () => toastListeners.delete(l); }, []);
  return html`<div class="ss2-toasts" role="status" aria-live="polite">
    ${toasts.map((t) => html`<div class=${`ss2-toast ss2-toast-${t.tone}`} key=${t.id}>
      <span>${t.message}</span>
      ${t.action ? html`<button class="ss2-toast-action" onClick=${() => { dismissToast(t.id); t.action.onClick(); }}>${t.action.label}</button>` : null}
      <button class="ss2-icon-btn ss2-toast-x" aria-label="Dismiss" onClick=${() => dismissToast(t.id)}><${Icon} name="x" size=${16} /></button>
    </div>`)}
  </div>`;
}
