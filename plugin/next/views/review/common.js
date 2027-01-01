// Small presentational helpers shared by the per-type detail views.
import { html } from '../../vendor/index.js';
import { relativeUrl } from '../../util.js';

export const stashboxBase = (endpoint) => String(endpoint || '').replace(/\/graphql$/, '');

export function ExtLink({ href, children }) {
  if (!href) return html`<span>${children}</span>`;
  return html`<a class="ss2-link" href=${href} target="_blank" rel="noopener noreferrer">${children}</a>`;
}

// Joins link-ish nodes with commas.
export function List({ items }) {
  const nodes = items.filter(Boolean);
  return nodes.map((n, i) => html`<span key=${i}>${i ? ', ' : ''}${n}</span>`);
}

export function Fact({ label, children }) {
  if (children == null || children === '' || children === false) return null;
  return html`<div class="ss2-fact"><span class="ss2-fact-label">${label}</span><span class="ss2-fact-value">${children}</span></div>`;
}

export const scenePreview = (scene) => relativeUrl(scene && scene.paths && scene.paths.preview) || null;
export const sceneImg = (scene) => relativeUrl(scene && scene.paths && scene.paths.screenshot);
