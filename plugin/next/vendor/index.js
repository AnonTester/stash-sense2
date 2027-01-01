// Vendored Preact 10.24.3 (MIT) + hooks, and htm 3.1.1 (Apache-2.0); see the LICENSE-* files here.
// Re-exported from one place so the app imports `{ html, useState, ... } from './vendor/index.js'`.
import { h, render, Fragment, createContext, cloneElement, options } from './preact.js';
export * from './hooks.js';
import htm from './htm.js';

export const html = htm.bind(h);
export { h, render, Fragment, createContext, cloneElement, options };
