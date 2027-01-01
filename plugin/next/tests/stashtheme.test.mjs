import test from 'node:test';
import assert from 'node:assert/strict';
import { parseColor, mix, luminance, deriveTokens } from '../ui/stashtheme.js';

test('computed colours are parsed', () => {
  assert.deepEqual(parseColor('rgb(32, 43, 51)'), [32, 43, 51, 1]);
  assert.deepEqual(parseColor('rgba(0, 0, 0, 0)'), [0, 0, 0, 0]);
  assert.deepEqual(parseColor('rgb(10 20 30 / 50%)'), [10, 20, 30, 0.5]);
  assert.deepEqual(parseColor('color(srgb 1 0 0)'), [255, 0, 0, 1]);
  assert.equal(parseColor('oklch(0.5 0.1 200)'), null);
  assert.equal(parseColor(''), null);
});

test('mixing and luminance', () => {
  assert.deepEqual(mix([0, 0, 0, 1], [100, 200, 50, 1], 0.5), [50, 100, 25, 1]);
  assert.ok(luminance([255, 255, 255]) > 0.99 && luminance([0, 0, 0]) < 0.01);
});

const stashDark = { bg: [32, 43, 51, 1], text: [245, 248, 250, 1], card: [48, 64, 77, 1], raised: [57, 75, 89, 1], link: [72, 175, 240, 1],
  primary: { bg: [19, 124, 189, 1], fg: [255, 255, 255, 1] }, success: [15, 153, 96, 1], warning: [217, 130, 43, 1], danger: [219, 55, 55, 1], info: [0, 0, 0, 0] };

test('Stash dark look maps onto the tokens', () => {
  const t = deriveTokens(stashDark);
  assert.equal(t.scheme, 'dark');
  assert.equal(t.vars['--ss2-bg'], 'rgba(32, 43, 51, 1)');
  assert.equal(t.vars['--ss2-surface'], 'rgba(48, 64, 77, 1)');
  assert.equal(t.vars['--ss2-surface-2'], 'rgba(57, 75, 89, 1)');
  assert.equal(t.vars['--ss2-accent-strong'], 'rgba(19, 124, 189, 1)');
  assert.equal(t.vars['--ss2-accent'], 'rgba(72, 175, 240, 1)');
  assert.equal(t.vars['--ss2-danger'], 'rgba(219, 55, 55, 1)');
});

test('a light Stash theme is detected and gets a light scheme', () => {
  const t = deriveTokens({ ...stashDark, bg: [240, 242, 245, 1], text: [30, 40, 50, 1], card: [255, 255, 255, 1], raised: [230, 234, 240, 1], link: [20, 100, 200, 1] });
  assert.equal(t.scheme, 'light');
  assert.equal(t.vars['--ss2-surface'], 'rgba(255, 255, 255, 1)');
});

test('an illegible link colour falls back to the primary colour, and unreadable pages give null', () => {
  const t = deriveTokens({ ...stashDark, link: [40, 50, 60, 1] }); // nearly the background colour
  assert.equal(t.vars['--ss2-accent'], 'rgba(19, 124, 189, 1)');
  assert.equal(deriveTokens({ ...stashDark, bg: null }), null);
  assert.equal(deriveTokens({ ...stashDark, text: [0, 0, 0, 0] }), null);
});

test('text that cannot be read on the background is not a usable Stash look', () => {
  assert.equal(deriveTokens({ ...stashDark, text: [13, 17, 23, 1], bg: [13, 17, 23, 1] }), null);
  assert.equal(deriveTokens({ ...stashDark, text: [0, 0, 0, 1], bg: [13, 17, 23, 1] }), null);
  assert.ok(deriveTokens(stashDark));
});
