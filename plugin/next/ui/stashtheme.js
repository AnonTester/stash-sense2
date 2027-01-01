// "Stash theme": derive this app's colour tokens from what Stash itself is showing (its own or a custom theme),
// so the dashboard matches whatever look the user configured. Pure colour maths is separate from the DOM probing.

/** Parses computed colours: rgb()/rgba() and color(srgb r g b / a). Returns [r,g,b,a] (0-255, a 0-1) or null. */
export function parseColor(str) {
  if (!str) return null;
  let m = String(str).match(/^rgba?\(\s*([\d.]+)[ ,]+([\d.]+)[ ,]+([\d.]+)(?:\s*[,/]\s*([\d.]+%?))?\s*\)$/);
  if (m) return [+m[1], +m[2], +m[3], m[4] === undefined ? 1 : (String(m[4]).endsWith('%') ? parseFloat(m[4]) / 100 : +m[4])];
  m = String(str).match(/^color\(srgb\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)(?:\s*\/\s*([\d.]+%?))?\s*\)$/);
  if (m) return [+m[1] * 255, +m[2] * 255, +m[3] * 255, m[4] === undefined ? 1 : (String(m[4]).endsWith('%') ? parseFloat(m[4]) / 100 : +m[4])];
  return null;
}

const solid = (c) => !!c && c[3] > 0.05;
const css = (c, a) => `rgba(${Math.round(c[0])}, ${Math.round(c[1])}, ${Math.round(c[2])}, ${a === undefined ? 1 : a})`;
/** t of `b` mixed into `a`. */
export const mix = (a, b, t) => [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t, 1];
export function luminance(c) {
  const f = (v) => { const s = v / 255; return s <= 0.03928 ? s / 12.92 : ((s + 0.055) / 1.055) ** 2.4; };
  return 0.2126 * f(c[0]) + 0.7152 * f(c[1]) + 0.0722 * f(c[2]);
}
const contrast = (a, b) => { const [hi, lo] = [luminance(a), luminance(b)].sort((x, y) => y - x); return (hi + 0.05) / (lo + 0.05); };

/**
 * sample: parsed colours {bg, text, card, raised, link, primary:{bg,fg}, success, warning, danger, info} (any may be missing).
 * Returns {vars, scheme} or null when the page background/text cannot be read.
 */
export function deriveTokens(s) {
  const bg = s.bg; const text = s.text;
  if (!solid(bg) || !solid(text)) return null;
  if (contrast(text, bg) < 4.5) return null; // unreadable text on this background: not a usable look, use the built-in theme
  const dark = luminance(bg) < 0.4;
  const surface = solid(s.card) && contrast(s.card, bg) > 1.02 ? s.card : mix(bg, text, 0.06);
  const surface2 = solid(s.raised) && contrast(s.raised, surface) > 1.02 ? s.raised : mix(surface, text, 0.06);
  const surface3 = mix(surface2, text, 0.09);
  const primary = solid(s.primary && s.primary.bg) ? s.primary.bg : (dark ? [109, 125, 255, 1] : [47, 65, 212, 1]);
  const primaryFg = solid(s.primary && s.primary.fg) ? s.primary.fg : [255, 255, 255, 1];
  // Links/accents are text on the page background: use the theme's link colour when it is legible, else the primary colour.
  const accent = solid(s.link) && contrast(s.link, bg) >= 3 ? s.link : (contrast(primary, bg) >= 3 ? primary : mix(primary, text, 0.4));
  const status = (c, fallback) => (solid(c) ? c : fallback);
  const ok = status(s.success, [76, 195, 138, 1]); const warn = status(s.warning, [230, 180, 80, 1]);
  const danger = status(s.danger, [255, 123, 114, 1]); const info = status(s.info, accent);
  const vars = {
    '--ss2-bg': css(bg), '--ss2-surface': css(surface), '--ss2-surface-2': css(surface2), '--ss2-surface-3': css(surface3),
    '--ss2-border': css(mix(bg, text, 0.16)), '--ss2-border-strong': css(mix(bg, text, 0.28)),
    '--ss2-text': css(text), '--ss2-muted': css(mix(bg, text, 0.68)), '--ss2-faint': css(mix(bg, text, 0.45)),
    '--ss2-accent': css(accent), '--ss2-accent-strong': css(primary), '--ss2-accent-bg': css(accent, 0.16), '--ss2-accent-fg': css(primaryFg),
    '--ss2-ok': css(ok), '--ss2-ok-bg': css(ok, 0.16), '--ss2-warn': css(warn), '--ss2-warn-bg': css(warn, 0.16),
    '--ss2-danger': css(danger), '--ss2-danger-bg': css(danger, 0.16), '--ss2-info': css(info), '--ss2-info-bg': css(info, 0.16),
    '--ss2-shadow': dark ? '0 8px 30px rgba(0, 0, 0, 0.45)' : '0 8px 30px rgba(20, 30, 50, 0.16)',
  };
  return { vars, scheme: dark ? 'dark' : 'light' };
}

/** Reads Stash's live look from the page using the same Bootstrap classes Stash itself renders. */
export function readStashSample() {
  const computed = (el) => getComputedStyle(el);
  const body = computed(document.body);
  const probe = (tag, cls) => {
    const e = document.createElement(tag); e.className = cls; e.style.cssText = 'position:absolute;visibility:hidden;pointer-events:none';
    document.body.appendChild(e); const c = computed(e); const out = { bg: parseColor(c.backgroundColor), fg: parseColor(c.color) }; e.remove(); return out;
  };
  const card = probe('div', 'card'); const secondary = probe('button', 'btn btn-secondary'); const primary = probe('button', 'btn btn-primary');
  const link = probe('a', ''); const success = probe('button', 'btn btn-success'); const warning = probe('button', 'btn btn-warning');
  const danger = probe('button', 'btn btn-danger'); const info = probe('button', 'btn btn-info');
  return {
    sample: {
      bg: parseColor(body.backgroundColor) || parseColor(computed(document.documentElement).backgroundColor), text: parseColor(body.color),
      card: card.bg, raised: secondary.bg, link: link.fg, primary: { bg: primary.bg, fg: primary.fg },
      success: success.bg, warning: warning.bg, danger: danger.bg, info: info.bg,
    },
    font: body.fontFamily,
  };
}

/** Token overrides for the current Stash look, or null (callers then keep the built-in dark tokens). */
export function stashTokens() {
  try {
    const { sample, font } = readStashSample();
    const t = deriveTokens(sample);
    if (!t) return null;
    if (font) t.vars['--ss2-font'] = font;
    return t;
  } catch { return null; }
}
