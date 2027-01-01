// Pure logic for applying upstream changes (no DOM). Mirrors the rules of the classic layout so both produce
// the same payloads: which differences are real, the default pick per field, alias/URL merging, and how the
// final `fields` object sent to the sidecar is assembled.

export const isNullishString = (v) => typeof v === 'string' && v.trim().toLowerCase() === 'null';
export const isEmptyLike = (v) => v === null || v === undefined || v === '' || v === 0 || isNullishString(v);

export function formatFieldValue(val) {
  if (val === null || val === undefined || isNullishString(val)) return '(empty)';
  if (Array.isArray(val)) {
    const items = val.map((v) => String(v).trim()).filter((v) => v && v.toLowerCase() !== 'null');
    return items.join(', ') || '(empty)';
  }
  return String(val) || '(empty)';
}

/** Text form of a value as stored/compared: empty becomes ''. */
export const asText = (v) => (formatFieldValue(v) === '(empty)' ? '' : String(v || ''));

export function normalizeEnumValue(val) {
  if (typeof val !== 'string' || !/^[A-Z][A-Z0-9_]*$/.test(val)) return val;
  return val.split('_').map((w) => w.charAt(0).toUpperCase() + w.slice(1).toLowerCase()).join(' ');
}

const NO_NORMALIZE = new Set(['cup_size', 'country']);
/** What the user reads for a value (enum-normalised unless the field is a code like cup size or country). */
export function displayText(val, field, normalize = true) {
  const t = formatFieldValue(val);
  return !normalize || NO_NORMALIZE.has(field) ? t : normalizeEnumValue(t);
}

/** Drops differences that are only cosmetic (case, whitespace, trailing slashes, empty vs empty). */
export function filterRealChanges(changes) {
  return (changes || []).filter((c) => {
    const local = c.local_value; const up = c.upstream_value;
    if (isEmptyLike(local) && isEmptyLike(up)) return false;
    if (typeof local === 'string' && typeof up === 'string') {
      const a = local.trim().toLowerCase(); const b = up.trim().toLowerCase();
      if (a === b) return false;
      if ((a === '' || a === 'null') && (b === '' || b === 'null')) return false;
    }
    if (Array.isArray(local) && Array.isArray(up)) {
      const norm = (v) => { const t = String(v).trim().toLowerCase().replace(/\/+$/, ''); return t === 'null' ? '' : t; };
      const A = new Set(local.map(norm).filter(Boolean)); const B = new Set(up.map(norm).filter(Boolean));
      if (A.size === B.size && [...A].every((v) => B.has(v))) return false;
    }
    if (local === up) return false;
    return true;
  });
}

/** Stash-box is the source of truth: prefer its value unless it is empty. */
export const smartDefault = (local, upstream) => (isEmptyLike(upstream) ? 'local' : 'upstream');

/** Union of local and upstream list items, case-insensitive, each tagged both / local-only / upstream-only. */
export function buildAliasList(local, upstream) {
  const norm = (s) => String(s).toLowerCase().replace(/\/+$/, '');
  const L = new Map((local || []).map(String).map((a) => [norm(a), a]));
  const U = new Map((upstream || []).map(String).map((a) => [norm(a), a]));
  const out = [];
  for (const key of new Set([...L.keys(), ...U.keys()])) {
    const inL = L.has(key); const inU = U.has(key);
    out.push({ value: inL ? L.get(key) : U.get(key), source: inL && inU ? 'both' : inL ? 'local-only' : 'upstream-only' });
  }
  return out;
}

// --- "Prefer Western Names" (sidecar display setting) -------------------------------------------------------------

/** Same test as the sidecar's name_script.is_western_script: true iff the name's letters are mostly Latin script. */
export function isWesternScript(text) {
  if (!text) return false;
  const letters = [...String(text)].filter((c) => /\p{L}/u.test(c));
  if (!letters.length) return false;
  const western = letters.filter((c) => { const n = c.codePointAt(0); return (n >= 0x41 && n <= 0x5a) || (n >= 0x61 && n <= 0x7a) || (n >= 0xc0 && n <= 0x2af) || (n >= 0x1e00 && n <= 0x1eff); });
  return western.length > letters.length / 2;
}

/** Value of the sidecar setting from a GET /settings response (false when unknown). */
export const preferWesternFrom = (data) => !!(data && data.categories && data.categories.display && data.categories.display.settings
  && data.categories.display.settings.prefer_western_names && data.categories.display.settings.prefer_western_names.value);

/** A name change that would replace a western name with a non-western one is not wanted when the setting is on. */
export const keepsWesternName = (change, prefer) => !!prefer && (change.merge_type || 'simple') === 'name' && change.field === 'name'
  && isWesternScript(asText(change.local_value)) && !!asText(change.upstream_value) && !isWesternScript(asText(change.upstream_value));

/** Marks those name changes `prefer_local`: the local name stays and the upstream name is added as an alias instead. */
export const applyWesternPreference = (changes, prefer) => (prefer ? changes.map((c) => (keepsWesternName(c, prefer) ? { ...c, prefer_local: true } : c)) : changes);

const hasDisplay = (c) => !!(c.local_display || c.upstream_display);

/** Initial editing state for one change (the smart default: upstream unless it is empty; lists merged). */
export function initialRow(change, normalize = true) {
  const type = change.merge_type || 'simple';
  if (type === 'alias_list') {
    return { kind: 'list', items: buildAliasList(change.local_value, change.upstream_value).map((a) => ({ ...a, checked: true })) };
  }
  const choice = change.prefer_local ? 'local' : smartDefault(change.local_value, change.upstream_value);
  return { kind: 'compare', choice, text: textFor(change, choice, normalize), addAlias: true };
}

/** Text shown in the editable "Result" box for a given choice. */
export function textFor(change, choice, normalize = true) {
  const side = choice === 'upstream' ? 'upstream' : 'local';
  const shown = hasDisplay(change) ? (change[`${side}_display`] || change[`${side}_value`]) : change[`${side}_value`];
  const t = formatFieldValue(shown);
  return t === '(empty)' ? '' : displayText(shown, change.field, normalize);
}

export const initialRows = (changes, normalize = true) => changes.map((c) => initialRow(c, normalize));

export function applyChoice(change, row, choice, normalize = true) {
  return { ...row, choice, text: textFor(change, choice, normalize) };
}

/** Every editable field set to local, or every field set to upstream (lists: keep local+shared, or everything). */
export function quickSelect(changes, rows, mode, normalize = true) {
  return rows.map((row, i) => {
    const c = changes[i];
    if ((c.merge_type || 'simple') === 'readonly') return row;
    if (row.kind === 'list') return { ...row, items: row.items.map((it) => ({ ...it, checked: mode === 'upstream' ? true : it.source !== 'upstream-only' })) };
    return { ...applyChoice(c, row, mode === 'upstream' && !c.prefer_local ? 'upstream' : 'local', normalize), addAlias: mode === 'upstream' ? true : row.addAlias };
  });
}

/** Raw value (not the normalised display text) for a chosen side, so the sidecar receives stash-box values. */
function chosenValue(change, row) {
  if (row.choice === 'upstream') return asText(change.upstream_value).trim();
  if (row.choice === 'local') return asText(change.local_value).trim();
  return String(row.text || '').trim();
}

/**
 * Assemble the `fields` payload from the per-field choices.
 * `aliasOnName`: offer/apply the "keep the old name as an alias" option (performers and tags only).
 */
export function collectFields(changes, rows, { aliasOnName = true } = {}) {
  const fields = {};
  const aliasIdx = changes.findIndex((c) => c.field === 'aliases');
  const keptAliases = aliasIdx >= 0 && rows[aliasIdx] && rows[aliasIdx].kind === 'list' ? rows[aliasIdx].items.filter((it) => it.checked).map((it) => it.value) : [];
  changes.forEach((change, i) => {
    const row = rows[i]; const type = change.merge_type || 'simple';
    if (!row || type === 'readonly') return;
    if (row.kind === 'list') { fields[change.field] = row.items.filter((it) => it.checked).map((it) => it.value); return; }
    const result = chosenValue(change, row);
    const local = asText(change.local_value);
    const nameAlias = aliasOnName && type === 'name' && change.field === 'name' && (row.addAlias || change.prefer_local);
    if (result === local) {
      if (nameAlias && row.choice !== 'upstream') {
        // Not needed when the alias list being saved already carries it (e.g. it was a local alias all along).
        const up = String(change.upstream_value || '');
        const listed = keptAliases.some((a) => a.toLowerCase() === up.toLowerCase());
        if (!listed) (fields._alias_add = fields._alias_add || []).push(up);
      }
      return;
    }
    fields[change.field] = result;
    if (nameAlias && row.choice === 'upstream') (fields._alias_add = fields._alias_add || []).push(String(change.local_value || ''));
  });
  return fields;
}

/** Smart-default payload for one recommendation (used by bulk accept). Returns null when nothing would change. */
export function batchFields(changes) {
  const fields = {}; const summaries = [];
  for (const c of changes) {
    const type = c.merge_type || 'simple';
    if (type === 'readonly') continue;
    if (type === 'alias_list') {
      const merged = [...new Set([...(Array.isArray(c.local_value) ? c.local_value : []), ...(Array.isArray(c.upstream_value) ? c.upstream_value : [])])];
      fields[c.field] = merged;
      const added = merged.length - (c.local_value || []).length;
      if (added > 0) summaries.push({ field: c.field_label || c.field, desc: `+${added} ${c.field === 'urls' ? 'URLs' : 'aliases'} merged` });
      continue;
    }
    const choice = c.prefer_local ? 'local' : smartDefault(c.local_value, c.upstream_value);
    const result = choice === 'upstream' ? c.upstream_value : c.local_value;
    const local = asText(c.local_value); const text = asText(result);
    if (text === local) {
      if (type === 'name' && choice !== 'upstream' && c.upstream_value) {
        const listed = (fields.aliases || []).some((a) => a.toLowerCase() === String(c.upstream_value).toLowerCase());
        if (!listed && !(changes.some((o) => o.field === 'aliases' && (o.local_value || []).some((a) => String(a).toLowerCase() === String(c.upstream_value).toLowerCase())))) {
          (fields._alias_add = fields._alias_add || []).push(String(c.upstream_value));
          summaries.push({ field: 'Alias', desc: `+ "${c.upstream_value}"` });
        }
      }
      continue;
    }
    fields[c.field] = text;
    if (type === 'name' && choice === 'upstream' && c.local_value) (fields._alias_add = fields._alias_add || []).push(String(c.local_value));
    summaries.push({ field: c.field_label || c.field, desc: `${formatFieldValue(c.local_value)} \u2192 ${formatFieldValue(result)}` });
  }
  return summaries.length ? { fields, summaries } : null;
}

/** Field key -> label for everything a recommendation really changes (scene relations get "@" pseudo-fields). */
export function recFieldSet(rec) {
  const out = new Map(); const d = (rec && rec.details) || {};
  for (const c of filterRealChanges(d.changes || [])) out.set(c.field, c.field_label || c.field);
  if (rec && rec.type === 'upstream_scene_changes') {
    if (d.studio_change != null) out.set('@studio', 'Studio');
    const pc = d.performer_changes || {}; const tc = d.tag_changes || {};
    if ((pc.added || []).length) out.set('@performers_added', 'Performers added');
    if ((pc.removed || []).length) out.set('@performers_removed', 'Performers removed');
    if ((tc.added || []).length) out.set('@tags_added', 'Tags added');
    if ((tc.removed || []).length) out.set('@tags_removed', 'Tags removed');
  }
  return out;
}

/** Entries whose fields are ALL within the selection (subset rule), and non-empty. */
export const selectRecsForFields = (entries, selected) => entries.filter((e) => e.fields.size > 0 && [...e.fields.keys()].every((k) => selected.has(k)));

export function summarizeFields(entries) {
  const by = new Map();
  for (const e of entries) for (const [key, label] of e.fields) { const it = by.get(key) || { key, label, count: 0 }; it.count += 1; by.set(key, it); }
  return [...by.values()].sort((a, b) => b.count - a.count || a.label.localeCompare(b.label));
}

// --- performer name validation (pure part) ---------------------------------------------------------------------

/** Removes aliases equal to the name, in place (same array the payload holds). Returns the duplicate-alias errors. */
export function checkAliases(name, aliases) {
  const errors = [];
  if (name && aliases) {
    const lower = name.toLowerCase();
    const kept = aliases.filter((a) => a.toLowerCase() !== lower);
    if (kept.length < aliases.length) { aliases.length = 0; aliases.push(...kept); }
  }
  if (aliases) {
    const seen = new Set();
    for (const a of aliases) { const l = a.toLowerCase(); if (seen.has(l)) errors.push(`Duplicate alias: "${a}"`); seen.add(l); }
  }
  return errors;
}

/** A same-named performer only counts as a conflict when they are not clearly different people. */
export function isRealNameConflict(candidate, proposedDisambig) {
  const a = String(candidate.disambiguation || '').trim().toLowerCase();
  const b = String(proposedDisambig || '').trim().toLowerCase();
  return !((a || b) && a !== b);
}

/** Friendlier wording for the sidecar's name/alias conflict errors. */
export function friendlyApplyError(message) {
  const m = String(message || '');
  if (m.includes('different disambiguation') || m.includes('cannot be auto-merged')) {
    return 'Name conflict: a performer with this name has a different disambiguation, so they are different people. Use "Update fields only" to apply the other changes without the name.';
  }
  if (m.includes('duplicate') || m.includes('alias')) return `Alias conflict: ${m}. Try removing duplicate aliases.`;
  return m;
}

export const STALE_SCENE = /scene .*not found|removed stale upstream scene recommendation|recommendation removed because|recommendation not found/i;
