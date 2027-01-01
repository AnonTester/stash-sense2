import test from 'node:test';
import assert from 'node:assert/strict';
import { filterRealChanges, initialRows, collectFields, quickSelect, applyChoice, batchFields, recFieldSet, selectRecsForFields,
  buildAliasList, checkAliases, isRealNameConflict, formatFieldValue, displayText } from '../views/review/upstreamlogic.js';

const name = { field: 'name', merge_type: 'name', local_value: 'Mika Osawa', upstream_value: 'Mika O.' };
const country = { field: 'country', merge_type: 'simple', local_value: 'US', upstream_value: 'CA' };
const height = { field: 'height', merge_type: 'simple', local_value: '162', upstream_value: '' };
const aliases = { field: 'aliases', merge_type: 'alias_list', local_value: ['A', 'b'], upstream_value: ['a', 'C'] };
const gender = { field: 'gender', merge_type: 'simple', local_value: 'FEMALE', upstream_value: 'TRANSGENDER_FEMALE' };

test('cosmetic differences are dropped', () => {
  const kept = filterRealChanges([
    { field: 'a', local_value: 'X ', upstream_value: 'x' }, { field: 'b', local_value: null, upstream_value: '' },
    { field: 'c', local_value: ['http://a/'], upstream_value: ['HTTP://A'] }, { field: 'd', local_value: 'one', upstream_value: 'two' }]);
  assert.deepEqual(kept.map((c) => c.field), ['d']);
});

test('defaults prefer upstream unless it is empty', () => {
  const rows = initialRows([country, height]);
  assert.equal(rows[0].choice, 'upstream'); assert.equal(rows[0].text, 'CA');
  assert.equal(rows[1].choice, 'local');
});

test('upstream name: applied, old name kept as alias', () => {
  const rows = initialRows([name]);
  assert.deepEqual(collectFields([name], rows), { name: 'Mika O.', _alias_add: ['Mika Osawa'] });
  rows[0].addAlias = false;
  assert.deepEqual(collectFields([name], rows), { name: 'Mika O.' });
});

test('keeping the local name adds the upstream name as alias, unless unticked', () => {
  const rows = [applyChoice(name, initialRows([name])[0], 'local')];
  assert.deepEqual(collectFields([name], rows), { _alias_add: ['Mika O.'] });
  rows[0].addAlias = false;
  assert.deepEqual(collectFields([name], rows), {});
});

test('tags and studios do not offer the name alias', () => {
  const rows = initialRows([name]);
  assert.deepEqual(collectFields([name], rows, { aliasOnName: false }), { name: 'Mika O.' });
});

test('keeping local sends nothing; editing sends the typed text', () => {
  let rows = initialRows([country, height]);
  rows = quickSelect([country, height], rows, 'local');
  assert.deepEqual(collectFields([country, height], rows), {});
  rows[0] = { ...rows[0], choice: 'custom', text: ' NZ ' };
  assert.deepEqual(collectFields([country, height], rows), { country: 'NZ' });
});

test('raw stash-box values are sent, not the normalised display text', () => {
  const rows = initialRows([gender]);
  assert.equal(rows[0].text, 'Transgender Female');
  assert.deepEqual(collectFields([gender], rows), { gender: 'TRANSGENDER_FEMALE' });
  assert.equal(displayText('CA', 'country'), 'CA');
});

test('alias lists merge case-insensitively and respect unticked items', () => {
  const list = buildAliasList(aliases.local_value, aliases.upstream_value);
  assert.deepEqual(list.map((x) => [x.value, x.source]), [['A', 'both'], ['b', 'local-only'], ['C', 'upstream-only']]);
  const rows = initialRows([aliases]);
  assert.deepEqual(collectFields([aliases], rows), { aliases: ['A', 'b', 'C'] });
  rows[0].items[2].checked = false;
  assert.deepEqual(collectFields([aliases], rows), { aliases: ['A', 'b'] });
  assert.deepEqual(collectFields([aliases], quickSelect([aliases], initialRows([aliases]), 'local')), { aliases: ['A', 'b'] });
});

test('bulk smart default matches the detail defaults', () => {
  const r = batchFields([name, country, height, aliases]);
  assert.deepEqual(r.fields, { name: 'Mika O.', _alias_add: ['Mika Osawa'], country: 'CA', aliases: ['A', 'b', 'a', 'C'] });
  assert.equal(batchFields([height]), null);
});

test('bulk field selection uses the subset rule', () => {
  const recs = [
    { type: 'upstream_performer_changes', details: { changes: [country, aliases] } },
    { type: 'upstream_performer_changes', details: { changes: [aliases] } },
    { type: 'upstream_scene_changes', details: { changes: [], tag_changes: { added: [{ id: 1 }], removed: [] } } }];
  const entries = recs.map((rec) => ({ rec, fields: recFieldSet(rec) }));
  assert.equal(selectRecsForFields(entries, new Set(['aliases'])).length, 1);
  assert.equal(selectRecsForFields(entries, new Set(['aliases', 'country'])).length, 2);
  assert.equal(selectRecsForFields(entries, new Set(['@tags_added'])).length, 1);
});

test('alias validation and name conflicts', () => {
  const a = ['Mika', 'mika O', 'Mika O'];
  const errors = checkAliases('Mika', a);
  assert.deepEqual(a, ['mika O', 'Mika O']); assert.equal(errors.length, 1);
  assert.equal(isRealNameConflict({ disambiguation: 'b. 1990' }, 'b. 1985'), false);
  assert.equal(isRealNameConflict({ disambiguation: '' }, ''), true);
  assert.equal(isRealNameConflict({ disambiguation: 'x' }, 'X'), true);
  assert.equal(formatFieldValue(['a', 'null', ' b ']), 'a, b');
});

import { isWesternScript, preferWesternFrom, keepsWesternName, applyWesternPreference } from '../views/review/upstreamlogic.js';

test('script detection follows the sidecar rule', () => {
  assert.equal(isWesternScript('Mika Osawa'), true);
  assert.equal(isWesternScript('Renée'), true);
  assert.equal(isWesternScript('大沢美加'), false);
  assert.equal(isWesternScript(''), false);
  assert.equal(isWesternScript('1234'), false);
});

test('setting is read from the display category', () => {
  assert.equal(preferWesternFrom({ categories: { display: { settings: { prefer_western_names: { value: true } } } } }), true);
  assert.equal(preferWesternFrom({ categories: { display: { settings: { prefer_western_names: { value: false } } } } }), false);
  assert.equal(preferWesternFrom(null), false);
});

const nameChange = { field: 'name', merge_type: 'name', local_value: 'Mika Osawa', upstream_value: '大沢美加' };
const aliasChange = { field: 'aliases', merge_type: 'alias_list', local_value: ['Mika', '大沢美加'], upstream_value: ['Mika'] };

test('western local name is kept and the upstream name becomes an alias', () => {
  assert.equal(keepsWesternName(nameChange, true), true);
  assert.equal(keepsWesternName(nameChange, false), false);
  assert.equal(keepsWesternName({ ...nameChange, local_value: '大沢美加', upstream_value: 'Mika Osawa' }, true), false);
  assert.equal(keepsWesternName({ ...nameChange, upstream_value: 'Mika Ohsawa' }, true), false);
  const changes = applyWesternPreference([nameChange], true);
  const rows = initialRows(changes);
  assert.equal(rows[0].choice, 'local');
  assert.deepEqual(collectFields(changes, rows), { _alias_add: ['大沢美加'] });
  assert.deepEqual(collectFields(applyWesternPreference([nameChange], false), initialRows([nameChange])), { name: '大沢美加', _alias_add: ['Mika Osawa'] });
});

test('no duplicate alias is added when the kept alias list already has it', () => {
  const changes = applyWesternPreference([aliasChange, nameChange], true);
  const fields = collectFields(changes, initialRows(changes));
  assert.equal(fields.name, undefined);
  assert.equal(fields._alias_add, undefined);
  assert.ok(fields.aliases.includes('大沢美加'));
});

test('take-upstream shortcuts and bulk accept also keep the western name', () => {
  const changes = applyWesternPreference([nameChange], true);
  const rows = quickSelect(changes, initialRows(changes), 'upstream');
  assert.equal(rows[0].choice, 'local');
  const plan = batchFields(changes);
  assert.deepEqual(plan.fields, { _alias_add: ['大沢美加'] });
  // Alias already present locally: nothing to change, so bulk accept just marks it reviewed.
  assert.equal(batchFields(applyWesternPreference([aliasChange, nameChange], true)), null);
});
