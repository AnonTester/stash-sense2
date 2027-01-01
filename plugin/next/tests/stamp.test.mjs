import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { join, dirname } from 'node:path';
import { fileURLToPath } from 'node:url';
import { collect } from '../tools/stamp.mjs';

test('modules.json is up to date (run node plugin/next/tools/stamp.mjs)', () => {
  const file = join(dirname(fileURLToPath(import.meta.url)), '..', 'modules.json');
  assert.deepEqual(JSON.parse(readFileSync(file, 'utf8')), collect());
});
