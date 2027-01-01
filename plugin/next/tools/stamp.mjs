// Writes next/modules.json: a content hash per module/stylesheet. boot.js turns it into an import map so every file is
// requested as <path>?v=<hash>. Stash serves these assets without cache headers, so without this a browser that loaded an
// earlier deploy can mix old and new files and fail to import. Run after every change under plugin/next/:
//   node plugin/next/tools/stamp.mjs
import { readdirSync, readFileSync, writeFileSync, statSync } from 'node:fs';
import { createHash } from 'node:crypto';
import { join, relative, dirname } from 'node:path';
import { fileURLToPath } from 'node:url';

const root = join(dirname(fileURLToPath(import.meta.url)), '..');
const SKIP = new Set(['dev', 'tests', 'tools', 'boot.js', 'modules.json']);

export function collect(dir = root, out = {}) {
  for (const name of readdirSync(dir).sort()) {
    const full = join(dir, name);
    const rel = relative(root, full).split('\\').join('/');
    if (SKIP.has(rel) || SKIP.has(name) && dir === root) continue;
    if (statSync(full).isDirectory()) collect(full, out);
    else if (/\.(js|css)$/.test(name)) out[rel] = createHash('sha1').update(readFileSync(full)).digest('hex').slice(0, 10);
  }
  return out;
}

if (process.argv[1] === fileURLToPath(import.meta.url)) {
  const map = collect();
  writeFileSync(join(root, 'modules.json'), JSON.stringify(map, null, 1) + '\n');
  console.log(`stamped ${Object.keys(map).length} files`);
}
