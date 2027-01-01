// Analysis jobs: the groups shown as one-tap "run" buttons on Home, and the queueing logic shared with Activity.
// The sidecar refuses a type that is already queued or running (409), so a group run only submits what is idle.
import { post, invalidate } from './api.js';

// Types whose user-triggered run should look at everything, not just what changed since the last run (same set the
// classic UI uses).
export const FULL_SCAN_TYPES = new Set(['scene_fingerprint_match', 'upstream_scene_changes', 'scene_face_match']);

// Order inside a group is the order they are queued in, which is also a sensible order to run them in
// (fingerprints first, face matching on top of them).
export const JOB_GROUPS = [
  { id: 'upstream', label: 'Upstream metadata', icon: 'download',
    blurb: 'Compare your performers, studios, tags and scenes with their stash-box records.',
    types: ['upstream_performer_changes', 'upstream_studio_changes', 'upstream_tag_changes', 'upstream_scene_changes'] },
  { id: 'duplicates', label: 'Duplicate checks', icon: 'copy',
    blurb: 'Look for duplicate performers, scenes and scene files.',
    types: ['duplicate_performer', 'duplicate_scenes', 'duplicate_scene_files'] },
  { id: 'identify', label: 'Fingerprints and identify', icon: 'identify',
    blurb: 'Fingerprint new scenes, refresh old matches, suggest performers and tag from stash-box.',
    types: ['fingerprint_generation', 'fingerprint_refresh_outdated', 'scene_face_match', 'scene_fingerprint_match'] },
  { id: 'database', label: 'Database and index', icon: 'library',
    blurb: 'Check for a newer face database and refresh the index of your own performers.',
    types: ['database_update', 'local_performer_sync'] },
];

// "Update all": the database and index first, then everything that builds on them.
export const ALL_ORDER = ['database', 'upstream', 'identify', 'duplicates'];

export function typesForGroups(ids, groups = JOB_GROUPS) {
  const out = [];
  for (const id of ids) {
    const g = groups.find((x) => x.id === id);
    if (g) for (const t of g.types) if (!out.includes(t)) out.push(t);
  }
  return out;
}

// What a run of `wanted` would do given what the sidecar knows (`known` ids) and what is already busy.
export function planRun(wanted, known, active) {
  const toRun = []; const busy = []; const unknown = [];
  for (const t of wanted) {
    if (known && known.size && !known.has(t)) unknown.push(t);
    else if (active.has(t)) busy.push(t);
    else toRun.push(t);
  }
  return { toRun, busy, unknown };
}

// Submit types one after another (so the queue keeps this order). A 409 means "already there", which is fine.
export async function queueTypes(ids, submit = (body) => post('/queue', body)) {
  const queued = []; const already = []; const failed = [];
  for (const id of ids) {
    const body = { type: id, triggered_by: 'user' };
    if (FULL_SCAN_TYPES.has(id)) body.cursor = '__full__';
    try { await submit(body); queued.push(id); }
    catch (error) {
      if (error && error.status === 409) already.push(id);
      else failed.push({ id, error });
    }
  }
  invalidate('/queue');
  return { queued, already, failed };
}

// Everything that is running or waiting, as a Set of type ids.
export function activeTypes(status, queued) {
  const s = new Set();
  for (const j of (status && status.running_jobs) || []) s.add(j.type);
  for (const j of (queued && queued.jobs) || []) s.add(j.type);
  return s;
}
