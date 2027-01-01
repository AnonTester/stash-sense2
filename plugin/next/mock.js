// In-memory fake sidecar for development and action testing (?mock=1). All data is synthetic.
// Every write is recorded in `calls` so tests and reviewers can assert exactly what would have been sent.
import { ApiError } from './api.js';

const NAMES = ['Alex Rivera', 'Sam Okafor', 'Jordan Lee', 'Taylor Brandt', 'Morgan Ellis', 'Casey Nakamura', 'Riley Santos', 'Avery Novak'];
const now = Date.now();
const iso = (minAgo) => new Date(now - minAgo * 60000).toISOString();

export function createMock() {
  let nextId = 1;
  const recs = [];
  const add = (type, details, confidence, status = 'pending', age = 30) => {
    const id = nextId++;
    recs.push({ id, type, status, target_type: 'scene', target_id: String(100 + id), details, confidence, created_at: iso(age * id), updated_at: iso(age * id) });
    return id;
  };

  for (let i = 0; i < 16; i++) {
    const cands = [0, 1, 2].map((k) => ({ recommendation_id: 1000 + i * 3 + k, person_id: k, frame_count: 9 - k, name: NAMES[(i + k) % NAMES.length], confidence: 0.92 - k * 0.11 - i * 0.01, endpoint: 'stashdb.org', universal_id: `stashdb.org:mock-${i}-${k}`, image_url: null, status: 'pending' }));
    add('scene_face_match', { scene_id: String(500 + i), scene_title: `Sample Scene ${500 + i}`, grouped: true, persons: [{ person_id: 0, frame_count: 9, candidates: cands }, ...(i % 3 === 0 ? [{ person_id: 1, frame_count: 5, candidates: cands.slice(1) }] : [])] }, 0.92 - i * 0.01);
  }
  for (let i = 0; i < 9; i++) add('duplicate_scenes', { source_scene_id: String(700 + i), source_summary: { title: `Duplicate Source ${i}`, studio: 'Mock Studio', performers: [NAMES[i % 8]], duration: 1800 + i * 60 }, match_count: 1 + (i % 3), top_confidence: 0.97 - i * 0.02, grouped: true,
    duplicate_matches: Array.from({ length: 1 + (i % 3) }, (_, k) => ({ recommendation_id: 2000 + i * 5 + k, match_scene_id: String(800 + i * 5 + k), confidence: 0.97 - i * 0.02, reasoning: ['Same fingerprint', 'Similar duration'], match_summary: { title: `Duplicate Match ${i}.${k}`, studio: 'Mock Studio', performers: [NAMES[i % 8]], duration: 1810 + i * 60 } })) }, 0.97 - i * 0.02);
  for (let i = 0; i < 12; i++) add('upstream_performer_changes', { endpoint: 'stashdb.org', endpoint_name: 'StashDB', stash_box_id: `mock-${i}`, performer_id: String(300 + i), performer_name: NAMES[i % 8], upstream_updated_at: iso(60 * i), upstream_status: 'active',
    changes: [{ field: 'country', field_label: 'Country', local_value: 'US', upstream_value: 'CA', merge_type: 'simple' }, ...(i % 2 ? [{ field: 'aliases', field_label: 'Aliases', local_value: ['A'], upstream_value: ['A', 'B'], merge_type: 'list' }] : [])] }, null);
  for (let i = 0; i < 6; i++) add('scene_fingerprint_match', { local_scene_id: String(900 + i), local_scene_title: `Unmatched Scene ${i}`, endpoint: 'https://stashdb.org/graphql', endpoint_name: 'StashDB', stashbox_scene_id: `sb-${i}`, stashbox_scene_title: `Catalogue Title ${i}`, stashbox_studio: 'Mock Studio', stashbox_studio_id: 'studio-1', stashbox_performer_links: [{ id: 'p1', name: NAMES[i % 8] }], stashbox_date: '2024-05-0' + (1 + i),
    duration_local: 1800 + i * 30, canonical_duration_remote: i % 3 === 0 ? 4800 : 1805 + i * 30, canonical_duration_submissions: 12, duration_mismatch: i % 3 === 0, duration_agreement: i % 3 !== 0,
    match_count: 2 + (i % 2), total_local_fingerprints: 3, match_percentage: 67 + (i % 2) * 33, high_confidence: i % 2 === 0,
    matching_fingerprints: [{ algorithm: 'PHASH', hash: 'a1b2c3d4e5f60718', duration: 1800, submissions: 14 }, { algorithm: 'OSHASH', hash: '0f1e2d3c4b5a6978', duration: 1800, submissions: 9 }] }, 0.9 - i * 0.05);
  for (let i = 0; i < 4; i++) add('duplicate_performer', { stash_id: 'aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee', performers: [
    { id: String(10 + i), name: NAMES[i], scene_count: 42, image_count: 3, gallery_count: 1, is_suggested_keeper: true },
    { id: String(20 + i), name: NAMES[i] + ' (dup)', scene_count: 2, image_count: 0, gallery_count: 0, is_suggested_keeper: false }] }, 0.8);
  for (let i = 0; i < 5; i++) add('scene_face_match', { scene_id: String(600 + i), scene_title: `Reviewed Scene ${i}`, persons: [] }, 0.9, 'resolved');
  for (let i = 0; i < 3; i++) add('upstream_tag_changes', { tag_name: `Tag ${i}`, changes: [{ field: 'description', field_label: 'Description' }] }, null, 'dismissed');

  const calls = [];
  const queue = { queued: 0, running: 1, running_jobs: [{ id: 1, type: 'scene_face_match', status: 'running', progress_label: 'Face Recommendations', items_total: 200, items_processed: 64 }] };

  function counts() {
    const out = {}; let total = 0;
    for (const r of recs) { out[r.type] = out[r.type] || {}; out[r.type][r.status] = (out[r.type][r.status] || 0) + 1; if (r.status === 'pending') total++; }
    return { counts: out, total_pending: total };
  }
  const find = (id) => recs.find((r) => r.id === Number(id));

  async function handler(method, rawPath, body) {
    await new Promise((r) => setTimeout(r, 60));
    const [path, query = ''] = rawPath.split('?');
    const params = new URLSearchParams(query);
    if (method !== 'GET') calls.push({ method, path, body });
    let m;
    if (path === '/health') return { status: 'healthy', database_loaded: true, version: '0.50.5', face_recognition_loading: false, latest_sidecar_version: '0.50.5', min_plugin_version: '0.14.19', latest_plugin_version: '0.41.1' };
    if (path === '/recommendations/counts') return counts();
    if (path === '/recommendations' && method === 'GET') {
      let items = recs.filter((r) => (!params.get('type') || r.type === params.get('type')) && (!params.get('status') || r.status === params.get('status')));
      const total = items.length; const off = Number(params.get('offset') || 0); const lim = Number(params.get('limit') || 100);
      return { recommendations: items.slice(off, off + lim), total };
    }
    if ((m = path.match(/^\/recommendations\/(\d+)$/)) && method === 'GET') { const r = find(m[1]); if (!r) throw new ApiError(404, 'Recommendation not found'); return r; }
    if ((m = path.match(/^\/recommendations\/(\d+)\/(dismiss|dismiss-upstream|resolve|undismiss)$/)) && method === 'POST') {
      const r = find(m[1]); if (!r) throw new ApiError(404, 'Recommendation not found');
      r.status = m[2] === 'resolve' ? 'resolved' : m[2] === 'undismiss' ? 'pending' : 'dismissed'; return { success: true };
    }
    if ((m = path.match(/^\/recommendations\/scene\/(\d+)$/))) return { id: m[1], title: `Synthetic scene ${m[1]}`, date: '2024-01-15', studio: { id: '1', name: 'Mock Studio' }, performers: [{ id: '5', name: NAMES[0] }], paths: {}, sceneStreams: [] };
    if (path.startsWith('/recommendations/actions/')) {
      if (path.endsWith('accept-scene-face-matches') && body && body.selections && body.selections.some((x) => x.recommendation_id === 1001) && !body.selections.some((x) => x.resolved_performer_id || x.force_create))
        return { success: false, ambiguous: [{ recommendation_id: 1001, name: NAMES[1], candidates: [{ id: '5', name: NAMES[1], alias_list: ['Sam O'] }, { id: '6', name: NAMES[1] + ' B', alias_list: [] }] }] };
      return { success: true, auto_dismissed_rec_ids: [] };
    }
    if (path === '/queue/status') return queue;
    if (path === '/database/info') return { version: '2026.12.28', performer_count: 452432, face_count: 1105063, sources: ['stashdb'], created_at: iso(1000) };
    throw new ApiError(404, `mock: no handler for ${method} ${path}`);
  }
  handler.calls = calls;
  handler.recs = recs;
  return handler;
}
