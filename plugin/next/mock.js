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
  for (let i = 0; i < 12; i++) add('upstream_performer_changes', { endpoint: 'https://stashdb.org/graphql', endpoint_name: 'StashDB', stash_box_id: `mock-${i}`, performer_id: String(300 + i), performer_name: NAMES[i % 8], performer_disambiguation: '', performer_image_path: null, upstream_updated_at: iso(60 * i), upstream_status: 'active',
    changes: [
      { field: 'country', field_label: 'Country', local_value: 'US', upstream_value: 'CA', merge_type: 'simple' },
      { field: 'gender', field_label: 'Gender', local_value: 'FEMALE', upstream_value: 'TRANSGENDER_FEMALE', merge_type: 'simple' },
      ...(i % 2 ? [{ field: 'aliases', field_label: 'Aliases', local_value: ['Ali A', 'Ali B'], upstream_value: ['ali a', 'Ali C'], merge_type: 'alias_list' },
        { field: 'name', field_label: 'Name', local_value: NAMES[i % 8], upstream_value: NAMES[i % 8] + ' Jr', merge_type: 'name' }] : []),
      ...(i === 2 ? [{ field: 'tattoos', field_label: 'Tattoos', local_value: 'Left arm', upstream_value: '', merge_type: 'text' }] : []),
      ...(i === 3 ? [{ field: 'name', field_label: 'Name', local_value: 'Conflict Name', upstream_value: 'Conflict Name 2', merge_type: 'name' }] : [])] }, null);
  add('upstream_performer_changes', { endpoint: 'https://stashdb.org/graphql', endpoint_name: 'StashDB', stash_box_id: 'mock-merged', performer_id: '399', performer_name: 'Merged Person', upstream_status: 'merged', relink: { old_stashbox_id: 'old-id', new_stashbox_id: 'new-id', stash_ids_after_relink: [{ endpoint: 'https://stashdb.org/graphql', stash_id: 'new-id' }] }, changes: [] }, null);
  add('upstream_performer_changes', { endpoint: 'https://stashdb.org/graphql', endpoint_name: 'StashDB', stash_box_id: 'mock-cosmetic', performer_id: '398', performer_name: 'Cosmetic Only', upstream_status: 'active', changes: [{ field: 'country', field_label: 'Country', local_value: 'us ', upstream_value: 'US', merge_type: 'simple' }] }, null);
  for (let i = 0; i < 2; i++) add('upstream_tag_changes', { endpoint: 'https://stashdb.org/graphql', endpoint_name: 'StashDB', stash_box_id: `tag-${i}`, tag_id: String(40 + i), tag_name: `Tag ${i}`, changes: [{ field: 'name', field_label: 'Name', local_value: `Tag ${i}`, upstream_value: `Tag ${i} Renamed`, merge_type: 'name' }, { field: 'description', field_label: 'Description', local_value: '', upstream_value: 'Upstream description', merge_type: 'text' }] }, null);
  for (let i = 0; i < 2; i++) add('upstream_studio_changes', { endpoint: 'https://stashdb.org/graphql', endpoint_name: 'StashDB', stash_box_id: `studio-${i}`, studio_id: String(60 + i), studio_name: `Mock Studio ${i}`, changes: [{ field: 'url', field_label: 'URL', local_value: '', upstream_value: 'https://studio.example/', merge_type: 'simple' }, { field: 'parent_studio', field_label: 'Parent studio', local_value: null, upstream_value: 'uuid-parent', local_display: null, upstream_display: 'Parent Network', merge_type: 'simple' }] }, null);
  for (let i = 0; i < 3; i++) add('upstream_scene_changes', { endpoint: 'https://stashdb.org/graphql', endpoint_name: 'StashDB', stash_box_id: `scene-${i}`, scene_id: String(1200 + i), scene_name: `Upstream Scene ${i}`,
    current_performer_ids: ['5'], current_tag_ids: ['7', '8'], current_studio_id: '1', current_studio: { id: '1', name: 'Mock Studio' },
    changes: [{ field: 'title', field_label: 'Title', local_value: `Upstream Scene ${i}`, upstream_value: `Upstream Scene ${i} (Remastered)`, merge_type: 'name' }, { field: 'date', field_label: 'Date', local_value: '', upstream_value: '2024-03-0' + (i + 1), merge_type: 'simple' },
      { field: 'urls', field_label: 'URLs', local_value: [], upstream_value: ['https://studio.example/scene-' + i], merge_type: 'alias_list' }],
    studio_change: i === 1 ? { local: null, upstream: { id: 'st-new', name: 'Brand New Studio' } } : null,
    performer_changes: { added: [{ id: 'pf-1', name: NAMES[1], local_match: { id: '6' } }, { id: 'pf-2', name: i === 2 ? 'Ambig Person' : 'Fresh Face', gender: 'FEMALE', aliases: ['FF'] }], removed: [{ id: 'pf-3', name: 'Gone Person' }], alias_changed: [] },
    tag_changes: { added: [{ id: 'tg-1', name: 'Known Tag', local_match: { id: '9' } }, { id: 'tg-2', name: 'New Tag' }], removed: [{ id: 'tg-3', name: 'Old Tag' }] } }, null);
  for (let i = 0; i < 6; i++) add('scene_fingerprint_match', { local_scene_id: String(900 + i), local_scene_title: `Unmatched Scene ${i}`, endpoint: 'https://stashdb.org/graphql', endpoint_name: 'StashDB', stashbox_scene_id: `sb-${i}`, stashbox_scene_title: `Catalogue Title ${i}`, stashbox_studio: 'Mock Studio', stashbox_studio_id: 'studio-1', stashbox_performer_links: [{ id: 'p1', name: NAMES[i % 8] }], stashbox_date: '2024-05-0' + (1 + i),
    duration_local: 1800 + i * 30, canonical_duration_remote: i % 3 === 0 ? 4800 : 1805 + i * 30, canonical_duration_submissions: 12, duration_mismatch: i % 3 === 0, duration_agreement: i % 3 !== 0,
    match_count: 2 + (i % 2), total_local_fingerprints: 3, match_percentage: 67 + (i % 2) * 33, high_confidence: i % 2 === 0,
    matching_fingerprints: [{ algorithm: 'PHASH', hash: 'a1b2c3d4e5f60718', duration: 1800, submissions: 14 }, { algorithm: 'OSHASH', hash: '0f1e2d3c4b5a6978', duration: 1800, submissions: 9 }] }, 0.9 - i * 0.05);
  for (let i = 0; i < 4; i++) add('duplicate_performer', { stash_id: 'aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee', performers: [
    { id: String(10 + i), name: NAMES[i], scene_count: 42, image_count: 3, gallery_count: 1, is_suggested_keeper: true },
    { id: String(20 + i), name: NAMES[i] + ' (dup)', scene_count: 2, image_count: 0, gallery_count: 0, is_suggested_keeper: false }] }, 0.8);
  for (let i = 0; i < 3; i++) add('duplicate_scene_files', { scene_title: `Multi-file Scene ${i}`, studio: { name: 'Mock Studio' }, total_size_formatted: '5.2 GB', potential_savings_formatted: '1.9 GB', files: [
    { id: 'f1', basename: 'scene_1080p.mp4', resolution: '1920x1080', video_codec: 'h264', size_formatted: '3.3 GB', duration_formatted: '30:02', path: '/data/mock/scene_1080p.mp4', is_suggested_keeper: true },
    { id: 'f2', basename: 'scene_720p.mp4', resolution: '1280x720', video_codec: 'h264', size_formatted: '1.9 GB', duration_formatted: '30:01', path: '/data/mock/scene_720p.mp4', is_suggested_keeper: false }] }, null);
  for (let i = 0; i < 5; i++) add('scene_face_match', { scene_id: String(600 + i), scene_title: `Reviewed Scene ${i}`, persons: [] }, 0.9, 'resolved');
  for (let i = 0; i < 3; i++) add('upstream_tag_changes', { tag_name: `Tag ${i}`, changes: [{ field: 'description', field_label: 'Description' }] }, null, 'dismissed');

  // "Prefer Western Names" cases: the upstream name is non-Latin while the local one is Latin (ids follow everything above).
  const WESTERN_BASE = { endpoint: 'https://stashdb.org/graphql', endpoint_name: 'StashDB', upstream_status: 'active', performer_image_path: null, upstream_updated_at: iso(30) };
  add('upstream_performer_changes', { ...WESTERN_BASE, stash_box_id: 'mock-west-1', performer_id: '391', performer_name: 'Yuki Tanaka', changes: [
    { field: 'aliases', field_label: 'Aliases', local_value: ['Yuki', '田中ゆき'], upstream_value: ['Yuki'], merge_type: 'alias_list' },
    { field: 'name', field_label: 'Name', local_value: 'Yuki Tanaka', upstream_value: '田中ゆき', merge_type: 'name' }] }, null);
  add('upstream_performer_changes', { ...WESTERN_BASE, stash_box_id: 'mock-west-2', performer_id: '392', performer_name: 'Ray Moon', changes: [
    { field: 'country', field_label: 'Country', local_value: 'US', upstream_value: 'JP', merge_type: 'simple' },
    { field: 'name', field_label: 'Name', local_value: 'Ray Moon', upstream_value: 'レイ', merge_type: 'name' }] }, null);
  const calls = [];
  const schedules = {};
  const interval = [{ hours: 24, label: 'Every day' }, { hours: 168, label: 'Every week' }];
  const JOB_TYPES = [['scene_face_match', 'Face Recommendations', 'gpu'], ['scene_fingerprint_match', 'Scene Stash-Box Tagger', 'network'], ['duplicate_scenes', 'Duplicate Scene Detection', 'light'],
    ['upstream_performer_changes', 'Upstream Performer Change Detection', 'network'], ['upstream_studio_changes', 'Upstream Studio Change Detection', 'network'], ['upstream_tag_changes', 'Upstream Tag Change Detection', 'network'],
    ['upstream_scene_changes', 'Upstream Scene Change Detection', 'network'], ['duplicate_performer', 'Duplicate Performer Detection', 'light'], ['duplicate_scene_files', 'Duplicate Scene File Detection', 'light'],
    ['fingerprint_generation', 'Fingerprint Missing', 'gpu'], ['fingerprint_refresh_outdated', 'Refresh Outdated', 'gpu'], ['database_update', 'Database Update', 'light'], ['local_performer_sync', 'Local Performer Sync', 'gpu']]
    .map(([id, name, res]) => ({ type_id: id, display_name: name, description: 'Synthetic job type for the dev harness', resource: res, effective_resource: res, default_priority: 50, supports_incremental: true, schedulable: true, default_interval_hours: 168, allowed_intervals: interval }));
  const jobs = [
    { id: 3, type: 'scene_face_match', status: 'running', items_total: 200, items_processed: 64, progress_label: 'Face Recommendations', triggered_by: 'user', created_at: iso(5) },
    { id: 2, type: 'duplicate_scenes', status: 'completed', items_total: 120, items_processed: 120, triggered_by: 'schedule', created_at: iso(300), completed_at: iso(290) },
    { id: 1, type: 'upstream_performer_changes', status: 'failed', error_message: 'Connection refused', items_total: 0, items_processed: 0, triggered_by: 'user', created_at: iso(900), completed_at: iso(899) }];
  for (let i = 0; i < 40; i++) jobs.push({ id: 10 + i, type: i % 2 ? 'duplicate_scenes' : 'scene_face_match', status: i % 7 === 0 ? 'failed' : 'completed', items_total: 50, items_processed: 50, triggered_by: 'schedule', created_at: iso(1000 + i * 60), completed_at: iso(990 + i * 60) });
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
    if (path === '/settings') return { categories: { display: { label: 'Display', settings: { prefer_western_names: { value: (typeof window === 'undefined' || window.__mockWestern !== false) } } } } };
    if (path === '/recommendations/settings') return { settings: { normalize_enum_display: true } };
    if (path.startsWith('/recommendations/actions/')) {
      const act = path.slice('/recommendations/actions/'.length);
      if (act === 'fingerprint-match-stats') { const p = recs.filter((r) => r.type === 'scene_fingerprint_match' && r.status === 'pending'); return { total: p.length, high_confidence: p.filter((r) => r.details.high_confidence).length, non_high_confidence: p.filter((r) => !r.details.high_confidence).length }; }
      if (act === 'accept-all-fingerprint-matches') { const p = recs.filter((r) => r.type === 'scene_fingerprint_match' && r.status === 'pending' && r.details.high_confidence); p.forEach((r) => { r.status = 'resolved'; }); return { success: true, accepted_count: p.length }; }
      if (act === 'find-linked-entity') return { result: body.stashbox_id === 'tg-1' ? { id: '9', name: 'Known Tag' } : null };
      if (act === 'search-entities') return { results: [{ id: '71', name: body.query + ' (local)', disambiguation: '', linked: false, aliases: [], stash_ids: [] }, { id: '72', name: 'Other ' + body.entity_type, linked: true, aliases: [], stash_ids: [] }] };
      if (act === 'link-entity') return { success: true };
      if (act === 'create-performer') {
        if (String(body.stashbox_data.name).startsWith('Ambig') && !body.resolved_performer_id && !body.force_create) return { success: false, ambiguous: true, candidates: [{ id: '81', name: 'Ambig Person', alias_list: ['AP'] }, { id: '82', name: 'Ambig Person B', alias_list: [] }], source: 'StashDB' };
        return { success: true, performer: { id: body.resolved_performer_id || '90', name: body.stashbox_data.name } };
      }
      if (act === 'create-tag') return { success: true, tag: { id: '91', name: body.stashbox_data.name } };
      if (act === 'create-studio') return { success: true, studio: { id: '92', name: body.stashbox_data.name } };
      if (act === 'upstream-scene-preview') return { title: 'Upstream Title', date: '2024-03-01', duration: 1900, cover_url: null, studio: { name: 'Mock Studio' }, performers: [{ name: NAMES[1] }, { name: 'Fresh Face' }] };
      if (act === 'accept-scene-change') return body.rec_id % 4 === 0 && !Object.keys(body.resolutions || {}).length ? { success: false, ambiguous: [{ stashbox_id: 'pf-2', name: 'Ambig Person', candidates: [{ id: '81', name: 'Ambig Person', alias_list: [] }] }] } : { success: true, action: 'accepted', ensured_performers_count: 1, ensured_tags_count: 0 };
      if (act === 'update-performer' && body.fields && body.fields.name === 'Fail Please') throw new ApiError(400, 'Name conflict: different disambiguation');
      if (path.endsWith('accept-scene-face-matches') && body && body.selections && body.selections.some((x) => x.recommendation_id === 1001) && !body.selections.some((x) => x.resolved_performer_id || x.force_create))
        return { success: false, ambiguous: [{ recommendation_id: 1001, name: NAMES[1], candidates: [{ id: '5', name: NAMES[1], alias_list: ['Sam O'] }, { id: '6', name: NAMES[1] + ' B', alias_list: [] }] }] };
      return { success: true, auto_dismissed_rec_ids: [] };
    }
    if (path.startsWith('/identify/history')) {
      if (typeof window !== 'undefined' && window.__mockNoServerHistory) throw new ApiError(404, 'Not Found');
      const KEY = '__ss2MockIdentifyHistory';
      const load = () => { try { return JSON.parse(sessionStorage.getItem(KEY) || '{}'); } catch { return {}; } };
      const save = (v) => sessionStorage.setItem(KEY, JSON.stringify(v));
      const db = load(); const hm = path.match(/^\/identify\/history\/([\w-]+)(\/image)?$/);
      if (path === '/identify/history' && method === 'GET') {
        const entries = Object.values(db).map((r) => ({ ...r.entry, id: r.id, updatedAt: r.updatedAt, storedBytes: r.image ? Math.round(r.image.length * 0.75) : 0 })).sort((a, b) => b.createdAt - a.createdAt);
        return { entries, count: entries.length, total_bytes: entries.reduce((n, e) => n + e.storedBytes, 0), max_entries: 1000 };
      }
      if (path === '/identify/history' && method === 'DELETE') { const n = Object.keys(db).length; save({}); return { deleted: n }; }
      if (hm && hm[2] && method === 'GET') { if (!db[hm[1]] || !db[hm[1]].image) throw new ApiError(404, 'No stored image for this entry'); return { content_type: db[hm[1]].type, image_base64: db[hm[1]].image }; }
      if (hm && method === 'PUT') { const prev = db[hm[1]] || {}; db[hm[1]] = { id: hm[1], entry: body.entry, image: body.image_base64 || prev.image, type: body.image_type || prev.type || 'image/jpeg', updatedAt: Date.now() }; save(db); return { id: hm[1], updated_at: db[hm[1]].updatedAt }; }
      if (hm && method === 'DELETE') { const had = !!db[hm[1]]; delete db[hm[1]]; save(db); return { deleted: had }; }
    }
    if (path === '/identify' && method === 'POST') {
      if (body.image_url && /fail/.test(body.image_url)) throw new ApiError(400, 'Failed to fetch image: 403 Forbidden');
      const box = (x, y, w, h) => ({ x, y, width: w, height: h, confidence: 0.99 });
      const cand = (i, conf) => ({ stashdb_id: `mock-${i}`, name: NAMES[i % 8], confidence: conf, distance: 1 - conf, endpoint: 'stashdb.org', country: 'US', image_url: null, already_tagged: false });
      if (body.image_url && /none/.test(body.image_url)) return { faces: [], face_count: 0 };
      return { face_count: 2, faces: [{ box: box(120, 90, 160, 160), matches: [cand(0, 0.86), cand(1, 0.52), cand(2, 0.41)] }, { box: box(420, 130, 140, 140), matches: [] }] };
    }
    if (path === '/identify/scene' && method === 'POST') return { scene_id: body.scene_id, frames_analyzed: 40, frames_requested: 40, faces_detected: 31, persons: [
      { person_id: 0, frame_count: 22, best_match: { name: NAMES[0], confidence: 0.83, stashdb_id: 'mock-0', endpoint: 'stashdb.org', top_timestamps_sec: [65, 190, 420] }, all_matches: [
        { name: NAMES[0], confidence: 0.83, stashdb_id: 'mock-0', endpoint: 'stashdb.org', top_timestamps_sec: [65, 190, 420] }, { name: NAMES[1], confidence: 0.61, stashdb_id: 'mock-1', endpoint: 'stashdb.org', top_timestamps_sec: [90] }] },
      { person_id: 1, frame_count: 6, best_match: null, all_matches: [] }], errors: [], used_cache: false };
    if (path === '/recommendations/fingerprints/status') return { total_fingerprints: 1480, complete_fingerprints: 1412, pending_fingerprints: 0, error_fingerprints: 7, current_db_version: '2026.12.28', current_version_count: 1300, needs_refresh_count: 180, outdated_count: 172, total_scenes: 1500 };
    if (path === '/queue/status') return { queued: jobs.filter((j) => j.status === 'queued').length, running: jobs.filter((j) => j.status === 'running').length, running_jobs: jobs.filter((j) => j.status === 'running') };
    if (path === '/queue/types') return { types: JOB_TYPES };
    if (path === '/queue/schedules') return { schedules: JOB_TYPES.map((t) => ({ type: t.type_id, enabled: schedules[t.type_id] ? 1 : 0, interval_hours: t.default_interval_hours, priority: 50, last_run_at: null, next_run_at: schedules[t.type_id] ? '2027-01-08 04:00:00' : null })) };
    if (path === '/queue' && method === 'GET') { const st = params.get('status'); const lim = Number(params.get('limit') || 50); return { jobs: jobs.filter((j) => !st || j.status === st).slice(0, lim) }; }
    if (path === '/queue' && method === 'POST') { if (jobs.some((j) => j.type === body.type && ['queued', 'running'].includes(j.status))) throw new ApiError(409, `Job of type '${body.type}' is already queued or running`); const id = 100 + jobs.length; jobs.unshift({ id, type: body.type, status: 'queued', items_total: 0, items_processed: 0, triggered_by: 'user', created_at: new Date().toISOString() }); return { job_id: id, message: 'queued' }; }
    if (path === '/queue/history' && method === 'DELETE') { for (let i = jobs.length - 1; i >= 0; i--) if (!['running', 'queued'].includes(jobs[i].status)) jobs.splice(i, 1); return { message: 'ok' }; }
    if ((m = path.match(/^\/queue\/schedules\/(\w+)$/)) && method === 'PUT') { schedules[m[1]] = !!body.enabled; return { message: 'ok' }; }
    if ((m = path.match(/^\/queue\/(\d+)(\/stop|\/retry)?$/))) { const j = jobs.find((x) => x.id === Number(m[1])); if (j) { if (m[2] === '/stop') j.status = 'stopped'; else if (m[2] === '/retry') j.status = 'queued'; else jobs.splice(jobs.indexOf(j), 1); } return { message: 'ok', job_id: m[1] }; }
    if (path === '/database/info') return { version: '2026.12.28', performer_count: 452432, face_count: 1105063, sources: ['stashdb'], created_at: iso(1000) };
    throw new ApiError(404, `mock: no handler for ${method} ${path}`);
  }
  handler.calls = calls;
  handler.recs = recs;
  return handler;
}
