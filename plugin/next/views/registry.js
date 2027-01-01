// Recommendation type registry: one entry per type, describing how it appears in the inbox and which
// component renders its detail view. Detail modules are added per type as they are ported; a type without
// one falls back to the generic detail (key facts + dismiss).
import { pct, timeAgo } from '../format.js';

export const WORKFLOWS = [
  { id: 'scenes', label: 'Scenes', icon: 'film', types: ['scene_fingerprint_match', 'scene_face_match', 'duplicate_scenes', 'duplicate_scene_files'] },
  { id: 'performers', label: 'Performers', icon: 'users', types: ['upstream_performer_changes', 'duplicate_performer'] },
  { id: 'metadata', label: 'Metadata sync', icon: 'tag', types: ['upstream_scene_changes', 'upstream_tag_changes', 'upstream_studio_changes'] },
];

const base = (o) => ({ detail: null, bulk: [], ...o });

export const TYPE_META = {
  scene_fingerprint_match: base({
    label: 'Stash-box tagger', icon: 'tag', workflow: 'scenes',
    blurb: 'Scenes in your library that match a scene on a stash-box by fingerprint. Accepting links the scene to it and imports its metadata.',
    summarize: (r) => {
      const d = r.details || {};
      return { title: d.local_scene_title || d.scene_title || d.title || `Scene ${d.local_scene_id || r.target_id}`,
        subtitle: [d.stash_box_title || d.matched_title, d.studio || d.stash_box_studio].filter(Boolean).join(' · '),
        image: d.stash_box_image || null, badges: [d.high_confidence && { tone: 'ok', text: 'High confidence' }].filter(Boolean) };
    },
  }),
  scene_face_match: base({
    label: 'Face matches', icon: 'identify', workflow: 'scenes',
    blurb: 'Performers recognised by face in scenes that do not list them yet.',
    summarize: (r) => {
      const d = r.details || {};
      const persons = d.persons || [];
      const names = persons.map((p) => p.candidates && p.candidates[0] && p.candidates[0].name).filter(Boolean);
      return { title: d.scene_title || `Scene ${d.scene_id || r.target_id}`,
        subtitle: names.slice(0, 3).join(', ') + (names.length > 3 ? ` +${names.length - 3}` : ''),
        image: persons[0] && persons[0].candidates && persons[0].candidates[0] && persons[0].candidates[0].image_url || d.image_url || null,
        badges: [persons.length > 1 && { tone: 'info', text: `${persons.length} people` }].filter(Boolean) };
    },
  }),
  duplicate_scenes: base({
    label: 'Duplicate scenes', icon: 'layers', workflow: 'scenes',
    blurb: 'Scenes that look like the same video. Keep one, merge the others into it, or mark them as not duplicates.',
    summarize: (r) => {
      const d = r.details || {};
      const src = d.source_summary || d.scene_a_summary || {};
      return { title: src.title || `Scene ${d.source_scene_id || d.scene_a_id || r.target_id}`,
        subtitle: d.match_count ? `${d.match_count} possible ${d.match_count === 1 ? 'duplicate' : 'duplicates'}` : '',
        image: (d.source_scene_id || d.scene_a_id) ? `/scene/${d.source_scene_id || d.scene_a_id}/screenshot` : null, badges: [] };
    },
  }),
  duplicate_scene_files: base({
    label: 'Duplicate files', icon: 'copy', workflow: 'scenes',
    blurb: 'Scenes with more than one video file. Keep the best one and delete the rest to free space.',
    summarize: (r) => {
      const d = r.details || {};
      return { title: d.scene_title || d.title || `Scene ${r.target_id}`, subtitle: d.file_count ? `${d.file_count} files` : '', image: (d.scene_id || r.target_id) ? `/scene/${d.scene_id || r.target_id}/screenshot` : null, badges: [] };
    },
  }),
  upstream_performer_changes: base({
    label: 'Performer updates', icon: 'users', workflow: 'performers',
    blurb: 'Performers whose stash-box entry changed since you last synced. Choose which fields to take.',
    summarize: (r) => {
      const d = r.details || {};
      const ch = d.changes || [];
      return { title: d.performer_name || `Performer ${d.performer_id || r.target_id}`,
        subtitle: ch.length ? ch.slice(0, 3).map((c) => c.field_label || c.field).join(', ') + (ch.length > 3 ? ` +${ch.length - 3}` : '') : (d.upstream_status || ''),
        image: d.performer_image_path || null,
        badges: [d.upstream_status && d.upstream_status !== 'active' && { tone: 'warn', text: d.upstream_status }, d.endpoint_name && { tone: 'neutral', text: d.endpoint_name }].filter(Boolean) };
    },
  }),
  duplicate_performer: base({
    label: 'Duplicate performers', icon: 'merge', workflow: 'performers',
    blurb: 'Performers in your library that are probably the same person.',
    summarize: (r) => {
      const d = r.details || {};
      return { title: [d.performer_a_name || d.name_a, d.performer_b_name || d.name_b].filter(Boolean).join(' / ') || `Performers ${r.target_id}`, subtitle: '', image: ((d.performers || [])[0] || {}).image_path || null, badges: [] };
    },
  }),
  upstream_scene_changes: base({
    label: 'Scene updates', icon: 'film', workflow: 'metadata',
    blurb: 'Scenes whose stash-box entry changed. Review metadata, performers, studio and tags.',
    summarize: (r) => {
      const d = r.details || {};
      const parts = (d.changes || []).slice(0, 3).map((c) => c.field_label || c.field);
      const pc = d.performer_changes || {}; const tc = d.tag_changes || {};
      if ((pc.added || []).length) parts.push(`+${pc.added.length} performer${pc.added.length > 1 ? 's' : ''}`);
      if ((tc.added || []).length) parts.push(`+${tc.added.length} tag${tc.added.length > 1 ? 's' : ''}`);
      if (d.studio_change != null) parts.push('studio');
      return { title: d.scene_name || d.scene_title || d.title || `Scene ${d.scene_id || r.target_id}`, subtitle: parts.join(', '), image: d.scene_id ? `/scene/${d.scene_id}/screenshot` : null, badges: [d.endpoint_name && { tone: 'neutral', text: d.endpoint_name }].filter(Boolean) };
    },
  }),
  upstream_tag_changes: base({
    label: 'Tag updates', icon: 'tag', workflow: 'metadata',
    blurb: 'Tags whose stash-box entry changed.',
    summarize: (r) => {
      const d = r.details || {};
      return { title: d.tag_name || d.name || `Tag ${r.target_id}`, subtitle: (d.changes || []).map((c) => c.field_label || c.field).join(', '), image: null, badges: [] };
    },
  }),
  upstream_studio_changes: base({
    label: 'Studio updates', icon: 'building', workflow: 'metadata',
    blurb: 'Studios whose stash-box entry changed.',
    summarize: (r) => {
      const d = r.details || {};
      return { title: d.studio_name || d.name || `Studio ${r.target_id}`, subtitle: (d.changes || []).map((c) => c.field_label || c.field).join(', '), image: null, badges: [] };
    },
  }),
};

export const ALL_TYPES = WORKFLOWS.flatMap((w) => w.types);

export function typeMeta(type) {
  return TYPE_META[type] || base({ label: type, icon: 'inbox', workflow: 'scenes', blurb: '', summarize: (r) => ({ title: `#${r.id}`, subtitle: r.type, image: null, badges: [] }) });
}

// Normalised row used by the list: { title, subtitle, image, badges, score, when }
export function summarize(rec) {
  const s = typeMeta(rec.type).summarize(rec);
  const score = rec.confidence != null ? rec.confidence : null;
  return { ...s, score, scoreText: score != null ? pct(score) : '', when: timeAgo(rec.updated_at || rec.created_at) };
}

export function registerDetail(type, component, extras = {}) {
  if (TYPE_META[type]) Object.assign(TYPE_META[type], { detail: component }, extras);
}
