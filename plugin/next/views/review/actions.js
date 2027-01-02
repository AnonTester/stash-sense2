// Generic recommendation actions shared by every type. Type-specific actions live in the type's own module.
import { post, api, invalidate } from '../../api.js';

export const isUpstreamType = (type) => String(type).startsWith('upstream_');

// Types whose dismissal is a single POST on the recommendation's own id. (scene_face_match and
// duplicate_scenes are grouped rows with their own dismiss endpoints and are handled in their modules.)
export const SIMPLE_DISMISS_TYPES = new Set([
  'scene_fingerprint_match', 'duplicate_performer', 'duplicate_scene_files',
  'upstream_performer_changes', 'upstream_scene_changes', 'upstream_tag_changes', 'upstream_studio_changes',
]);

// Types where "accept" has one unambiguous default, so it can be applied to a whole selection. Merging performers and
// deleting duplicate scenes/files need a per-item choice of what to keep, so they stay one-at-a-time.
export const BULK_ACCEPT_TYPES = new Set([
  'scene_fingerprint_match',
  'upstream_performer_changes', 'upstream_scene_changes', 'upstream_tag_changes', 'upstream_studio_changes',
]);

export const acceptFingerprintMatch = (rec) => post('/recommendations/actions/accept-fingerprint-match', {
  recommendation_id: rec.id, scene_id: rec.details.local_scene_id, endpoint: rec.details.endpoint, stash_id: rec.details.stashbox_scene_id,
});

export function dismissRec(rec, { permanent = false } = {}) {
  if (isUpstreamType(rec.type)) return post(`/recommendations/${rec.id}/dismiss-upstream`, { permanent });
  return post(`/recommendations/${rec.id}/dismiss`, {});
}

export const undismissRec = (rec) => post(`/recommendations/${rec.id}/undismiss`, {});

export function resolveRec(rec, action, details) {
  return post(`/recommendations/${rec.id}/resolve`, { action, details: details || null });
}

export const getRec = (id) => api('GET', `/recommendations/${id}`);

export function refreshReviewData() { invalidate('/recommendations'); }
