// scene_face_match ("Face Recommendations"): per detected person, choose which candidate performer(s) to add to the scene.
import { html, useState, useRef, useMemo } from '../../vendor/index.js';
import { useApi, useAction } from '../../ui/hooks.js';
import { post, invalidate } from '../../api.js';
import { Card, Button, IconButton, Badge, Thumb, Checkbox, Skeleton, Empty, ActionBar } from '../../ui/kit.js';
import { toast, toastError, confirm, openModal } from '../../ui/overlay.js';
import { Icon } from '../../ui/icons.js';
import { relativeUrl, thumbnailUrl } from '../../util.js';
import { duration as fmtDuration, timeAgo } from '../../format.js';
import { registerDetail } from '../registry.js';
import { ExtLink } from './common.js';

// Same link conventions as the classic card: catalogue source > local performer (+ StashDB) > stash-box.
export function candidateLinks(c) {
  const endpoint = c.endpoint || 'stashdb.org';
  const host = (u) => { try { return new URL(u).hostname.replace(/^www\./, ''); } catch { return null; } };
  if (c.source) {
    const href = c.profile_url || c.catalogue_url;
    if (!href) return [{ text: `Source: ${c.source}` }];
    return [{ href, text: `View on ${(c.profile_url && host(c.profile_url)) || c.source}` }];
  }
  if (!c.local_performer_id) {
    if (!c.stashdb_id) return [];
    if (!endpoint.includes('.')) return [{ text: `Source: ${endpoint}` }];
    return [{ href: `https://${endpoint}/performers/${c.stashdb_id}`, text: `View on ${endpoint}` }];
  }
  const links = [{ href: `/performers/${encodeURIComponent(c.local_performer_id)}`, text: 'Local performer' }];
  if (c.stashdb_id && c.stashdb_id !== c.local_performer_id) links.unshift({ href: `https://stashdb.org/performers/${c.stashdb_id}`, text: 'View on stashdb.org' });
  if (c.profile_url) links.unshift({ href: c.profile_url, text: `View on ${host(c.profile_url) || 'source'}` });
  return links;
}

function Candidate({ c, checked, onToggle, onJump, onDismissOne, dismissed }) {
  const img = c.image_url ? thumbnailUrl(c.image_url) : null;
  const inactive = c.status !== 'pending' || dismissed;
  const stamps = (c.top_timestamps_sec || []).slice(0, 4);
  return html`<div class=${`ss2-cand ${checked ? 'is-checked' : ''} ${inactive ? 'is-inactive' : ''}`}>
    <div class="ss2-cand-main" onClick=${(e) => { if (!inactive && !e.target.closest('label, a, button')) onToggle(); }}>
      ${!inactive ? html`<${Checkbox} checked=${checked} onChange=${onToggle} />` : null}
      <${Thumb} src=${img} ratio="3 / 4" size=${64} fallback="user" />
      <div class="ss2-cand-body">
        <div class="ss2-cand-name">${c.name || 'Unknown'}${c.disambiguation ? html` <span class="ss2-muted">(${c.disambiguation})</span>` : null}</div>
        ${c.original_name ? html`<div class="ss2-muted ss2-small">aka ${c.original_name}</div>` : null}
        <div class="ss2-row-wrap"><${Badge} tone=${(c.confidence || 0) >= 0.5 ? 'ok' : 'neutral'}>${Math.round((c.confidence || 0) * 100)}% match<//>
          ${c.is_best_match ? html`<${Badge} tone="accent">Best<//>` : null}
          ${c.status !== 'pending' && !dismissed ? html`<${Badge}>${c.status}<//>` : null}</div>
        ${dismissed && c.dismissed_at ? html`<div class="ss2-faint-text">Dismissed ${timeAgo(c.dismissed_at)}</div>` : null}
      </div>
      ${onDismissOne ? (dismissed ? html`<${Button} size="sm" variant="ghost" class="ss2-cand-act" onClick=${onDismissOne}>Restore<//>`
        : html`<${IconButton} icon="x" label=${`Dismiss ${c.name || 'this match'}`} class="ss2-cand-act" onClick=${onDismissOne} />`) : null}
    </div>
    <div class="ss2-cand-links">${candidateLinks(c).map((l, i) => l.href ? html`<${ExtLink} key=${i} href=${l.href}>${l.text}<//>` : html`<span key=${i} class="ss2-muted">${l.text}</span>`)}</div>
    ${stamps.length ? html`<div class="ss2-jumps" aria-label="Jump to frames">${stamps.map((t, i) => html`<button key=${i} type="button" class="ss2-chip ss2-chip-sm" onClick=${() => onJump(t, (c.top_timestamp_boxes || [])[i])}>${fmtDuration(t)}</button>`)}</div>` : null}
  </div>`;
}

function Person({ person, index, selected, toggle, jump, dismissOne, dismissed }) {
  const frames = person.frame_count || 0;
  return html`<section class="ss2-person"><header class="ss2-person-head">Person ${(person.person_id ?? index) + 1}<span class="ss2-muted"> · ${frames} frame${frames === 1 ? '' : 's'}</span></header>
    <div class="ss2-person-cands">${(person.candidates || []).map((c) => html`<${Candidate} key=${c.recommendation_id} c=${c} dismissed=${dismissed}
      checked=${selected.has(c.recommendation_id)} onToggle=${() => toggle(c.recommendation_id)} onJump=${jump}
      onDismissOne=${dismissOne ? () => dismissOne(c) : null} />`)}</div></section>`;
}

// Choose the right local performer for names that matched several existing ones, or create a new one.
export function AmbiguousChooser({ items, close }) {
  const [picked, setPicked] = useState(() => new Map());
  const set = (id, v) => setPicked((m) => new Map(m).set(id, v));
  return html`<div class="ss2-modal-body ss2-stack">
    <p>${items.length} performer name${items.length === 1 ? '' : 's'} matched an existing performer's name or alias, but nothing confirms it is the same person. Pick the right one for each, or create a new performer.</p>
    ${items.map((it) => {
      const cur = picked.get(it.recommendation_id);
      return html`<${Card} key=${it.recommendation_id}>
        <h4 class="ss2-card-title">${it.name || 'Unknown'}</h4>
        ${it.image_url || it.profile_url ? html`<div class="ss2-row ss2-muted ss2-small">${it.image_url ? html`<${Thumb} src=${thumbnailUrl(it.image_url)} size=${44} ratio="3 / 4" fallback="user" />` : null}
          <span>Originally matched</span>${it.profile_url ? html`<${ExtLink} href=${it.profile_url}>${it.source ? `View on ${it.source}` : 'View source'}<//>` : null}</div>` : null}
        <div class="ss2-choices">${(it.candidates || []).map((c) => html`<button key=${c.id} type="button" class=${`ss2-choice ${cur && cur.resolvedPerformerId === String(c.id) ? 'is-selected' : ''}`}
          onClick=${() => set(it.recommendation_id, { resolvedPerformerId: String(c.id) })}>
          <${Thumb} src=${c.image_path ? relativeUrl(c.image_path) : null} size=${48} ratio="3 / 4" fallback="user" />
          <span class="ss2-choice-body"><strong>${c.name || 'Unknown'}</strong>${(c.alias_list || []).length ? html`<span class="ss2-muted ss2-small">aka ${(c.alias_list || []).slice(0, 4).join(', ')}</span>` : null}</span>
          ${cur && cur.resolvedPerformerId === String(c.id) ? html`<${Icon} name="check" size=${18} />` : null}</button>`)}
          <button type="button" class=${`ss2-choice ${cur && cur.forceCreate ? 'is-selected' : ''}`} onClick=${() => set(it.recommendation_id, { forceCreate: true })}>
            <span class="ss2-choice-body"><strong>None of these</strong><span class="ss2-muted ss2-small">Create as a new performer</span></span>${cur && cur.forceCreate ? html`<${Icon} name="check" size=${18} />` : null}</button></div>
      <//>`;
    })}
    <div class="ss2-modal-actions"><${Button} variant="ghost" onClick=${() => close(null)}>Cancel<//>
      <${Button} variant="primary" disabled=${picked.size < items.length} onClick=${() => close(picked)}>Confirm and continue<//></div>
  </div>`;
}

function FaceMatchDetail({ rec, busy, onDone, reload }) {
  const d = rec.details || {};
  const pending = rec.status === 'pending';
  const sceneId = String(d.scene_id || '');
  const scene = useApi(sceneId ? `/recommendations/scene/${sceneId}` : null, { ttl: 60000 });
  const sc = scene.data;
  const persons = d.persons || [];
  const dismissedPersons = d.dismissed_persons || [];
  const [showDismissed, setShowDismissed] = useState(false);
  const videoRef = useRef(null);
  const [box, setBox] = useState(null);

  // Pre-select the best candidate of each person when it is well supported (same rule as the classic UI).
  const initial = useMemo(() => {
    const s = new Set();
    for (const p of persons) for (const c of p.candidates || []) if (c.is_best_match && (c.frame_count || 0) > 5 && (c.confidence || 0) >= 0.10 && c.status === 'pending') s.add(c.recommendation_id);
    return s;
  }, [rec.id]);
  const [selected, setSelected] = useState(initial);
  const toggle = (id) => setSelected((s) => { const n = new Set(s); n.has(id) ? n.delete(id) : n.add(id); return n; });

  const streams = Array.isArray(sc && sc.sceneStreams) ? sc.sceneStreams.filter((s) => s.url) : [];
  const streamUrl = relativeUrl(sc && sc.paths && sc.paths.stream);
  const poster = relativeUrl(sc && sc.paths && sc.paths.screenshot);
  const title = (sc && sc.title) || d.scene_title || `Scene ${sceneId}`;

  const jump = (t, b) => {
    const v = videoRef.current; if (!v) return;
    v.pause(); v.currentTime = t;
    if (b && v.videoWidth && v.videoHeight) setBox({ l: b.x / v.videoWidth * 100, t: b.y / v.videoHeight * 100, w: b.width / v.videoWidth * 100, h: b.height / v.videoHeight * 100, at: t }); else setBox(null);
  };
  const onTime = () => { const v = videoRef.current; if (box && v && Math.abs(v.currentTime - box.at) > 0.5) setBox(null); };

  const [dismissOne] = useAction(async (c) => {
    const dismissed = c.status === 'pending';
    try {
      await post(`/recommendations/actions/${dismissed ? 'dismiss' : 'undismiss'}-scene-face-match`, { rec_id: c.recommendation_id });
      invalidate('/recommendations'); toast(dismissed ? 'Candidate dismissed' : 'Candidate restored'); reload();
    } catch (e) { toastError(e); }
  });
  const restoreOne = async (c) => {
    try { await post('/recommendations/actions/undismiss-scene-face-match', { rec_id: c.recommendation_id }); invalidate('/recommendations'); toast('Match restored'); reload(); } catch (e) { toastError(e); }
  };

  const submit = async (resolutions) => post('/recommendations/actions/accept-scene-face-matches', {
    scene_id: sceneId,
    selections: [...selected].map((id) => { const r = resolutions && resolutions.get(id); return { recommendation_id: id, resolved_performer_id: r ? r.resolvedPerformerId : undefined, force_create: r ? !!r.forceCreate : false }; }),
  });
  const [accept, accepting] = useAction(async () => {
    if (!selected.size) { toast({ tone: 'warn', message: 'Select at least one performer to accept.' }); return; }
    try {
      let result = await submit();
      if (result.success === false && result.ambiguous) {
        const map = await openModal({ title: 'Choose the right performer', size: 'lg', render: (close) => html`<${AmbiguousChooser} items=${result.ambiguous} close=${close} />` });
        if (!map) return; // cancelled: nothing was applied
        result = await submit(map);
      }
      if (result.success === false && result.stale_performers) { toast({ tone: 'warn', message: result.detail || 'A matched performer no longer exists in Stash.' }); return; }
      toast({ tone: 'ok', message: 'Performers added' });
      onDone(rec.id);
    } catch (e) { toastError(e, 'Could not accept: '); }
  });
  const [rejectAll, rejecting] = useAction(async () => {
    const ok = await confirm({ title: 'Reject all for this scene?', body: 'It moves to Dismissed, but may come back if a later scan finds new matches.', confirmLabel: 'Reject all', danger: true });
    if (!ok) return;
    try { await post('/recommendations/actions/reject-all-scene-face-matches', { scene_id: sceneId }); toast('Rejected'); onDone(rec.id); } catch (e) { toastError(e); }
  });

  const dismissedCount = d.dismissed_count || dismissedPersons.reduce((n, p) => n + (p.candidates || []).length, 0);
  return html`<div class="ss2-stack">
    <div class="ss2-row-wrap"><a class="ss2-link" href=${`/scenes/${sceneId}`} target="_blank" rel="noopener"><strong>${title}</strong> <${Icon} name="external" size=${14} /></a></div>
    ${scene.loading && !sc ? html`<${Skeleton} h=${240} r="14px" />`
      : (streams.length || streamUrl) ? html`<div class="ss2-video-wrap"><video ref=${videoRef} class="ss2-video" controls preload="metadata" poster=${poster || undefined} onTimeUpdate=${onTime}>
            ${streams.length ? streams.map((s, i) => html`<source key=${i} src=${relativeUrl(s.url)} type=${s.mime_type || undefined} />`) : html`<source src=${streamUrl} />`}</video>
          ${box ? html`<div class="ss2-bbox" style=${`left:${box.l}%;top:${box.t}%;width:${box.w}%;height:${box.h}%`}></div>` : null}</div>`
      : html`<div class="ss2-note">No video preview available.</div>`}

    <div class="ss2-persons">${persons.map((p, i) => html`<${Person} key=${p.person_id ?? i} person=${p} index=${i} selected=${selected} toggle=${toggle} jump=${jump}
      dismissOne=${pending ? dismissOne : null} />`)}</div>
    ${!persons.length ? html`<${Empty} icon="user" title="No candidates">Every candidate for this scene was dismissed or the scene has no matches.<//>` : null}

    ${pending && dismissedCount > 0 ? html`<div><${Button} variant="ghost" size="sm" icon=${showDismissed ? 'chevron-up' : 'chevron-down'} onClick=${() => setShowDismissed(!showDismissed)}>${showDismissed ? 'Hide' : 'Show'} dismissed (${dismissedCount})<//></div>` : null}
    ${pending && showDismissed ? html`<div class="ss2-persons">${dismissedPersons.map((p, i) => html`<${Person} key=${'d' + i} person=${p} index=${i} selected=${new Set()} toggle=${() => {}} jump=${jump} dismissed=${true} dismissOne=${restoreOne} />`)}</div>` : null}

    ${pending ? html`<${ActionBar}>
      <${Button} variant="primary" icon="check" busy=${accepting} disabled=${busy || rejecting} onClick=${accept}>Accept selected${selected.size ? ` (${selected.size})` : ''}<//>
      <${Button} variant="secondary" icon="x" busy=${rejecting} disabled=${accepting} onClick=${rejectAll}>Reject all<//>
    <//>` : html`<${Card}>Status: <strong>${rec.status}</strong><//>`}
  </div>`;
}

registerDetail('scene_face_match', FaceMatchDetail);
