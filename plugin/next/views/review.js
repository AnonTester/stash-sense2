// Review: the unified inbox. List pane (filters, search, sort, selection, infinite load) + detail pane.
// Desktop (>= 1100px): both side by side. Phone/tablet: one pane at a time, driven by the URL (?rec=).
import { html, useState, useEffect, useMemo, useRef, useCallback } from '../vendor/index.js';
import { useAppContext } from '../app.js';
import { api, get, post, qs, invalidate } from '../api.js';
import { useApi, useMedia, useAction, useKey } from '../ui/hooks.js';
import { Icon } from '../ui/icons.js';
import { FooterContext, Button, IconButton, Chip, Segmented, Badge, Card, Thumb, ListSkeleton, Empty, ErrorState, Checkbox, Menu, Skeleton } from '../ui/kit.js';
import { toast, toastError, confirm, openModal } from '../ui/overlay.js';
import { WORKFLOWS, ALL_TYPES, typeMeta, summarize } from './registry.js';
import { GenericDetail } from './review/generic.js';
import './review/stashboxmatch.js';
import './review/facematch.js';
import './review/dupperformer.js';
import './review/duplicatescenes.js';
import './review/duplicatefiles.js';
import './review/upstream.js';
import './review/upstreamscene.js';
import { openBulkAccept, runBulk } from './review/upstreambulk.js';
import { dismissRec, undismissRec, SIMPLE_DISMISS_TYPES, BULK_ACCEPT_TYPES, acceptFingerprintMatch, getRec, isUpstreamType } from './review/actions.js';
import { displayImage } from '../util.js';
import { debounce, plural } from '../format.js';

const PAGE = 50;

// ---------- data: paged list for one type/status ----------
function useRecList(type, status) {
  const [state, setState] = useState({ items: [], total: 0, loading: true, more: false, error: null });
  const seq = useRef(0);

  const loadPage = useCallback(async (reset) => {
    const mine = ++seq.current;
    setState((s) => ({ ...s, loading: reset || s.items.length === 0, more: !reset, error: null, items: reset ? [] : s.items }));
    try {
      const offset = reset ? 0 : stateRef.current.items.length;
      const res = await get(`/recommendations${qs({ type, status, limit: PAGE, offset })}`, { ttl: 0, force: true });
      if (mine !== seq.current) return;
      setState((s) => {
        const items = reset ? res.recommendations : [...s.items, ...res.recommendations.filter((r) => !s.items.some((x) => x.id === r.id))];
        return { items, total: res.total, loading: false, more: false, error: null };
      });
    } catch (error) {
      if (mine === seq.current) setState((s) => ({ ...s, loading: false, more: false, error }));
    }
  }, [type, status]);

  const stateRef = useRef(state);
  stateRef.current = state;
  useEffect(() => { if (type) loadPage(true); }, [type, status, loadPage]);

  return {
    ...state,
    hasMore: state.items.length < state.total,
    loadMore: () => { if (!state.more && !state.loading) loadPage(false); },
    reload: () => loadPage(true),
    remove: (ids) => setState((s) => ({ ...s, items: s.items.filter((r) => !ids.includes(r.id)), total: Math.max(0, s.total - ids.length) })),
  };
}

function sortItems(items, sort) {
  const copy = [...items];
  if (sort === 'newest') copy.sort((a, b) => String(b.updated_at || b.created_at).localeCompare(String(a.updated_at || a.created_at)));
  else if (sort === 'oldest') copy.sort((a, b) => String(a.updated_at || a.created_at).localeCompare(String(b.updated_at || b.created_at)));
  else copy.sort((a, b) => (b.confidence ?? -1) - (a.confidence ?? -1));
  return copy;
}

// ---------- row ----------
const PORTRAIT_TYPES = new Set(['scene_face_match', 'upstream_performer_changes', 'duplicate_performer']);
function RecRow({ rec, active, selecting, selected, onOpen, onToggle }) {
  const s = useMemo(() => summarize(rec), [rec]);
  const meta = typeMeta(rec.type);
  // Performer photos are portrait, scene images landscape: give each its natural shape so nothing is cropped.
  const portrait = PORTRAIT_TYPES.has(rec.type);
  const img = displayImage(s.image);
  return html`<div class=${`ss2-rec ${active ? 'is-active' : ''} ${selected ? 'is-selected' : ''}`} role="button" tabindex="0" data-rec=${rec.id}
      onClick=${() => (selecting ? onToggle(rec) : onOpen(rec))}
      onKeyDown=${(e) => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); selecting ? onToggle(rec) : onOpen(rec); } }}>
    ${selecting ? html`<span onClick=${(e) => e.stopPropagation()}><${Checkbox} checked=${selected} onChange=${() => onToggle(rec)} /></span>` : null}
    <${Thumb} src=${img} size=${portrait ? 48 : 92} ratio=${portrait ? '3 / 4' : '16 / 9'} fallback=${portrait ? 'user' : 'film'} />
    <div class="ss2-rec-body">
      <div class="ss2-rec-title ss2-trunc">${s.title}</div>
      ${s.subtitle ? html`<div class="ss2-rec-sub ss2-trunc ss2-muted">${s.subtitle}</div>` : null}
      <div class="ss2-rec-tags">${s.badges.map((b, i) => html`<${Badge} tone=${b.tone} key=${i}>${b.text}<//>`)}${s.when ? html`<span class="ss2-faint-text">${s.when}</span>` : null}</div>
    </div>
    ${s.scoreText ? html`<span class="ss2-rec-score">${s.scoreText}</span>` : null}
    ${!selecting ? html`<${Icon} name="chevron-right" size=${18} class="ss2-rec-chev" />` : null}
  </div>`;
}

function OverviewSection({ type, status, q, onOpen, onViewAll }) {
  const meta = typeMeta(type);
  const res = useApi(`/recommendations${qs({ type, status, limit: 5 })}`, { ttl: 10000 });
  const items = ((res.data && res.data.recommendations) || []).filter((r) => !q || summarize(r).title.toLowerCase().includes(q.toLowerCase()));
  if (res.loading && !res.data) return html`<div class="ss2-ov"><${Skeleton} h=${18} w="40%" /><div style="height:8px"></div><${ListSkeleton} rows=${2} /></div>`;
  if (!res.data || (res.data.total === 0)) return null;
  return html`<section class="ss2-ov">
    <header class="ss2-ov-head"><${Icon} name=${meta.icon} size=${18} /><h3 class="ss2-grow">${meta.label}</h3>
      <button class="ss2-link-btn" onClick=${() => onViewAll(type)}>View all ${res.data.total}<${Icon} name="chevron-right" size=${16} /></button></header>
    <div class="ss2-rec-list">${items.map((r) => html`<${RecRow} key=${r.id} rec=${r} onOpen=${onOpen} />`)}</div>
  </section>`;
}

// ---------- detail pane ----------
function DetailPane({ id, listType, onClose, onRemoved, onPrev, onNext, position }) {
  const { navigate } = useAppContext();
  const res = useApi(id ? `/recommendations/${id}` : null, { ttl: 5000 });
  const rec = res.data;
  const [footer, setFooter] = useState(undefined); // undefined until the footer element exists
  const [dismiss, dismissing] = useAction(async (opts) => {
    await dismissRec(rec, opts);
    toast({ tone: 'ok', message: 'Dismissed', action: { label: 'Undo', onClick: async () => { try { await undismissRec(rec); onRemoved(null, true); toast('Restored'); } catch (e) { toastError(e); } } } });
    onRemoved(rec.id);
  });
  if (res.loading && !rec) return html`<div class="ss2-detail"><div class="ss2-detail-scroll"><${Skeleton} h=${26} w="50%" /><div style="height:16px"></div><${Skeleton} h=${220} r="14px" /></div></div>`;
  if (res.error && !rec) return html`<div class="ss2-detail"><${ErrorState} error=${res.error} onRetry=${res.reload} /></div>`;
  const meta = typeMeta(rec.type);
  const s = summarize(rec);
  const Detail = meta.detail;
  const ctx = { rec, busy: dismissing, onDismiss: dismiss, onDone: (removedId, extra = []) => onRemoved(removedId ?? rec.id, false, extra), reload: res.reload };
  return html`<div class="ss2-detail">
    <header class="ss2-detail-head">
      <${IconButton} icon="arrow-left" label="Back to list" class="ss2-only-narrow" onClick=${onClose} />
      <div class="ss2-grow"><div class="ss2-detail-kicker">${meta.label}</div><h2 class="ss2-trunc">${s.title}</h2></div>
      ${position ? html`<span class="ss2-muted ss2-small">${position}</span>` : null}
      <${IconButton} icon="chevron-up" label="Previous" onClick=${onPrev} disabled=${!onPrev} />
      <${IconButton} icon="chevron-down" label="Next" onClick=${onNext} disabled=${!onNext} />
    </header>
    <${FooterContext.Provider} value=${footer === undefined ? null : footer}>
      <div class="ss2-detail-scroll">${Detail ? html`<${Detail} ...${ctx} />` : html`<${GenericDetail} ...${ctx} />`}</div>
      <div class="ss2-detail-footer" ref=${setFooter}></div>
    <//>
  </div>`;
}

// ---------- main ----------
export function Review() {
  const { route, navigate, counts } = useAppContext();
  const wide = useMedia('(min-width: 1100px)');
  const { type, status, rec: openId, q, sort } = route;
  const list = useRecList(type, status);
  const [selecting, setSelecting] = useState(false);
  const [selected, setSelected] = useState(() => new Set());
  const [search, setSearch] = useState(q);
  const pushSearch = useMemo(() => debounce((v) => navigate({ q: v }, { replace: true }), 250), [navigate]);
  useEffect(() => setSearch(q), [q]);

  const countMap = (counts.data && counts.data.counts) || {};
  const totalFor = (t) => Object.values(countMap[t] || {}).reduce((a, b) => a + b, 0);
  const statusCount = (s) => (type ? (countMap[type] && countMap[type][s]) || 0 : ALL_TYPES.reduce((n, t) => n + ((countMap[t] && countMap[t][s]) || 0), 0));

  // Visible, searched and sorted items (type view).
  const visible = useMemo(() => {
    let items = list.items;
    if (q) { const needle = q.toLowerCase(); items = items.filter((r) => { const s = summarize(r); return `${s.title} ${s.subtitle}`.toLowerCase().includes(needle); }); }
    return sortItems(items, sort);
  }, [list.items, q, sort]);

  // A search needs the whole queue to be meaningful; pull the remaining pages (bounded).
  useEffect(() => { if (q && type && list.hasMore && !list.more && !list.loading && list.items.length < 1000) list.loadMore(); }, [q, type, list.items.length, list.hasMore, list.more, list.loading]);

  // Infinite scroll sentinel
  const sentinel = useRef(null);
  useEffect(() => {
    if (!sentinel.current || !type) return undefined;
    const io = new IntersectionObserver((es) => { if (es[0].isIntersecting && list.hasMore) list.loadMore(); }, { rootMargin: '300px' });
    io.observe(sentinel.current);
    return () => io.disconnect();
  }, [type, list.hasMore, list.items.length]);

  const idx = visible.findIndex((r) => r.id === openId);
  const open = (r) => navigate({ rec: r.id, type: r.type });
  const closeDetail = () => navigate({ rec: null });
  const go = (i) => { const r = visible[i]; if (r) navigate({ rec: r.id, type: r.type }, { replace: true }); };

  const onRemoved = (removedId, reloadAll, extraIds = []) => {
    invalidate('/recommendations');
    counts.reload();
    if (reloadAll) { list.reload(); return; }
    if (removedId != null) {
      // Move on to the neighbour, or back to the list when that was the last one.
      const gone = new Set([removedId, ...extraIds]);
      const nextRec = visible.slice(idx + 1).find((r) => !gone.has(r.id)) || visible.slice(0, Math.max(0, idx)).reverse().find((r) => !gone.has(r.id));
      list.remove([...gone]);
      if (nextRec && wide) navigate({ rec: nextRec.id }, { replace: true });
      else navigate({ rec: null }, { replace: true });
    }
  };

  useKey((e, typing) => {
    if (typing || e.metaKey || e.ctrlKey || e.altKey) return;
    if (e.key === 'j' || e.key === 'ArrowDown') { if (visible.length) { e.preventDefault(); go(Math.min(visible.length - 1, idx + 1)); } }
    else if (e.key === 'k' || e.key === 'ArrowUp') { if (visible.length) { e.preventDefault(); go(Math.max(0, idx - 1)); } }
    else if (e.key === 'Escape' && openId) closeDetail();
    else if (e.key === '/') { e.preventDefault(); document.getElementById('ss2-search')?.focus(); }
  }, [visible, idx, openId]);

  // Deep link to a recommendation: make sure its type is set so the list shows next to it.
  useEffect(() => {
    if (openId && !type) api('GET', `/recommendations/${openId}`).then((r) => navigate({ type: r.type }, { replace: true })).catch(() => {});
  }, [openId, type]);

  const canBulkDismiss = type && SIMPLE_DISMISS_TYPES.has(type) && status === 'pending';
  const [bulkDismiss, bulking] = useAction(async () => {
    const ids = [...selected];
    const ok = await confirm({ title: `Dismiss ${plural(ids.length, 'item')}?`, body: 'They will not be suggested again until the next analysis.', confirmLabel: 'Dismiss', danger: true });
    if (!ok) return;
    const recs = list.items.filter((r) => selected.has(r.id));
    const results = await Promise.allSettled(recs.map((r) => dismissRec(r)));
    const done = recs.filter((_, i) => results[i].status === 'fulfilled').map((r) => r.id);
    list.remove(done); invalidate('/recommendations'); counts.reload();
    setSelected(new Set()); setSelecting(false);
    const failed = results.length - done.length;
    toast({ tone: failed ? 'error' : 'ok', message: failed ? `Dismissed ${done.length}, ${failed} failed` : `Dismissed ${plural(done.length, 'item')}`,
      action: done.length ? { label: 'Undo', onClick: async () => { await Promise.allSettled(recs.filter((r) => done.includes(r.id)).map(undismissRec)); list.reload(); counts.reload(); } } : null });
  });

  const canBulkAccept = type && BULK_ACCEPT_TYPES.has(type) && status === 'pending';
  const [bulkAccept, accepting] = useAction(async () => {
    const recs = list.items.filter((r) => selected.has(r.id));
    if (!recs.length) return;
    const upstream = isUpstreamType(type);
    const weak = upstream ? 0 : recs.filter((r) => !(r.details && r.details.high_confidence)).length;
    const ok = await confirm({
      title: `Accept ${plural(recs.length, 'item')}?`,
      body: upstream ? 'Each is applied with the default choices: upstream values win (unless empty) and alias and URL lists are merged. Review them one by one instead if you want to choose per field.'
        : `Each local scene is linked to its Stash-box match and the match's metadata is applied.${weak ? ` ${weak} of them ${weak === 1 ? 'is' : 'are'} not marked high confidence.` : ''}`,
      confirmLabel: 'Accept', danger: false });
    if (!ok) return;
    let accepted = 0; const failed = []; let pending = 0; let extra = '';
    if (upstream) {
      const res = await runBulk(type, recs, { onProgress: () => {}, cancelled: () => false });
      accepted = res.accepted + res.inSync + res.cleaned; failed.push(...res.failed); pending = res.pending;
      if (res.created) extra = ` ${plural(res.created, 'performer')} created.`;
    } else {
      const covered = new Set(); // accepting one match can dismiss other suggestions for the same scene
      for (const r of recs) {
        if (covered.has(r.id)) continue;
        try { const out = await acceptFingerprintMatch(r); accepted += 1; ((out && out.auto_dismissed_rec_ids) || []).forEach((id) => covered.add(id)); }
        catch (e) { failed.push(`${summarize(r).title}: ${e.message}`); }
      }
      const skipped = recs.filter((r) => covered.has(r.id)).length;
      if (skipped) extra = ` ${plural(skipped, 'duplicate suggestion')} for the same scenes skipped.`;
    }
    invalidate('/recommendations'); setSelected(new Set()); setSelecting(false); list.reload(); counts.reload();
    toast({ tone: failed.length ? 'error' : 'ok', message: failed.length
      ? `Accepted ${accepted}, ${failed.length} failed (${failed[0]})` : `Accepted ${plural(accepted, 'item')}.${extra}${pending ? ` ${pending} left pending.` : ''}` });
  });

  // Tagger matches: "Accept all high-confidence" (same endpoint and rule as the classic button). The count comes from the sidecar.
  const isTagger = type === 'scene_fingerprint_match' && status === 'pending';
  const [hiConf, setHiConf] = useState(null);
  useEffect(() => {
    if (!isTagger) { setHiConf(null); return undefined; }
    let live = true;
    post('/recommendations/actions/fingerprint-match-stats', {}).then((r) => live && setHiConf(r && Number.isFinite(r.high_confidence) ? r.high_confidence : null)).catch(() => live && setHiConf(null));
    return () => { live = false; };
  }, [isTagger, list.total]);
  const [acceptHigh, acceptingHigh] = useAction(async () => {
    const ok = await confirm({ title: `Accept all high-confidence matches${hiConf ? ` (${hiConf})` : ''}?`,
      body: 'Every pending match marked high confidence is linked to its Stash-box scene and its metadata applied. Matches marked "Review recommended" are left for you.', confirmLabel: 'Accept all', danger: false });
    if (!ok) return;
    try {
      const r = await post('/recommendations/actions/accept-all-fingerprint-matches', {});
      invalidate('/recommendations'); list.reload(); counts.reload();
      toast({ tone: 'ok', message: `Accepted ${plural((r && r.accepted_count) || 0, 'match', 'matches')}` });
    } catch (e) { toastError(e, 'Could not accept: '); }
  });

  const openTypePicker = () => openModal({ title: 'Choose a type', size: 'sm', render: (close) => html`<div class="ss2-picker">
      <button type="button" class=${`ss2-picker-item ${!type ? 'is-active' : ''}`} onClick=${() => { close(); navigate({ type: null, rec: null }); }}>
        <${Icon} name="inbox" size=${20} /><span class="ss2-grow">All types</span><${Badge}>${statusCount(status)}<//></button>
      ${WORKFLOWS.map((w) => html`<div key=${w.id} class="ss2-picker-group"><div class="ss2-picker-head">${w.label}</div>
        ${w.types.map((t) => { const n = (countMap[t] && countMap[t][status]) || 0; return html`<button key=${t} type="button" class=${`ss2-picker-item ${type === t ? 'is-active' : ''} ${n ? '' : 'is-empty'}`}
          onClick=${() => { close(); navigate({ type: t, rec: null }); }}><${Icon} name=${typeMeta(t).icon} size=${20} /><span class="ss2-grow">${typeMeta(t).label}</span><${Badge}>${n}<//></button>`; })}</div>`)}
    </div>` });
  const showDetail = !!openId;
  const listVisible = wide || !showDetail;
  const detailVisible = wide || showDetail;
  const position = idx >= 0 ? `${idx + 1} / ${visible.length}` : '';

  return html`<div class=${`ss2-review ${wide ? 'is-wide' : ''}`}>
    ${listVisible ? html`<section class="ss2-listpane" aria-label="Recommendations">
      <div class="ss2-listpane-head">
        <div class="ss2-page-head" style="margin-bottom:10px"><div><h1>Review</h1></div>
          <div class="ss2-row">
            ${type && isUpstreamType(type) && status === 'pending' && !selecting ? html`<${Button} size="sm" variant="secondary" icon="check" onClick=${async () => { if (await openBulkAccept(type, typeMeta(type).label)) { list.reload(); counts.reload(); } }}>Bulk accept<//>` : null}
            ${isTagger && hiConf > 0 && !selecting ? html`<${Button} size="sm" variant="secondary" icon="check" busy=${acceptingHigh} onClick=${acceptHigh}>Accept all high-confidence (${hiConf})<//>` : null}
            ${canBulkDismiss ? html`<${Button} size="sm" variant=${selecting ? 'primary' : 'secondary'} icon="check" onClick=${() => { setSelecting(!selecting); setSelected(new Set()); }}>${selecting ? 'Done' : 'Select'}<//>` : null}
          </div></div>
        <button type="button" class="ss2-typepick" aria-haspopup="dialog" onClick=${openTypePicker}>
          <${Icon} name=${type ? typeMeta(type).icon : 'inbox'} size=${20} />
          <span class="ss2-typepick-label"><span class="ss2-typepick-kicker">Type</span><span class="ss2-typepick-name">${type ? typeMeta(type).label : 'All types'}</span></span>
          <${Badge} tone="accent">${type ? ((countMap[type] && countMap[type][status]) || 0) : statusCount(status)}<//>
          <${Icon} name="chevron-down" size=${18} />
        </button>
        <div class="ss2-filterbar">
          <${Segmented} label="Status" value=${status} onChange=${(v) => navigate({ status: v, rec: null })}
            options=${[{ value: 'pending', label: 'Pending', count: statusCount('pending') }, { value: 'resolved', label: 'Done', count: statusCount('resolved') }, { value: 'dismissed', label: 'Dismissed', count: statusCount('dismissed') }]} />
          <div class="ss2-row" style="flex:1 1 220px">
            <div class="ss2-search"><${Icon} name="search" size=${18} /><input id="ss2-search" class="ss2-input" type="search" placeholder="Search…  ( / )" value=${search}
              onInput=${(e) => { setSearch(e.currentTarget.value); pushSearch(e.currentTarget.value); }} /></div>
            <select class="ss2-select ss2-select-compact" aria-label="Sort" value=${sort} onChange=${(e) => navigate({ sort: e.currentTarget.value }, { replace: true })}>
              <option value="confidence">Best match</option><option value="newest">Newest</option><option value="oldest">Oldest</option></select>
          </div>
        </div>
        ${type ? html`<p class="ss2-muted ss2-small ss2-blurb">${typeMeta(type).blurb}</p>` : null}
      </div>

      <div class="ss2-listpane-body">
        ${!type
          ? html`${ALL_TYPES.map((t) => html`<${OverviewSection} key=${t + status} type=${t} status=${status} q=${q} onOpen=${open} onViewAll=${(tt) => navigate({ type: tt })} />`)}
              ${counts.data && statusCount(status) === 0 ? html`<${Empty} icon="check" title=${status === 'pending' ? 'Nothing to review' : 'Nothing here'}>${status === 'pending' ? 'Run an analysis from Activity to find new items.' : 'Items you handle will appear here.'}<//>` : null}`
          : list.loading && !list.items.length ? html`<${ListSkeleton} />`
          : list.error && !list.items.length ? html`<${ErrorState} error=${list.error} onRetry=${list.reload} />`
          : visible.length === 0 ? html`<${Empty} icon=${q ? 'search' : 'check'} title=${q ? 'No matches' : status === 'pending' ? 'All done here' : 'Nothing here'}>${q ? 'Try a different search.' : ''}<//>`
          : html`<div class="ss2-rec-list">${visible.map((r) => html`<${RecRow} key=${r.id} rec=${r} active=${r.id === openId} selecting=${selecting}
                selected=${selected.has(r.id)} onOpen=${open} onToggle=${(x) => setSelected((s) => { const n = new Set(s); n.has(x.id) ? n.delete(x.id) : n.add(x.id); return n; })} />`)}
              <div ref=${sentinel} class="ss2-sentinel">${list.hasMore ? html`<${Button} variant="ghost" busy=${list.more} onClick=${list.loadMore}>Load more (${list.total - list.items.length})<//>` : null}</div></div>`}
      </div>

      ${selecting ? html`<div class="ss2-bulkbar" role="toolbar" aria-label="Bulk actions">
        <${Checkbox} checked=${selected.size > 0 && selected.size === visible.length} indeterminate=${selected.size > 0 && selected.size < visible.length}
          onChange=${(on) => setSelected(on ? new Set(visible.map((r) => r.id)) : new Set())}>${selected.size ? `${selected.size} selected` : 'Select all'}<//>
        <span class="ss2-grow"></span>
        <${Button} variant="danger" icon="x" busy=${bulking} disabled=${!selected.size || accepting} onClick=${bulkDismiss}>Dismiss<//>
        ${canBulkAccept ? html`<${Button} variant="primary" icon="check" busy=${accepting} disabled=${!selected.size || bulking} onClick=${bulkAccept}>Accept<//>` : null}
      </div>` : null}
    </section>` : null}

    ${detailVisible ? html`<section class="ss2-detailpane" aria-label="Detail">
      ${showDetail ? html`<${DetailPane} key=${openId} id=${openId} listType=${type} onClose=${closeDetail} onRemoved=${onRemoved}
          position=${position} onPrev=${idx > 0 ? () => go(idx - 1) : null} onNext=${idx >= 0 && idx < visible.length - 1 ? () => go(idx + 1) : null} />`
        : html`<div class="ss2-detail-empty"><${Empty} icon="inbox" title="Select an item">Choose something from the list to review it. Use <kbd class="ss2-kbd">j</kbd> / <kbd class="ss2-kbd">k</kbd> to move.<//></div>`}
    </section>` : null}
  </div>`;
}
