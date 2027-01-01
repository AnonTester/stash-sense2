// Identify: find out who is in a photo. Upload, paste or link an image; every run is kept in a history (the picture,
// where it came from, and the result) that can be deleted. Scenes are identified by the analysis jobs (see Review ->
// Face matches) and from the scene page itself, so this page is only for loose images.
import { html, useState, useEffect, useRef, useMemo } from '../vendor/index.js';
import { useAppContext } from '../app.js';
import { api } from '../api.js';
import { Icon } from '../ui/icons.js';
import { Button, IconButton, Card, Badge, Thumb, Empty, Skeleton } from '../ui/kit.js';
import { toast, toastError, confirm } from '../ui/overlay.js';
import { thumbnailUrl, safeGet, safeSet } from '../util.js';
import { timeAgo } from '../format.js';
import { ExtLink } from './review/common.js';
import { candidateLinks } from './review/facematch.js';
import { prepareImage, blobToBase64, fetchImageBlob } from '../imageprep.js';
import {
  openSyncedHistory, mergeRemote, isOrphaned, newId, parseImageUrl, sourceTitle, sourceLabel, summarize, faceCropStyle, faceBoxStyle, formatBytes,
} from '../identifyhistory.js';

const WIDE = () => typeof window !== 'undefined' && window.innerWidth >= 1000;
const isBusy = (e) => e.status === 'running' || e.status === 'queued';
const POLL_MS = 15000;
const remote = { get: (p) => api('GET', p), put: (p, b) => api('PUT', p, b), del: (p) => api('DELETE', p) };
function deviceId() { let id = safeGet('ss2.identify.device'); if (!id) { id = newId(); safeSet('ss2.identify.device', id); } return id; }

function Match({ m }) {
  const links = candidateLinks(m);
  return html`<div class="ss2-idmatch"><${Thumb} src=${m.image_url ? thumbnailUrl(m.image_url) : null} ratio="3 / 4" size=${52} fallback="user" />
    <div class="ss2-cand-body"><div class="ss2-cand-name">${m.name}${m.disambiguation ? html` <span class="ss2-muted">(${m.disambiguation})</span>` : null}${m.already_tagged ? html` <${Badge} tone="ok">Already tagged<//>` : null}</div>
      ${m.original_name ? html`<div class="ss2-muted ss2-small">aka ${m.original_name}</div>` : null}
      <div class="ss2-row-wrap"><${Badge} tone=${(m.confidence || 0) >= 0.5 ? 'ok' : 'neutral'}>${Math.round((m.confidence || 0) * 100)}% match<//>${m.endpoint && m.endpoint !== 'local' ? html`<${Badge}>${m.endpoint}<//>` : null}${m.country ? html`<span class="ss2-muted ss2-small">${m.country}</span>` : null}</div>
      <div class="ss2-cand-links">${links.map((l, i) => l.href ? html`<${ExtLink} key=${i} href=${l.href}>${l.text}<//>` : html`<span key=${i} class="ss2-muted">${l.text}</span>`)}</div></div></div>`;
}

function Result({ entry, imageUrl, onAgain, onDelete }) {
  const [natural, setNatural] = useState(null);
  const [hot, setHot] = useState(null);
  const faces = (entry.result && entry.result.faces) || [];
  const W = entry.width || (natural && natural.w); const H = entry.height || (natural && natural.h);
  const src = imageUrl || (entry.source.kind === 'url' ? entry.source.url : null);
  const busy = isBusy(entry);
  useEffect(() => { setNatural(null); setHot(null); }, [entry.id]);
  const focusFace = (i) => { setHot(i); const el = document.getElementById(`ss2-face-${entry.id}-${i}`); if (el) el.scrollIntoView({ behavior: 'smooth', block: 'nearest' }); };

  return html`<div class="ss2-identify-result" aria-live="polite">
    <${Card}>
      <div class="ss2-card-head"><div class="ss2-grow" style="min-width:0"><h3 class="ss2-card-title ss2-trunc" title=${sourceTitle(entry)}>${sourceTitle(entry)}</h3>
          <div class="ss2-muted ss2-small">${sourceLabel(entry)} · ${timeAgo(new Date(entry.createdAt).toISOString())}${entry.source.kind === 'url' ? html` · <${ExtLink} href=${entry.source.url}>Open link<//>` : null}</div></div>
        <div class="ss2-row"><${Button} size="sm" variant="secondary" icon="refresh" disabled=${busy} onClick=${() => onAgain(entry)}>Run again<//>
          <${Button} size="sm" variant="ghost" icon="trash" onClick=${() => onDelete(entry)}>Delete<//></div></div>
      ${src ? html`<div class="ss2-idimg"><img src=${src} alt=${`Photo: ${sourceTitle(entry)}`} referrerpolicy="no-referrer" onLoad=${(e) => setNatural({ w: e.currentTarget.naturalWidth, h: e.currentTarget.naturalHeight })} />
          ${faces.map((f, i) => html`<button key=${i} type="button" class=${`ss2-facebox ${f.matches && f.matches.length ? '' : 'is-none'} ${hot === i ? 'is-hot' : ''}`} style=${faceBoxStyle(f.box, W, H)}
            aria-label=${`Face ${i + 1}`} onClick=${() => focusFace(i)}><span>${i + 1}</span></button>`)}</div>`
        : html`<p class="ss2-muted ss2-small">The picture itself is not stored for this link (the other site would not let the browser download it), so only the result is kept.</p>`}
      ${busy ? html`<div class="ss2-row" style="margin-top:12px"><${Icon} name="identify" /><span class="ss2-muted">${entry.status === 'queued' ? 'Waiting for the previous photo…' : 'Looking for faces…'}</span></div>` : null}
      ${entry.status === 'error' ? html`<div class="ss2-note ss2-note-warn" style="margin-top:12px">${entry.error || 'Identification failed'}</div>` : null}
    <//>
    ${entry.status === 'done' && !faces.length ? html`<${Empty} icon="user" title="No faces found">Nothing usable was detected in this image. A larger or sharper photo may work.<//>` : null}
    ${faces.length ? html`<div class="ss2-persons">${faces.map((f, i) => {
      const matches = (f.matches || []).slice().sort((a, b) => (b.confidence || 0) - (a.confidence || 0));
      return html`<section class=${`ss2-person ${hot === i ? 'is-hot' : ''}`} id=${`ss2-face-${entry.id}-${i}`} key=${i}>
        <header class="ss2-person-head ss2-row">${imageUrl && W && H ? html`<span class="ss2-facecrop" style=${`background-image:url("${imageUrl}");${faceCropStyle(f.box, W, H, 48)}`} aria-hidden="true"></span>` : null}
          <span class="ss2-grow">Face ${i + 1}</span><span class="ss2-muted ss2-small">${matches.length ? `${matches.length} possible` : 'no match'}</span></header>
        <div class="ss2-person-cands">${matches.length ? matches.slice(0, 5).map((m, k) => html`<${Match} key=${k} m=${m} />`) : html`<p class="ss2-muted">No confident match for this face.</p>`}</div></section>`;
    })}</div>` : null}
  </div>`;
}

function HistoryItem({ e, active, onPick, onDelete }) {
  return html`<div class=${`ss2-rec ss2-hist ${active ? 'is-active' : ''}`} role="button" tabindex="0" onClick=${() => onPick(e)} onKeyDown=${(ev) => { if (ev.target === ev.currentTarget && (ev.key === 'Enter' || ev.key === ' ')) { ev.preventDefault(); onPick(e); } }}>
    ${e.thumb ? html`<img class="ss2-hist-thumb" src=${e.thumb} alt="" />` : html`<span class="ss2-hist-thumb ss2-hist-nothumb"><${Icon} name=${e.source.kind === 'url' ? 'link' : 'image'} /></span>`}
    <div class="ss2-rec-body"><div class="ss2-rec-title ss2-trunc">${sourceTitle(e)}</div>
      <div class=${`ss2-rec-sub ss2-trunc ${e.status === 'error' ? 'ss2-danger-text' : 'ss2-muted'}`}>${summarize(e)}</div>
      <div class="ss2-faint-text">${sourceLabel(e)} · ${timeAgo(new Date(e.createdAt).toISOString())}</div></div>
    ${isBusy(e) ? html`<span class="ss2-spinner" role="status" aria-label="Working"></span>` : null}
    <${IconButton} icon="trash" label=${`Delete ${sourceTitle(e)}`} onClick=${(ev) => { ev.stopPropagation(); onDelete(e); }} />
  </div>`;
}

export function Identify() {
  const { env } = useAppContext();
  const me = useMemo(deviceId, []);
  const storeP = useRef(null);
  if (!storeP.current) storeP.current = openSyncedHistory({ remote, deviceId: me });
  const getStore = () => storeP.current.then((o) => o.store);
  const synced = useRef(new Set());
  const active = useRef(new Set());
  const [loaded, setLoaded] = useState(false);
  const [mode, setMode] = useState('server');
  const [entries, setEntries] = useState([]);
  const [selectedId, setSelectedId] = useState(null);
  const [imageUrl, setImageUrl] = useState(null);
  const [link, setLink] = useState('');
  const [over, setOver] = useState(false);
  const fileInput = useRef(null); const cameraInput = useRef(null);
  const chain = useRef(Promise.resolve());
  const live = useRef(true);
  const coarse = useMemo(() => typeof matchMedia === 'function' && matchMedia('(pointer: coarse)').matches, []);

  const selected = entries.find((e) => e.id === selectedId) || null;

  const persist = (entry, blob) => getStore().then((s) => s.save(entry, blob)).then(() => { synced.current.add(entry.id); }).catch((e) => toastError(e, 'Could not save to history: '));
  const upsert = (entry, blob) => {
    if (live.current) setEntries((list) => (list.some((x) => x.id === entry.id) ? list.map((x) => (x.id === entry.id ? entry : x)) : [entry, ...list]));
    return persist(entry, blob);
  };

  useEffect(() => {
    live.current = true;
    storeP.current.then(async ({ store, mode: m, moved }) => {
      if (!live.current) return;
      setMode(m);
      let list = await store.list();
      // A run that can no longer finish (its page was closed) is marked as such.
      list = await Promise.all(list.map(async (e) => {
        if (!isOrphaned(e, me)) return e;
        const fixed = { ...e, status: 'error', error: 'Interrupted: the page was closed before this finished.' };
        await store.save(fixed).catch(() => {}); return fixed;
      }));
      if (!live.current) return;
      if (m === 'server') for (const e of list) synced.current.add(e.id);
      setEntries((cur) => [...cur, ...list.filter((e) => !cur.some((c) => c.id === e.id))].sort((a, b) => b.createdAt - a.createdAt));
      setLoaded(true);
      if (moved) toast(`${moved} photo${moved === 1 ? '' : 's'} from this browser moved to the server history`);
      if (WIDE() && list.length) setSelectedId((id) => id || list[0].id);
    });
    return () => { live.current = false; };
  }, []);

  // Keep other devices' changes flowing in: poll while the page is visible, and refresh when it comes back.
  useEffect(() => {
    if (mode !== 'server') return undefined;
    let busy = false;
    const sync = async () => {
      if (busy || document.hidden) return;
      busy = true;
      try {
        const rows = await (await getStore()).list();
        if (!live.current) return;
        const ids = new Set(rows.map((e) => e.id));
        setEntries((cur) => mergeRemote(cur, rows, synced.current, active.current));
        for (const id of ids) synced.current.add(id);
        for (const id of [...synced.current]) if (!ids.has(id) && !active.current.has(id)) synced.current.delete(id);
      } catch { /* the next tick tries again */ } finally { busy = false; }
    };
    const timer = setInterval(sync, POLL_MS);
    document.addEventListener('visibilitychange', sync);
    return () => { clearInterval(timer); document.removeEventListener('visibilitychange', sync); };
  }, [mode]);

  // Load the stored picture of the selected entry.
  useEffect(() => {
    let url = null; let cancelled = false;
    setImageUrl(null);
    if (selectedId) {
      getStore().then((s) => s.image(selectedId)).then((blob) => { if (blob && !cancelled) { url = URL.createObjectURL(blob); setImageUrl(url); } });
    }
    return () => { cancelled = true; if (url) URL.revokeObjectURL(url); };
  }, [selectedId, selected && selected.bytes]);

  // ---- running an identification ----
  const identifyBlob = async (payloadBuilder) => {
    const res = await api('POST', '/identify', await payloadBuilder());
    if (res && res.error) throw new Error(res.error);
    return res;
  };

  const runJob = async (job) => {
    active.current.add(job.entry.id);
    let entry = { ...job.entry, status: 'running' };
    await upsert(entry);
    try {
      let blob = job.blob || null;
      if (!blob && job.file) blob = job.file;
      if (!blob && job.source.kind === 'url') blob = await fetchImageBlob(job.source.url);
      let payload;
      if (blob && !job.prepared) {
        const prep = await prepareImage(blob);
        entry = { ...entry, thumb: prep.thumb, width: prep.width, height: prep.height, bytes: prep.bytes };
        await upsert(entry, prep.blob);
        payload = async () => ({ image_base64: await blobToBase64(prep.blob) });
      } else if (blob) {
        payload = async () => ({ image_base64: await blobToBase64(blob) });
      } else {
        payload = async () => ({ image_url: job.source.url }); // the sidecar fetches it
      }
      const result = await identifyBlob(payload);
      entry = { ...entry, status: 'done', result, error: null, doneAt: Date.now() };
    } catch (error) {
      entry = { ...entry, status: 'error', error: (error && error.message) || String(error) };
    }
    await upsert(entry);
    active.current.delete(entry.id);
  };

  const enqueue = (job) => {
    const entry = { id: newId(), device: me, createdAt: Date.now(), status: 'queued', source: job.source, width: 0, height: 0, bytes: 0, thumb: null, result: null, error: null };
    active.current.add(entry.id);
    upsert(entry);
    setSelectedId(entry.id);
    if (!WIDE()) setTimeout(() => { const el = document.querySelector('.ss2-identify-result'); if (el) el.scrollIntoView({ behavior: 'smooth', block: 'start' }); }, 80);
    chain.current = chain.current.then(() => runJob({ ...job, entry })).catch(() => {});
  };

  const addFiles = (files, kind = 'upload') => {
    const imgs = [...files].filter((f) => (f.type || '').startsWith('image/') || /\.(jpe?g|png|webp|gif|bmp|avif|heic|heif)$/i.test(f.name || ''));
    if (!imgs.length) { toast({ tone: 'error', message: 'Those files are not images.' }); return; }
    if (imgs.length < files.length) toast(`${files.length - imgs.length} non-image file(s) skipped`);
    for (const f of imgs) enqueue({ file: f, source: { kind, name: f.name || null } });
  };
  const addUrl = (text) => {
    const url = parseImageUrl(text, location.origin);
    if (!url) { toast({ tone: 'error', message: 'Enter a link that starts with http:// or https://' }); return false; }
    enqueue({ source: { kind: 'url', url } });
    return true;
  };

  const runAgain = async (entry) => {
    const store = await getStore();
    const blob = await store.image(entry.id);
    const fresh = { ...entry, device: me, status: 'queued', error: null, result: null };
    active.current.add(fresh.id);
    upsert(fresh);
    chain.current = chain.current.then(() => runJob(blob
      ? { entry: fresh, blob, prepared: true, source: entry.source }
      : { entry: fresh, source: entry.source })).catch(() => {});
  };

  // ---- deleting ----
  const removeEntry = async (entry) => {
    const store = await getStore();
    const blob = await store.image(entry.id).catch(() => null);
    try { await store.remove(entry.id); } catch (e) { toastError(e, 'Could not delete: '); return; }
    synced.current.delete(entry.id);
    setEntries((l) => l.filter((x) => x.id !== entry.id));
    if (selectedId === entry.id) setSelectedId(null);
    toast({ message: 'Removed from history', timeout: 9000, action: { label: 'Undo', onClick: () => { setEntries((l) => [entry, ...l.filter((x) => x.id !== entry.id)].sort((a, b) => b.createdAt - a.createdAt)); persist(entry, blob || undefined); } } });
  };
  const clearAll = async () => {
    const ok = await confirm({ title: 'Delete all identify history?', body: `This removes ${entries.length} stored photo${entries.length === 1 ? '' : 's'} and their results from this browser. It cannot be undone.`, confirmLabel: 'Delete all', danger: true });
    if (!ok) return;
    try { await (await getStore()).clear(); } catch (e) { toastError(e, 'Could not delete: '); return; }
    synced.current.clear();
    setEntries([]); setSelectedId(null); toast('History deleted');
  };

  // ---- paste and drop anywhere on the page ----
  const actions = useRef({}); actions.current = { addFiles, addUrl };
  useEffect(() => {
    const onPaste = (ev) => {
      const files = [...((ev.clipboardData && ev.clipboardData.files) || [])].filter((f) => (f.type || '').startsWith('image/'));
      if (files.length) { ev.preventDefault(); actions.current.addFiles(files, 'paste'); return; }
      const t = ev.target; if (t && (t.tagName === 'INPUT' || t.tagName === 'TEXTAREA')) return;
      const text = ev.clipboardData && ev.clipboardData.getData('text');
      if (text && /^\s*https?:\/\//i.test(text)) { ev.preventDefault(); actions.current.addUrl(text); }
    };
    document.addEventListener('paste', onPaste);
    return () => document.removeEventListener('paste', onPaste);
  }, []);
  const onDrop = (ev) => {
    ev.preventDefault(); setOver(false);
    const dt = ev.dataTransfer; if (!dt) return;
    if (dt.files && dt.files.length) { addFiles(dt.files, 'upload'); return; }
    const uri = dt.getData('text/uri-list') || dt.getData('text/plain');
    if (uri) addUrl(uri);
  };

  const totalBytes = entries.reduce((n, e) => n + (e.storedBytes || e.bytes || 0), 0);
  const pick = (e) => { setSelectedId(e.id); if (!WIDE()) setTimeout(() => { const el = document.querySelector('.ss2-identify-result'); if (el) el.scrollIntoView({ behavior: 'smooth', block: 'start' }); }, 60); };

  return html`<div class="ss2-page"><div class="ss2-page-head"><div><h1>Identify</h1>
      <p class="ss2-muted">Find out who is in a photo. Scenes are identified by the analysis jobs and from the scene page.</p></div></div>
    <div class="ss2-identify">
      <div class="ss2-identify-input">
        <${Card}>
          <div class=${`ss2-drop ${over ? 'is-over' : ''}`} role="button" tabindex="0" aria-label="Choose photos to identify"
            onClick=${() => fileInput.current && fileInput.current.click()} onKeyDown=${(e) => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); fileInput.current && fileInput.current.click(); } }}
            onDragOver=${(e) => { e.preventDefault(); setOver(true); }} onDragLeave=${() => setOver(false)} onDrop=${onDrop}>
            <${Icon} name="upload" size=${28} /><strong>Drop photos here, or tap to choose</strong>
            <span class="ss2-muted ss2-small">You can also paste an image or a link anywhere on this page.</span></div>
          <input ref=${fileInput} type="file" accept="image/*" multiple hidden onChange=${(e) => { addFiles(e.currentTarget.files, 'upload'); e.currentTarget.value = ''; }} />
          <input ref=${cameraInput} type="file" accept="image/*" capture="environment" hidden onChange=${(e) => { addFiles(e.currentTarget.files, 'camera'); e.currentTarget.value = ''; }} />
          ${coarse ? html`<div style="margin-top:10px"><${Button} icon="camera" onClick=${() => cameraInput.current && cameraInput.current.click()}>Take a photo<//></div>` : null}
          <form class="ss2-urlrow" onSubmit=${(e) => { e.preventDefault(); if (addUrl(link)) setLink(''); }}>
            <div class="ss2-search"><${Icon} name="link" size=${18} /><input class="ss2-input" type="url" inputmode="url" placeholder="…or paste an image link" value=${link} aria-label="Image link" onInput=${(e) => setLink(e.currentTarget.value)} /></div>
            <${Button} type="submit" variant="primary" icon="identify" disabled=${!link.trim()}>Identify<//></form>
        <//>
      </div>

      <div class="ss2-identify-current">
        ${selected ? html`<${Result} entry=${selected} imageUrl=${imageUrl} onAgain=${runAgain} onDelete=${removeEntry} />`
          : html`<${Empty} icon="identify" title=${entries.length ? 'Pick a photo from the history' : 'No photo yet'}>${entries.length ? 'Select an entry to see its faces and matches.' : 'Add a photo above to see who is in it.'}<//>`}
      </div>

      <div class="ss2-identify-history">
        <div class="ss2-section-head"><div><h2>History</h2><p class="ss2-muted ss2-small">${entries.length ? `${entries.length} stored · ${formatBytes(totalBytes)}` : 'Every photo you identify is kept here.'}</p></div>
          ${entries.length ? html`<${Button} size="sm" variant="ghost" icon="trash" onClick=${clearAll}>Delete all<//>` : null}</div>
        ${mode === 'memory' ? html`<div class="ss2-note ss2-note-warn" style="margin-bottom:10px">This browser window does not allow storage (private mode?), so history is lost when the page is closed.</div>` : null}
        ${mode === 'browser' ? html`<div class="ss2-note ss2-note-warn" style="margin-bottom:10px">The sidecar is too old to keep history (or cannot be reached), so it is stored in this browser only. Update the sidecar to share it across devices.</div>` : null}
        <div class="ss2-rec-list">
          ${!loaded && !entries.length ? html`<${Skeleton} h=${64} r="12px" /><${Skeleton} h=${64} r="12px" />`
            : entries.map((e) => html`<${HistoryItem} key=${e.id} e=${e} active=${e.id === selectedId} onPick=${pick} onDelete=${removeEntry} />`)}
        </div>
        ${loaded && entries.length ? html`<p class="ss2-faint-text" style="margin-top:10px">${mode === 'server' ? 'Stored on the server and shared by every device. Photos are saved at reduced size.' : 'Photos are saved at reduced size.'}</p>` : null}
      </div>
    </div></div>`;
}
