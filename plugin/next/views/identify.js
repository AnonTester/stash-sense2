// Identify: find a scene and run face identification on it. Adding the performers to the scene is done from the
// scene's own page (where Stash Sense's Identify buttons live), so each result links straight there.
import { html, useState, useEffect, useMemo } from '../vendor/index.js';
import { useAppContext } from '../app.js';
import { api } from '../api.js';
import { Icon } from '../ui/icons.js';
import { Button, Card, Badge, Thumb, Empty, Skeleton, ErrorState, Segmented } from '../ui/kit.js';
import { toastError } from '../ui/overlay.js';
import { relativeUrl, thumbnailUrl } from '../util.js';
import { debounce, duration } from '../format.js';
import { ExtLink } from './review/common.js';
import { candidateLinks } from './review/facematch.js';

// Scenes that already list performers are usually finished, so the default is "no performers yet". Read-only queries.
const QUERY = `query($q:String!,$sf:SceneFilterType){findScenes(filter:{q:$q,per_page:20,sort:"created_at",direction:DESC},scene_filter:$sf){count scenes{id title date paths{screenshot} performers{name}}}}`;
const NO_PERFORMERS = { performer_count: { value: 0, modifier: 'EQUALS' } };

function MatchCard({ m }) {
  const links = candidateLinks(m);
  return html`<div class="ss2-cand"><div class="ss2-cand-main"><${Thumb} src=${m.image_url ? thumbnailUrl(m.image_url) : null} ratio="3 / 4" size=${56} fallback="user" />
    <div class="ss2-cand-body"><div class="ss2-cand-name">${m.name}${m.already_tagged ? html` <${Badge} tone="ok">Already on scene<//>` : null}</div>
      <div class="ss2-row-wrap"><${Badge} tone=${(m.confidence || 0) >= 0.5 ? 'ok' : 'neutral'}>${Math.round((m.confidence || 0) * 100)}% match<//>${m.endpoint && m.endpoint !== 'local' ? html`<${Badge}>${m.endpoint}<//>` : null}</div></div></div>
    <div class="ss2-cand-links">${links.map((l, i) => l.href ? html`<${ExtLink} key=${i} href=${l.href}>${l.text}<//>` : html`<span key=${i} class="ss2-muted">${l.text}</span>`)}</div>
    ${(m.top_timestamps_sec || []).length ? html`<div class="ss2-muted ss2-small">Strongest frames: ${m.top_timestamps_sec.slice(0, 4).map((t) => duration(t)).join(', ')}</div>` : null}
  </div>`;
}

export function Identify() {
  const { env } = useAppContext();
  const [q, setQ] = useState('');
  const [debounced, setDebounced] = useState('');
  const push = useMemo(() => debounce(setDebounced, 350), []);
  const [list, setList] = useState({ loading: true, scenes: [], error: null });
  const [mode, setMode] = useState('empty'); // empty = scenes without performers, all = every scene
  const [scene, setScene] = useState(null);
  const [run, setRun] = useState({ state: 'idle', result: null, error: null });

  useEffect(() => {
    let live = true; setList((l) => ({ ...l, loading: true, error: null }));
    env.stashGraphql(QUERY, { q: debounced, sf: mode === 'empty' ? NO_PERFORMERS : null })
      .then((d) => live && setList({ loading: false, scenes: d.findScenes.scenes, total: d.findScenes.count, error: null }))
      .catch((error) => live && setList({ loading: false, scenes: [], error }));
    return () => { live = false; };
  }, [debounced, mode]);

  const identify = async (s) => {
    setRun({ state: 'running', result: null, error: null });
    try {
      const res = env.mock ? await api('POST', '/identify/scene', { scene_id: String(s.id) }) : await env.runOp('identify_scene', { sidecar_url: env.sidecarUrl, scene_id: String(s.id) });
      if (res && res.error) throw new Error(res.error);
      setRun({ state: 'done', result: res, error: null });
    } catch (error) { setRun({ state: 'error', result: null, error }); toastError(error, 'Identification failed: '); }
  };
  const pick = (s) => {
    setScene(s); setRun({ state: 'idle', result: null, error: null });
    // On a phone the result sits below the list: bring it into view.
    if (window.innerWidth < 1000) setTimeout(() => { const el = document.querySelector('.ss2-identify-result'); if (el) el.scrollIntoView({ behavior: 'smooth', block: 'start' }); }, 60);
  };
  const r = run.result;

  return html`<div class="ss2-page"><div class="ss2-page-head"><div><h1>Identify</h1><p class="ss2-muted">Find performers for scenes that have none yet. Scenes already analysed show up in Review under Face matches.</p></div></div>
    <div class="ss2-identify">
      <div class="ss2-identify-pick">
        <div style="margin-bottom:10px"><${Segmented} label="Which scenes" value=${mode} onChange=${(v) => { setMode(v); setScene(null); }} options=${[{ value: 'empty', label: 'No performers yet' }, { value: 'all', label: 'All scenes' }]} /></div>
        <div class="ss2-search"><${Icon} name="search" size=${18} /><input class="ss2-input" type="search" placeholder=${mode === 'empty' ? 'Search scenes without performers…' : 'Search all scenes…'} value=${q} aria-label="Search scenes" onInput=${(e) => { setQ(e.currentTarget.value); push(e.currentTarget.value.trim()); }} /></div>
        <div class="ss2-rec-list" style="margin-top:10px">
          ${list.loading ? html`<${Skeleton} h=${64} r="12px" /><${Skeleton} h=${64} r="12px" />`
            : list.error ? html`<${ErrorState} error=${list.error} />`
            : !list.scenes.length ? html`<${Empty} icon="check" title=${mode === 'empty' && !debounced ? 'Every scene has performers' : 'No scenes found'}>${mode === 'empty' ? 'Switch to All scenes to identify one that already has performers.' : ''}<//>`
            : list.scenes.map((s) => html`<div key=${s.id} class=${`ss2-rec ${scene && scene.id === s.id ? 'is-active' : ''}`} role="button" tabindex="0" onClick=${() => pick(s)} onKeyDown=${(e) => { if (e.key === 'Enter') pick(s); }}>
                <${Thumb} src=${relativeUrl(s.paths && s.paths.screenshot)} size=${52} ratio="16 / 9" fallback="film" />
                <div class="ss2-rec-body"><div class="ss2-rec-title ss2-trunc">${s.title || `Scene ${s.id}`}</div><div class="ss2-rec-sub ss2-trunc ss2-muted">${(s.performers || []).map((p) => p.name).join(', ') || 'No performers yet'}</div></div></div>`)}
        </div>
      </div>
      <div class="ss2-identify-result">
        ${!scene ? html`<${Empty} icon="identify" title="Pick a scene">Choose a scene on the left, then run identification.<//>` : html`
          <${Card}><div class="ss2-card-head"><div><h3 class="ss2-card-title">${scene.title || `Scene ${scene.id}`}</h3><a class="ss2-link ss2-small" href=${`/scenes/${scene.id}`} target="_blank" rel="noopener">Open scene in Stash</a></div>
            <${Button} variant="primary" icon="identify" busy=${run.state === 'running'} onClick=${() => identify(scene)}>${r ? 'Run again' : 'Identify performers'}<//></div>
            ${run.state === 'running' ? html`<p class="ss2-muted">Analysing frames. This can take a minute or two for long scenes.</p>` : null}
            ${run.state === 'error' ? html`<div class="ss2-note ss2-note-warn">${String(run.error && run.error.message)}</div>` : null}
            ${r ? html`<p class="ss2-muted ss2-small">${r.faces_detected} faces in ${r.frames_analyzed} frames${r.used_cache ? ' (from stored analysis)' : ''}.</p>` : null}
          <//>
          ${r ? html`<div class="ss2-persons">${(r.persons || []).map((p) => html`<section class="ss2-person" key=${p.person_id}><header class="ss2-person-head">Person ${p.person_id + 1}<span class="ss2-muted"> · ${p.frame_count} frames</span></header>
              <div class="ss2-person-cands">${(p.all_matches || []).length ? p.all_matches.slice(0, 5).map((m, i) => html`<${MatchCard} key=${i} m=${m} />`) : html`<p class="ss2-muted">No confident match.</p>`}</div></section>`)}</div>
            ${!(r.persons || []).length ? html`<${Empty} icon="user" title="No faces found">Nothing usable was detected in this scene.<//>` : null}
            ${(r.persons || []).length ? html`<p class="ss2-muted ss2-small">To add performers to the scene, open it in Stash and use the Stash Sense buttons there.</p>` : null}` : null}`}
      </div>
    </div></div>`;
}
