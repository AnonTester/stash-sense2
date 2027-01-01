import { useState, useEffect, useRef, useCallback } from '../vendor/index.js';
import { get, peek } from '../api.js';

// Cached GET with stale-while-revalidate: renders the last known value immediately (if any) and refreshes.
//   const { data, error, loading, reload } = useApi('/recommendations/counts', { ttl: 10000, poll: 0 })
// `path` may be null to skip the request (conditional fetching).
export function useApi(path, { ttl = 15000, poll = 0, select } = {}) {
  const [state, setState] = useState(() => {
    const cached = path ? peek(path) : undefined;
    return { data: cached, error: null, loading: path != null && cached === undefined };
  });
  const alive = useRef(true);
  const seq = useRef(0);

  const load = useCallback(async (force) => {
    if (path == null) return;
    const mine = ++seq.current;
    try {
      const data = await get(path, { ttl, force });
      if (alive.current && mine === seq.current) setState({ data, error: null, loading: false });
    } catch (error) {
      if (alive.current && mine === seq.current) setState((s) => ({ data: s.data, error, loading: false }));
    }
  }, [path, ttl]);

  useEffect(() => {
    alive.current = true;
    const cached = path ? peek(path) : undefined;
    setState({ data: cached, error: null, loading: path != null && cached === undefined });
    load(false);
    let timer;
    if (poll > 0 && path != null) timer = setInterval(() => { if (!document.hidden) load(true); }, poll);
    return () => { alive.current = false; clearInterval(timer); };
  }, [path, poll, load]);

  const reload = useCallback(() => load(true), [load]);
  return { data: select && state.data !== undefined ? select(state.data) : state.data, error: state.error, loading: state.loading, reload };
}

// Tracks a CSS media query (e.g. useMedia('(max-width: 820px)')).
export function useMedia(query) {
  const [matches, setMatches] = useState(() => typeof matchMedia === 'function' && matchMedia(query).matches);
  useEffect(() => {
    if (typeof matchMedia !== 'function') return undefined;
    const mq = matchMedia(query);
    const on = () => setMatches(mq.matches);
    on();
    mq.addEventListener('change', on);
    return () => mq.removeEventListener('change', on);
  }, [query]);
  return matches;
}

// Runs an async action, exposing busy/error state; ignores re-entry while running.
export function useAction(fn) {
  const [busy, setBusy] = useState(false);
  const running = useRef(false);
  const fnRef = useRef(fn);
  fnRef.current = fn;
  const run = useCallback(async (...args) => {
    if (running.current) return undefined;
    running.current = true; setBusy(true);
    try { return await fnRef.current(...args); } finally { running.current = false; setBusy(false); }
  }, []);
  return [run, busy];
}

export function useKey(handler, deps = []) {
  useEffect(() => {
    const on = (e) => {
      const el = e.target;
      const typing = el && (el.tagName === 'INPUT' || el.tagName === 'TEXTAREA' || el.tagName === 'SELECT' || el.isContentEditable);
      handler(e, typing);
    };
    window.addEventListener('keydown', on);
    return () => window.removeEventListener('keydown', on);
  }, deps);
}
