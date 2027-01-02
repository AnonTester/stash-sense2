// URL <-> route mapping for the Next UI. Pure functions (no DOM) so they can be unit-tested with node.
//
// The dashboard is one Stash route (/plugins/<id>) that swaps its own content, so its position lives in
// query parameters. The classic UI's own parameters (tab=recommendations|operations|settings, type, status,
// page, rec) are still understood, so old bookmarks and links from sidecar-generated notifications keep working.

export const TABS = ['home', 'review', 'identify', 'activity', 'library', 'settings'];
export const STATUSES = ['pending', 'resolved', 'dismissed'];
export const SORTS = ['confidence', 'newest', 'oldest'];

const LEGACY_TABS = { recommendations: 'review', operations: 'activity' };
const DEFAULT_STATUS = 'pending';
const DEFAULT_SORT = 'confidence';

export function defaultRoute() {
  return { tab: 'home', type: null, status: DEFAULT_STATUS, rec: null, q: '', sort: DEFAULT_SORT, section: null };
}

export function parseRoute(search = '') {
  const params = new URLSearchParams(search);
  const route = defaultRoute();

  const rawTab = params.get('tab');
  const type = params.get('type');
  const rec = parseInt(params.get('rec'), 10);

  if (rawTab && TABS.includes(rawTab)) route.tab = rawTab;
  else if (rawTab && LEGACY_TABS[rawTab]) route.tab = LEGACY_TABS[rawTab];
  else if (!rawTab && (type || Number.isFinite(rec))) route.tab = 'review'; // a classic deep link

  if (type && /^[a-z_]+$/.test(type)) route.type = type;
  const status = params.get('status');
  if (STATUSES.includes(status)) route.status = status;
  if (Number.isFinite(rec) && rec > 0) route.rec = rec;
  const sort = params.get('sort');
  if (SORTS.includes(sort)) route.sort = sort;
  route.q = (params.get('q') || '').slice(0, 200);
  const section = params.get('section');
  if (section && /^[a-z_-]+$/.test(section)) route.section = section;

  // Parameters only make sense on their own tab.
  if (route.tab !== 'review') {
    route.type = null; route.rec = null; route.q = ''; route.status = DEFAULT_STATUS; route.sort = DEFAULT_SORT;
  }
  if (!['library', 'settings', 'activity'].includes(route.tab)) route.section = null;
  return route;
}

// Builds the query string for `route`, preserving unrelated parameters already in `baseSearch`
// (e.g. ?mock=1 while developing) and dropping every value that equals its default.
export function buildSearch(route, baseSearch = '') {
  const params = new URLSearchParams(baseSearch);
  for (const k of ['tab', 'type', 'status', 'rec', 'q', 'sort', 'section', 'page']) params.delete(k);
  if (route.tab && route.tab !== 'home') params.set('tab', route.tab);
  if (route.tab === 'review') {
    if (route.type) params.set('type', route.type);
    if (route.status && route.status !== DEFAULT_STATUS) params.set('status', route.status);
    if (route.rec) params.set('rec', String(route.rec));
    if (route.q) params.set('q', route.q);
    if (route.sort && route.sort !== DEFAULT_SORT) params.set('sort', route.sort);
  }
  if (['library', 'settings', 'activity'].includes(route.tab) && route.section) params.set('section', route.section);
  const text = params.toString();
  return text ? `?${text}` : '';
}

export function routeKey(route) {
  return [route.tab, route.type || '', route.status, route.rec || '', route.q, route.sort, route.section || ''].join('|');
}

export function sameRoute(a, b) {
  return routeKey(a) === routeKey(b);
}
