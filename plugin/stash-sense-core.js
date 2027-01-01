/**
 * Stash Sense Core Module
 * Shared utilities, settings, and API client
 */
(function() {
  'use strict';

  // Plugin configuration
  //
  // PLUGIN_ID must match the directory name this plugin is actually
  // installed under in Stash (Stash derives a local plugin's id from its
  // folder name, not from any field in the .yml manifest -- see
  // stash-plugin-repo's own docs for the same rule on the distributed
  // path). It's used both to look up this plugin's own saved settings
  // (configuration.plugins[PLUGIN_ID] via GraphQL) and to route
  // runPluginOperation calls to the right backend script. Getting this
  // wrong doesn't error -- it silently reads/drives *whichever other
  // plugin* happens to be installed under the stale id instead, which is
  // exactly what happened here: this stayed 'stash-sense' (v1's id) while
  // v2 was installed side-by-side under 'stash-sense2', so v2's UI was
  // unknowingly reading v1's sidecar URL and invoking v1's backend the
  // entire time. If you install this under a different local folder name,
  // change this constant to match.
  const PLUGIN_ID = 'stash-sense2';
  const PLUGIN_NAME = 'Stash Sense 2';
  const PLUGIN_VERSION = '0.42.10';

  // Where each half of this project actually ships from on GitHub -- NOT
  // the same repo for both, despite both living in this one monorepo's
  // working tree. Mirrors api/release_info.py's own SIDECAR_REPO /
  // PLUGIN_INDEX_REPO split (that module polls these same two repos to
  // learn "is a newer sidecar/plugin available" -- see its own docstring):
  // the sidecar's source and tagged GHCR-image releases live in this repo,
  // but the plugin itself is actually distributed through stash-plugin-repo
  // (Settings > Plugins > Available Plugins installs/updates from there,
  // not from this repo directly), so that's the more useful "plugin" link.
  const SIDECAR_REPO_URL = 'https://github.com/AnonTester/stash-sense2';
  const PLUGIN_REPO_URL = 'https://github.com/AnonTester/stash-plugin-repo/tree/main/plugins/stash-sense2';

  // Served via the `assets:` mapping in stash-sense.yml (/logo -> plugin/logo/).
  const LOGO_SVG_URL = `/plugin/${PLUGIN_ID}/assets/logo/stash-sense-logo.svg`;
  // apple-touch-icon must be a raster image (PNG) -- iOS/Android home-screen
  // icon handling doesn't reliably render SVG there, unlike the tab favicon.
  const LOGO_TOUCH_ICON_URL = `/plugin/${PLUGIN_ID}/assets/logo/stash-sense-icon-180.png`;

  // Lowest sidecar version this plugin JS actually works against -- bump
  // this alongside PLUGIN_VERSION whenever a JS change starts depending on
  // a sidecar-side API/field that didn't exist before (e.g. the
  // source/catalogue_url/profile_url match fields added in sidecar 0.13.3,
  // or the create-performer-from-catalogue endpoint in 0.13.3). Compared
  // against the sidecar's own reported /health version in checkHealth()
  // below so a plugin update that outran its sidecar container shows a
  // clear "sidecar needs updating" signal instead of silently missing
  // fields or hitting 404s on endpoints that don't exist yet.
  //
  // Bumped to 0.14.12 for Scene Face Matches: the recommendations UI now
  // depends on the scene_face_match job type existing in JOB_REGISTRY, its
  // three new /recommendations/actions/*-scene-face-matches* endpoints, and
  // PerformerMatchResponse.top_timestamps_sec -- none of which exist on an
  // older sidecar.
  //
  // Bumped to 0.35.0 for the Settings model list: it now reads the
  // `deprecated` flag from /models/status and calls DELETE /models/{name},
  // neither of which exists on an older sidecar.
  const MIN_SIDECAR_VERSION = '0.35.0';

  // Default settings
  const DEFAULTS = {
    sidecarUrl: 'http://localhost:5000',
    minConfidence: 50,
    maxResults: 5,
  };

  // Cached state
  let cachedSettings = null;
  let sidecarStatus = null; // null = unknown, true = connected, false = disconnected
  // null = unknown, else { current, required, outdated, latestVersion,
  // updateAvailable, changelog } -- `outdated`/`required` is the existing
  // "this plugin needs a newer sidecar" (blocking) check; `latestVersion`/
  // `updateAvailable` is the newer, non-blocking "a newer sidecar exists"
  // notice; `changelog` is what's new since `current`, from the sidecar's
  // own changelog.txt (see release_info.py server-side).
  let sidecarVersionInfo = null;
  // null = unknown, else { current, minRequired, tooOld, latestVersion,
  // updateAvailable, changelog } -- the reverse direction: `tooOld` is
  // this plugin build being below the *connected sidecar's own*
  // min_plugin_version (blocking -- the sidecar may have shipped
  // fields/endpoints this plugin doesn't know about yet).
  let pluginVersionInfo = null;

  // ==================== Version Comparison ====================

  /**
   * Compares two "X.Y.Z" version strings. Returns negative if a < b, 0 if
   * equal, positive if a > b. Deliberately simple (numeric dot-segments
   * only) -- matches this project's own plain-semver versioning, not a
   * full semver spec (no pre-release/build metadata to worry about).
   */
  function compareVersions(a, b) {
    const pa = String(a || '0').split('.').map(n => parseInt(n, 10) || 0);
    const pb = String(b || '0').split('.').map(n => parseInt(n, 10) || 0);
    for (let i = 0; i < Math.max(pa.length, pb.length); i++) {
      const diff = (pa[i] || 0) - (pb[i] || 0);
      if (diff !== 0) return diff;
    }
    return 0;
  }

  // ==================== Settings ====================

  async function getSettings() {
    if (cachedSettings) return cachedSettings;

    try {
      const response = await fetch('/graphql', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          query: `query Configuration { configuration { plugins } }`,
        }),
      });
      const result = await response.json();
      const pluginConfig = result?.data?.configuration?.plugins?.[PLUGIN_ID];

      cachedSettings = {
        sidecarUrl: (pluginConfig?.sidecarUrl || DEFAULTS.sidecarUrl).replace(/\/$/, ''),
        minConfidence: parseInt(pluginConfig?.minConfidence || DEFAULTS.minConfidence, 10),
        maxResults: parseInt(pluginConfig?.maxResults || DEFAULTS.maxResults, 10),
      };

      console.log(`[${PLUGIN_NAME}] Settings loaded:`, cachedSettings);
      return cachedSettings;
    } catch (e) {
      console.error(`[${PLUGIN_NAME}] Failed to load settings:`, e);
      return DEFAULTS;
    }
  }

  function clearSettingsCache() {
    cachedSettings = null;
  }

  // ==================== Sidecar API Client ====================

  /**
   * Make a request to the sidecar API
   */
  async function sidecarFetch(endpoint, options = {}) {
    const settings = await getSettings();
    const url = `${settings.sidecarUrl}${endpoint}`;

    const response = await fetch(url, {
      ...options,
      headers: {
        'Content-Type': 'application/json',
        ...options.headers,
      },
    });

    if (!response.ok) {
      const error = await response.text();
      throw new Error(`Sidecar API error: ${response.status} - ${error}`);
    }

    return response.json();
  }

  /**
   * Run a plugin operation via Stash's GraphQL API (for operations that need Stash access)
   */
  async function runPluginOperation(mode, args = {}) {
    const query = `
      mutation RunPluginOperation($plugin_id: ID!, $args: Map!) {
        runPluginOperation(plugin_id: $plugin_id, args: $args)
      }
    `;

    const response = await fetch('/graphql', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        query,
        variables: {
          plugin_id: PLUGIN_ID,
          args: { mode, ...args },
        },
      }),
    });

    if (!response.ok) {
      const errorText = await response.text().catch(() => 'Unknown error');
      console.error(`[${PLUGIN_NAME}] runPluginOperation HTTP error: ${response.status} - ${errorText}`);
      throw new Error(`Plugin operation failed: HTTP ${response.status}`);
    }

    const result = await response.json();

    if (result.errors) {
      throw new Error(result.errors[0]?.message || 'GraphQL error');
    }

    const output = result?.data?.runPluginOperation;
    if (typeof output === 'string') {
      try {
        const parsed = JSON.parse(output);
        return parsed.output || parsed;
      } catch {
        return { error: output };
      }
    }

    return output?.output || output || {};
  }

  /**
   * Check sidecar health (via Python backend to bypass CSP)
   */
  async function checkHealth() {
    try {
      const settings = await getSettings();
      const result = await runPluginOperation('health', {
        sidecar_url: settings.sidecarUrl,
        plugin_version: PLUGIN_VERSION,
      });
      if (result.error) {
        sidecarStatus = false;
        sidecarVersionInfo = null;
        pluginVersionInfo = null;
        return null;
      }
      sidecarStatus = true;
      if (result.version) {
        const outdated = compareVersions(result.version, MIN_SIDECAR_VERSION) < 0;
        const latestVersion = result.latest_sidecar_version || null;
        const updateAvailable = !!latestVersion && compareVersions(latestVersion, result.version) > 0;
        sidecarVersionInfo = {
          current: result.version, required: MIN_SIDECAR_VERSION, outdated,
          latestVersion, updateAvailable, changelog: result.sidecar_changelog || [],
        };
        if (outdated) {
          console.warn(
            `[${PLUGIN_NAME}] Sidecar is running v${result.version}, but this plugin (v${PLUGIN_VERSION}) `
            + `needs at least v${MIN_SIDECAR_VERSION}. Some features may be missing or broken until the `
            + `sidecar container is rebuilt/updated to a newer version.`
          );
        }
      } else {
        sidecarVersionInfo = null; // older sidecar that predates /health reporting a version at all
      }

      // Reverse direction: does the *connected sidecar* require a newer
      // plugin than this one? Only known once a sidecar with
      // min_plugin_version support has actually responded -- an older
      // sidecar predating this field leaves pluginVersionInfo null, same
      // "unknown, not false" treatment as sidecarVersionInfo above.
      if (result.min_plugin_version) {
        const tooOld = compareVersions(PLUGIN_VERSION, result.min_plugin_version) < 0;
        const latestVersion = result.latest_plugin_version || null;
        const updateAvailable = !!latestVersion && compareVersions(latestVersion, PLUGIN_VERSION) > 0;
        pluginVersionInfo = {
          current: PLUGIN_VERSION, minRequired: result.min_plugin_version, tooOld,
          latestVersion, updateAvailable, changelog: result.plugin_changelog || [],
        };
        if (tooOld) {
          console.warn(
            `[${PLUGIN_NAME}] This plugin (v${PLUGIN_VERSION}) is older than the connected sidecar `
            + `requires (v${result.min_plugin_version}+). Update the plugin from Settings > Plugins > `
            + `Available Plugins to avoid broken or missing functionality.`
          );
        }
      } else {
        pluginVersionInfo = null;
      }

      return result;
    } catch (e) {
      sidecarStatus = false;
      sidecarVersionInfo = null;
      pluginVersionInfo = null;
      return null;
    }
  }

  function getSidecarStatus() {
    return sidecarStatus;
  }

  function setSidecarStatus(status) {
    sidecarStatus = status;
  }

  function getPluginVersionInfo() {
    return pluginVersionInfo;
  }

  /** Returns { current, required, outdated } from the last checkHealth() call, or null if unknown/unavailable. */
  function getSidecarVersionInfo() {
    return sidecarVersionInfo;
  }

  /**
   * Full sidecar + plugin changelog history, on demand -- unlike
   * checkHealth()'s own sidecarVersionInfo.changelog/pluginVersionInfo.
   * changelog (only "what's new since my version," empty once you're
   * already on the latest), this always has content to show. Returns
   * { sidecar: [...], plugin: [...] } or null on failure.
   */
  async function fetchChangelog() {
    try {
      const settings = await getSettings();
      const result = await runPluginOperation('release_changelog', { sidecar_url: settings.sidecarUrl });
      if (result.error) return null;
      return { sidecar: result.sidecar || [], plugin: result.plugin || [] };
    } catch (e) {
      console.error(`[${PLUGIN_NAME}] Failed to fetch changelog:`, e);
      return null;
    }
  }

  // ==================== Stash GraphQL Helpers ====================

  /**
   * Execute a GraphQL query against Stash
   */
  async function stashQuery(query, variables = {}) {
    let response;
    try {
      response = await fetch('/graphql', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ query, variables }),
      });
    } catch (e) {
      console.error(`[${PLUGIN_NAME}] stashQuery fetch failed:`, e);
      return null;
    }
    if (!response.ok) {
      console.error(`[${PLUGIN_NAME}] stashQuery HTTP error: ${response.status}`);
      return null;
    }
    const result = await response.json();
    if (result.errors) {
      throw new Error(result.errors[0]?.message || 'GraphQL error');
    }
    return result.data;
  }

  /**
   * Look up a performer by StashDB ID
   */
  async function findPerformerByStashDBId(stashdbId, endpoint = 'https://stashdb.org/graphql') {
    const query = `
      query FindByStashDBId($stashdb_id: String!, $endpoint: String!) {
        findPerformers(performer_filter: {
          stash_id_endpoint: {
            endpoint: $endpoint
            stash_id: $stashdb_id
            modifier: EQUALS
          }
        }) {
          performers {
            id
            name
            disambiguation
            image_path
          }
        }
      }
    `;

    try {
      const data = await stashQuery(query, { stashdb_id: stashdbId, endpoint });
      const performers = data?.findPerformers?.performers || [];
      return performers.length > 0 ? performers[0] : null;
    } catch (e) {
      console.error('Failed to lookup performer:', e);
      return null;
    }
  }

  /**
   * Look up a performer by one of its URLs (first of `urls` that matches wins). Stash compares URLs exactly, so each
   * is tried with and without a trailing slash.
   */
  async function findPerformerByUrl(urls) {
    const query = `
      query FindByUrl($url: String!) {
        findPerformers(performer_filter: { url: { value: $url, modifier: EQUALS } }) {
          performers { id name disambiguation image_path }
        }
      }
    `;
    const candidates = [];
    for (const u of urls || []) {
      if (!u) continue;
      for (const v of [u, u.endsWith('/') ? u.slice(0, -1) : `${u}/`]) {
        if (!candidates.includes(v)) candidates.push(v);
      }
    }
    for (const url of candidates) {
      try {
        const data = await stashQuery(query, { url });
        const performers = data?.findPerformers?.performers || [];
        if (performers.length > 0) return performers[0];
      } catch (e) {
        console.error('Failed to lookup performer by URL:', e);
      }
    }
    return null;
  }

  /**
   * Get performer details by ID
   */
  async function getPerformer(id) {
    const query = `
      query GetPerformer($id: ID!) {
        findPerformer(id: $id) {
          id
          name
          disambiguation
          image_path
          scene_count
        }
      }
    `;
    const data = await stashQuery(query, { id });
    return data?.findPerformer;
  }

  /**
   * Get scene details by ID
   */
  async function getScene(id) {
    const query = `
      query GetScene($id: ID!) {
        findScene(id: $id) {
          id
          title
          date
          paths {
            screenshot
          }
          files {
            id
            path
            basename
            size
            duration
            video_codec
            width
            height
          }
          performers {
            id
            name
            image_path
          }
          studio {
            id
            name
          }
        }
      }
    `;
    const data = await stashQuery(query, { id });
    return data?.findScene;
  }

  /**
   * Get image details by ID
   */
  async function getImage(id) {
    const query = `
      query GetImage($id: ID!) {
        findImage(id: $id) {
          id
          title
          paths {
            image
            thumbnail
          }
          performers {
            id
            name
            image_path
          }
        }
      }
    `;
    const data = await stashQuery(query, { id });
    return data?.findImage;
  }

  /**
   * Get gallery details by ID
   */
  async function getGallery(id) {
    const query = `
      query GetGallery($id: ID!) {
        findGallery(id: $id) {
          id
          title
          image_count
          performers {
            id
            name
            image_path
          }
        }
      }
    `;
    const data = await stashQuery(query, { id });
    return data?.findGallery;
  }

  // ==================== URL Routing ====================

  /**
   * Get the current route info
   */
  function getRoute() {
    const path = window.location.pathname;

    // Scene page
    const sceneMatch = path.match(/\/scenes\/(\d+)/);
    if (sceneMatch) {
      return { type: 'scene', id: sceneMatch[1] };
    }

    // Image page
    const imageMatch = path.match(/\/images\/(\d+)/);
    if (imageMatch) {
      return { type: 'image', id: imageMatch[1] };
    }

    // Gallery page
    const galleryMatch = path.match(/\/galleries\/(\d+)/);
    if (galleryMatch) {
      return { type: 'gallery', id: galleryMatch[1] };
    }

    // Performer page
    const performerMatch = path.match(/\/performers\/(\d+)/);
    if (performerMatch) {
      return { type: 'performer', id: performerMatch[1] };
    }

    // Plugin page -- must be this plugin's own route specifically.
    // PLUGIN_ID-derived, not a hardcoded 'stash-sense' prefix: that
    // literal also matches '/plugins/stash-sense2' (a v1-vs-v2 route
    // collision when both are installed side-by-side -- see changelog
    // 0.14.1/0.14.2), and would equally mismatch if this plugin is ever
    // installed under yet another folder name.
    const pluginPrefix = '/plugins/' + PLUGIN_ID;
    if (path === pluginPrefix || path.startsWith(pluginPrefix + '/')) {
      const subpath = path.slice(pluginPrefix.length) || '/';
      return { type: 'plugin', subpath };
    }

    return { type: 'other', path };
  }

  // ==================== UI Utilities ====================

  /**
   * Format bytes to human readable
   */
  function formatSize(bytes) {
    if (bytes === 0) return '0 B';
    const units = ['B', 'KB', 'MB', 'GB', 'TB'];
    const i = Math.floor(Math.log(bytes) / Math.log(1024));
    return (bytes / Math.pow(1024, i)).toFixed(1) + ' ' + units[i];
  }

  /**
   * Format duration in seconds to HH:MM:SS
   */
  function formatDuration(seconds) {
    if (!seconds) return 'Unknown';
    const h = Math.floor(seconds / 3600);
    const m = Math.floor((seconds % 3600) / 60);
    const s = Math.floor(seconds % 60);
    if (h > 0) {
      return `${h}:${m.toString().padStart(2, '0')}:${s.toString().padStart(2, '0')}`;
    }
    return `${m}:${s.toString().padStart(2, '0')}`;
  }

  /**
   * Format a date string
   */
  function formatDate(dateStr) {
    if (!dateStr) return '';
    const date = new Date(dateStr);
    return date.toLocaleDateString(undefined, {
      year: 'numeric',
      month: 'short',
      day: 'numeric',
      hour: '2-digit',
      minute: '2-digit',
    });
  }

  /**
   * Create an element with classes and attributes
   */
  function createElement(tag, options = {}) {
    const el = document.createElement(tag);
    if (options.className) el.className = options.className;
    if (options.id) el.id = options.id;
    if (options.innerHTML) el.innerHTML = options.innerHTML;
    if (options.textContent) el.textContent = options.textContent;
    if (options.attrs) {
      for (const [key, value] of Object.entries(options.attrs)) {
        el.setAttribute(key, value);
      }
    }
    if (options.styles) Object.assign(el.style, options.styles);
    if (options.events) {
      for (const [event, handler] of Object.entries(options.events)) {
        el.addEventListener(event, handler);
      }
    }
    if (options.children) {
      for (const child of options.children) {
        el.appendChild(child);
      }
    }
    return el;
  }

  /**
   * Convert distance (0-2) to confidence percentage (0-100)
   */
  function distanceToConfidence(distance) {
    const clamped = Math.max(0, Math.min(1, distance));
    return Math.round((1 - clamped) * 100);
  }

  /**
   * Get confidence level class
   */
  function getConfidenceClass(confidence) {
    if (confidence >= 70) return 'high';
    if (confidence >= 50) return 'medium';
    return 'low';
  }

  /**
   * Escape a string for safe insertion into HTML
   */
  /**
   * The light-grey " (disambiguation)" suffix shown behind a performer name, so
   * same-name performers can be told apart. Empty string when there is none.
   */
  function disambHtml(disambiguation) {
    const text = (disambiguation || '').trim();
    return text ? ` <span class="ss-disamb">(${escapeHtml(text)})</span>` : '';
  }

  function escapeHtml(str) {
    const div = document.createElement('div');
    div.appendChild(document.createTextNode(String(str)));
    return div.innerHTML;
  }

  // The universal_id a third-party tool should use to cross-reference a
  // match -- NOT always the same as the match's own `universal_id`. A
  // linked local+stashdb match can win the sidecar's own internal scoring
  // merge as a "local:<id>" identity even when a real, resolvable
  // stashdb_id is already known for it, and "local:<id>" refers to THIS
  // Stash instance's own performer id space, meaningless anywhere else.
  // Prefers the real stashdb.org identity whenever one is known (same
  // condition already used for each caller's own "View on stashdb.org"
  // link), falling back to the match's own universal_id (empty string for
  // a local-only match with no stashdb link at all).
  function reviewableUniversalId(match) {
    if (match.local_performer_id && match.stashdb_id && match.stashdb_id !== match.local_performer_id) {
      return `stashdb.org:${match.stashdb_id}`;
    }
    return match.universal_id || '';
  }

  // Strip an absolute sidecar-origin URL down to a same-origin-relative
  // path -- the sidecar's own STASH_URL isn't necessarily the address the
  // browser uses to reach Stash (reverse proxy, different LAN
  // hostname/port), so an absolute URL from it can point somewhere the
  // browser can't reach. Was duplicated identically in stash-sense.js and
  // stash-sense-recommendations.js; centralized here now that
  // renderPerformerCandidateCards (below) needs it too.
  function relativeUrl(url) {
    if (!url) return url;
    try { return new URL(url).pathname; }
    catch (e) { return url; }
  }

  // Generic "missing image" placeholders for performer headshots and scene
  // covers -- used wherever a cover/headshot image might not load (a local
  // file moved/deleted, or -- far more commonly -- an *external* source
  // photo: the source site/CDN going away, a network issue, the user being
  // geo/IP-blocked, etc.). Previously these just hid the broken <img> via
  // onerror="this.style.display='none'", leaving a blank area with no
  // indication anything was ever there. Same icons (and exact path data)
  // Stash's own UI uses for its sidebar Performers (fa-user) and Scenes
  // (fa-circle-play) nav entries, so they read as consistent with the rest
  // of the app rather than a one-off plugin-specific glyph.
  //
  // Implemented as a data: URI swapped onto the SAME <img> element (not a
  // DOM replacement) specifically so every existing call site's own sizing/
  // object-fit/border-radius CSS (already set via a class on the <img>
  // itself in most of these templates) keeps applying unchanged -- no
  // per-call-site markup changes needed beyond the onerror value itself.
  const _FALLBACK_ICON_PATHS = {
    performer: { viewBox: '0 0 448 512', d: 'M224 248a120 120 0 1 0 0-240 120 120 0 1 0 0 240zm-29.7 56C95.8 304 16 383.8 16 482.3 16 498.7 29.3 512 45.7 512l356.6 0c16.4 0 29.7-13.3 29.7-29.7 0-98.5-79.8-178.3-178.3-178.3l-59.4 0z' },
    scene: { viewBox: '0 0 512 512', d: 'M0 256a256 256 0 1 1 512 0 256 256 0 1 1 -512 0zM188.3 147.1c-7.6 4.2-12.3 12.3-12.3 20.9l0 176c0 8.7 4.7 16.7 12.3 20.9s16.8 4.1 24.3-.5l144-88c7.1-4.4 11.5-12.1 11.5-20.5s-4.4-16.1-11.5-20.5l-144-88c-7.4-4.5-16.7-4.7-24.3-.5z' },
  };
  const _fallbackIconCache = {};
  function fallbackIconUri(kind) {
    if (_fallbackIconCache[kind]) return _fallbackIconCache[kind];
    const icon = _FALLBACK_ICON_PATHS[kind] || _FALLBACK_ICON_PATHS.performer;
    // Centered on a neutral square canvas (not just the bare icon) so it
    // stays fully visible and centered under object-fit:cover regardless of
    // the call site's own (often non-square) aspect ratio, instead of
    // getting cropped like the bare glyph would.
    const svg = '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 100">' +
      '<rect width="100" height="100" fill="#2a2a2a"/>' +
      '<svg x="20" y="20" width="60" height="60" viewBox="' + icon.viewBox + '" preserveAspectRatio="xMidYMid meet">' +
      '<path fill="#666" d="' + icon.d + '"/>' +
      '</svg></svg>';
    const uri = 'data:image/svg+xml;utf8,' + encodeURIComponent(svg);
    _fallbackIconCache[kind] = uri;
    return uri;
  }

  /** Swap a broken <img> to the fallback icon in place of hiding it. `kind`
   * is 'performer' or 'scene'. Called from inline onerror="..." HTML
   * attributes (hence exported on window.StashSense, not just the local
   * module scope those attributes can't see) as
   * window.StashSense.imgFallback(this, 'performer'|'scene'). */
  function imgFallback(img, kind) {
    if (!img) return;
    const uri = fallbackIconUri(kind);
    if (img.src === uri) return; // already showing the fallback -- avoid any error-handler loop
    img.onerror = null;
    img.src = uri;
  }

  /**
   * Rewrite an external performer match photo (StashDB/catalogue
   * `image_url`, e.g. on a match card or a Face Recommendations candidate)
   * to a source-specific *thumbnail* variant, instead of loading the
   * full-size original just to display it at card size -- meaningful
   * bandwidth savings across a list of many match cards. Falls back to the
   * original URL untouched for any source with no known rewrite (including
   * on a URL parse failure), so this always returns something displayable.
   *
   * Only for *display* -- never rewrite a URL that's about to be sent back
   * to the sidecar to actually download/import a performer photo (e.g.
   * _catalogueDataAttrs' data-image-url), which needs the real full-size
   * original.
   *
   * Known sources, add more here as needed:
   * - stashdb.org (`/images/<uuid>`) -- StashDB's own image endpoint
   *   accepts a `size` query param for a resized variant.
   * - media.seekfans.com -- no resizing of its own; proxied through
   *   seekfans.com's own Next.js image optimizer (the same one the site
   *   itself uses to serve these same photos at thumbnail size).
   *
   * Deliberately NOT rewritten: pornbox (cdn77-image.gtflixtv.com). Its
   * `image_url` is already a pre-sized CDN77 thumbnail as stored by
   * stash-sense2-data-gen's pornbox_discovery.py -- that module's own
   * docstring documents (against live testing) that changing the
   * signed URL's width/height query params is unreliable and mostly 403s,
   * so the stored URL is always left query-intact and used as-is. No
   * rewrite needed here since it's already thumbnail-sized; don't add one.
   */
  function thumbnailUrl(url) {
    if (!url) return url;
    try {
      const parsed = new URL(url);
      const host = parsed.hostname.replace(/^www\./, '');

      if (host === 'stashdb.org' && parsed.pathname.startsWith('/images/')) {
        parsed.searchParams.set('size', '600');
        return parsed.toString();
      }

      if (host === 'media.seekfans.com') {
        return `https://seekfans.com/_next/image?url=${encodeURIComponent(url)}&w=256&q=75`;
      }

      return url;
    } catch (e) {
      return url;
    }
  }

  /**
   * Render a set of local-performer candidates as visual cards (cover
   * image, name, alias preview, verifiable external links) for the user
   * to explicitly pick from or reject -- replaces matching by name/alias
   * text alone, which is exactly what let an alias collision silently
   * pick the wrong same-named performer in the past (a real incident: see
   * the sidecar's recommendations_router.py, PerformerIdentityAmbiguous).
   * A same-name text row can't be told apart; a real cover photo and a
   * verifiable "View on stashdb.org" link can.
   *
   * @param container - element to render into (innerHTML replaced)
   * @param candidates - [{id, name, image_path, alias_list, stash_ids, urls}, ...]
   *   (image_path is an absolute sidecar-origin URL, relativized here)
   * @param options.onSelectExisting(performerId) - called when a card's
   *   "Use this performer" is clicked
   * @param options.onCreateNew() - called when "create as new" is clicked;
   *   omit to hide that action (e.g. when creation isn't offered here)
   * @param options.localPerformerUrl(id) - builds the "View local
   *   performer" href, default `/performers/{id}`
   * @param options.stashboxPerformerUrl(domain, stashId) - builds a
   *   "View on {domain}" href, default `https://{domain}/performers/{id}`
   */
  function renderPerformerCandidateCards(container, candidates, options = {}) {
    const onSelectExisting = options.onSelectExisting;
    const onCreateNew = options.onCreateNew;
    const localPerformerUrl = options.localPerformerUrl || ((id) => `/performers/${id}`);
    const stashboxPerformerUrl = options.stashboxPerformerUrl
      || ((domain, stashId) => `https://${domain}/performers/${stashId}`);

    const cardHtml = (c) => {
      const aliasPreview = (c.alias_list || []).slice(0, 4).join(', ');
      const stashLinks = (c.stash_ids || []).map((sid) => {
        const domain = String(sid.endpoint || '').replace(/^https?:\/\//, '').replace(/\/graphql$/, '');
        const href = stashboxPerformerUrl(domain, sid.stash_id);
        return `<a href="${escapeHtml(href)}" target="_blank" rel="noopener" class="ss-link">View on ${escapeHtml(domain)}</a>`;
      }).join(' ');
      return `
        <div class="ss-candidate-card" data-performer-id="${escapeHtml(c.id)}">
          <div class="ss-candidate-card-image">
            ${c.image_path
              ? `<img src="${escapeHtml(relativeUrl(c.image_path))}" alt="" onerror="window.StashSense.imgFallback(this,'performer')" />`
              : `<img src="${fallbackIconUri('performer')}" alt="" />`
            }
          </div>
          <div class="ss-candidate-card-body">
            <div class="ss-candidate-card-name">${escapeHtml(c.name || 'Unknown')}</div>
            ${aliasPreview ? `<div class="ss-candidate-card-aliases">aka ${escapeHtml(aliasPreview)}</div>` : ''}
            <div class="ss-candidate-card-links">
              <a href="${escapeHtml(localPerformerUrl(c.id))}" target="_blank" rel="noopener" class="ss-link ss-link-local">View local performer</a>
              ${stashLinks}
            </div>
            <button type="button" class="ss-btn ss-btn-secondary ss-candidate-card-select">Use this performer</button>
          </div>
        </div>
      `;
    };

    container.innerHTML = `
      <div class="ss-candidate-cards">
        ${candidates.map(cardHtml).join('')}
      </div>
      ${onCreateNew ? '<button type="button" class="ss-btn ss-btn-secondary ss-candidate-create-new">None of these — create as new performer</button>' : ''}
    `;

    container.querySelectorAll('.ss-candidate-card').forEach((card) => {
      const btn = card.querySelector('.ss-candidate-card-select');
      btn.addEventListener('click', () => {
        if (onSelectExisting) onSelectExisting(card.dataset.performerId);
      });
    });
    const createBtn = container.querySelector('.ss-candidate-create-new');
    if (createBtn && onCreateNew) {
      createBtn.addEventListener('click', onCreateNew);
    }
  }

  // ==================== Page URL State ====================
  //
  // The plugin page is one Stash route (/plugins/<id>) that swaps its own
  // DOM, so its position lives in query parameters:
  //   tab     recommendations (default) | operations | settings
  //   type    recommendation type (queue) open in the Recommendations tab
  //   status  pending (default) | resolved | dismissed
  //   page    1-based list page (default 1)
  //   rec     recommendation id open in the detail view
  // Moving "forward" (open a queue, change page/status, open a detail, switch
  // tab) pushes a history entry so the browser Back button walks back through
  // them; moving "up" (an in-page Back button, or returning after an action)
  // pops to the entry it came from when there is one, so the in-page Back and
  // the browser Back stay the same thing instead of piling up entries.
  // Every pushed entry remembers the route it was pushed from (`ssFrom`).

  const ROUTE_PARAM_KEYS = ['tab', 'type', 'status', 'page', 'rec'];
  const DEFAULT_TAB = 'recommendations';
  const DEFAULT_STATUS = 'pending';
  const VALID_TABS = ['recommendations', 'operations', 'settings'];
  const VALID_STATUSES = ['pending', 'resolved', 'dismissed'];

  // Parse a query string into a normalized route. Parameters that belong to
  // the Recommendations tab are only kept while that tab is the active one.
  function parseRoute(search = window.location.search) {
    const params = new URLSearchParams(search);
    const tabParam = params.get('tab');
    const tab = VALID_TABS.includes(tabParam) ? tabParam : DEFAULT_TAB;
    const route = { tab, type: null, status: DEFAULT_STATUS, page: 1, rec: null };
    if (tab !== DEFAULT_TAB) return route;
    const type = params.get('type');
    if (type && /^[a-z_]+$/.test(type)) route.type = type;
    const status = params.get('status');
    if (VALID_STATUSES.includes(status)) route.status = status;
    const page = parseInt(params.get('page'), 10);
    if (Number.isFinite(page) && page > 1) route.page = page;
    const rec = parseInt(params.get('rec'), 10);
    if (Number.isFinite(rec) && rec > 0) route.rec = rec;
    return route;
  }

  function routeKey(route) {
    return [route.tab, route.type || '', route.status, route.page, route.rec || ''].join('|');
  }

  function buildSearch(route) {
    const params = new URLSearchParams(window.location.search);
    ROUTE_PARAM_KEYS.forEach(k => params.delete(k));
    if (route.tab !== DEFAULT_TAB) params.set('tab', route.tab);
    if (route.tab === DEFAULT_TAB) {
      if (route.type) params.set('type', route.type);
      if (route.type && route.status !== DEFAULT_STATUS) params.set('status', route.status);
      if (route.type && route.page > 1) params.set('page', String(route.page));
      if (route.type && route.rec) params.set('rec', String(route.rec));
    }
    const text = params.toString();
    return text ? `?${text}` : '';
  }

  function getCurrentRoute() {
    return parseRoute();
  }

  // Set while a browser Back/Forward is being applied: the URL is already
  // right then, so nothing may push, replace or pop.
  let restoringFromHistory = false;
  const routeChangeCallbacks = [];

  function onRouteChange(callback) {
    routeChangeCallbacks.push(callback);
  }

  function isRestoringFromHistory() {
    return restoringFromHistory;
  }

  window.addEventListener('popstate', () => {
    if (getRoute().type !== 'plugin') return;
    restoringFromHistory = true;
    try {
      const route = parseRoute();
      for (const callback of routeChangeCallbacks) {
        try {
          callback(route);
        } catch (e) {
          console.error(`[${PLUGIN_NAME}] Route change callback error:`, e);
        }
      }
    } finally {
      restoringFromHistory = false;
    }
  });

  /**
   * Make the address bar show `route`.
   *   kind 'forward'  push a new history entry
   *   kind 'up'       go back to the entry this one was pushed from if it is
   *                   `route`, otherwise replace the current entry
   *   kind 'replace'  replace the current entry
   * A no-op when the URL already shows `route`, or during a history restore.
   */
  function setRoute(route, kind = 'forward') {
    if (restoringFromHistory) return;
    const targetKey = routeKey(route);
    const currentKey = routeKey(parseRoute());
    if (targetKey === currentKey) return;
    const url = window.location.pathname + buildSearch(route) + window.location.hash;
    const state = history.state && typeof history.state === 'object' ? history.state : {};
    if (kind === 'up' && state.ssFrom === targetKey) {
      history.back();
      return;
    }
    if (kind === 'forward') {
      history.pushState({ ssFrom: currentKey }, '', url);
    } else {
      history.replaceState({ ...state, ssFrom: state.ssFrom }, '', url);
    }
  }

  // Tab URL state. Switching tab is a forward move; the Recommendations
  // tab comes back showing whatever queue/page/detail it was left on.
  let recommendationsRouteProvider = null;

  function registerRecommendationsRouteProvider(provider) {
    recommendationsRouteProvider = provider;
  }

  function getTabFromUrl() {
    return parseRoute().tab;
  }

  function setTabInUrl(tabName) {
    const route = { tab: tabName, type: null, status: DEFAULT_STATUS, page: 1, rec: null };
    if (tabName === DEFAULT_TAB && recommendationsRouteProvider) {
      Object.assign(route, recommendationsRouteProvider() || {}, { tab: DEFAULT_TAB });
    }
    setRoute(route, 'forward');
  }

  // ==================== SPA Navigation ====================

  const navigationCallbacks = [];
  const leavePluginCallbacks = [];

  function onNavigate(callback) {
    navigationCallbacks.push(callback);
  }

  function onLeavePlugin(callback) {
    leavePluginCallbacks.push(callback);
  }

  // ==================== Page title ====================

  // Stash titles its own pages "<Page> | <branding>" (the branding is Settings > Interface > Custom title,
  // "Stash" when unset) but leaves the plugin page with just the bare branding, so name it the same way.
  const PAGE_TITLE = 'SS2 Plugin';
  let brandingPromise = null;

  function getBranding() {
    if (!brandingPromise) {
      brandingPromise = fetch('/graphql', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ query: '{ configuration { ui } }' }),
      })
        .then((r) => r.json())
        .then((j) => (j.data && j.data.configuration && j.data.configuration.ui && j.data.configuration.ui.title) || 'Stash')
        .catch(() => { brandingPromise = null; return 'Stash'; });
    }
    return brandingPromise;
  }

  async function applyPageTitle() {
    if (getRoute().type !== 'plugin') return;
    const title = `${PAGE_TITLE} | ${await getBranding()}`;
    if (getRoute().type === 'plugin' && document.title !== title) document.title = title;
  }

  async function restorePageTitle() {
    // Stash normally sets the next page's own title; only undo ours if it is still showing.
    if (document.title.startsWith(`${PAGE_TITLE} | `)) document.title = await getBranding();
  }

  // ==================== Favicon / home-screen icon ====================

  // Same apply-on-enter/restore-on-leave shape as the page title above, for
  // the same reason: show our own icon (tab favicon + Android/iOS "add to
  // home screen" icon) only while actually on this plugin's page, not
  // globally for the whole Stash instance. The originals are captured
  // lazily (once, on first apply) rather than hardcoded, since Stash owns
  // those <link> tags and their href could change in a future Stash
  // release.
  let originalFaviconHref = null;
  let originalTouchIconHref = null;
  const resolvedLogoSvgUrl = new URL(LOGO_SVG_URL, document.baseURI).href;
  const resolvedTouchIconUrl = new URL(LOGO_TOUCH_ICON_URL, document.baseURI).href;

  function applyFavicon() {
    if (getRoute().type !== 'plugin') return;
    const iconLink = document.querySelector('link[rel~="icon"]');
    if (iconLink) {
      if (originalFaviconHref === null) originalFaviconHref = iconLink.href;
      if (iconLink.href !== resolvedLogoSvgUrl) iconLink.href = LOGO_SVG_URL;
    }
    const touchLink = document.querySelector('link[rel="apple-touch-icon"]');
    if (touchLink) {
      if (originalTouchIconHref === null) originalTouchIconHref = touchLink.href;
      if (touchLink.href !== resolvedTouchIconUrl) touchLink.href = LOGO_TOUCH_ICON_URL;
    }
  }

  function restoreFavicon() {
    const iconLink = document.querySelector('link[rel~="icon"]');
    if (iconLink && originalFaviconHref !== null && iconLink.href === resolvedLogoSvgUrl) {
      iconLink.href = originalFaviconHref;
    }
    const touchLink = document.querySelector('link[rel="apple-touch-icon"]');
    if (touchLink && originalTouchIconHref !== null && touchLink.href === resolvedTouchIconUrl) {
      touchLink.href = originalTouchIconHref;
    }
  }

  function initNavigationWatcher() {
    let lastUrl = window.location.href;
    let lastRouteType = getRoute().type;

    // Stash can rewrite <title>/<link> after we set them (its own head
    // handling re-runs on some renders).
    applyPageTitle();
    applyFavicon();
    new MutationObserver(() => { applyPageTitle(); applyFavicon(); }).observe(document.head, { childList: true, subtree: true, characterData: true });

    const observer = new MutationObserver(() => {
      if (window.location.href !== lastUrl) {
        lastUrl = window.location.href;
        const route = getRoute();

        // Fire leave-plugin callbacks when navigating away from plugin page
        if (route.type === 'plugin') { applyPageTitle(); applyFavicon(); }
        if (lastRouteType === 'plugin' && route.type !== 'plugin') {
          restorePageTitle();
          restoreFavicon();
          for (const callback of leavePluginCallbacks) {
            try {
              callback();
            } catch (e) {
              console.error(`[${PLUGIN_NAME}] Leave plugin callback error:`, e);
            }
          }
        }
        lastRouteType = route.type;

        for (const callback of navigationCallbacks) {
          try {
            callback(route);
          } catch (e) {
            console.error(`[${PLUGIN_NAME}] Navigation callback error:`, e);
          }
        }
      }
    });

    observer.observe(document.body, { childList: true, subtree: true });
  }

  // ==================== Export ====================

  window.StashSense = {
    // Constants
    PLUGIN_ID,
    PLUGIN_NAME,
    PLUGIN_VERSION,
    MIN_SIDECAR_VERSION,
    DEFAULTS,
    SIDECAR_REPO_URL,
    PLUGIN_REPO_URL,
    LOGO_SVG_URL,
    LOGO_TOUCH_ICON_URL,

    // Settings
    getSettings,
    clearSettingsCache,

    // Sidecar API
    sidecarFetch,
    runPluginOperation,
    checkHealth,
    getSidecarStatus,
    setSidecarStatus,
    getSidecarVersionInfo,
    getPluginVersionInfo,
    compareVersions,
    fetchChangelog,

    // Stash GraphQL
    stashQuery,
    findPerformerByStashDBId,
    findPerformerByUrl,
    getPerformer,
    getScene,
    getImage,
    getGallery,

    // Routing
    getRoute,
    onNavigate,
    onLeavePlugin,
    initNavigationWatcher,
    getTabFromUrl,
    setTabInUrl,
    getCurrentRoute,
    parseRoute,
    routeKey,
    setRoute,
    onRouteChange,
    isRestoringFromHistory,
    registerRecommendationsRouteProvider,

    // Utilities
    formatSize,
    formatDuration,
    formatDate,
    createElement,
    distanceToConfidence,
    getConfidenceClass,
    escapeHtml,
    disambHtml,
    relativeUrl,
    imgFallback,
    fallbackIconUri,
    reviewableUniversalId,
    thumbnailUrl,
    renderPerformerCandidateCards,
  };

  console.log(`[${PLUGIN_NAME}] Core module loaded`);
})();
