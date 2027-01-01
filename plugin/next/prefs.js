// Per-browser display preferences (localStorage). Kept separate from the sidecar's own settings on purpose:
// they describe this screen, not the library.
import { safeGet, safeSet } from './util.js';
import { STORAGE_KEYS } from './env.js';

export const THEMES = ['stash', 'auto', 'dark', 'light'];
export const DEFAULT_PREFS = { theme: 'stash', barDesktop: false, barPhone: false };

export function loadPrefs() {
  const theme = safeGet(STORAGE_KEYS.theme, DEFAULT_PREFS.theme);
  return {
    theme: THEMES.includes(theme) ? theme : DEFAULT_PREFS.theme,
    barDesktop: safeGet(STORAGE_KEYS.barDesktop, '0') === '1',
    barPhone: safeGet(STORAGE_KEYS.barPhone, '0') === '1',
  };
}

export function savePref(key, value) {
  if (key === 'theme') safeSet(STORAGE_KEYS.theme, value);
  else if (key === 'barDesktop') safeSet(STORAGE_KEYS.barDesktop, value ? '1' : '0');
  else if (key === 'barPhone') safeSet(STORAGE_KEYS.barPhone, value ? '1' : '0');
}
