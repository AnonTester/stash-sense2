// Runtime environment handed to the app by boot.js (or the dev harness): a thin seam so no module reaches
// for window globals directly.
import { createContext } from './vendor/index.js';

export const AppContext = createContext(null);

export const STORAGE_KEYS = { ui: 'ss2.ui', theme: 'ss2.theme', barDesktop: 'ss2.bar.desktop', barPhone: 'ss2.bar.phone' };
