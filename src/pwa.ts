/**
 * Register the offline service worker (vite-plugin-pwa, vite.config.ts) on a
 * production build. Not in dev, not on `?harness` pages (their runs must not
 * depend on a cache), and quietly not where service workers are unavailable
 * (file://, private modes): the page works the same, just online only.
 */
export function registerOffline(harness: boolean, onReady?: () => void): void {
  if (import.meta.env.DEV || harness || typeof navigator === 'undefined' || !('serviceWorker' in navigator)) return;
  void import('virtual:pwa-register')
    .then(({ registerSW }) => {
      registerSW({ immediate: true, ...(onReady ? { onOfflineReady: onReady } : {}) });
    })
    .catch(() => undefined);
}
