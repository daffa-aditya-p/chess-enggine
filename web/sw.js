const CACHE = 'pawn-turbo-sentinel-v28';
const CORE = [
  './',
  './index.html',
  './style.css',
  './app.js',
  './engine-worker.js',
  './engine.wasm',
  './move_map.json',
  './manifest.webmanifest',
  './icon.svg'
];
const OPTIONAL_MODELS = ['./knight-nnue-v1.bin', './knight-nnue-v2.bin'];

self.addEventListener('install', e => {
  e.waitUntil(
    caches.open(CACHE).then(async c => {
      await Promise.allSettled(CORE.map(u => c.add(u)));
      await Promise.allSettled(OPTIONAL_MODELS.map(u => c.add(u)));
    }).then(() => self.skipWaiting())
  );
});

self.addEventListener('activate', e => {
  e.waitUntil(
    caches.keys()
      .then(keys => Promise.all(keys.filter(k => k.startsWith('pawn-turbo-') && k !== CACHE).map(k => caches.delete(k))))
      .then(() => self.clients.claim())
  );
});

self.addEventListener('fetch', e => {
  const u = new URL(e.request.url);
  if (e.request.method !== 'GET' || u.origin !== location.origin || u.pathname.startsWith('/api/')) return;
  const fresh = /\/$|\.(html|js|css|wasm|json)$/.test(u.pathname);
  e.respondWith(
    caches.open(CACHE).then(async c => {
      if (fresh) {
        try {
          const r = await fetch(e.request, { cache: 'no-store' });
          if (r.ok) c.put(e.request, r.clone()).catch(() => {});
          return r;
        } catch {
          const m = await c.match(e.request, { ignoreSearch: true });
          if (m) return m;
          throw Error('offline');
        }
      }
      let r = await c.match(e.request, { ignoreSearch: true });
      if (r) return r;
      r = await fetch(e.request);
      if (r.ok) c.put(e.request, r.clone()).catch(() => {});
      return r;
    })
  );
});
