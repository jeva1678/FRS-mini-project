/* FRS — Minimal, Auth-Safe Service Worker (root scope '/') */
const CACHE_NAME = "frs-static-v1";
const PRECACHE_URLS = [
  "/icons/icon-192.png",
  "/icons/icon-512.png",
  "/icons/icon-maskable-192.png",
  "/icons/icon-maskable-512.png",
  "/icons/apple-touch-icon.png",
];

self.addEventListener("install", (event) => {
  event.waitUntil(
    caches
      .open(CACHE_NAME)
      .then((cache) =>
        Promise.allSettled(PRECACHE_URLS.map((url) => cache.add(url)))
      )
      .catch(() => {})
      .then(() => self.skipWaiting())
  );
});

self.addEventListener("activate", (event) => {
  event.waitUntil(
    caches
      .keys()
      .then((keys) =>
        Promise.all(
          keys
            .filter((key) => key !== CACHE_NAME)
            .map((oldKey) => caches.delete(oldKey))
        )
      )
      .catch(() => {})
      .then(() => self.clients.claim())
  );
});

function shouldBypass(request, url) {
  if (request.method !== "GET") return true;
  if (url.origin !== self.location.origin) return true;
  if (request.mode === "navigate") return true;

  const p = url.pathname;
  if (
    p.startsWith("/api/") ||
    p === "/login" ||
    p === "/logout" ||
    p === "/dashboard" ||
    p === "/dashboard.html" ||
    p === "/enroll" ||
    p === "/attendance" ||
    p === "/review" ||
    p === "/math-lab" ||
    p === "/sw.js"
  ) {
    return true;
  }

  return !(p.startsWith("/icons/") || p === "/manifest.webmanifest");
}

self.addEventListener("fetch", (event) => {
  let url;
  try {
    url = new URL(event.request.url);
  } catch (_) {
    return;
  }

  if (shouldBypass(event.request, url)) return;

  event.respondWith(
    caches.match(event.request).then((cached) => {
      if (cached) return cached;
      return fetch(event.request).then((response) => {
        if (response && response.ok && response.status === 200) {
          const copy = response.clone();
          caches
            .open(CACHE_NAME)
            .then((cache) => cache.put(event.request, copy))
            .catch(() => {});
        }
        return response;
      });
    })
  );
});
