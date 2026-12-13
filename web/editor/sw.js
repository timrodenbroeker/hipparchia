// Service Worker for the Hipparchia Web Editor PWA.
// Scoped to the editor directory (./) so it never intercepts the Hugo docs.
// Every URL is resolved relative to self.registration.scope (no hardcoded
// repository prefix), so the same build works under /hipparchia/web-editor/,
// at a custom domain /web-editor/, or locally under /editor/.

const SHELL_VERSION = "__HIPPARCHIA_SHELL_VERSION__";
const TOOLCHAIN_VERSION = "__HIPPARCHIA_TOOLCHAIN_VERSION__";

const CACHE_PREFIX = "hipparchia-editor-";
const SHELL_CACHE = `${CACHE_PREFIX}shell-${SHELL_VERSION}`;
const TOOLCHAIN_CACHE = `${CACHE_PREFIX}toolchain-${TOOLCHAIN_VERSION}`;

const SHELL_ASSETS = [
  "./index.html",
  "./style.css",
  "./manifest.webmanifest",
  "./icons/icon-192.png",
  "./icons/icon-512.png",
  "./icons/icon-maskable-512.png",
  "./dist/editor.js",
  "./dist/autocomplete.js",
  "./dist/coach.js",
  "./dist/coach_catalogue.js",
  "./dist/coach_format.js",
  "./dist/coach_worker.js",
  "./dist/completion_catalogue.js",
  "./dist/deeplink.js",
  "./dist/diagnostics.js",
  "./dist/gif_optimize.js",
  "./dist/gif_worker.js",
  "./dist/indent.js",
  "./dist/mouse.js",
  "./dist/syntax.js",
  "./dist/templates.js",
  "./dist/pwa.js",
  "../fonts/Hack-Regular.ttf",
  "../pkg/dist/index.js",
  "../pkg/dist/sketch-host.js",
  "../pkg/wasm/hipparchia_wasm.js",
  "../pkg/wasm/hipparchia_wasm_bg.wasm",
  "./rustc/worker.js",
  "./rustc/dist/manifest.json",
  "./rustc/dist/examples.json",
  "./rustc/dist/riwl_wasm.wasm",
  "./rustc/dist/vendor/browser_wasi_shim/index.js",
  "./rustc/dist/vendor/browser_wasi_shim/wasi.js",
  "./rustc/dist/vendor/browser_wasi_shim/wasi_defs.js",
  "./rustc/dist/vendor/browser_wasi_shim/fd.js",
  "./rustc/dist/vendor/browser_wasi_shim/fs_mem.js",
  "./rustc/dist/vendor/browser_wasi_shim/fs_opfs.js",
  "./rustc/dist/vendor/browser_wasi_shim/strace.js",
  "./rustc/dist/vendor/browser_wasi_shim/debug.js",
];

// Populated by build-pages.sh if additional editor assets exist at deploy time.
const EXTRA_SHELL_ASSETS = /*__HIPPARCHIA_EXTRA_SHELL_ASSETS__*/ [];

const OPTIONAL_SHELL_ASSETS = ["./examples/img/hipparchia.png"];

// Large compiler binaries (~172 MB total): cached on first use rather than at
// install time so initial SW install stays fast and repeat/offline visits skip
// re-downloading the toolchain.
const TOOLCHAIN_ASSETS = [
  "./rustc/dist/rustc.wasm",
  "./rustc/dist/sysroot.bundle",
];

function resolveUrls(relPaths) {
  const scope = self.registration.scope;
  return relPaths.map((rel) => new URL(rel, scope).href);
}

self.addEventListener("install", (event) => {
  const requiredUrls = Array.from(
    new Set(resolveUrls([...SHELL_ASSETS, ...EXTRA_SHELL_ASSETS])),
  );
  const optionalUrls = resolveUrls(OPTIONAL_SHELL_ASSETS);

  event.waitUntil(
    (async () => {
      const cache = await caches.open(SHELL_CACHE);
      await Promise.all(
        requiredUrls.map(async (assetUrl) => {
          const resp = await fetch(new Request(assetUrl, { cache: "reload" }));
          if (!resp.ok) {
            throw new Error(`Precache failed (${resp.status}): ${assetUrl}`);
          }
          await cache.put(assetUrl, resp);
        }),
      );
      await Promise.all(
        optionalUrls.map(async (assetUrl) => {
          try {
            const resp = await fetch(new Request(assetUrl, { cache: "reload" }));
            if (resp.ok) {
              await cache.put(assetUrl, resp);
            }
          } catch {
            // Optional asset; ignore if unavailable.
          }
        }),
      );
    })(),
  );
});

self.addEventListener("activate", (event) => {
  const keep = new Set([SHELL_CACHE, TOOLCHAIN_CACHE]);
  event.waitUntil(
    (async () => {
      const keys = await caches.keys();
      await Promise.all(
        keys
          .filter((k) => k.startsWith(CACHE_PREFIX) && !keep.has(k))
          .map((k) => caches.delete(k)),
      );
      await self.clients.claim();
    })(),
  );
});

self.addEventListener("message", (event) => {
  if (event.data && event.data.type === "SKIP_WAITING") {
    void self.skipWaiting();
  }
});

self.addEventListener("fetch", (event) => {
  const { request } = event;
  if (request.method !== "GET") return;

  const url = new URL(request.url);
  if (url.origin !== self.location.origin) return;
  if (url.href === self.location.href) return;

  const scope = self.registration.scope;
  const indexUrl = new URL("./index.html", scope).href;

  if (request.mode === "navigate") {
    if (!url.href.startsWith(scope)) return;
    event.respondWith(
      (async () => {
        const cache = await caches.open(SHELL_CACHE);
        const cached = await cache.match(indexUrl);
        if (cached) return cached;
        return fetch(request);
      })(),
    );
    return;
  }

  const toolchainUrls = new Set(resolveUrls(TOOLCHAIN_ASSETS));
  if (toolchainUrls.has(url.href)) {
    event.respondWith(
      (async () => {
        const cache = await caches.open(TOOLCHAIN_CACHE);
        const cached = await cache.match(url.href);
        if (cached) return cached;
        const resp = await fetch(request);
        if (resp.ok) {
          const copy = resp.clone();
          event.waitUntil(cache.put(url.href, copy).catch(() => {}));
        }
        return resp;
      })(),
    );
    return;
  }

  const shellUrls = new Set(
    resolveUrls([
      ...SHELL_ASSETS,
      ...EXTRA_SHELL_ASSETS,
      ...OPTIONAL_SHELL_ASSETS,
    ]),
  );
  if (shellUrls.has(url.href) || url.href.startsWith(scope)) {
    event.respondWith(
      (async () => {
        const cache = await caches.open(SHELL_CACHE);
        const cached = await cache.match(url.href);
        if (cached) return cached;
        const resp = await fetch(request);
        if (resp.ok) {
          const copy = resp.clone();
          event.waitUntil(cache.put(url.href, copy).catch(() => {}));
        }
        return resp;
      })(),
    );
  }
});
