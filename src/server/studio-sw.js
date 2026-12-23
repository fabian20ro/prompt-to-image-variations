// Only handle page navigations. Never store private content or replay requests.
self.addEventListener('fetch', event => {
  const request = event.request;
  if (request.method !== 'GET' || request.mode !== 'navigate') return;
  const url = new URL(request.url);
  if (url.origin !== self.location.origin ||
      !/^\/(?:index|gallery\/[^/]+|archive\/[^/]+)?$/.test(url.pathname)) return;

  event.respondWith(fetch(request, {cache: 'no-store'}).catch(() => new Response(`
    <!doctype html><html lang="en"><meta charset="utf-8">
    <meta name="viewport" content="width=device-width, initial-scale=1">
    <title>Studio unavailable</title>
    <style>
      body { background:#101416; color:#edf2f2; font:1rem system-ui; margin:15vh auto;
             max-width:26rem; padding:1.5rem }
      span, a { color:#91e7c4 }
    </style>
    <h1><span>◈</span> Studio unavailable</h1>
    <p>Check your connection and make sure Studio is running on your Mac.</p>
    <a href="" onclick="location.reload(); return false">Retry</a>
  `, {headers: {'Content-Type': 'text/html; charset=utf-8', 'Cache-Control': 'no-store'}})));
});
