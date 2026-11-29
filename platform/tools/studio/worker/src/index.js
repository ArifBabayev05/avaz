// AzCall Studio on Cloudflare: static UI from ../public (Workers static assets) + a proxy for the backend routes to the
// AzCall demo server (tools/demo/server.py), reached through a Cloudflare quick tunnel whose URL changes. Two backends:
// the home GPU PC (scripts/pc/tunnel_keeper.sh -> KV "origin", primary) and the Mac (scripts/local/studio_tunnel.sh ->
// KV "origin_fallback"); each publishes its tunnel URL through POST /__origin, so the studio URL never changes. Requests
// go to the primary while it answers (health probe cached per isolate for 15 s), else to the fallback.
// The viewer's IP goes to the backend in X-AzCall-Client-IP with the shared X-AzCall-Proxy secret (login throttling per
// viewer, not per Worker egress address).
const PROXY = [/^\/api\//, /^\/login$/, /^\/logout$/, /^\/live(\/.*)?$/];

const SLOTS = { primary: "origin", fallback: "origin_fallback" };
const HEALTH = new Map();  // origin -> {ok, t}: per-isolate cache of the /login probe

async function healthy(origin) {
  const h = HEALTH.get(origin);
  if (h && Date.now() - h.t < 15000) return h.ok;
  let ok = false;
  try {
    const r = await fetch(new URL("/login", origin).toString(), { signal: AbortSignal.timeout(4000), redirect: "manual" });
    ok = r.status === 200;
  } catch (e) { ok = false; }
  HEALTH.set(origin, { ok, t: Date.now() });
  return ok;
}

async function pickOrigin(env) {
  const [primary, fallback] = await Promise.all([
    env.STUDIO_KV.get(SLOTS.primary, { cacheTtl: 30 }), env.STUDIO_KV.get(SLOTS.fallback, { cacheTtl: 30 })]);
  if (primary && await healthy(primary)) return primary;
  if (fallback && fallback !== primary && await healthy(fallback)) return fallback;
  return null;
}

function offline(path, detail) {
  const msg = "Server hazırda əlçatan deyil: modellər işləyən kompüter oflayndır və ya yenidən başlayır. Bir neçə dəqiqə sonra yenə yoxlayın.";
  if (path.startsWith("/api/") || path === "/login" || path === "/logout") {
    return new Response(JSON.stringify({ error: msg, code: "backend_offline", detail }), {
      status: 503, headers: { "content-type": "application/json; charset=utf-8", "cache-control": "no-store", "retry-after": "30" },
    });
  }
  return new Response(`<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>AzCall Studio</title><body style="font-family:system-ui,sans-serif;display:grid;place-items:center;min-height:90vh;margin:0;background:#fafafa;color:#111">
<div style="max-width:420px;padding:24px;text-align:center"><h2>Server hazırda əlçatan deyil</h2><p style="color:#555">${msg}</p></div>`, {
    status: 503, headers: { "content-type": "text/html; charset=utf-8", "cache-control": "no-store", "retry-after": "30" },
  });
}

export default {
  async fetch(request, env) {
    const url = new URL(request.url);
    // the backend node (Mac or the home GPU PC) publishes its current tunnel origin here, proven by the shared secret
    if (url.pathname === "/__origin" && request.method === "POST") {
      const given = request.headers.get("x-azcall-proxy") || "";
      if (!env.PROXY_SECRET || given !== env.PROXY_SECRET) return new Response("forbidden", { status: 403 });
      let origin = "", slot = "primary";
      try { const j = await request.json(); origin = String(j.origin || ""); slot = String(j.slot || "primary"); } catch (e) { /* bad body */ }
      if (!/^https:\/\/[a-z0-9-]+\.trycloudflare\.com$/.test(origin)) return new Response("bad origin", { status: 400 });
      if (!(slot in SLOTS)) return new Response("bad slot", { status: 400 });
      await env.STUDIO_KV.put(SLOTS[slot], origin);
      HEALTH.clear();
      return new Response(JSON.stringify({ ok: true, slot, origin }), { headers: { "content-type": "application/json" } });
    }
    if (!PROXY.some((re) => re.test(url.pathname))) return env.ASSETS.fetch(request);

    if ((request.headers.get("upgrade") || "").toLowerCase() === "websocket") {
      const o = request.headers.get("origin");
      if (o && new URL(o).host !== url.host) return new Response("forbidden origin", { status: 403 });
    }
    const origin = await pickOrigin(env);
    if (!origin) return offline(url.pathname, "no backend answers");
    const target = new URL(url.pathname + url.search, origin);

    const headers = new Headers(request.headers);
    headers.delete("host");
    headers.set("x-azcall-proxy", env.PROXY_SECRET || "");
    headers.set("x-azcall-client-ip", request.headers.get("cf-connecting-ip") || "");
    headers.set("x-forwarded-proto", "https");
    const init = { method: request.method, headers, redirect: "manual" };
    if (!["GET", "HEAD"].includes(request.method)) init.body = request.body;

    let resp;
    try {
      resp = await fetch(target.toString(), init);
    } catch (err) {
      return offline(url.pathname, String(err));
    }
    // 502/530/1033: the tunnel is gone (Mac asleep, cloudflared restarting) - say so instead of Cloudflare's error page
    if (resp.status === 530 || resp.status === 502 || resp.status === 1033) return offline(url.pathname, `tunnel ${resp.status}`);
    if (resp.webSocket) return resp;  // live agent WebSocket (/live/ws): pass the 101 through
    return resp;
  },
};
