import { createServer } from "node:http";
import { readFile, stat } from "node:fs/promises";
import path from "node:path";
import { fileURLToPath } from "node:url";

const host = process.env.HOST || "127.0.0.1";
const port = Number(process.env.PORT || 3000);
const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const dashboardRoot = path.join(root, "live-dashboard");
const publicRoot = path.join(root, "public");
const dataRoot = path.join(publicRoot, "data");

const MIME = {
  ".css": "text/css; charset=utf-8",
  ".html": "text/html; charset=utf-8",
  ".js": "text/javascript; charset=utf-8",
  ".json": "application/json; charset=utf-8",
  ".png": "image/png",
  ".svg": "image/svg+xml; charset=utf-8",
};

function send(response, status, body, contentType, extraHeaders = {}) {
  response.writeHead(status, {
    "Content-Type": contentType,
    "Content-Length": body.length,
    "Cache-Control": "no-store, max-age=0",
    "X-Content-Type-Options": "nosniff",
    "Referrer-Policy": "no-referrer",
    "Permissions-Policy": "camera=(), microphone=(), geolocation=()",
    "Content-Security-Policy": [
      "default-src 'self'",
      "script-src 'self'",
      "style-src 'self' 'unsafe-inline'",
      "img-src 'self' data:",
      "media-src 'self' http://127.0.0.1:8766 http://localhost:8766",
      "connect-src 'self' http://127.0.0.1:8766 http://127.0.0.1:8767 http://127.0.0.1:8768 http://localhost:8766 http://localhost:8767 http://localhost:8768",
      "object-src 'none'",
      "base-uri 'self'",
      "frame-ancestors 'none'",
    ].join("; "),
    ...extraHeaders,
  });
  response.end(body);
}

function safePath(base, requested) {
  const relative = requested.replace(/^[/\\]+/, "");
  const resolved = path.resolve(base, relative);
  const baseWithSeparator = `${path.resolve(base)}${path.sep}`;
  return resolved.startsWith(baseWithSeparator) ? resolved : null;
}

async function readEnvFlags() {
  let content = "";
  try {
    content = await readFile(path.join(root, ".env"), "utf8");
  } catch {
    // Environment variables below are still checked when .env is absent.
  }
  const configured = new Map();
  for (const rawLine of content.split(/\r?\n/u)) {
    const line = rawLine.trim();
    if (!line || line.startsWith("#") || !line.includes("=")) continue;
    const index = line.indexOf("=");
    const key = line.slice(0, index).trim();
    const value = line.slice(index + 1).trim().replace(/^['"]|['"]$/gu, "");
    configured.set(key, Boolean(value));
  }
  const has = (key) => Boolean(process.env[key]) || configured.get(key) === true;
  return {
    openrouter: has("OPENROUTER_API_KEY"),
    soniox: has("SONIOX_API_KEY"),
    elevenlabs: has("ELEVENLABS_API_KEY"),
  };
}

async function runtimePayload() {
  const flags = await readEnvFlags();
  return {
    status: "operational",
    generated_at: new Date().toISOString(),
    config_digest: "cb67b5225b23819e",
    evidence: {
      measured_micro_word_accuracy: 0.696139477,
      status: "diagnostic_only",
    },
    providers: {
      openrouter: { configured: flags.openrouter },
      soniox: { configured: flags.soniox },
      elevenlabs: { configured: flags.elevenlabs },
    },
    review_endpoints: {
      dashboard: "http://127.0.0.1:8766",
      targeted: "http://127.0.0.1:8767",
      representative: "http://127.0.0.1:8768",
    },
    route: {
      require_measured: true,
      core_models: ["Gemini 3.7 audio", "Gemini 3.5 audio", "Soniox", "Scribe v2"],
      selector_models: ["Gemini 3.1 Pro", "Chirp 3"],
      role_identity: ["PBX channel", "operator voiceprint", "context consensus"],
    },
  };
}

async function sendFile(response, filePath) {
  try {
    const info = await stat(filePath);
    if (!info.isFile()) throw new Error("not a file");
    const body = await readFile(filePath);
    send(response, 200, body, MIME[path.extname(filePath).toLowerCase()] || "application/octet-stream");
  } catch {
    const body = Buffer.from(JSON.stringify({ error: "not_found" }));
    send(response, 404, body, MIME[".json"]);
  }
}

const server = createServer(async (request, response) => {
  const url = new URL(request.url || "/", `http://${request.headers.host || `${host}:${port}`}`);
  const pathname = decodeURIComponent(url.pathname);

  if (request.method !== "GET" && request.method !== "HEAD") {
    const body = Buffer.from(JSON.stringify({ error: "method_not_allowed" }));
    send(response, 405, body, MIME[".json"], { Allow: "GET, HEAD" });
    return;
  }

  if (pathname === "/health") {
    send(response, 200, Buffer.from(JSON.stringify({ status: "ok" })), MIME[".json"]);
    return;
  }

  if (pathname === "/api/runtime") {
    send(response, 200, Buffer.from(JSON.stringify(await runtimePayload())), MIME[".json"]);
    return;
  }

  if (pathname.startsWith("/data/")) {
    const filePath = safePath(dataRoot, pathname.slice("/data/".length));
    if (!filePath) {
      send(response, 403, Buffer.from(JSON.stringify({ error: "forbidden" })), MIME[".json"]);
      return;
    }
    await sendFile(response, filePath);
    return;
  }

  if (pathname.startsWith("/assets/")) {
    const filePath = safePath(dashboardRoot, pathname.slice("/assets/".length));
    if (!filePath) {
      send(response, 403, Buffer.from(JSON.stringify({ error: "forbidden" })), MIME[".json"]);
      return;
    }
    await sendFile(response, filePath);
    return;
  }

  if (pathname === "/favicon.svg" || pathname === "/og-azcall.png") {
    await sendFile(response, path.join(publicRoot, pathname.slice(1)));
    return;
  }

  await sendFile(response, path.join(dashboardRoot, "index.html"));
});

server.listen(port, host, () => {
  process.stdout.write(`AzCall live dashboard: http://${host}:${port}/\n`);
});

function shutdown() {
  server.close(() => process.exit(0));
}

process.on("SIGINT", shutdown);
process.on("SIGTERM", shutdown);
