import { createServer } from "node:http";
import { readFile, stat } from "node:fs/promises";
import { extname, join, normalize } from "node:path";

try {
  process.loadEnvFile(new URL("../.env", import.meta.url));
} catch {
  // The dashboard can still serve public benchmark data without local secrets.
}

const { default: worker } = await import("../dist/server/index.js");

const host = process.env.HOST ?? "127.0.0.1";
const port = Number(process.env.PORT ?? 3000);
const clientRoot = join(process.cwd(), "dist", "client");
const mimeTypes = {
  ".css": "text/css; charset=utf-8",
  ".js": "text/javascript; charset=utf-8",
  ".json": "application/json; charset=utf-8",
  ".png": "image/png",
  ".svg": "image/svg+xml",
  ".wav": "audio/wav",
  ".mp3": "audio/mpeg",
  ".m4a": "audio/mp4",
  ".flac": "audio/flac",
  ".woff2": "font/woff2",
};

function clientPath(urlPath) {
  const relative = normalize(decodeURIComponent(urlPath)).replace(/^([/\\])+/, "");
  const candidate = join(clientRoot, relative);
  return candidate.startsWith(clientRoot) ? candidate : null;
}

async function serveAsset(request, response) {
  if (request.method !== "GET" && request.method !== "HEAD") return false;
  const path = clientPath(new URL(request.url, `http://${host}:${port}`).pathname);
  if (!path) return false;
  try {
    const info = await stat(path);
    if (!info.isFile()) return false;
    const range = request.headers.range?.match(/^bytes=(\d*)-(\d*)$/u);
    const fullBody = await readFile(path);
    let status = 200;
    let body = fullBody;
    let contentRange;
    if (range) {
      const requestedStart = range[1] ? Number(range[1]) : 0;
      const requestedEnd = range[2] ? Number(range[2]) : info.size - 1;
      const start = Math.max(0, Math.min(requestedStart, info.size - 1));
      const end = Math.max(start, Math.min(requestedEnd, info.size - 1));
      status = 206;
      body = fullBody.subarray(start, end + 1);
      contentRange = `bytes ${start}-${end}/${info.size}`;
    }
    response.writeHead(status, {
      "Content-Type": mimeTypes[extname(path)] ?? "application/octet-stream",
      "Content-Length": body.length,
      "Cache-Control": "no-store",
      "Accept-Ranges": "bytes",
      ...(contentRange ? { "Content-Range": contentRange } : {}),
    });
    response.end(request.method === "HEAD" ? undefined : body);
    return true;
  } catch {
    return false;
  }
}

const server = createServer(async (request, response) => {
  try {
    if (await serveAsset(request, response)) return;
    const chunks = [];
    for await (const chunk of request) chunks.push(chunk);
    const body = chunks.length ? Buffer.concat(chunks) : undefined;
    const webRequest = new Request(
      `http://${request.headers.host ?? `${host}:${port}`}${request.url ?? "/"}`,
      {
        method: request.method,
        headers: request.headers,
        body,
        duplex: body ? "half" : undefined,
      },
    );
    const webResponse = await worker.fetch(webRequest, {}, {
      passThroughOnException() {},
      waitUntil() {},
    });
    const responseBody = Buffer.from(await webResponse.arrayBuffer());
    response.writeHead(webResponse.status, Object.fromEntries(webResponse.headers));
    response.end(responseBody);
  } catch (error) {
    const message = Buffer.from("Dashboard server error\n");
    response.writeHead(500, {
      "Content-Type": "text/plain; charset=utf-8",
      "Content-Length": message.length,
    });
    response.end(message);
    console.error(error);
  }
});

server.listen(port, host, () => {
  console.log(`AzCall dashboard: http://${host}:${port}/`);
});
