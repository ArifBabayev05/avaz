import assert from "node:assert/strict";
import { spawn } from "node:child_process";
import net from "node:net";
import test from "node:test";

async function freePort() {
  return new Promise((resolve, reject) => {
    const server = net.createServer();
    server.once("error", reject);
    server.listen(0, "127.0.0.1", () => {
      const address = server.address();
      server.close(() => resolve(address.port));
    });
  });
}

async function waitForServer(url) {
  let lastError;
  for (let attempt = 0; attempt < 40; attempt += 1) {
    try {
      const response = await fetch(url);
      if (response.ok) return response;
    } catch (error) {
      lastError = error;
    }
    await new Promise((resolve) => setTimeout(resolve, 75));
  }
  throw lastError || new Error("Dashboard server did not start");
}

test("live dashboard serves real assets and privacy-safe runtime state", async (context) => {
  const port = await freePort();
  const child = spawn(process.execPath, ["scripts/serve-live-dashboard.mjs"], {
    cwd: process.cwd(),
    env: { ...process.env, HOST: "127.0.0.1", PORT: String(port) },
    stdio: ["ignore", "pipe", "pipe"],
  });
  context.after(() => child.kill());

  const base = `http://127.0.0.1:${port}`;
  await waitForServer(`${base}/health`);

  const [home, css, js, icons, runtime, calibration] = await Promise.all([
    fetch(`${base}/`).then((response) => response.text()),
    fetch(`${base}/assets/styles.css`).then((response) => response.text()),
    fetch(`${base}/assets/app.js`).then((response) => response.text()),
    fetch(`${base}/assets/lucide.min.js`).then((response) => response.text()),
    fetch(`${base}/api/runtime`).then((response) => response.json()),
    fetch(`${base}/data/private-calibration.json`).then((response) => response.json()),
  ]);

  assert.match(home, /AzCall · Transcript Intelligence/u);
  assert.match(home, /Transcript intelligence/u);
  assert.doesNotMatch(home, /Log in|Sign in/u);
  assert.match(css, /\.review-workspace/u);
  assert.match(js, /Production \/ gold-calibrated ensemble v3/u);
  assert.match(icons, /createIcons/u);
  assert.equal(runtime.route.require_measured, true);
  assert.equal(typeof runtime.providers.openrouter.configured, "boolean");
  assert.equal(JSON.stringify(runtime).includes("API_KEY"), false);
  assert.equal(calibration.metrics.micro_word_accuracy, 0.696139477);
});

test("static file routing rejects traversal", async (context) => {
  const port = await freePort();
  const child = spawn(process.execPath, ["scripts/serve-live-dashboard.mjs"], {
    cwd: process.cwd(),
    env: { ...process.env, HOST: "127.0.0.1", PORT: String(port) },
    stdio: ["ignore", "pipe", "pipe"],
  });
  context.after(() => child.kill());

  const base = `http://127.0.0.1:${port}`;
  await waitForServer(`${base}/health`);
  const response = await fetch(`${base}/data/%2e%2e%2fpackage.json`);
  const body = await response.text();
  assert.notEqual(response.status, 200);
  assert.equal(body.includes("azcall-intelligence-pilot"), false);
});
