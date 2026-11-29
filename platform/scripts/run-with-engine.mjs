import { spawn } from "node:child_process";
import process from "node:process";

const mode = process.argv[2];
const supportedModes = new Set(["dev", "start", "engine"]);

if (!supportedModes.has(mode)) {
  console.error("Usage: node scripts/run-with-engine.mjs <dev|start|engine>");
  process.exit(2);
}

function run(command, args, options = {}) {
  return new Promise((resolve) => {
    const child = spawn(command, args, {
      cwd: process.cwd(),
      env: process.env,
      stdio: options.stdio ?? "inherit",
    });
    child.once("error", () => resolve({ code: 127 }));
    child.once("exit", (code, signal) => resolve({ code: code ?? 1, signal }));
  });
}

async function dockerIsReady() {
  const result = await run("docker", ["info"], { stdio: "ignore" });
  return result.code === 0;
}

async function waitForDocker() {
  if (await dockerIsReady()) return;

  if (process.platform === "darwin") {
    console.log("AzCall: Docker Desktop başladılır…");
    const opened = await run("open", ["-a", "Docker"], { stdio: "ignore" });
    if (opened.code !== 0) {
      throw new Error("Docker Desktop avtomatik başladıla bilmədi.");
    }
  } else {
    throw new Error("Docker işlək deyil. Docker-i başladıb yenidən yoxlayın.");
  }

  const deadline = Date.now() + 120_000;
  while (Date.now() < deadline) {
    await new Promise((resolve) => setTimeout(resolve, 1_500));
    if (await dockerIsReady()) return;
  }
  throw new Error("Docker Desktop 120 saniyə ərzində hazır olmadı.");
}

async function waitForEngine() {
  const deadline = Date.now() + 90_000;
  while (Date.now() < deadline) {
    try {
      const response = await fetch("http://127.0.0.1:8080/health", {
        signal: AbortSignal.timeout(2_000),
      });
      if (response.ok) return;
    } catch {
      // The API may still be waiting for first-run model provisioning.
    }
    await new Promise((resolve) => setTimeout(resolve, 1_000));
  }
  throw new Error("AzCall analiz servisi hazır olmadı. Docker loglarını yoxlayın.");
}

async function ensureEngine() {
  await waitForDocker();
  console.log("AzCall: analiz mühərriki yoxlanılır…");
  const compose = await run("docker", ["compose", "up", "--build", "-d"]);
  if (compose.code !== 0) {
    throw new Error("AzCall Docker servisləri başladıla bilmədi.");
  }
  await waitForEngine();
  console.log("AzCall: analiz mühərriki hazırdır.");
}

try {
  await ensureEngine();
} catch (error) {
  console.error(`AzCall: ${error instanceof Error ? error.message : String(error)}`);
  process.exit(1);
}

if (mode === "engine") process.exit(0);

if (mode === "start") {
  console.log("AzCall: dashboard build yenilənir…");
  const build = await run("vinext", ["build"]);
  if (build.code !== 0) {
    console.error("AzCall: dashboard build tamamlana bilmədi.");
    process.exit(build.code || 1);
  }
}

const command = mode === "dev" ? "vinext" : "node";
const args = mode === "dev"
  ? ["dev"]
  : ["scripts/serve-built-dashboard.mjs"];
const frontend = spawn(command, args, {
  cwd: process.cwd(),
  env: process.env,
  stdio: "inherit",
});

function forward(signal) {
  if (!frontend.killed) frontend.kill(signal);
}

process.once("SIGINT", () => forward("SIGINT"));
process.once("SIGTERM", () => forward("SIGTERM"));
frontend.once("error", (error) => {
  console.error(`AzCall frontend başladıla bilmədi: ${error.message}`);
  process.exit(1);
});
frontend.once("exit", (code, signal) => {
  if (signal) process.kill(process.pid, signal);
  else process.exit(code ?? 1);
});
