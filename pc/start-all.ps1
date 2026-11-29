param([string]$Voice = 'bos1', [string]$Brain = 'claude')   # bos1 = BOS-recipe fine-tune (local default since 2026-10-23; better question/statement intonation in 5/5 seeds) | v4 = original product checkpoint (revert: -Voice v4)
# Avaz local stack. Run: powershell -ExecutionPolicy Bypass -File start-all.ps1
# Ports: TTS 8000 | OpenRouter proxy 8181 | Live agent 8095 | Studio 8900 | Landing 5173 | Legacy dashboard 3000
$root = $PSScriptRoot
$py   = "$root\tts-venv\Scripts\python.exe"
$tools = "$root\project\platform\tools"
$env:PYTHONIOENCODING = "utf-8"
# ctranslate2 (faster-whisper) finds cublas/cudnn through PyTorch's bundled DLLs
$env:PATH = "$root\tts-venv\Lib\site-packages\torch\lib;" + $env:PATH

function Start-Bg($file, $argList, $name, $wd = $root) {
  Start-Process $file -ArgumentList $argList -WorkingDirectory $wd -WindowStyle Hidden `
    -RedirectStandardOutput "$root\$name.log" -RedirectStandardError "$root\$name.err"
}

# 1) TTS server (product voice az-t3-v4) on the GPU
$env:AZCALL_TTS_CKPT      = if ($Voice -eq "v4") { "$root\models\ckpt-az-t3-v4-best" } else { "$root\models\ckpt-az-t3-bos1" }
$env:AZCALL_TTS_REF       = "$root\models\refs\arif.wav"
$env:AZCALL_TTS_MODEL_DIR = "$root\models\base-model"
$env:AZCALL_TTS_DEVICE    = "cuda"
$env:HF_HUB_OFFLINE       = "1"
Start-Bg $py @("$tools\tts-server\server.py","--host","127.0.0.1","--port","8000") "tts-server"

# 2) OpenRouter proxy (key read from secrets\openrouter.key, spend guard inside)
Start-Bg $py @("$root\openrouter-proxy.py","8181") "proxy"

# 3) Live voice agent (STT on GPU, LLM via proxy, voice via TTS server)
$env:AZCALL_LIVE_TTS        = "chatterbox"
$env:AZCALL_LIVE_CB_REMOTE  = "http://127.0.0.1:8000"
$env:AZCALL_LIVE_STT        = "$root\models\stt-azcall-soup-v1v2"
$env:AZCALL_LIVE_STT_DEVICE = "cuda"
$env:AZCALL_LIVE_COMPUTE    = "float16"
# Open persona: talks about any topic (the Kontakt-only persona refused e.g. a doctor question)
$env:AZCALL_LIVE_PERSONA_FILE = "$tools\demo\persona.kontakt-open.az.txt"
# Brain: claude = Claude Opus 5.5 direct (best quality, secrets\anthropic.key) | local = our fine-tuned model on this GPU
# (llama.cpp, no provider) | openrouter = Claude Haiku 5.5 through the spend-capped proxy
switch ($Brain) {
  "local" {
    $gguf = Get-ChildItem "$root\llm\runs\*\model-Q4_K_M.gguf" -ErrorAction SilentlyContinue | Sort-Object LastWriteTime | Select-Object -Last 1
    Start-Bg "$root\bin\llama\llama-server.exe" @("-m", $gguf.FullName, "--port", "8191", "-ngl", "99", "-c", "4096", "--jinja") "llm-local"
    $env:AZCALL_LLM_BASE_URL = "http://127.0.0.1:8191/v1"; $env:AZCALL_LIVE_LLM = "local"
  }
  "openrouter" { $env:AZCALL_LLM_BASE_URL = "http://127.0.0.1:8181/v1"; $env:AZCALL_LIVE_LLM = "anthropic/claude-haiku-5.5" }
  default {
    $env:AZCALL_LIVE_LLM_PROVIDER = "anthropic"; $env:AZCALL_ANTHROPIC_KEY_FILE = "$root\secrets\anthropic.key"
    $env:AZCALL_LIVE_CLAUDE_MODEL = "claude-sonnet-5-5"; $env:AZCALL_LIVE_CLAUDE_EFFORT = "low"
    $env:AZCALL_LIVE_CLAUDE_THINKING_OFF = "1"   # ~1.2 s to the first word instead of ~4 s
  }
}
Start-Bg $py @("-m","uvicorn","server:app","--host","127.0.0.1","--port","8095") "live" "$tools\live-agent"

# 4) Studio (demo backend + UI). Login password: secrets\demo-password.txt
$env:AZCALL_DEMO_PASSWORD = (Get-Content "$root\secrets\demo-password.txt" -Raw).Trim()
$env:AZCALL_DEMO_ECAPA_DIR = "$root\models\ecapa-voxceleb"
$env:AZCALL_DEMO_STT       = "$root\models\stt-azcall-soup-v1v2"
# Operator/customer roles in call analysis: Claude reads the transcript (one cheap call per analysed call); the
# lexical + acoustic decision stays the fallback when the key or the network is missing.
$env:AZCALL_DEMO_CLAUDE_ROLES = "1"; $env:AZCALL_ANTHROPIC_KEY_FILE = "$root\secrets\anthropic.key"
$env:AZCALL_DEMO_TTS_URL  = "http://127.0.0.1:8000"
$env:AZCALL_DEMO_LIVE_URL = "http://127.0.0.1:8095"
Start-Bg $py @("$tools\demo\server.py","--port","8900") "demo"

# 5) Landing and legacy dashboard
Start-Bg "npm.cmd" @("run","dev","--","--host","127.0.0.1","--port","5173") "landing-dev" "$root\project\landing"
Start-Bg "npx.cmd" @("-y","pnpm@10","run","dev:vinext") "platform-dev" "$root\project\platform"

"Studio    http://127.0.0.1:8900   (password in secrets\demo-password.txt)"
"Landing   http://127.0.0.1:5173"
"Dashboard http://localhost:3000"
"TTS       http://127.0.0.1:8000/health"





