# Local fallback brain for the live agent: Gemma 4 E4B + our QLoRA (blind Claude-judged 8.14/10 vs 7.12 base), on the CPU
# (the 12 GB GPU is the TTS server's), ~2 s per reply. OpenAI-compatible at http://127.0.0.1:8191/v1; the WSL live agent
# reaches it through mirrored networking (AZCALL_LLM_BASE_URL) and uses it when Claude fails before the first word.
$root = $PSScriptRoot
& "$root\bin\llama\llama-server.exe" -m "$root\llm\gguf\gemma4-e4b.gguf" --lora "$root\llm\runs\gemma4e4b-r1\lora-f16.gguf" `
  --host 127.0.0.1 --port 8191 -ngl 0 -c 8192 --parallel 2 --jinja -t 12 --alias gemma4-avaz *> "$root\logs\llm-local.log"
