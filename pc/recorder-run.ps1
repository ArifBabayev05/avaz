# Owner voice-recording page (http://127.0.0.1:8767/) for avaz-resume.ps1. Started through PowerShell's call operator:
# the uv venv launcher, started directly by Start-Process from the logon script, failed with "No Python at '"C:\...'".
$root = $PSScriptRoot
$rec = "$root\project\platform\tools\voice-recorder"
& "$root\tts-venv\Scripts\python.exe" "$rec\question_recorder.py" --data "$root\recordings\owner-voice-v2" --prompts "$rec\owner_voice_prompts_v2.json" --port 8767 > "$root\logs\recorder.log" 2> "$root\logs\recorder.err"
