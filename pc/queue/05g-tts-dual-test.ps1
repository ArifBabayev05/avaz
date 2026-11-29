$ErrorActionPreference = 'Continue'
cd C:\Users\user\Desktop\Projects\Avaz
$env:PATH = "C:\Users\user\Desktop\Projects\Avaz\tts-venv\Lib\site-packages\torch\lib;" + $env:PATH
$env:PYTHONIOENCODING = 'utf-8'; $env:HF_HUB_OFFLINE = '1'
# at most 2 attempts: a failing test must not keep the public demo stopped (the queue retries until JOB-DONE)
$n = [int](Get-Content logs\05g.attempts -ErrorAction SilentlyContinue) + 1; Set-Content logs\05g.attempts $n
if ($n -gt 2) { 'gave up after 2 attempts (see logs\05g-tts-dual-test.log / eval\tts_dual\server.log)'; 'JOB-DONE'; exit }
# tts-server second T3 (female voices from Avaz-7) smoke test on port 8010, before it goes to the WSL Studio
& '.\tts-venv\Scripts\python.exe' tts_dual_test.py models\ckpt-avaz7v3
