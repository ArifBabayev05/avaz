$ErrorActionPreference = 'Continue'
cd C:\Users\user\Desktop\Projects\Avaz
$env:PATH = "C:\Users\user\Desktop\Projects\Avaz\tts-venv\Lib\site-packages\torch\lib;" + $env:PATH
$env:PYTHONIOENCODING = 'utf-8'; $env:HF_HUB_OFFLINE = '1'
$n = [int](Get-Content logs\05i.attempts -ErrorAction SilentlyContinue) + 1; Set-Content logs\05i.attempts $n
if ($n -gt 2) { 'gave up after 2 attempts'; 'JOB-DONE'; exit }
# reranker scoring v1 vs v2 on the same best-of-4 candidates -> blind A/B page for the owner
& '.\tts-venv\Scripts\python.exe' ab_rerank.py
