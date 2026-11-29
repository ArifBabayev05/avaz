$ErrorActionPreference = 'Continue'
cd C:\Users\user\Desktop\Projects\Avaz
$env:PATH = "C:\Users\user\Desktop\Projects\Avaz\tts-venv\Lib\site-packages\torch\lib;" + $env:PATH
$env:PYTHONIOENCODING = 'utf-8'; $env:HF_HUB_OFFLINE = '1'
$py = '.\tts-venv\Scripts\python.exe'
$n = [int](Get-Content logs\22c.attempts -ErrorAction SilentlyContinue) + 1; Set-Content logs\22c.attempts $n
if ($n -gt 2) { 'gave up after 2 attempts'; 'JOB-DONE'; exit }
# cfg 0.4 won on both stock seeds (bad lines 9/10 -> 6/6, more pauses); the product decodes with fast bf16 T3, so check it
# there before it becomes the product setting (compare with nat_results_avaz5-fb_s0/s1)
foreach ($sd in 0,1) { if (-not (Test-Path "eval\nat_results_avaz5-c04-fb_s$sd.json")) { & $py eval_nat.py avaz5=models\avaz-5-s1250 --seed $sd --cfg 0.4 --fast } }
if ((Test-Path eval\nat_results_avaz5-c04-fb_s0.json) -and (Test-Path eval\nat_results_avaz5-c04-fb_s1.json)) { 'JOB-DONE' }
