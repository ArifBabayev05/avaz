$ErrorActionPreference = 'Continue'
cd C:\Users\user\Desktop\Projects\Avaz
$env:PATH = "C:\Users\user\Desktop\Projects\Avaz\tts-venv\Lib\site-packages\torch\lib;" + $env:PATH
$env:PYTHONIOENCODING = 'utf-8'; $env:HF_HUB_OFFLINE = '1'
$py = '.\tts-venv\Scripts\python.exe'
# does the hybrid owner voice (clean S3Gen prompt) raise DNSMOS without losing words / identity? (plain avaz5: eval/nat_results_avaz5_a45_s0.json)
& $py eval_nat.py avaz5=models\avaz-5-s1250 --seed 0 --hybrid
if (Test-Path eval\nat_results_avaz5-h_s0.json) { & $py eval_nat.py --ab avaz5 avaz5-h --seed 0; 'JOB-DONE' }
