$ErrorActionPreference = 'Continue'
cd C:\Users\user\Desktop\Projects\Avaz
$env:PATH = "C:\Users\user\Desktop\Projects\Avaz\tts-venv\Lib\site-packages\torch\lib;" + $env:PATH
$env:PYTHONIOENCODING = 'utf-8'; $env:HF_HUB_OFFLINE = '1'
$py = '.\tts-venv\Scripts\python.exe'
# released by watch_runs.sh once runs/az-t3-v6/best is on this PC: naturalness (2 seeds) + question intonation (5 seeds)
foreach ($sd in 0,1) { if (-not (Test-Path "eval\nat_results_avaz6_avaz5_s$sd.json")) { & $py eval_nat.py avaz6=models\ckpt-avaz6 avaz5=models\avaz-5-s1250 --seed $sd } }
& $py eval_nat.py --ab avaz5 avaz6 --seed 0
if (-not (Test-Path eval\nat_results_avaz6-f_avaz5-f_s0.json)) { & $py eval_nat.py avaz6=models\ckpt-avaz6 avaz5=models\avaz-5-s1250 --seed 0 --female }
foreach ($sd in 0,1,2,3,4) { if (-not (Test-Path "eval\q_results_avaz6_avaz5_s$sd.json")) { & $py eval_q.py avaz6=models\ckpt-avaz6 avaz5=models\avaz-5-s1250 --n 20 --seed $sd } }
if ((Test-Path eval\q_results_avaz6_avaz5_s4.json) -and (Test-Path eval\nat_results_avaz6_avaz5_s1.json)) { 'JOB-DONE' }
