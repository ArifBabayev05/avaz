$ErrorActionPreference = 'Continue'
cd C:\Users\user\Desktop\Projects\Avaz
$env:PATH = 'C:\Users\user\Desktop\Projects\Avaz\tts-venv\Lib\site-packages\torch\lib;' + $env:PATH
$env:PYTHONIOENCODING = 'utf-8'; $env:HF_HUB_OFFLINE = '1'
$py = '.\tts-venv\Scripts\python.exe'
# owner-taste DPO vs avaz-5: naturalness (2 seeds) + blind A/B page for the owner, questions (3 seeds)
foreach ($sd in 0,1) { if (-not (Test-Path "eval\nat_results_avaz5dpo_avaz5_s$sd.json")) { & $py eval_nat.py avaz5dpo=models\ckpt-avaz5dpo avaz5=models\avaz-5-s1250 --seed $sd } }
& $py eval_nat.py --ab avaz5 avaz5dpo --seed 0
foreach ($sd in 0,1,2) { if (-not (Test-Path "eval\q_results_avaz5dpo_avaz5_s$sd.json")) { & $py eval_q.py avaz5dpo=models\ckpt-avaz5dpo avaz5=models\avaz-5-s1250 --n 20 --seed $sd } }
if ((Test-Path eval\q_results_avaz5dpo_avaz5_s2.json) -and (Test-Path eval\nat_results_avaz5dpo_avaz5_s1.json)) { 'JOB-DONE' }
