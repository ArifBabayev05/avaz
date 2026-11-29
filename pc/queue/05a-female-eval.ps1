$ErrorActionPreference = 'Continue'
cd C:\Users\user\Desktop\Projects\Avaz
$env:PATH = "C:\Users\user\Desktop\Projects\Avaz\tts-venv\Lib\site-packages\torch\lib;" + $env:PATH
$env:PYTHONIOENCODING = 'utf-8'; $env:HF_HUB_OFFLINE = '1'
$py = '.\tts-venv\Scripts\python.exe'
# which checkpoint voices a non-owner reference (female2, the Studio female voice) best: picks the landing/showcase/Studio female model
& $py eval_nat.py avaz5=models\avaz-5-s1250 bos1=models\ckpt-az-t3-bos1 avaz6=models\ckpt-avaz6 --seed 0 --female
if (Test-Path eval\nat_results_avaz5-f_bos1-f_avaz6-f_s0.json) { 'JOB-DONE' }
