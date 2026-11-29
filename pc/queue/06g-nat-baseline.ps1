$ErrorActionPreference = 'Continue'
cd C:\Users\user\Desktop\Projects\Avaz
$env:PATH = "C:\Users\user\Desktop\Projects\Avaz\tts-venv\Lib\site-packages\torch\lib;" + $env:PATH
$env:PYTHONIOENCODING = 'utf-8'; $env:HF_HUB_OFFLINE = '1'
$py = '.\tts-venv\Scripts\python.exe'; $c = 'project\platform\training\tts\chatterbox'
& $py eval_nat.py avaz5=models\avaz-5-s1250 a45=models\avaz-4-dpo-pm-s100 --seed 0
& $py eval_nat.py avaz5=models\avaz-5-s1250 bos1=models\ckpt-az-t3-bos1 --seed 0 --female
if (Test-Path eval\nat_results_avaz5_a45_s0.json) { & $py eval_nat.py --ab avaz5 a45 --seed 0; 'JOB-DONE' }
