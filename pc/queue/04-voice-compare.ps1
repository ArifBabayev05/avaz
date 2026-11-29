$ErrorActionPreference = 'Continue'
cd C:\Users\user\Desktop\Projects\Avaz
$env:PATH = "C:\Users\user\Desktop\Projects\Avaz\tts-venv\Lib\site-packages\torch\lib;" + $env:PATH
$env:PYTHONIOENCODING = 'utf-8'; $env:HF_HUB_OFFLINE = '1'
$py = '.\tts-venv\Scripts\python.exe'; $c = 'project\platform\training\tts\chatterbox'
foreach ($sd in 0,1,2) { & $py eval_q.py avaz5=models\avaz-5-s1250 bos1=models\ckpt-az-t3-bos1 a45=models\avaz-4-dpo-pm-s100 --n 20 --seed $sd }
if (Test-Path eval\q_results_avaz5_bos1_a45_s2.json) { 'JOB-DONE' }
