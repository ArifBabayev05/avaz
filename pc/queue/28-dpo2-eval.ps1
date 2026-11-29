$ErrorActionPreference = 'Continue'
cd C:\Users\user\Desktop\Projects\Avaz
$env:PATH = 'C:\Users\user\Desktop\Projects\Avaz\tts-venv\Lib\site-packages\torch\lib;' + $env:PATH
$env:PYTHONIOENCODING = 'utf-8'; $env:HF_HUB_OFFLINE = '1'
$py = '.\tts-venv\Scripts\python.exe'; $c = 'project\platform\training\tts\chatterbox'
$n = [int](Get-Content logs\28.attempts -ErrorAction SilentlyContinue) + 1; Set-Content logs\28.attempts $n
if ($n -gt 2) { 'gave up after 2 attempts'; 'JOB-DONE'; exit }
# round 2 vs avaz-5 (and round 1 when it exists): naturalness on 2 seeds + blind A/B page for the owner
$m = 'avaz5dpo2=models\ckpt-avaz5dpo2', 'avaz5=models\avaz-5-s1250'
if (Test-Path models\ckpt-avaz5dpo\t3_mtl23ls_v2.safetensors) { $m += 'avaz5dpo=models\ckpt-avaz5dpo' }
foreach ($sd in 0,1) { & $py eval_nat.py @m --seed $sd }
& $py eval_nat.py --ab avaz5 avaz5dpo2 --seed 0
'JOB-DONE'
