$ErrorActionPreference = 'Continue'
cd C:\Users\user\Desktop\Projects\Avaz
$env:PATH = "C:\Users\user\Desktop\Projects\Avaz\tts-venv\Lib\site-packages\torch\lib;" + $env:PATH
$env:PYTHONIOENCODING = 'utf-8'; $env:HF_HUB_OFFLINE = '1'
$py = '.\tts-venv\Scripts\python.exe'
$n = [int](Get-Content logs\05j.attempts -ErrorAction SilentlyContinue) + 1; Set-Content logs\05j.attempts $n
if ($n -gt 2) { 'gave up after 2 attempts'; 'JOB-DONE'; exit }
# owner taste = more pauses, fewer slips: does a lower CFG weight (Chatterbox: slower, more deliberate pacing) give that
# without losing words? avaz-5 at cfg 0.3 / 0.4 vs the product 0.5 (the 0.5 wavs exist: rescored for f0_robust_st)
& $py eval_nat.py avaz5=models\avaz-5-s1250 --seed 0
& $py eval_nat.py avaz5=models\avaz-5-s1250 --seed 0 --cfg 0.4
& $py eval_nat.py avaz5=models\avaz-5-s1250 --seed 0 --cfg 0.3
'JOB-DONE'
