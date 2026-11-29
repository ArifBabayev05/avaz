$ErrorActionPreference = 'Continue'
cd C:\Users\user\Desktop\Projects\Avaz
$env:PATH = "C:\Users\user\Desktop\Projects\Avaz\tts-venv\Lib\site-packages\torch\lib;" + $env:PATH
$env:PYTHONIOENCODING = 'utf-8'; $env:HF_HUB_OFFLINE = '1'
$py = '.\tts-venv\Scripts\python.exe'
$n = [int](Get-Content logs\23.attempts -ErrorAction SilentlyContinue) + 1; Set-Content logs\23.attempts $n
if ($n -gt 2) { 'gave up after 2 attempts'; 'JOB-DONE'; exit }
# cfg 0.4 looked better on seed 0 (bad lines 9 -> 6, WER same): a second seed before it becomes the product setting
& $py eval_nat.py avaz5=models\avaz-5-s1250 --seed 1
& $py eval_nat.py avaz5=models\avaz-5-s1250 --seed 1 --cfg 0.4
'JOB-DONE'
