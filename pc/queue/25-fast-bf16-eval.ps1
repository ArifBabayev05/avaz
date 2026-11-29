$ErrorActionPreference = 'Continue'
cd C:\Users\user\Desktop\Projects\Avaz
$env:PATH = "C:\Users\user\Desktop\Projects\Avaz\tts-venv\Lib\site-packages\torch\lib;" + $env:PATH
$env:PYTHONIOENCODING = 'utf-8'; $env:HF_HUB_OFFLINE = '1'
$py = '.\tts-venv\Scripts\python.exe'
$n = [int](Get-Content logs\25.attempts -ErrorAction SilentlyContinue) + 1; Set-Content logs\25.attempts $n
if ($n -gt 2) { 'gave up after 2 attempts'; 'JOB-DONE'; exit }
# bf16 + CUDA-graph T3 (fast_t3.py, ~2.5x faster decoding) against the stock product voice on the 40 operator lines
& $py eval_nat.py avaz5=models\avaz-5-s1250 --seed 0 --fast
& $py eval_nat.py avaz5=models\avaz-5-s1250 --seed 1 --fast
'JOB-DONE'
