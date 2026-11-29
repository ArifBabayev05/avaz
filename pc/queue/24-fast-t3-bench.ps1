$ErrorActionPreference = 'Continue'
cd C:\Users\user\Desktop\Projects\Avaz
$n = [int](Get-Content logs\24.attempts -ErrorAction SilentlyContinue) + 1; Set-Content logs\24.attempts $n
if ($n -gt 2) { 'gave up after 2 attempts'; 'JOB-DONE'; exit }
# stock vs CUDA-graph T3 decoding (fast_t3.py) on the product model: logits, speed, STT read-back
wsl.exe -d Ubuntu-24.04 -e bash -lc "cd /mnt/c/Users/user/Desktop/Projects/Avaz && ~/azcall/venv/bin/python bench_fast_t3.py --seeds 2 2>&1 | grep -vE 'Sampling|it/s|Warning|warn'"
'JOB-DONE'
