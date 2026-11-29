$ErrorActionPreference = 'Continue'
cd C:\Users\user\Desktop\Projects\Avaz
$n = [int](Get-Content logs\22a.attempts -ErrorAction SilentlyContinue) + 1; Set-Content logs\22a.attempts $n
if ($n -gt 2) { 'gave up after 2 attempts'; 'JOB-DONE'; exit }
# fast_t3 decode step v2 on the product model: fused q/k/v + gate/up matmuls, then torch.compile; logits vs HF and ms/step
wsl.exe -d Ubuntu-24.04 -e bash -lc "cd /mnt/c/Users/user/Desktop/Projects/Avaz && ~/azcall/venv/bin/python bench_fast_t3_v2.py 2>&1 | grep -vE 'Sampling|it/s|Warning|warn'"
if (Test-Path eval\fast_t3_v2.json) { 'JOB-DONE' }
