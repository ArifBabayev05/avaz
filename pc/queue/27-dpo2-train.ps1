$ErrorActionPreference = 'Continue'
cd C:\Users\user\Desktop\Projects\Avaz
$env:PATH = 'C:\Users\user\Desktop\Projects\Avaz\tts-venv\Lib\site-packages\torch\lib;' + $env:PATH
$env:PYTHONIOENCODING = 'utf-8'; $env:HF_HUB_OFFLINE = '1'
$py = '.\tts-venv\Scripts\python.exe'; $c = 'project\platform\training\tts\chatterbox'
$n = [int](Get-Content logs\27.attempts -ErrorAction SilentlyContinue) + 1; Set-Content logs\27.attempts $n
if ($n -gt 2) { 'gave up after 2 attempts'; 'JOB-DONE'; exit }
# NATURALNESS_ROADMAP guards as round 1 (beta 0.1, lr 1e-7, <= 150 steps, last 8 layers): ~2x the pairs, same budget
$base = (Get-Content train\dpo2_base.txt -Raw).Trim()
& $py "$c\dpo_t3.py" --pairs train\dpo2-cands\pairs.jsonl --init-t3 $base --model-dir models\base-model --out train\dpo-owner2 --device cuda --beta 0.1 --lr 1e-7 --max-steps 150 --batch-pairs 1 --grad-accum 4 --save-every 50 --keep-steps --train-last-layers 8 --grad-ckpt
if ($LASTEXITCODE -eq 0 -and (Test-Path train\dpo-owner2\best\t3_mtl23ls_v2.safetensors)) { New-Item -ItemType Directory -Force models\ckpt-avaz5dpo2 | Out-Null; Copy-Item train\dpo-owner2\best\* models\ckpt-avaz5dpo2\ -Force; 'JOB-DONE' }
