$ErrorActionPreference = 'Continue'
cd C:\Users\user\Desktop\Projects\Avaz
$env:PATH = 'C:\Users\user\Desktop\Projects\Avaz\tts-venv\Lib\site-packages\torch\lib;' + $env:PATH
$env:PYTHONIOENCODING = 'utf-8'; $env:HF_HUB_OFFLINE = '1'
$py = '.\tts-venv\Scripts\python.exe'; $c = 'project\platform\training\tts\chatterbox'
# NATURALNESS_ROADMAP guards: beta 0.1, lr 1e-7, <= 150 steps (longer DPO flattened F0 before)
& $py "$c\dpo_t3.py" --pairs train\dpo-owner-cands\pairs.jsonl --init-t3 models\avaz-5-s1250 --model-dir models\base-model --out train\dpo-owner --device cuda --beta 0.1 --lr 1e-7 --max-steps 150 --batch-pairs 1 --grad-accum 4 --save-every 50 --keep-steps --train-last-layers 8 --grad-ckpt
if ($LASTEXITCODE -eq 0 -and (Test-Path train\dpo-owner\best\t3_mtl23ls_v2.safetensors)) { New-Item -ItemType Directory -Force models\ckpt-avaz5dpo | Out-Null; Copy-Item train\dpo-owner\best\* models\ckpt-avaz5dpo\ -Force; 'JOB-DONE' }
