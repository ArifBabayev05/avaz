$ErrorActionPreference = 'Continue'
cd C:\Users\user\Desktop\Projects\Avaz
$env:PYTHONIOENCODING = 'utf-8'
$lpy = '.\llm-venv\Scripts\python.exe'
# at most 2 attempts: a failing smoke test must not keep the public demo stopped (the queue retries until JOB-DONE)
$n = [int](Get-Content logs\08c.attempts -ErrorAction SilentlyContinue) + 1; Set-Content logs\08c.attempts $n
if ($n -gt 2) { 'gave up after 2 attempts (see logs\08c-llm-smoke.err)'; 'JOB-DONE'; exit }
# 5-step QLoRA on Gemma 4 E4B before tonight's full run (09-llm-train.night): loads, trains, saves the adapter on 12 GB?
& $lpy llm\train_llm.py train --base llm\hf\gemma-4-E4B-it --out runs\gemma-smoke --max-steps 3 --bs 2 --accum 1 --max-len 1024
if ((Test-Path llm\runs\gemma-smoke\adapter\adapter_config.json)) { Remove-Item -Recurse -Force llm\runs\gemma-smoke; 'JOB-DONE' }
