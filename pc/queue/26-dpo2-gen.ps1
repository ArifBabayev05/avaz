$ErrorActionPreference = 'Continue'
cd C:\Users\user\Desktop\Projects\Avaz
$env:PATH = 'C:\Users\user\Desktop\Projects\Avaz\tts-venv\Lib\site-packages\torch\lib;' + $env:PATH
$env:PYTHONIOENCODING = 'utf-8'; $env:HF_HUB_OFFLINE = '1'
$py = '.\tts-venv\Scripts\python.exe'; $c = 'project\platform\training\tts\chatterbox'
$n = [int](Get-Content logs\26.attempts -ErrorAction SilentlyContinue) + 1; Set-Content logs\26.attempts $n
if ($n -gt 3) { 'gave up after 3 attempts'; 'JOB-DONE'; exit }
# Owner-taste DPO round 2, on-policy: candidates from the round-1 model if it kept WER and added pauses (pick_dpo_base.py),
# else from avaz-5 again; all 400 sentences, fast bf16 sampling (fast_t3.py). Resumable (same --out).
& $py pick_dpo_base.py
$base = (Get-Content train\dpo2_base.txt -Raw).Trim()
& $py "$c\gen_candidates.py" --fast --ckpt $base --out train\dpo2-cands --model-dir models\base-model --sentences train\dpo_sentences_400.txt --n 6 --ref arif=models\refs\arif.wav --exaggeration 0.5 --cfg-weight 0.5 --repetition-guard relaxed --stt-model models\stt-azcall-soup-v1v2 --stt-device cpu --stt-compute int8 --score-workers 2 --no-mos --device cuda --target-syl 7.3 --f0-cap 22 --w-pause 2.0 --pause-floor 0.17
if ($LASTEXITCODE -eq 0 -and (Test-Path train\dpo2-cands\pairs.jsonl)) { 'JOB-DONE' }
