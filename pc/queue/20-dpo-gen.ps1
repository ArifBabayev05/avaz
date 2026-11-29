$ErrorActionPreference = 'Continue'
cd C:\Users\user\Desktop\Projects\Avaz
$env:PATH = 'C:\Users\user\Desktop\Projects\Avaz\tts-venv\Lib\site-packages\torch\lib;' + $env:PATH
$env:PYTHONIOENCODING = 'utf-8'; $env:HF_HUB_OFFLINE = '1'
$py = '.\tts-venv\Scripts\python.exe'; $c = 'project\platform\training\tts\chatterbox'
# Owner-taste DPO on the product voice. Blind A/B 2026-10-26 (avaz-5 vs avaz-7, 28:12): the chosen take had MORE pauses
# (27/40) and fewer word errors (27/40); F0 range showed no preference once measured robustly (prosody_stats' range is
# mostly octave errors: ~17 st vs ~5.5 st with octave-jump filtering), so the F0 floor stays off. Rushed pause-less takes
# lose (--w-pause), WER and early stops weigh as before. Resumable (same --out).
$base = 'models\avaz-5-s1250'; Set-Content train\dpo_base.txt $base
& $py "$c\gen_candidates.py" --ckpt $base --out train\dpo-owner-cands --model-dir models\base-model --sentences train\dpo_sentences_400.txt --limit 200 --n 6 --ref arif=models\refs\arif.wav --exaggeration 0.5 --cfg-weight 0.5 --repetition-guard relaxed --stt-model models\stt-azcall-soup-v1v2 --stt-device cpu --stt-compute int8 --score-workers 1 --no-mos --device cuda --target-syl 7.3 --f0-cap 22 --w-pause 2.0 --pause-floor 0.17
if ($LASTEXITCODE -eq 0 -and (Test-Path train\dpo-owner-cands\pairs.jsonl)) { 'JOB-DONE' }
