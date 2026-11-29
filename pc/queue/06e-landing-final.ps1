$ErrorActionPreference = 'Continue'
cd C:\Users\user\Desktop\Projects\Avaz
$env:PATH = "C:\Users\user\Desktop\Projects\Avaz\tts-venv\Lib\site-packages\torch\lib;" + $env:PATH
$env:PYTHONIOENCODING = 'utf-8'; $env:HF_HUB_OFFLINE = '1'
$py = '.\tts-venv\Scripts\python.exe'
# Final landing set: male = product voice as the hybrid owner voice (T3 arif.wav, S3Gen arif-clean.wav), female = female2
# with the checkpoint that clones other voices best (eval_nat --female), then the three live-call dialogues the same way.
$male = 'models\avaz-5-s1250'
$fc = (& $py -X utf8 pick_female_ckpt.py).Trim(); "female ckpt: $fc"
if (-not (Test-Path logs\06e-male.done)) { & $py gen_landing.py samples --ckpt $male --female-ref models\refs\female\female2.wav --best-of 6 --only-voice male; if ($LASTEXITCODE -eq 0) { New-Item logs\06e-male.done | Out-Null } }
if (-not (Test-Path logs\06e-female.done)) { & $py gen_landing.py samples --ckpt $fc --female-ref models\refs\female\female2.wav --best-of 6 --only-voice female; if ($LASTEXITCODE -eq 0) { New-Item logs\06e-female.done | Out-Null } }
& $py gen_showcase.py --ckpt $male --customer-ckpt $fc --customer-ref models\refs\female\female2.wav --best-of 6
& $py finalize_landing.py
if ((Test-Path logs\06e-male.done) -and (Test-Path logs\06e-female.done)) { 'JOB-DONE' }
