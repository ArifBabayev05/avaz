$ErrorActionPreference = 'Continue'
cd C:\Users\user\Desktop\Projects\Avaz
$env:PATH = "C:\Users\user\Desktop\Projects\Avaz\tts-venv\Lib\site-packages\torch\lib;" + $env:PATH
$env:PYTHONIOENCODING = 'utf-8'; $env:HF_HUB_OFFLINE = '1'
$py = '.\tts-venv\Scripts\python.exe'; $c = 'project\platform\training\tts\chatterbox'
$v = 'project\landing\public\samples\v2'
New-Item -ItemType Directory -Force "$v\spk273-avaz5" | Out-Null
if (-not (Test-Path "$v\spk273-avaz5\samples.v2.json")) { Get-ChildItem "$v\*-female.wav" | Copy-Item -Destination "$v\spk273-avaz5\" -Force; Copy-Item "project\landing\public\samples\samples.v2.json","project\landing\public\samples\curated.v2.json" "$v\spk273-avaz5\" -Force; Copy-Item logs\06a-landing-female.log "$v\spk273-avaz5\gen.log" -Force }
& $py gen_landing.py samples --ckpt models\ckpt-az-t3-bos1 --female-ref models\refs\female\spk273.wav --best-of 6 --only-voice female
New-Item -ItemType Directory -Force "$v\spk273-bos1" | Out-Null; Get-ChildItem "$v\*-female.wav" | Copy-Item -Destination "$v\spk273-bos1\" -Force; Copy-Item "project\landing\public\samples\samples.v2.json","project\landing\public\samples\curated.v2.json" "$v\spk273-bos1\" -Force
