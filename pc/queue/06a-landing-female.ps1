$ErrorActionPreference = 'Continue'
cd C:\Users\user\Desktop\Projects\Avaz
$env:PATH = "C:\Users\user\Desktop\Projects\Avaz\tts-venv\Lib\site-packages\torch\lib;" + $env:PATH
$env:PYTHONIOENCODING = 'utf-8'; $env:HF_HUB_OFFLINE = '1'
$py = '.\tts-venv\Scripts\python.exe'; $c = 'project\platform\training\tts\chatterbox'
New-Item -ItemType Directory -Force project\landing\public\samples\v2\female2 | Out-Null
Get-ChildItem project\landing\public\samples\v2\*-female.wav | Copy-Item -Destination project\landing\public\samples\v2\female2\ -Force
Copy-Item project\landing\public\samples\samples.v2.json project\landing\public\samples\v2\female2\ -Force; Copy-Item project\landing\public\samples\curated.v2.json project\landing\public\samples\v2\female2\ -Force
& $py gen_landing.py samples --ckpt models\avaz-5-s1250 --female-ref models\refs\female\spk273.wav --best-of 6 --only-voice female
