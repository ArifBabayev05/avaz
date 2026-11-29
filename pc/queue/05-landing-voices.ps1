$ErrorActionPreference = 'Continue'
cd C:\Users\user\Desktop\Projects\Avaz
$env:PATH = "C:\Users\user\Desktop\Projects\Avaz\tts-venv\Lib\site-packages\torch\lib;" + $env:PATH
$env:PYTHONIOENCODING = 'utf-8'; $env:HF_HUB_OFFLINE = '1'
$py = '.\tts-venv\Scripts\python.exe'; $c = 'project\platform\training\tts\chatterbox'
& $py gen_landing.py voices --ckpt models\ckpt-az-t3-bos1 --refs restore-base\AzCall\work\tts-data\chatterbox-v1\refs\spk185.wav restore-base\AzCall\work\tts-data\chatterbox-v1\refs\spk401.wav restore-base\AzCall\work\tts-data\chatterbox-v1\refs\spk014.wav restore-base\AzCall\work\tts-data\chatterbox-v1\refs\spk273.wav restore-base\AzCall\work\tts-data\chatterbox-v1\refs\spk289.wav restore-base\AzCall\work\tts-data\chatterbox-v1\refs\spk136.wav
if (Test-Path eval\landing_voices\summary.json) { 'JOB-DONE' }


