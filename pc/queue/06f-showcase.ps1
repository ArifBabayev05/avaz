$ErrorActionPreference = 'Continue'
cd C:\Users\user\Desktop\Projects\Avaz
$env:PATH = "C:\Users\user\Desktop\Projects\Avaz\tts-venv\Lib\site-packages\torch\lib;" + $env:PATH
$env:PYTHONIOENCODING = 'utf-8'; $env:HF_HUB_OFFLINE = '1'
$py = '.\tts-venv\Scripts\python.exe'; $c = 'project\platform\training\tts\chatterbox'
$cc = (& $py -X utf8 pick_female_ckpt.py).Trim(); "customer ckpt: $cc"
& $py gen_showcase.py --ckpt models\avaz-5-s1250 --customer-ckpt $cc --customer-ref models\refs\female\spk273.wav --best-of 6
