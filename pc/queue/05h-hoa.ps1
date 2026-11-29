$ErrorActionPreference = 'Continue'
cd C:\Users\user\Desktop\Projects\Avaz
$env:PATH = "C:\Users\user\Desktop\Projects\Avaz\tts-venv\Lib\site-packages\torch\lib;" + $env:PATH
$env:PYTHONIOENCODING = 'utf-8'; $env:HF_HUB_OFFLINE = '1'
$n = [int](Get-Content logs\05h.attempts -ErrorAction SilentlyContinue) + 1; Set-Content logs\05h.attempts $n
if ($n -gt 2) { 'gave up after 2 attempts'; 'JOB-DONE'; exit }
# landing "İnsan, yoxsa Avaz?": AI clips re-voiced by Avaz-7 in each human clip's voice, then the MP3 set is rebuilt
& '.\tts-venv\Scripts\python.exe' gen_hoa.py --ckpt models\ckpt-avaz7v3 --best-of 8
& '.\tts-venv\Scripts\python.exe' -X utf8 finalize_landing.py
