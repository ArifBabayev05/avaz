$ErrorActionPreference = 'Continue'
cd C:\Users\user\Desktop\Projects\Avaz
$env:PATH = "C:\Users\user\Desktop\Projects\Avaz\tts-venv\Lib\site-packages\torch\lib;" + $env:PATH
$env:PYTHONIOENCODING = 'utf-8'; $env:HF_HUB_OFFLINE = '1'
$py = '.\tts-venv\Scripts\python.exe'; $c = 'project\platform\training\tts\chatterbox'
$ms = @()
foreach ($m in 'qwen3.5-4b','gemma4-e4b','qwen3.5-9b','gemma4-12b-qat') { if (Test-Path "llm\gguf\$m.gguf") { $ms += "$($m -replace '[.-]','_')=llm\gguf\$m.gguf" } }
& $py llm\eval_llm.py run @ms --ngl 99
$names = $ms | % { ($_ -split '=')[0] }
& $py llm\eval_llm.py judge @names
if (Test-Path llm\eval\judge.json) { 'JOB-DONE' }
