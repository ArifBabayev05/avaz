$ErrorActionPreference = 'Continue'
cd C:\Users\user\Desktop\Projects\Avaz
$env:PYTHONIOENCODING = 'utf-8'
$tpy = '.\tts-venv\Scripts\python.exe'
# Gemma 4 E4B + our QLoRA (trained on Colab A100: eval loss 0.606, token accuracy 83.5 %), LoRA applied by llama-server
# on the base Q4 GGUF; then the blind Claude-judged comparison with the base models (llm/eval/*.json).
& $tpy llm\eval_llm.py run "gemma4e4b_ft=llm\gguf\gemma4-e4b.gguf+llm\runs\gemma4e4b-r1\lora-f16.gguf" --ngl 99
$names = @('gemma4e4b_ft') + (Get-ChildItem llm\eval\*.json | ? { $_.BaseName -notin @('judge','gemma4e4b_ft') } | % BaseName)
& $tpy llm\eval_llm.py judge @names
if (Test-Path llm\eval\gemma4e4b_ft.json) { 'JOB-DONE' }
