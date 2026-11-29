cd C:\Users\user\Desktop\Projects\Avaz
$hf='https://huggingface.co'
$files = @(
 @('qwen3.5-4b.gguf', "$hf/unsloth/Qwen3.5-4B-GGUF/resolve/main/Qwen3.5-4B-Q4_K_M.gguf", 2740000000),
 @('gemma4-e4b.gguf', "$hf/unsloth/gemma-4-E4B-it-GGUF/resolve/main/gemma-4-E4B-it-Q4_K_M.gguf", 4980000000),
 @('qwen3.5-9b.gguf', "$hf/unsloth/Qwen3.5-9B-GGUF/resolve/main/Qwen3.5-9B-Q4_K_M.gguf", 5680000000),
 @('gemma4-12b-qat.gguf', "$hf/google/gemma-4-12B-it-qat-q4_0-gguf/resolve/main/gemma-4-12b-it-qat-q4_0.gguf", 6980000000))
foreach ($f in $files) {
  $p = "llm\gguf\$($f[0])"
  for ($i = 0; $i -lt 30; $i++) {
    curl.exe -sL -C - --retry 5 --speed-limit 50000 --speed-time 60 -o $p $f[1]
    if ((Test-Path $p) -and (Get-Item $p).Length -ge $f[2] * 0.99) { break }
    Start-Sleep 5
  }
  "$($f[0]) $((Get-Item $p).Length)" | Add-Content llm\gguf\progress.txt
}
