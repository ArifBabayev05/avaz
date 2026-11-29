$ErrorActionPreference = 'Continue'
cd C:\Users\user\Desktop\Projects\Avaz
$n = [int](Get-Content logs\22b.attempts -ErrorAction SilentlyContinue) + 1; Set-Content logs\22b.attempts $n
if ($n -gt 2) { 'gave up after 2 attempts'; 'JOB-DONE'; exit }
# Live STT: the agent runs asr-soup-v124 with beam 1; the v1v2 soup is the better ASR on FLEURS (14.0% WER).
# Both models, beam 1 and 3, on CUDA float16 as in the live agent: WER and decode ms per clip.
# The WSL venv has no pyarrow, so the 300 FLEURS clips are extracted here first.
if (-not (Test-Path eval\fleurs_az_test300.npz)) { $env:PYTHONIOENCODING = 'utf-8'; & .\tts-venv\Scripts\python.exe stt_beam_bench.py --extract }
foreach ($m in 'asr-soup-v124-ct2', 'asr-soup-v1v2-ct2') {
  if (-not (Test-Path "eval\stt_beam_bench_$m.json")) {
    # CTranslate2 finds cuBLAS/cuDNN only through the pip nvidia wheels, as in run_pc.sh
    wsl.exe -d Ubuntu-24.04 -e bash -lc "cd /mnt/c/Users/user/Desktop/Projects/Avaz && NV=`$(~/azcall/venv/bin/python -c 'import nvidia, os; print(os.path.dirname(nvidia.__file__))') && export LD_LIBRARY_PATH=/usr/lib/wsl/lib:`$NV/cublas/lib:`$NV/cudnn/lib && ~/azcall/venv/bin/python stt_beam_bench.py --model ~/azcall/models/$m --beams 1,3 2>&1 | grep -vE 'Warning|warn'"
  }
}
if ((Test-Path eval\stt_beam_bench_asr-soup-v124-ct2.json) -and (Test-Path eval\stt_beam_bench_asr-soup-v1v2-ct2.json)) { 'JOB-DONE' }
