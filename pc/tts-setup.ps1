$ErrorActionPreference='Continue'
cd C:\Users\user\Desktop\Projects\Avaz
uv venv tts-venv --python 3.11
$py='C:\Users\user\Desktop\Projects\Avaz\tts-venv\Scripts\python.exe'
uv pip install --python $py torch==2.6.0 torchaudio==2.6.0 --index-url https://download.pytorch.org/whl/cu124
uv pip install --python $py --no-deps chatterbox-tts==0.1.7
uv pip install --python $py "s3tokenizer==0.3.0" "conformer==0.3.2" "diffusers>=0.29" resemble-perth pyloudnorm omegaconf "pykakasi==2.3.0" einops onnx "transformers>=4.46,<5" accelerate safetensors soundfile librosa num2words faster-whisper jiwer audiotsm huggingface_hub
uv pip install --python $py fastapi "uvicorn[standard]" "websockets>=13" numpy
& $py -c "import chatterbox, torch, fastapi, uvicorn, websockets; print('ok torch', torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
