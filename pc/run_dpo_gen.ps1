$env:PATH='C:\Users\user\Desktop\Projects\Avaz\tts-venv\Lib\site-packages\torch\lib;'+$env:PATH; $env:PYTHONIOENCODING='utf-8'; $env:HF_HUB_OFFLINE='1'
cd C:\Users\user\Desktop\Projects\Avaz
.\tts-venv\Scripts\python.exe project\platform\training\tts\chatterbox\gen_candidates.py --ckpt models\ckpt-az-t3-bos1 --out train\dpo-bos1-cands --model-dir models\base-model --sentences train\dpo_sentences_400.txt --n 6 --ref arif=models\refs\arif.wav --exaggeration 0.5 --cfg-weight 0.5 --repetition-guard relaxed --stt-model models\stt-azcall-soup-v1v2 --stt-device cpu --stt-compute int8 --score-workers 1 --no-mos --device cuda *> train\dpo-gen.log

