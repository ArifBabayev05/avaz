$env:PATH="C:\Users\user\Desktop\Projects\Avaz\tts-venv\Lib\site-packages\torch\lib;"+$env:PATH; $env:PYTHONIOENCODING='utf-8'; $env:HF_HUB_OFFLINE='1'
cd C:\Users\user\Desktop\Projects\Avaz
foreach($sd in 0,1,2){ .\tts-venv\Scripts\python.exe eval_q.py bos1=train\run-bos1\final bos2=train\run-bos2\final --n 20 --seed $sd *> eval\bos_seed$sd.log }
