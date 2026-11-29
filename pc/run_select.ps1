$env:PATH="C:\Users\user\Desktop\Projects\Avaz\tts-venv\Lib\site-packages\torch\lib;"+$env:PATH; $env:PYTHONIOENCODING='utf-8'; $env:HF_HUB_OFFLINE='1'
cd C:\Users\user\Desktop\Projects\Avaz
foreach($sd in 0,1,2){ .\tts-venv\Scripts\python.exe eval_q.py v1=restore\AzCall\work\tts-eval\ckpt-az-t3-v1-best v2b=restore\AzCall\work\tts-eval\ckpt-az-t3-v2b-best v3=restore\AzCall\work\tts-eval\ckpt-az-t3-v3-best v4=models\ckpt-az-t3-v4-best --n 20 --seed $sd *> eval\sel_seed$sd.log }
