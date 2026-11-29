$env:PATH="C:\Users\user\Desktop\Projects\Avaz\tts-venv\Lib\site-packages\torch\lib;"+$env:PATH; $env:PYTHONIOENCODING='utf-8'; $env:HF_HUB_OFFLINE='1'
cd C:\Users\user\Desktop\Projects\Avaz
foreach($sd in 3,4){ .\tts-venv\Scripts\python.exe eval_q.py v4=models\ckpt-az-t3-v4-best bos1=train\run-bos1\final --n 20 --seed $sd *> eval\cmp_seed$sd.log }
