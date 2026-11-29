$env:PATH="C:\Users\user\Desktop\Projects\Avaz\tts-venv\Lib\site-packages\torch\lib;"+$env:PATH; $env:PYTHONIOENCODING='utf-8'; $env:HF_HUB_OFFLINE='1'
cd C:\Users\user\Desktop\Projects\Avaz
foreach($s in 1,2){ .\tts-venv\Scripts\python.exe eval_q.py v4=models\ckpt-az-t3-v4-best q1final=train\run-q1\final q2final=train\run-q2\final --n 20 --seed $s *> eval\seed$s.log }
