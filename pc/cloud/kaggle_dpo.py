# Avaz TTS DPO on a Kaggle GPU (one cell; run with "Save Version -> Save & Run All" so it keeps going in the background).
# Pulls code + the bos1 checkpoint + STT from the owner's PC through the share tunnel, generates DPO candidates, trains
# DPO, compares DPO vs bos1 over 3 seeds and PUTs the checkpoint and the numbers back to the PC.
import json, os, subprocess, sys, time, urllib.request
from pathlib import Path

SHARE = "__SHARE_URL__"          # https://<random>.trycloudflare.com/<token>
SENTENCES = __SENTENCES__        # how many DPO sentences (x6 candidates each)
ROOT = Path("/tmp/avaz"); ROOT.mkdir(parents=True, exist_ok=True)
os.environ["AVAZ_ROOT"] = str(ROOT)
LOG = Path("/kaggle/working/progress.log")


def log(msg):
    line = f"{time.strftime('%H:%M:%S')} {msg}"
    print(line, flush=True)
    with LOG.open("a") as f:
        f.write(line + "\n")


def sh(cmd, check=True):
    log("$ " + cmd[:200])
    r = subprocess.run(cmd, shell=True)
    if check and r.returncode != 0:
        raise SystemExit(f"failed ({r.returncode}): {cmd[:200]}")
    return r.returncode


def fetch(name):
    dst = ROOT / name
    for attempt in range(5):
        try:
            urllib.request.urlretrieve(f"{SHARE}/{name}", dst)
            return dst
        except Exception as e:
            log(f"fetch {name} failed ({e}), retry"); time.sleep(10)
    raise SystemExit(f"cannot fetch {name}")


def put(path, name):
    data = Path(path).read_bytes()
    req = urllib.request.Request(f"{SHARE}/upload/{name}", data=data, method="PUT")
    for attempt in range(5):
        try:
            urllib.request.urlopen(req, timeout=1800); log(f"uploaded {name} ({len(data)>>20} MB)"); return
        except Exception as e:
            log(f"upload {name} failed ({e}), retry"); time.sleep(20)


log("start")
sh('pip -q install --no-deps "chatterbox-tts==0.1.7"')
sh('pip -q install "s3tokenizer==0.3.0" "conformer==0.3.2" "diffusers>=0.29" resemble-perth pyloudnorm omegaconf '
   '"pykakasi==2.3.0" einops onnx "transformers>=4.46,<5" accelerate safetensors soundfile librosa num2words '
   'faster-whisper jiwer audiotsm')
import glob
local_code = glob.glob("/kaggle/input/**/code.tar.gz", recursive=True)  # code comes with the notebook's own upload
sh(f"tar -xf {local_code[0]} -C {ROOT}")
for name in ("bos1.tar", "stt.tar"):                                   # only model weights come from the PC
    p = fetch(name); sh(f"tar -xf {p} -C {ROOT}"); p.unlink()
from huggingface_hub import snapshot_download
snapshot_download("ResembleAI/chatterbox", local_dir=str(ROOT / "models/base-model"),
                  allow_patterns=["ve.pt", "s3gen.pt", "t3_mtl23ls_v2.safetensors", "grapheme_mtl_merged_expanded_v1.json",
                                  "conds.pt", "Cangjie5_TC.json"])
log("inputs ready")
os.chdir(ROOT)
C = "project/platform/training/tts/chatterbox"
sents = (ROOT / "train/dpo_sentences_400.txt").read_text(encoding="utf-8").splitlines()[:SENTENCES]
(ROOT / "train/dpo_sentences.txt").write_text("\n".join(sents) + "\n", encoding="utf-8")
sh(f"python {C}/gen_candidates.py --ckpt models/ckpt-az-t3-bos1 --out train/cands --model-dir models/base-model "
   f"--sentences train/dpo_sentences.txt --n 6 --ref arif=models/refs/arif.wav --exaggeration 0.5 --cfg-weight 0.5 "
   f"--repetition-guard relaxed --stt-model models/stt-azcall-soup-v1v2 --stt-device cuda --no-mos --device cuda")
summ = json.loads((ROOT / "train/cands/summary.json").read_text())
log("candidates: " + json.dumps({k: summ.get(k) for k in ("candidates", "pairs", "wer_mean", "syl_s_mean", "early_stop_rate")}))
dpo = (f"python {C}/dpo_t3.py --pairs train/cands/pairs.jsonl --init-t3 models/ckpt-az-t3-bos1 --model-dir models/base-model "
       f"--out train/dpo --device cuda --beta 0.05 --lr 3e-7 --max-steps 300 --batch-pairs 1 --grad-accum 4 --save-every 100 "
       f"--precision fp32 --grad-ckpt")
if sh(dpo, check=False) != 0:
    log("full-parameter DPO failed, retrying with the last 8 layers")
    sh(dpo + " --train-last-layers 8")
log("dpo done: " + (ROOT / "train/dpo/summary.json").read_text()[:400])
res = {}
for seed in (0, 1, 2):
    sh(f"python eval_q.py dpo=train/dpo/best bos1=models/ckpt-az-t3-bos1 --n 20 --seed {seed}")
    res[seed] = json.loads((ROOT / f"eval/q_results_dpo_bos1_s{seed}.json").read_text())
    log(f"seed {seed}: {json.dumps(res[seed])}")
Path("/kaggle/working/dpo_eval.json").write_text(json.dumps(res, indent=1))
put(ROOT / "train/dpo/best/t3_mtl23ls_v2.safetensors", "dpo_t3_mtl23ls_v2.safetensors")
put("/kaggle/working/dpo_eval.json", "dpo_eval.json")
put(ROOT / "train/cands/summary.json", "dpo_cands_summary.json")
sh(f"tar -czf /tmp/dpo_samples.tgz eval/q_dpo_s0 eval/q_bos1_s0 train/dpo/log.jsonl train/dpo/summary.json", check=False)
put("/tmp/dpo_samples.tgz", "dpo_samples.tgz")
put(LOG, "kaggle_progress.log")
log("ALL DONE")
