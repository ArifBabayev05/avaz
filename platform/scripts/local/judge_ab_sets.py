"""Claude-judged reading slips for A/B sample sets that have no eval-suite report (e.g. work/ab/voices-*/<system>):
STT (the soup-v124 CT2 model, CPU) of every clip, then judge_slips_claude.judge per text with all systems' transcripts
together. Usage: judge_ab_sets.py SYSTEM [SYSTEM ...]   (systems as registered in work/ab/systems.json)"""
import json, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "training/tts/chatterbox"))
from judge_slips_claude import client, judge  # noqa: E402
from faster_whisper import WhisperModel  # noqa: E402
ab = json.loads((ROOT / "work/ab/systems.json").read_text())
names = sys.argv[1:]
stt = WhisperModel(str(ROOT / "work/azure-mirror/models/azcall-asr-soup-v124-ct2-float16"), device="cpu", compute_type="int8", cpu_threads=6)
hyps = {}
for n in names:
    for key, wav in ab["systems"][n].items():
        p = wav if Path(wav).is_absolute() else ROOT / wav
        hyps[(n, key)] = " ".join(s.text for s in stt.transcribe(str(p), language="az", beam_size=5)[0]).strip()
c = client("~/AzCallLocal/demo/.anthropic-key")
slips = {}
def one(key):
    takes = [{"seed": i, "hyp": hyps[(n, key)]} for i, n in enumerate(names) if (n, key) in hyps]
    res = judge(c, ab["texts"][key], takes)
    for i, n in enumerate(names):
        if i in res: slips[(n, key)] = int(res[i]["slips"])
with ThreadPoolExecutor(8) as ex:
    list(ex.map(one, sorted(ab["texts"])))
print("| system | test | dialogue | long | total slips/words |\n|---|---|---|---|---|")
for n in names:
    cells, ts, tw = [], 0, 0
    for pre in "tdl":
        s = sum(v for (m, k), v in slips.items() if m == n and k[0] == pre)
        w = sum(len(ab["texts"][k].split()) for (m, k) in slips if m == n and k[0] == pre)
        cells.append(f"{s}/{w} ({s / max(w, 1):.1%})"); ts += s; tw += w
    print(f"| {n} | {' | '.join(cells)} | {ts}/{tw} ({ts / max(tw, 1):.1%}) |")
