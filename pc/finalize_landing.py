"""Builds the landing sample set v2 for review: every line of samples.v2.json / curated.v2.json (gen_landing.py, best-of-N)
and the live-call showcase (gen_showcase.py) as MP3 (libsndfile, ~10x smaller than the WAVs). Writes
public/samples/{samples,curated}.next.json and showcase/showcase.next.json and reports the STT WER of the chosen takes;
--apply copies them over the live JSONs (originals kept once as *.v1.json).

python finalize_landing.py            # build + report
python finalize_landing.py --apply    # after review: switch the site to the new set
"""
import json
import re
import shutil
import sys
from pathlib import Path

import soundfile as sf

ROOT = Path(__file__).resolve().parent
S = ROOT / "project/landing/public/samples"
V2 = S / "v2"


def line_wers(*logs: Path) -> dict[str, float]:
    """file name -> WER of the chosen take, from gen_landing logs (later logs win: a voice redone with --only-voice)."""
    out = {}
    for log in logs:
        if log.exists():
            for x in log.read_text(encoding="utf-8", errors="replace").splitlines():
                m = re.match(r"(\S+\.wav) (\S+) ", x)
                if m and m.group(2) != "None":
                    out[m.group(1)] = float(m.group(2))
    return out


def mp3(src: Path, dst: Path) -> None:
    y, sr = sf.read(src)
    dst.parent.mkdir(parents=True, exist_ok=True)
    sf.write(dst, y, sr, format="MP3", subtype="MPEG_LAYER_III")


def main(apply: bool) -> None:
    logs = sorted(ROOT.glob("logs/*landing*.log"), key=lambda p: p.stat().st_mtime)
    wers = line_wers(*logs)
    report = {"male": [], "female": []}
    out_dir = S / "v2mp3"
    for name in ("samples", "curated"):
        data = json.loads((S / f"{name}.v2.json").read_text(encoding="utf-8"))
        for sc in data["scenarios"]:
            for ln in sc["lines"]:
                src = V2 / Path(ln["src"]).name
                if not src.exists():
                    continue
                report[ln.get("voice", "male")].append(wers.get(src.name, 9.0))
                dst = out_dir / (src.stem + ".mp3")
                mp3(src, dst)
                ln["src"] = f"/samples/v2mp3/{dst.name}"
        for row in data.get("humanOrAi", []):  # gen_hoa.py's re-voiced AI clips
            src = V2 / Path(row["src"]).name
            if row["src"].startswith("/samples/v2/") and src.exists():
                dst = out_dir / (src.stem + ".mp3")
                mp3(src, dst)
                row["src"] = f"/samples/v2mp3/{dst.name}"
        (S / f"{name}.next.json").write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    show = S / "showcase/showcase.json"
    if show.exists():
        data = json.loads(show.read_text(encoding="utf-8"))
        for c in data["calls"]:
            wav = (S / "showcase" / Path(c["src"]).name).with_suffix(".wav")
            mp3(wav, wav.with_suffix(".mp3"))
            c["src"] = f"/samples/showcase/{wav.stem}.mp3"
        (S / "showcase/showcase.next.json").write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    for k, ws in report.items():
        known = [w for w in ws if w < 9]
        print(k, "lines", len(ws), "mean WER", round(sum(known) / max(1, len(known)), 3), "bad (>0.2)", sum(w > 0.2 for w in known))
    if apply:
        for name in ("samples", "curated"):
            if not (S / f"{name}.v1.json").exists():
                shutil.copy(S / f"{name}.json", S / f"{name}.v1.json")
            shutil.copy(S / f"{name}.next.json", S / f"{name}.json")
        if (S / "showcase/showcase.next.json").exists():
            shutil.copy(S / "showcase/showcase.next.json", S / "showcase/showcase.json")
        print("applied")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main("--apply" in sys.argv)
