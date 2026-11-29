"""Score the studio's call analysis (tools/demo/calls.process, what "Zəng yüklə" runs) on the owner's real 8 kHz
call-centre clips with gold text + roles (work/gold-review-*/gold/drafts/owner), with the engine's own metric code
(engine/azcall/evaluation.evaluate_prediction: WER on evaluation_words, speaker/role-attributed WER, role-timed
diarization error). The packet's production-anchor predictions (the cloud-ensemble engine) are scored the same way
for comparison when present.
Usage: eval_demo_calls.py [--packet work/gold-review-representative-v04-private ...] [--out work/analysis/demo-calls-8k.json]
       [--audio-transform none|resample16] (resample16: the same clips upsampled to 16 kHz, to separate 8 kHz effects)
"""
from __future__ import annotations

import argparse
import json
import statistics as st
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "engine"))
sys.path.insert(0, str(ROOT / "tools/demo"))


def to_prediction(result: dict, source_id: str) -> dict:
    """calls.process() output -> the engine prediction shape evaluate_prediction() reads. Roles may be per speaker or
    per turn (Claude on a one-voice split), so the scored "speaker" of a turn is its role when it has one."""
    turns = [t for t in result.get("turns", []) if t.get("text")]

    def spk(t):
        return t["role"] if t.get("role") else f"spk{t.get('speaker')}"

    return {"source_id": source_id, "operator_name": None,
            "role_mapping": {r: r for r in ("operator", "customer")},
            "diarization": {"turns": [{"start": t["start"], "end": t["end"], "speaker": spk(t)} for t in turns]},
            "transcript": {"text": result.get("text", ""),
                           "segments": [{"start": t["start"], "end": t["end"], "speaker": spk(t),
                                         "role": t.get("role") or "unknown", "text": t["text"]} for t in turns]}}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--packet", action="append")
    ap.add_argument("--out", default=str(ROOT / "work/analysis/demo-calls-8k.json"))
    ap.add_argument("--audio-transform", default="none", choices=["none", "resample16"])
    a = ap.parse_args()
    packets = a.packet or [str(ROOT / "work/gold-review-representative-v04-private"),
                           str(ROOT / "work/gold-review-targeted-v05-private")]
    import calls  # noqa: PLC0415  (first: registers a bare "azcall" package, skipping azcall/__init__ -> cryptography)
    from azcall.evaluation import evaluate_prediction  # noqa: PLC0415

    rows = []
    for packet in map(Path, packets):
        drafts = packet / "gold/drafts"
        annot = drafts / "owner" if (drafts / "owner").is_dir() else sorted(p for p in drafts.iterdir() if p.is_dir())[0]
        for gold_path in sorted(annot.glob("*.json")):
            call_id = gold_path.stem
            gold = json.loads(gold_path.read_text())
            audio = packet / "audio" / f"{call_id}.wav"
            if not audio.exists():
                continue
            path = audio
            if a.audio_transform == "resample16":
                import librosa, soundfile as sf  # noqa: PLC0415, E401
                y, _ = librosa.load(audio, sr=16000)
                tmp = Path(tempfile.mkdtemp()) / f"{call_id}.wav"
                sf.write(tmp, y, 16000)
                path = tmp
            result = calls.process(path, mode="call")
            pred = to_prediction(result, gold["source_id"])
            row = {"packet": packet.name, "call": call_id}
            try:
                m = evaluate_prediction(pred, gold)
                row.update({k: m.get(k) for k in ("wer", "cer", "speaker_attributed_wer")})
                row["role_der"] = (m.get("diarization") or {}).get("diarization_error_rate")
            except Exception as exc:  # noqa: BLE001 - a malformed gold row must not stop the run
                row["error"] = f"{type(exc).__name__}: {exc}"[:200]
            prod = packet / "predictions/production-anchor" / f"{call_id}.json"
            if prod.exists():
                try:
                    pm = evaluate_prediction(json.loads(prod.read_text()), gold)
                    row.update({"prod_wer": pm.get("wer"), "prod_speaker_attributed_wer": pm.get("speaker_attributed_wer"),
                                "prod_role_der": (pm.get("diarization") or {}).get("diarization_error_rate")})
                except Exception:  # noqa: BLE001
                    pass
            row["speakers"] = result.get("speakers")
            row["roles_strength"] = (result.get("roles") or {}).get("strength")
            rows.append(row)
            print(json.dumps(row, ensure_ascii=False), flush=True)

    def mean(k):
        v = [r[k] for r in rows if isinstance(r.get(k), (int, float))]
        return round(st.mean(v), 4) if v else None

    summary = {"n": len(rows), "transform": a.audio_transform, "wer": mean("wer"), "cer": mean("cer"),
               "speaker_attributed_wer": mean("speaker_attributed_wer"), "role_der": mean("role_der"),
               "prod_wer": mean("prod_wer"), "prod_speaker_attributed_wer": mean("prod_speaker_attributed_wer"),
               "prod_role_der": mean("prod_role_der")}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps({"summary": summary, "rows": rows}, ensure_ascii=False, indent=1))
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
