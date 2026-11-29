"""Offline checkpoint probe using the production single-chunk serving backend.

Runs on Kaggle, never hot-swaps the live PC. Same hybrid voice, normalizer,
duration retries, repetition guard, token cap, PCM fades and 180 ms lead-in.
"""
import argparse
import json
from pathlib import Path
import time

from question_lab import ROOT, digest, read_jsonl, write_json
import sys
sys.path.insert(0, str(ROOT/"tools/tts-server"))
import server


def run(a):
    rows = read_jsonl(a.manifest)
    wanted = set(json.loads(a.plan.read_text())["items"])
    rows = [r for r in rows if r["id"] in wanted]
    if {r["id"] for r in rows} != wanted:
        raise ValueError("evaluation plan has unknown text IDs")
    normalizer = server._load_normalizer(str(Path(__file__).parent/"chatterbox"))
    if any(len(server.plan_chunks(normalizer(r["text"]))) != 1 for r in rows):
        raise ValueError("probe contains a multi-chunk text; do not silently change its seed/chunk contract")
    assets = [a.ckpt/"t3_mtl23ls_v2.safetensors", a.ckpt/"grapheme_mtl_merged_expanded_v1.json",
              a.base/"s3gen.pt", a.base/"ve.pt", a.ref_original, a.ref_clean]
    identity = {"schema": 1, "model": a.name+":"+digest(assets[0]), "manifest_sha256": digest(a.manifest),
                "plan_sha256": digest(a.plan), "items": [r["id"] for r in rows], "seeds": [0, 1],
                "assets_sha256": {str(p): digest(p) for p in assets},
                "serving_code_sha256": digest(Path(server.__file__)),
                "options": {"voice": "arif-hybrid", "temperature": .8, "cfg_weight": .5,
                            "exaggeration": .5, "cfm_steps": 0, "best_of": 1, "lead_ms": 180},
                "duration_retries": 4, "repetition_guard": "relaxed"}
    a.out.mkdir(parents=True, exist_ok=True)
    if (a.out/"run.json").exists() and json.loads((a.out/"run.json").read_text())["identity"] != identity:
        raise ValueError("checkpoint probe identity changed")
    write_json(a.out/"run.json", {"identity": identity})
    cfg = server.Config(ckpt=str(a.ckpt), model_dir=str(a.base), code_dir=str(Path(__file__).parent/"chatterbox"),
                        ref=str(a.ref_original), device="cuda", lang="az", cache_dir="off", stt_model="", token="",
                        voices={"arif-hybrid": str(a.ref_original)+"|"+str(a.ref_clean)},
                        repetition_guard="relaxed", fix_dotless_i=False, prewarm="")
    synth = server.ChatterboxSynth(cfg)
    synth.load()
    journal = a.out/"synthesis.jsonl"
    done = {(r["id"], r["seed"]): r for r in read_jsonl(journal)} if journal.exists() else {}
    for row in rows:
        text = normalizer(row["text"])
        for seed in (0, 1):
            if (row["id"], seed) in done:
                old = done[row["id"], seed]
                if digest(a.out/old["audio"]) != old["audio_sha256"]:
                    raise ValueError("previous probe WAV changed")
                continue
            params = server.Params(seed=seed, voice="arif-hybrid", exaggeration=.5, cfg_weight=.5, temperature=.8)
            started = time.monotonic()
            wav, metadata = server.synth_with_retry(lambda t, s: synth.generate(t, s, params), text, seed, 4, synth.sr)
            pcm = server.silence(180)+server.to_pcm16(wav)
            filename = f"{row['id']}-s{seed}.wav"
            (a.out/filename).write_bytes(server.wav_bytes(pcm))
            result = {**row, "seed": seed, "audio": filename, "audio_sha256": digest(a.out/filename),
                      "wall_s": round(time.monotonic()-started, 3), "events": [], "generation": metadata}
            with journal.open("a") as f:
                f.write(json.dumps(result, ensure_ascii=False)+"\n")
                f.flush()
            done[row["id"], seed] = result
            print(json.dumps({"model": a.name, "completed": len(done), "total": len(rows)*2,
                              "id": row["id"], "seed": seed}), flush=True)
    write_json(a.out/"synthesis_complete.json", {"identity": identity, "completed": len(done)})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("manifest", "plan", "ckpt", "base", "ref-original", "ref-clean", "out"):
        p.add_argument("--"+name, type=Path, required=True)
    p.add_argument("--name", required=True)
    run(p.parse_args())


if __name__ == "__main__":
    main()
