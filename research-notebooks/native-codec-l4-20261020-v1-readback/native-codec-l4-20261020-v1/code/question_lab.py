"""Reproducible question experiments through the resident TTS service, without another GPU model.

Synthesis yields between requests when Studio is active. Audio + WS metadata are
resumable; changing model/options/corpus under an existing run is an error.
Analyze uses CPU ASR and pitch tracking, never an additional CUDA allocation.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import re
import sys
import time
import urllib.request
import wave

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "tools/tts-server"))
sys.path.insert(0, str(HERE / "chatterbox"))


def digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024*1024), b""):
            h.update(chunk)
    return h.hexdigest()


def dependency_versions():
    return {name: importlib.metadata.version(name) for name in
            ("numpy", "librosa", "soundfile", "praat-parselmouth", "faster-whisper", "ctranslate2")}


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def write_json(path, data):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def get_json(url):
    with urllib.request.urlopen(url, timeout=5) as resp:
        return json.load(resp)


def balanced(rows, limit):
    """Round robin across BOTH type and domain; never use the first N bank examples."""
    if limit < 0:
        raise ValueError("item limit cannot be negative")
    if not limit or limit >= len(rows):
        return rows
    buckets = defaultdict(lambda: defaultdict(list))
    for row in rows:
        buckets[row["question_type"]][row["domain"]].append(row)
    selected = []
    cursors = defaultdict(int)
    while len(selected) < limit:
        for kind in sorted(buckets):
            domains = sorted(d for d, values in buckets[kind].items() if values)
            if domains:
                domain = domains[cursors[kind] % len(domains)]
                cursors[kind] += 1
                selected.append(buckets[kind][domain].pop(0))
                if len(selected) == limit:
                    break
    return selected


def wait_idle(base, studio, grace):
    since = None
    while True:
        # If a status request fails, fail closed and retry rather than starting work.
        try:
            health = get_json(base + "/health")
            demo = get_json(studio + "/api/status")["queue"]
            idle = (health["status"] == "ready" and not health["queue"]["busy"]
                    and not health["queue"]["waiting"] and not demo["queued"]
                    and not demo["running"] and not demo["live_active"])
        except (OSError, ValueError, KeyError):
            idle = False
        now = time.monotonic()
        since = (since if since is not None else now) if idle else None
        if since is not None and now - since >= grace:
            return health
        time.sleep(1)


def synth(args):
    from client import TTSClient, save_wav

    if not (0 <= args.exaggeration <= 2 and 0 <= args.cfg_weight <= 1
            and .05 <= args.temperature <= 1.5 and 0 <= args.cfm_steps <= 10):
        raise ValueError("sampling parameters outside resident server limits")
    rows = balanced(read_jsonl(args.manifest), args.limit)
    if not rows or len({r["id"] for r in rows}) != len(rows):
        raise ValueError("benchmark needs nonempty uniquely identified items")
    if any(not re.fullmatch(r"[A-Za-z0-9_-]+", r["id"]) for r in rows):
        raise ValueError("benchmark IDs must be filename-safe")
    if len(set(args.seeds)) != len(args.seeds) or any(s < 0 for s in args.seeds):
        raise ValueError("seeds must be unique and nonnegative")
    if args.pause < 0 or args.idle_grace < 0:
        raise ValueError("pause and idle grace must be nonnegative")
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    health = get_json(args.server + "/health")
    if health.get("status") != "ready":
        raise SystemExit("resident TTS model is not ready")
    asset_paths = [Path(health["ckpt"]) / "t3_mtl23ls_v2.safetensors",
                   Path(health["ckpt"]) / "grapheme_mtl_merged_expanded_v1.json", Path(health["ref"])]
    asset_paths.extend(args.reference_file)
    hashes = {str(p): digest(p) for p in asset_paths if p.is_file()}
    options = {"cache": False, "verify": False, "best_of": 1, "voice": args.voice,
               "temperature": args.temperature, "cfm_steps": args.cfm_steps,
               "exaggeration": args.exaggeration, "cfg_weight": args.cfg_weight, "lead_ms": 180}
    identity = {"schema": 1, "manifest_sha256": digest(args.manifest), "items": [r["id"] for r in rows],
                "model": health["model"], "assets_sha256": hashes, "seeds": args.seeds, "options": options,
                "duration_retries": health["retries"], "repetition_guard": health["repetition_guard"]}
    run_path = out / "run.json"
    if run_path.exists():
        old = json.loads(run_path.read_text())
        if old["identity"] != identity:
            raise SystemExit("run identity changed; choose a new output directory")
    else:
        write_json(run_path, {"identity": identity, "started_utc": time.strftime("%FT%TZ", time.gmtime()),
                              "health_at_start": health})
    journal = out / "synthesis.jsonl"
    done = {(r["id"], r["seed"]): r for r in read_jsonl(journal)} if journal.exists() else {}
    client = TTSClient(args.server.replace("http", "ws", 1) + "/ws", timeout=180)
    try:
        for row in rows:
            for seed in args.seeds:
                key = (row["id"], seed)
                if key in done:
                    saved = out / done[key]["audio"]
                    if saved.is_file() and digest(saved) == done[key]["audio_sha256"]:
                        continue
                    raise SystemExit(f"missing/corrupt recorded audio: {saved}; use a new run")
                current = wait_idle(args.server, args.studio, args.idle_grace)
                if current["model"] != health["model"]:
                    raise SystemExit("resident model changed during the experiment")
                started = time.monotonic()
                pcm = client.synthesize(row["text"], seed=seed, **options)
                events = client.events[:]
                client.close()
                if not pcm or not events or events[-1].get("type") != "done" or events[-1].get("cancelled"):
                    raise RuntimeError("incomplete server result")
                path = out / f"{row['id']}-s{seed}.wav"
                tmp = path.with_suffix(".wav.tmp")
                save_wav(str(tmp), pcm)
                os.replace(tmp, path)
                result = {**row, "seed": seed, "audio": path.name, "audio_sha256": digest(path),
                          "wall_s": round(time.monotonic()-started, 3), "events": events}
                with journal.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(result, ensure_ascii=False, allow_nan=False) + "\n")
                    f.flush()
                    os.fsync(f.fileno())
                done[key] = result
                write_json(out / "progress.json", {"completed": len(done), "total": len(rows)*len(args.seeds),
                                                  "last_id": row["id"], "last_seed": seed})
                print(f"synth {len(done)}/{len(rows)*len(args.seeds)} {row['id']} seed={seed}", flush=True)
                time.sleep(args.pause)
    finally:
        client.close()
    write_json(out / "synthesis_complete.json", {"completed": len(done), "identity": identity})


def analyze(args):
    import soundfile as sf
    from rerank import Scorer
    from question_prosody import VERSION, analyze_audio

    src = args.out / "synthesis.jsonl"
    dest = args.out / "analysis.jsonl"
    complete = args.out/"synthesis_complete.json"
    if not complete.exists():
        raise SystemExit("synthesis is still incomplete; don't score a moving journal")
    completed = json.loads(complete.read_text())
    synthesis = read_jsonl(src)
    expected = {(item, seed) for item in completed["identity"]["items"] for seed in completed["identity"]["seeds"]}
    if len(synthesis) != len(expected) or {(r["id"], r["seed"]) for r in synthesis} != expected:
        raise ValueError("synthesis manifest is incomplete or contains duplicates")
    analysis_identity = {"synthesis_sha256": digest(src), "metric_version": VERSION,
                         "stt_path": str(args.stt_model), "stt_model_sha256": digest(args.stt_model / "model.bin"),
                         "dependencies": dependency_versions(),
                         "code_sha256": {p.name: digest(p) for p in (HERE/"question_prosody.py", Path(__file__),
                                                                      HERE/"chatterbox/rerank.py")}}
    identity_path = args.out / "analysis_config.json"
    if identity_path.exists() and json.loads(identity_path.read_text()) != analysis_identity:
        raise SystemExit("analysis inputs changed; preserve this run and use a different output directory")
    write_json(identity_path, analysis_identity)
    existing = read_jsonl(dest) if dest.exists() else []
    done = {(r["id"], r["seed"], r["audio_sha256"]) for r in existing}
    scorer = Scorer(args.stt_model, device="cpu", compute_type="int8", cpu_threads=args.threads,
                    use_prosody=True, use_onset=False)
    for row in synthesis:
        key = row["id"], row["seed"], row["audio_sha256"]
        if key in done:
            continue
        path = args.out / row["audio"]
        if digest(path) != row["audio_sha256"]:
            raise ValueError(f"audio hash mismatch: {path}")
        y, sr = sf.read(path, dtype="float32")
        measurements = scorer.score(y, sr, row["text"])
        contour = analyze_audio(y, sr, text=row["text"], kind=row["question_type"])
        result = {**{k: v for k, v in row.items() if k != "events"}, **measurements,
                  "generic_f0_range_st": measurements.get("f0_range_st"), **contour}
        with dest.open("a", encoding="utf-8") as f:
            f.write(json.dumps(result, ensure_ascii=False, allow_nan=False) + "\n")
            f.flush()
        existing.append(result)
        print(f"analyze {len(existing)} {row['id']} seed={row['seed']} wer={result['wer']}", flush=True)
    write_json(args.out / "analysis_complete.json", analysis_identity)


def report(args):
    import numpy as np
    from question_prosody import choose_candidate

    marker = args.out/"analysis_complete.json"
    if not marker.exists():
        raise ValueError("analysis is incomplete; do not publish a moving partial report")
    identity = json.loads(marker.read_text())
    if identity["synthesis_sha256"] != digest(args.out/"synthesis.jsonl"):
        raise ValueError("synthesis changed after analysis")
    rows = read_jsonl(args.out / "analysis.jsonl")
    expected = {(r["id"], r["seed"], r["audio_sha256"]) for r in read_jsonl(args.out/"synthesis.jsonl")}
    actual = {(r["id"], r["seed"], r["audio_sha256"]) for r in rows}
    if len(rows) != len(expected) or actual != expected:
        raise ValueError("analysis has missing or duplicate takes")
    groups, kinds = defaultdict(list), defaultdict(list)
    comparisons = []
    for row in rows:
        groups[row["id"]].append(row)
        kinds[row["question_type"]].append(row)
    for item_id, takes in groups.items():
        takes.sort(key=lambda r: r["seed"])
        complete = [r for r in takes if not r["early_stop"]]
        if not complete:
            continue
        baseline = min(complete, key=lambda r: (r["score"], r["seed"]))
        try:
            pick = takes[choose_candidate(takes)]
        except ValueError:
            continue
        comparisons.append({"id": item_id, "text": baseline["text"], "question_type": baseline["question_type"],
                            "baseline": baseline["audio"], "candidate": pick["audio"],
                            "baseline_wer": baseline["wer"], "candidate_wer": pick["wer"],
                            "baseline_contour": baseline.get("contour_penalty"),
                            "candidate_contour": pick.get("contour_penalty"),
                            "changed": baseline["audio"] != pick["audio"]})
    def med(items, key):
        vs = [r[key] for r in items if r.get(key) is not None]
        return round(float(np.median(vs)), 4) if vs else None
    summary = {"takes": len(rows), "texts": len(groups), "changed_picks": sum(r["changed"] for r in comparisons),
               "human_validation": "pending", "automatic_promotion": False,
               "by_type": {k: {"takes": len(v), "wer_median": med(v, "wer"),
                                "reliable_final_delta_st_median": med([r for r in v if r["reliable"]], "final_delta_st"),
                                "audio_s_median": med(v, "audio_s"),
                                "syl_per_s_median": med(v, "syl_per_s"),
                                "pause_ratio_median": med(v, "pause_ratio"),
                                "contour_penalty_median": med(v, "contour_penalty"),
                                "reliable_fraction": sum(r["reliable"] for r in v)/len(v)} for k, v in kinds.items()}}
    write_json(args.out / "summary.json", summary)
    write_json(args.out / "ab_comparisons.json", comparisons)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


def review(args):
    """Private static listening page. Votes stay in the browser until explicitly exported."""
    groups = defaultdict(list)
    for row in read_jsonl(args.out/"synthesis.jsonl"):
        groups[row["id"]].append(row)
    comparisons = {r["id"]: r for r in json.loads((args.out/"ab_comparisons.json").read_text())} \
        if (args.out/"ab_comparisons.json").exists() else {}
    cases = []
    for item_id, takes in groups.items():
        takes.sort(key=lambda r: r["seed"])
        unique = list({r["audio_sha256"]: r for r in reversed(takes)}.values())
        unique.sort(key=lambda r: r["seed"])
        if len(unique) < 2:
            continue
        hashes = {r["audio"]: r["audio_sha256"] for r in takes}
        comp = comparisons.get(item_id)
        if comp and comp["changed"] and hashes[comp["baseline"]] != hashes[comp["candidate"]]:
            a, b = comp["baseline"], comp["candidate"]
        else:
            a, b = unique[0]["audio"], unique[1]["audio"]
        cases.append({"id": item_id, "text": takes[0]["text"], "question_type": takes[0]["question_type"],
                      "context": takes[0].get("context"), "files": [a, b], "audio_sha256": [hashes[a], hashes[b]],
                      "split": takes[0].get("split", "held_out_eval"), "eligible_for_training": False})
    if not cases:
        raise SystemExit("need at least two recorded seeds per text")
    template = (HERE/"question_review.html").read_text(encoding="utf-8")
    # Prevent data from becoming executable HTML when someone brings a custom manifest.
    data = json.dumps(cases, ensure_ascii=False).replace("<", "\\u003c")
    run_id = digest(args.out/"run.json")
    review_id = hashlib.sha256((run_id+data).encode()).hexdigest()
    html = template.replace("__CASES_JSON__", data).replace("__RUN_ID__", run_id).replace("__REVIEW_ID__", review_id)
    (args.out/"review.html").write_text(html, encoding="utf-8")
    print(json.dumps({"review": str(args.out/"review.html"), "cases": len(cases), "public": False}))


def inspect_suite(args):
    """Re-measure archived suite WAVs, reusing only its already recorded ASR WER.

    Multi-sentence clips retain UNKNOWN labels. Their final sentence may not align
    with the overall text, so they must not masquerade as typed question gold.
    """
    import numpy as np
    import soundfile as sf
    from question_prosody import VERSION, analyze_audio, classify

    source = json.loads(args.report.read_text())
    if args.out.exists():
        raise SystemExit("choose a new output directory for a new archived-suite analysis")
    args.out.mkdir(parents=True)
    measurements = []
    for set_name, data in source["sets"].items():
        for row in data["rows"]:
            path = Path(row["path"])
            path = path if path.is_absolute() else ROOT / path
            y, sr = sf.read(path, dtype="float32")
            kind = classify(row["text"])["kind"]
            m = analyze_audio(y, sr, text=row["text"], kind=kind)
            result = {"id": row["key"], "set": set_name, "text": row["text"], "audio": str(path),
                      "audio_sha256": digest(path), "archived_wer": row["wer"],
                      "archived_f0_range_st": row.get("f0_range_st"),
                      "archived_f0_range_oc_st": row.get("f0_range_oc_st"), **m}
            measurements.append(result)
            print(f"inspect {row['key']} {kind} final_delta={m.get('final_delta_st')}", flush=True)
    by_type = defaultdict(list)
    for row in measurements:
        by_type[row["question_type"]].append(row)
    summary = {"source": str(args.report), "source_sha256": digest(args.report), "model": source["name"],
               "dependencies": dependency_versions(), "contour_code_sha256": digest(HERE/"question_prosody.py"),
               "metric_version": VERSION, "audio_files": len(measurements), "human_validation": "pending",
               "by_type": {kind: {"n": len(items), "reliable": sum(r["reliable"] for r in items),
                                  "final_delta_st_median": round(float(np.median([r["final_delta_st"] for r in items
                                                                                 if r.get("reliable")])), 3)
                                  if any(r["reliable"] for r in items) else None} for kind, items in by_type.items()}}
    write_json(args.out / "archived_measurements.json", measurements)
    write_json(args.out / "archived_summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    p = sub.add_parser("synth")
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--server", default="http://127.0.0.1:8000")
    p.add_argument("--studio", default="http://127.0.0.1:8900")
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--voice", default="arif-hybrid")
    p.add_argument("--temperature", type=float, default=.8)
    p.add_argument("--exaggeration", type=float, default=.5)
    p.add_argument("--cfg-weight", type=float, default=.5)
    p.add_argument("--cfm-steps", type=int, default=0)
    p.add_argument("--reference-file", type=Path, action="append", default=[])
    p.add_argument("--idle-grace", type=float, default=5)
    p.add_argument("--pause", type=float, default=1)
    p.add_argument("--out", type=Path, required=True)
    p = sub.add_parser("analyze")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--stt-model", type=Path, required=True)
    p.add_argument("--threads", type=int, default=4)
    p = sub.add_parser("report")
    p.add_argument("--out", type=Path, required=True)
    p = sub.add_parser("inspect-suite")
    p.add_argument("--report", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p = sub.add_parser("review")
    p.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    {"synth": synth, "analyze": analyze, "report": report, "inspect-suite": inspect_suite,
     "review": review}[args.action](args)


if __name__ == "__main__":
    main()
