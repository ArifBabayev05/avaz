#!/usr/bin/env python
"""Run local ASR variants against the supplied sounds_2 proxy transcripts.

The supplied ``.txt`` files are useful comparison references, not adjudicated
gold.  Results are therefore labelled proxy metrics and must not be used to
relax production quality thresholds.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "engine"))

from azcall.pipeline import AzCallPipeline, PipelineConfig  # noqa: E402

from eval_reference_benchmark import (  # noqa: E402
    normalize_text,
    parse_txt_file,
    word_error_rate,
)


VARIANTS = {
    "turbo": {
        "model": "work/models/azerbaijani-whisper-turbo-ct2",
        "force_retry": False,
        "selective_repair": False,
    },
    "turbo_retry": {
        "model": "work/models/azerbaijani-whisper-turbo-ct2",
        "force_retry": True,
        "selective_repair": False,
    },
    "turbo_repair": {
        "model": "work/models/azerbaijani-whisper-turbo-ct2",
        "force_retry": False,
        "selective_repair": True,
    },
    "az_medium": {
        "model": "work/models/samil24-whisper-medium-azerbaijani-v1-ct2",
        "force_retry": False,
        "selective_repair": False,
    },
    "large_v3": {
        "model": "large-v3",
        "force_retry": False,
        "selective_repair": False,
    },
    "kontakt_retry": {
        "model": "work/models/azerbaijani-whisper-turbo-ct2",
        "force_retry": True,
        "selective_repair": False,
        "context_prompt": (
            "Azərbaycan dili. Kontakt mağazalar şəbəkəsi çağrı mərkəzi. "
            "Mövzular: sifariş, çatdırılma, məhsul, mebel, divan, soyuducu, "
            "ünvan, mağaza, müraciət, quraşdırılma, servis, qiymətləndirmə."
        ),
        "hotwords": (
            "Kontakt, çağrı mərkəzi, sifariş, çatdırılma, məhsul, mebel, "
            "divan, soyuducu, ünvan, mağaza, müraciət, quraşdırılma, servis"
        ),
    },
}


def proxy_score(result: dict, reference_path: Path) -> dict[str, float | int | str | None]:
    reference = parse_txt_file(reference_path)
    generated = result.get("transcript", {}).get("segments", [])
    reference_text = " ".join(
        segment["text"]
        for segment in reference
        if segment["role"] in {"operator", "customer"}
    )
    generated_text = " ".join(str(segment.get("text", "")) for segment in generated)
    reference_words = normalize_text(reference_text).split()
    generated_words = normalize_text(generated_text).split()
    edits = word_error_rate(reference_words, generated_words)

    role_total = 0
    role_matches = 0
    role_available = any(
        str(segment.get("role") or "").lower() in {"operator", "customer"}
        for segment in generated
    )
    for expected in reference:
        if expected["role"] not in {"operator", "customer"}:
            continue
        role_total += 1
        winner = None
        overlap = 0.0
        for actual in generated:
            shared = max(
                0.0,
                min(float(expected["end"]), float(actual.get("end", 0)))
                - max(float(expected["start"]), float(actual.get("start", 0))),
            )
            if shared > overlap:
                overlap = shared
                winner = actual
        if winner and winner.get("role") == expected["role"]:
            role_matches += 1

    return {
        "reference_words": len(reference_words),
        "word_edits": edits,
        "word_accuracy": round(100 * (1 - edits / max(1, len(reference_words))), 2),
        "role_segments": role_total,
        "role_accuracy": (
            round(100 * role_matches / max(1, role_total), 2)
            if role_available
            else None
        ),
        "role_status": "measured" if role_available else "unavailable_without_verified_role_mapping",
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--calls", nargs="+", required=True, help="WAV stems")
    parser.add_argument("--variants", nargs="+", default=list(VARIANTS))
    parser.add_argument("--output-dir", default="work/sounds_2_variant_eval")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--compute-type", default="float16")
    args = parser.parse_args()

    unknown = set(args.variants) - set(VARIANTS)
    if unknown:
        raise ValueError(f"Unknown variants: {sorted(unknown)}")
    audio_dir = ROOT / "sounds" / "sounds_2"
    output_dir = ROOT / args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    summary: dict[str, object] = {
        "metric_status": "proxy_reference_not_human_gold",
        "calls": args.calls,
        "variants": {},
    }

    for variant_name in args.variants:
        settings = VARIANTS[variant_name]
        configured_model = str(settings["model"])
        model_path = ROOT / configured_model
        config = PipelineConfig(
            segmentation_model=str(ROOT / "work/diar-models/segmentation.onnx"),
            embedding_model=str(ROOT / "work/diar-models/speaker-embedding.onnx"),
            whisper_model=str(model_path) if model_path.exists() else configured_model,
            device=args.device,
            compute_type=args.compute_type,
            force_retry=bool(settings["force_retry"]),
            enable_selective_repair=bool(settings["selective_repair"]),
        )
        if "context_prompt" in settings:
            config.context_prompt = str(settings["context_prompt"])
        if "hotwords" in settings:
            config.hotwords = str(settings["hotwords"])
        pipeline = AzCallPipeline(config)
        rows = []
        for call_id in args.calls:
            audio = audio_dir / f"{call_id}.wav"
            reference = audio_dir / f"{call_id}.txt"
            if not audio.is_file() or not reference.is_file():
                raise FileNotFoundError(f"Missing audio or proxy transcript for {call_id}")
            print(f"[{variant_name}] {call_id}", flush=True)
            result = pipeline.process(audio, operator_name=call_id.split("-")[0].replace("_", " ").title()).to_dict()
            score = proxy_score(result, reference)
            result["proxy_evaluation"] = score
            path = output_dir / f"{variant_name}__{call_id}.json"
            path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
            rows.append({"call_id": call_id, **score})
            print(f"  proxy word={score['word_accuracy']}% role={score['role_accuracy'] if score['role_accuracy'] is not None else 'unavailable'}", flush=True)
        total_words = sum(int(row["reference_words"]) for row in rows)
        total_edits = sum(int(row["word_edits"]) for row in rows)
        summary["variants"][variant_name] = {
            "config": asdict(config),
            "calls": rows,
            "micro_word_accuracy": round(100 * (1 - total_edits / max(1, total_words)), 2),
            "mean_role_accuracy": (
                round(
                    sum(float(row["role_accuracy"]) for row in rows if row["role_accuracy"] is not None)
                    / sum(1 for row in rows if row["role_accuracy"] is not None),
                    2,
                )
                if any(row["role_accuracy"] is not None for row in rows)
                else None
            ),
        }
        del pipeline
    (output_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
