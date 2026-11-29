from __future__ import annotations

import argparse
import copy
import json
import re
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from azcall.transcript_adjudicator import (
    SYSTEM_PROMPT,
    build_disagreement_regions,
    build_payload,
    compose_adjudicated_result,
    result_text,
)


def _named_directory(value: str) -> tuple[str, Path]:
    name, separator, raw_path = value.partition("=")
    if not separator or not name.strip() or not raw_path.strip():
        raise argparse.ArgumentTypeError("Expected NAME=DIRECTORY")
    return name.strip(), Path(raw_path.strip()).resolve()


def _read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _write(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    temporary.replace(path)


def _load_results(call_id: str, candidate_sets: list[tuple[str, Path]]) -> list[dict]:
    results: list[dict] = []
    for index, (name, directory) in enumerate(candidate_sets):
        result = copy.deepcopy(_read(directory / f"{call_id}.json"))
        if index == 0:
            result["model_family"] = "rover-consensus"
        result["candidate_label"] = name
        results.append(result)
    return results


def _json_object(text: str) -> dict:
    cleaned = text.strip()
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.I)
    try:
        value = json.loads(cleaned)
    except json.JSONDecodeError:
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start < 0 or end <= start:
            raise ValueError("Local adjudicator returned no JSON object")
        value = json.loads(cleaned[start : end + 1])
    if not isinstance(value, dict):
        raise ValueError("Local adjudicator response must be a JSON object")
    return value


def _request_decisions(
    *,
    lattice: dict,
    model,
    tokenizer,
    model_name: str,
    max_new_tokens: int,
    force_choice: bool,
) -> tuple[dict, float]:
    payload = build_payload(lattice=lattice, model=model_name)
    messages = payload["messages"]
    system = SYSTEM_PROMPT
    if force_choice:
        system += (
            " This is a forced-choice diagnostic: choose exactly one supplied "
            "variant index for every region and never return null."
        )
    messages = [{"role": "system", "content": system}, messages[1]]
    inputs = tokenizer.apply_chat_template(
        messages,
        add_generation_prompt=True,
        return_tensors="pt",
        return_dict=True,
    ).to(model.device)
    started = time.time()
    with torch.inference_mode():
        generated = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            repetition_penalty=1.02,
        )
    elapsed = time.time() - started
    completion = generated[0, inputs["input_ids"].shape[1] :]
    return _json_object(tokenizer.decode(completion, skip_special_tokens=True)), elapsed


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run a local LLM over bounded multi-STT disagreement variants"
    )
    parser.add_argument("--packet", required=True)
    parser.add_argument(
        "--candidate-set", action="append", type=_named_directory, required=True
    )
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--model", default="Qwen/Qwen3-4B-Instruct-2507")
    parser.add_argument("--calls", nargs="+")
    parser.add_argument("--min-confidence", type=float, default=0.82)
    parser.add_argument("--max-new-tokens", type=int, default=2048)
    parser.add_argument("--force-choice", action="store_true")
    args = parser.parse_args()
    if len(args.candidate_set) < 3:
        parser.error("At least three candidate sets are required")

    packet = Path(args.packet).resolve()
    output = Path(args.output_dir).resolve()
    calls = _read(packet / "tasks.json").get("calls", [])
    requested = set(args.calls or [str(call["call_id"]) for call in calls])
    unknown = requested - {str(call["call_id"]) for call in calls}
    if unknown:
        raise ValueError(f"Unknown calls: {sorted(unknown)}")

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        dtype=torch.bfloat16,
        device_map="auto",
        attn_implementation="sdpa",
    )
    model.eval()

    rows: list[dict] = []
    for position, call in enumerate(calls, start=1):
        call_id = str(call["call_id"])
        results = _load_results(call_id, args.candidate_set)
        if call_id not in requested:
            result = copy.deepcopy(results[0])
            result["local_adjudication_screen"] = {"status": "not_selected"}
        else:
            usable = [result for result in results if result_text(result).strip()]
            lattice = build_disagreement_regions(usable, primary_index=0)
            decisions, elapsed = _request_decisions(
                lattice=lattice,
                model=model,
                tokenizer=tokenizer,
                model_name=args.model,
                max_new_tokens=args.max_new_tokens,
                force_choice=args.force_choice,
            )
            result = compose_adjudicated_result(
                lattice=lattice,
                decisions=decisions,
                model=args.model,
                min_confidence=args.min_confidence,
                elapsed=elapsed,
            )
        _write(output / f"{call_id}.json", result)
        rows.append(
            {
                "call_id": call_id,
                "selected": call_id in requested,
                "applied_change_count": result.get("summary", {}).get(
                    "applied_change_count", 0
                ),
            }
        )
        print(
            f"[{position}/{len(calls)}] {call_id}: selected={call_id in requested} "
            f"changes={rows[-1]['applied_change_count']}",
            flush=True,
        )

    _write(
        output / "summary.json",
        {
            "schema_version": 1,
            "strategy": "local_bounded_multi_stt_adjudication_v1",
            "model": args.model,
            "force_choice": args.force_choice,
            "min_confidence": args.min_confidence,
            "candidate_sets": [name for name, _directory in args.candidate_set],
            "selected_calls": sorted(requested),
            "calls": rows,
        },
    )


if __name__ == "__main__":
    main()
