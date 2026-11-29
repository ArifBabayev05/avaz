from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
import time
import wave
from pathlib import Path


def _named_directory(value: str) -> tuple[str, Path]:
    name, separator, raw_path = value.partition("=")
    if not separator or not name.strip() or not raw_path.strip():
        raise argparse.ArgumentTypeError("Expected NAME=DIRECTORY")
    return name.strip(), Path(raw_path.strip()).resolve()


def _read_audio(path: Path, np, resample_poly):
    with wave.open(str(path), "rb") as stream:
        channels = stream.getnchannels()
        width = stream.getsampwidth()
        rate = stream.getframerate()
        frames = stream.readframes(stream.getnframes())
    if width != 2 or channels != 1:
        raise ValueError(f"Expected mono 16-bit PCM audio: {path}")
    audio = np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0
    if rate != 16000:
        divisor = math.gcd(rate, 16000)
        audio = resample_poly(audio, 16000 // divisor, rate // divisor).astype(
            np.float32
        )
    return audio


def _file_source_id(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()[:16]


def _resolve_audio(packet: Path, task: dict) -> Path:
    """Resolve packet audio, including provenance-only selector-union packets."""
    direct = (packet / str(task["audio_file"])).resolve()
    if direct.is_file():
        audio = direct
    else:
        provenance = task.get("selector_union_provenance") or {}
        source_packet_value = str(provenance.get("packet") or "").strip()
        source_call_id = str(provenance.get("source_call_id") or "").strip()
        if not source_packet_value or not source_call_id:
            raise FileNotFoundError(direct)
        source_packet = Path(source_packet_value).resolve()
        manifest = json.loads(
            (source_packet / "tasks.json").read_text(encoding="utf-8")
        )
        source_task = next(
            (
                row
                for row in manifest.get("calls", [])
                if str(row.get("call_id")) == source_call_id
            ),
            None,
        )
        if source_task is None:
            raise ValueError(
                f"Unknown provenance call {source_call_id} in {source_packet}"
            )
        audio = (source_packet / str(source_task["audio_file"])).resolve()
        if not audio.is_file():
            raise FileNotFoundError(audio)

    expected_source_id = str(task.get("source_id") or "").strip()
    if expected_source_id and _file_source_id(audio) != expected_source_id:
        raise ValueError(f"Packet source_id mismatch for {task['call_id']}")
    return audio


def _ctc_text(text: str) -> str:
    _original, rendered, _origins = _ctc_units(text)
    return " ".join(rendered)


def _ctc_units(text: str) -> tuple[list[str], list[str], list[int]]:
    from azcall.hybrid_stt import _number_words
    from azcall.quality import normalized_words

    original = normalized_words(text)
    rendered: list[str] = []
    origins: list[int] = []
    for index, word in enumerate(original):
        if word.isdigit():
            words = _number_words(word)
        else:
            words = [re.sub(r"[^a-zəöüğçşı]", "", word)]
        for rendered_word in words:
            if rendered_word:
                rendered.append(rendered_word)
                origins.append(index)
    return original, rendered, origins


def _evaluation_token_scores(
    text: str,
    original_words: list[str],
    word_scores: list[float | None],
) -> list[float | None]:
    from azcall.evaluation import evaluation_words

    if len(original_words) != len(word_scores):
        raise ValueError("Original words and acoustic scores must have equal lengths")
    # Numeric canonicalization is context-sensitive: "on bir" becomes 11,
    # while canonicalizing "on" and "bir" independently would produce 101.
    # Numeric selector slots are protected elsewhere, so expose no acoustic
    # confidence for them and align ordinary words monotonically.
    scores: list[float | None] = []
    source_index = 0
    for token in evaluation_words(text):
        if token.startswith("num:"):
            scores.append(None)
            continue
        match = next(
            (
                index
                for index in range(source_index, len(original_words))
                if original_words[index] == token
            ),
            None,
        )
        if match is None:
            scores.append(None)
            continue
        scores.append(word_scores[match])
        source_index = match + 1
    return scores


def _candidate_text(result: dict) -> str:
    """Render candidate text with explicit segment boundaries for scoring."""
    segments = result.get("transcript", {}).get("segments", [])
    texts = [str(segment.get("text", "")).strip() for segment in segments]
    rendered = " ".join(text for text in texts if text)
    if rendered:
        return rendered
    from azcall.transcript_adjudicator import result_text

    return result_text(result)


def _forced_word_scores(*, emissions, processor, text: str, torch, forced_align):
    original, rendered, origins = _ctc_units(text)
    if not rendered:
        return [None] * len(original), [], []

    delimiter = processor.tokenizer.word_delimiter_token_id
    labels: list[int] = []
    label_origins: list[int | None] = []
    for word_index, (word, origin) in enumerate(zip(rendered, origins)):
        if word_index:
            labels.append(delimiter)
            label_origins.append(None)
        word_labels = processor.tokenizer(
            word, add_special_tokens=False
        ).input_ids
        labels.extend(word_labels)
        label_origins.extend([origin] * len(word_labels))
    if not labels or len(labels) > emissions.shape[1]:
        return [None] * len(original), labels, label_origins

    targets = torch.tensor([labels], dtype=torch.long, device=emissions.device)
    alignment, path_scores = forced_align(
        emissions,
        targets,
        blank=processor.tokenizer.pad_token_id,
    )
    path = alignment[0].tolist()
    scores = path_scores[0].tolist()
    blank = processor.tokenizer.pad_token_id
    target_scores: list[float] = []
    frame = 0
    while frame < len(path):
        label = path[frame]
        if label == blank:
            frame += 1
            continue
        end = frame + 1
        while end < len(path) and path[end] == label:
            end += 1
        target_scores.append(sum(scores[frame:end]) / (end - frame))
        frame = end
    if len(target_scores) != len(labels):
        return [None] * len(original), labels, label_origins

    grouped: list[list[float]] = [[] for _word in original]
    for origin, score in zip(label_origins, target_scores):
        if origin is not None:
            grouped[origin].append(score)
    word_scores = [
        round(math.exp(sum(values) / len(values)), 6) if values else None
        for values in grouped
    ]
    return (
        _evaluation_token_scores(text, original, word_scores),
        labels,
        label_origins,
    )


def _configure_transformers_bridge(
    *, torch, transformers_site: Path | None, compatibility_site: Path | None
) -> None:
    """Reuse a CUDA Torch venv with Transformers installed in another venv."""
    if transformers_site is None:
        return

    # Import compiled dependencies from the active CUDA venv before hiding its
    # incompatible Hugging Face package metadata.
    import scipy  # noqa: F401

    active_site = str(Path(torch.__file__).resolve().parent.parent)
    sys.path[:] = [path for path in sys.path if Path(path).resolve() != Path(active_site)]
    if compatibility_site is not None:
        sys.path.insert(0, str(compatibility_site))

    # Transformers uses the third-party regex API for tokenizers. Wav2Vec2's
    # local vocabulary only needs the stdlib-compatible subset.
    sys.modules.setdefault("regex", re)
    import huggingface_hub  # noqa: F401
    import tokenizers  # noqa: F401

    sys.path.insert(0, str(transformers_site))


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Score cached transcript candidates with a local CTC acoustic model"
    )
    parser.add_argument("--packet", required=True)
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--adapter")
    parser.add_argument(
        "--candidate-set", action="append", type=_named_directory, required=True
    )
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--calls", nargs="+")
    parser.add_argument(
        "--transformers-site",
        help="Optional site-packages containing Transformers for a split CUDA venv",
    )
    parser.add_argument(
        "--compatibility-site",
        help="Optional same-Python site-packages containing tokenizers/huggingface_hub",
    )
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    import numpy as np
    import torch
    import torch.nn.functional as functional
    from scipy.signal import resample_poly

    from azcall.ctc_alignment import forced_align_log_probs

    transformers_site = (
        Path(args.transformers_site).resolve() if args.transformers_site else None
    )
    compatibility_site = (
        Path(args.compatibility_site).resolve() if args.compatibility_site else None
    )
    _configure_transformers_bridge(
        torch=torch,
        transformers_site=transformers_site,
        compatibility_site=compatibility_site,
    )
    import transformers

    if transformers_site is not None:
        # These optional integrations are irrelevant for Wav2Vec2 inference and
        # may belong to the other Python ABI in a split environment.
        transformers.utils.import_utils._sklearn_available = False
        transformers.utils.import_utils._librosa_available = False
        transformers.utils.import_utils._torchvision_available = False
    from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor

    packet = Path(args.packet).resolve()
    model_dir = Path(args.model_dir).resolve()
    adapter = (
        Path(args.adapter).resolve() if args.adapter else model_dir / "adapter.az.pt"
    )
    tasks = json.loads((packet / "tasks.json").read_text(encoding="utf-8"))["calls"]
    if args.calls:
        selected = set(args.calls)
        tasks = [task for task in tasks if str(task["call_id"]) in selected]
        missing = sorted(selected - {str(task["call_id"]) for task in tasks})
        if missing:
            raise ValueError(f"Unknown packet calls: {missing}")
    processor = Wav2Vec2Processor.from_pretrained(model_dir, local_files_only=True)
    model = Wav2Vec2ForCTC.from_pretrained(model_dir, local_files_only=True)
    if adapter.is_file():
        model.load_state_dict(
            torch.load(adapter, map_location="cpu", weights_only=True), strict=False
        )
    dtype = torch.float16 if args.device.startswith("cuda") else torch.float32
    model.to(device=args.device, dtype=dtype).eval()

    rows = []
    started = time.time()
    for index, task in enumerate(tasks, start=1):
        call_id = str(task["call_id"])
        audio_path = _resolve_audio(packet, task)
        audio = _read_audio(audio_path, np, resample_poly)
        inputs = processor(audio, sampling_rate=16000, return_tensors="pt")
        model_inputs = {
            "input_values": inputs.input_values.to(args.device, dtype=dtype)
        }
        if "attention_mask" in inputs:
            model_inputs["attention_mask"] = inputs.attention_mask.to(args.device)
        with torch.inference_mode():
            logits = model(**model_inputs).logits.float()
        emissions = logits.log_softmax(dim=-1)
        log_probabilities = emissions.transpose(0, 1)
        input_lengths = torch.tensor([logits.shape[1]], device=args.device)
        scores = {}
        word_scores = {}
        for name, directory in args.candidate_set:
            result = json.loads(
                (directory / f"{call_id}.json").read_text(encoding="utf-8")
            )
            candidate_text = _candidate_text(result)
            normalized = _ctc_text(candidate_text)
            words, _labels, _label_origins = _forced_word_scores(
                emissions=emissions,
                processor=processor,
                text=candidate_text,
                torch=torch,
                forced_align=forced_align_log_probs,
            )
            word_scores[name] = words
            labels = processor.tokenizer(
                normalized, add_special_tokens=False
            ).input_ids
            if not labels or len(labels) > logits.shape[1]:
                scores[name] = None
                continue
            # PyTorch does not implement CTC loss on Apple MPS. The expensive
            # encoder stays on the requested accelerator; this small scoring
            # reduction is deterministic on CPU for every device.
            cpu_log_probabilities = log_probabilities.cpu()
            targets = torch.tensor(labels, dtype=torch.long)
            target_lengths = torch.tensor([len(labels)])
            cpu_input_lengths = input_lengths.cpu()
            loss = functional.ctc_loss(
                cpu_log_probabilities,
                targets,
                cpu_input_lengths,
                target_lengths,
                blank=model.config.pad_token_id,
                reduction="mean",
                zero_infinity=True,
            )
            scores[name] = round(float(loss.item()), 6)
        rows.append(
            {
                "call_id": call_id,
                "source_id": str(task["source_id"]),
                "scores": scores,
                "word_scores": word_scores,
            }
        )
        print(f"[{index}/{len(tasks)}] {call_id}", flush=True)

    report = {
        "schema_version": 2,
        "model": model_dir.name,
        "adapter": adapter.name if adapter.is_file() else None,
        "candidate_names": [name for name, _directory in args.candidate_set],
        "clip_count": len(rows),
        "elapsed_sec": round(time.time() - started, 3),
        "calls": rows,
    }
    destination = Path(args.output).resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    temporary.write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    temporary.replace(destination)
    print(json.dumps({key: report[key] for key in report if key != "calls"}))


if __name__ == "__main__":
    main()
