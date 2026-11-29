from __future__ import annotations

import argparse
import json
import wave
from pathlib import Path

import numpy as np

from azcall.audio import decode_audio


def _normalize(samples: np.ndarray, *, target_peak: float = 0.72) -> np.ndarray:
    signal = samples.astype(np.float32)
    signal -= float(np.mean(signal))
    reference = float(np.percentile(np.abs(signal), 99.5))
    if reference <= 1e-6:
        return np.zeros_like(samples, dtype=np.int16)
    gain = min(target_peak * 32767.0 / reference, 4.0)
    return np.clip(np.rint(signal * gain), -32768, 32767).astype("<i2")


def _preemphasis(samples: np.ndarray, coefficient: float = 0.93) -> np.ndarray:
    signal = samples.astype(np.float32)
    emphasized = np.empty_like(signal)
    emphasized[0] = signal[0]
    emphasized[1:] = signal[1:] - coefficient * signal[:-1]
    return _normalize(emphasized)


def _write_wav(path: Path, samples: np.ndarray, sample_rate: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as output:
        output.setnchannels(1)
        output.setsampwidth(2)
        output.setframerate(sample_rate)
        output.writeframes(samples.astype("<i2", copy=False).tobytes())


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Create deterministic telephony preprocessing A/B WAVs"
    )
    parser.add_argument("--packet", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--calls", nargs="+", required=True)
    args = parser.parse_args()

    packet = Path(args.packet).resolve()
    output = Path(args.output_dir).resolve()
    manifest = json.loads((packet / "tasks.json").read_text(encoding="utf-8"))
    selected = set(args.calls)
    known = {str(call["call_id"]): call for call in manifest.get("calls", [])}
    missing = sorted(selected - set(known))
    if missing:
        parser.error(f"Unknown call IDs: {', '.join(missing)}")

    rows: list[dict] = []
    for call_id in sorted(selected):
        call = known[call_id]
        decoded = decode_audio(packet / str(call["audio_file"]))
        samples = decoded.samples
        if samples.ndim == 2:
            samples = np.rint(samples.astype(np.float32).mean(axis=1)).astype("<i2")
        variants = {
            "level": _normalize(samples),
            "preemphasis": _preemphasis(samples),
        }
        for name, transformed in variants.items():
            path = output / name / f"{call_id}.wav"
            _write_wav(path, transformed, decoded.sample_rate)
            rows.append(
                {
                    "call_id": call_id,
                    "variant": name,
                    "source_id": call["source_id"],
                    "audio_file": path.relative_to(output).as_posix(),
                }
            )

    output.mkdir(parents=True, exist_ok=True)
    (output / "manifest.json").write_text(
        json.dumps({"schema_version": 1, "variants": rows}, indent=2),
        encoding="utf-8",
    )
    print(json.dumps({"call_count": len(selected), "variant_count": len(rows)}))


if __name__ == "__main__":
    main()
