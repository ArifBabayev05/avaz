from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torchaudio
from speechbrain.inference.separation import SepformerSeparation


DEFAULT_MODEL = "speechbrain/sepformer-whamr"


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Separate two-speaker Gold clips with a pretrained SepFormer model"
    )
    parser.add_argument("--packet", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--calls", nargs="+", required=True)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    packet = Path(args.packet).resolve()
    output_root = Path(args.output_dir).resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    calls = {
        str(call["call_id"]): call
        for call in _read_json(packet / "tasks.json").get("calls", [])
    }
    unknown = sorted(set(args.calls) - set(calls))
    if unknown:
        raise ValueError(f"Unknown calls: {unknown}")

    model = SepformerSeparation.from_hparams(
        source=args.model,
        savedir=str(output_root / "model"),
        run_opts={"device": args.device},
    )
    rows: list[dict] = []
    for index, call_id in enumerate(args.calls, start=1):
        audio_path = packet / str(calls[call_id]["audio_file"])
        samples, sample_rate = sf.read(str(audio_path), dtype="float32", always_2d=True)
        waveform = torch.from_numpy(np.asarray(samples).T).mean(dim=0, keepdim=True)
        if sample_rate != 8000:
            waveform = torchaudio.functional.resample(waveform, sample_rate, 8000)
            sample_rate = 8000

        started = time.time()
        with torch.inference_mode():
            sources = model.separate_batch(waveform.to(args.device))
        elapsed = time.time() - started
        if sources.ndim != 3 or sources.shape[-1] != 2:
            raise ValueError(f"Unexpected separator output shape: {tuple(sources.shape)}")

        call_root = output_root / call_id
        call_root.mkdir(parents=True, exist_ok=True)
        for source_index in range(2):
            source = sources[0, :, source_index].detach().cpu().unsqueeze(0)
            sf.write(
                str(call_root / f"source_{source_index + 1}.wav"),
                source.squeeze(0).numpy(),
                sample_rate,
                subtype="PCM_16",
            )
        row = {
            "call_id": call_id,
            "input": str(audio_path),
            "sample_rate": sample_rate,
            "sample_count": int(sources.shape[1]),
            "elapsed_sec": round(elapsed, 3),
            "device": args.device,
        }
        rows.append(row)
        print(
            f"[{index}/{len(args.calls)}] {call_id}: elapsed={elapsed:.2f}s",
            flush=True,
        )

    (output_root / "summary.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "model": args.model,
                "device": args.device,
                "calls": rows,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
