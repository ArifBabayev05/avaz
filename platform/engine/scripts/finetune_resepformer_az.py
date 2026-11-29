from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torchaudio.functional as audio_functional
from speechbrain.inference.separation import SepformerSeparation


TARGET_SAMPLE_RATE = 8000


@dataclass(frozen=True)
class Recording:
    path: Path
    gender: str
    source_samples: int


def _stable_bucket(value: str) -> int:
    return int(hashlib.sha256(value.encode()).hexdigest()[:8], 16) % 10


def _recordings(tsv: Path, audio_dir: Path, crop_samples: int) -> dict[str, list[Recording]]:
    pools: dict[str, list[Recording]] = {
        "train_male": [],
        "train_female": [],
        "holdout_male": [],
        "holdout_female": [],
    }
    with tsv.open("r", encoding="utf-8", newline="") as stream:
        for row in csv.reader(stream, delimiter="\t"):
            if len(row) < 7 or row[6] not in {"MALE", "FEMALE"}:
                continue
            source_samples = int(row[5])
            minimum_source_samples = math.ceil(crop_samples * 16000 / TARGET_SAMPLE_RATE)
            path = audio_dir / row[1]
            if source_samples < minimum_source_samples or not path.is_file():
                continue
            split = "holdout" if _stable_bucket(row[1]) == 0 else "train"
            pools[f"{split}_{row[6].lower()}"].append(
                Recording(path=path, gender=row[6], source_samples=source_samples)
            )
    for values in pools.values():
        values.sort(key=lambda recording: recording.path.name)
    if any(not values for values in pools.values()):
        raise ValueError("Every gender/split pool must contain usable recordings")
    return pools


def _load_crop(recording: Recording, crop_samples: int, rng: random.Random) -> torch.Tensor:
    samples, sample_rate = sf.read(recording.path, dtype="float32", always_2d=True)
    signal = torch.from_numpy(np.mean(samples, axis=1))
    if sample_rate != TARGET_SAMPLE_RATE:
        signal = audio_functional.resample(signal, sample_rate, TARGET_SAMPLE_RATE)
    if len(signal) < crop_samples:
        signal = torch.nn.functional.pad(signal, (0, crop_samples - len(signal)))
    else:
        start = rng.randint(0, len(signal) - crop_samples)
        signal = signal[start : start + crop_samples]
    signal = signal - signal.mean()
    rms = signal.square().mean().sqrt().clamp_min(1e-5)
    return signal * (0.08 / rms)


def _pair(
    pools: dict[str, list[Recording]],
    *,
    split: str,
    crop_samples: int,
    rng: random.Random,
) -> tuple[torch.Tensor, torch.Tensor, dict]:
    male_pool = pools[f"{split}_male"]
    female_pool = pools[f"{split}_female"]
    if rng.random() < 0.75:
        first = rng.choice(male_pool)
        second = rng.choice(female_pool)
    else:
        pool = rng.choice((male_pool, female_pool))
        first, second = rng.sample(pool, 2)
    first_signal = _load_crop(first, crop_samples, rng)
    second_signal = _load_crop(second, crop_samples, rng)
    relative_db = rng.uniform(-18.0, 18.0)
    first_gain = 10 ** (relative_db / 40)
    second_gain = 10 ** (-relative_db / 40)
    targets = torch.stack(
        (first_signal * first_gain, second_signal * second_gain), dim=-1
    )
    mixture = targets.sum(dim=-1)
    scale = min(1.0, 0.92 / float(mixture.abs().max().clamp_min(1e-6)))
    mixture = mixture * scale
    targets = targets * scale
    return mixture.unsqueeze(0), targets.unsqueeze(0), {
        "first": first.path.name,
        "second": second.path.name,
        "relative_db": round(relative_db, 3),
    }


def _si_snr(estimate: torch.Tensor, reference: torch.Tensor) -> torch.Tensor:
    estimate = estimate - estimate.mean(dim=1, keepdim=True)
    reference = reference - reference.mean(dim=1, keepdim=True)
    projection = (
        (estimate * reference).sum(dim=1, keepdim=True)
        * reference
        / reference.square().sum(dim=1, keepdim=True).clamp_min(1e-8)
    )
    noise = estimate - projection
    return 10 * torch.log10(
        projection.square().sum(dim=1).clamp_min(1e-8)
        / noise.square().sum(dim=1).clamp_min(1e-8)
    )


def _pit_score(estimate: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    direct = (
        _si_snr(estimate[:, :, 0], target[:, :, 0])
        + _si_snr(estimate[:, :, 1], target[:, :, 1])
    ) / 2
    swapped = (
        _si_snr(estimate[:, :, 0], target[:, :, 1])
        + _si_snr(estimate[:, :, 1], target[:, :, 0])
    ) / 2
    return torch.maximum(direct, swapped)


def _evaluate(
    model: SepformerSeparation,
    pools: dict[str, list[Recording]],
    *,
    crop_samples: int,
    pairs: int,
    seed: int,
    device: torch.device,
) -> dict:
    model.mods.masknet.eval()
    rng = random.Random(seed)
    improvements: list[float] = []
    scores: list[float] = []
    with torch.inference_mode():
        for _ in range(pairs):
            mixture, target, _ = _pair(
                pools, split="holdout", crop_samples=crop_samples, rng=rng
            )
            mixture = mixture.to(device)
            target = target.to(device)
            estimate = model.separate_batch(mixture)
            score = _pit_score(estimate, target)
            baseline = _pit_score(mixture.unsqueeze(-1).expand_as(target), target)
            scores.append(float(score.item()))
            improvements.append(float((score - baseline).item()))
    model.mods.masknet.train()
    return {
        "pair_count": pairs,
        "mean_si_snr_db": round(sum(scores) / len(scores), 4),
        "mean_si_snri_db": round(sum(improvements) / len(improvements), 4),
        "min_si_snri_db": round(min(improvements), 4),
        "max_si_snri_db": round(max(improvements), 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tsv", type=Path, required=True)
    parser.add_argument("--audio-dir", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--initial-checkpoint", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--seconds", type=float, default=3.0)
    parser.add_argument("--learning-rate", type=float, default=1e-5)
    parser.add_argument("--validation-pairs", type=int, default=12)
    parser.add_argument("--seed", type=int, default=20260829)
    parser.add_argument("--device", default="mps")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    device = torch.device(args.device)
    crop_samples = round(args.seconds * TARGET_SAMPLE_RATE)
    pools = _recordings(args.tsv, args.audio_dir, crop_samples)
    model = SepformerSeparation.from_hparams(
        source="speechbrain/resepformer-wsj02mix",
        savedir=str(args.model_dir),
        run_opts={"device": str(device)},
        freeze_params=False,
    )
    if args.initial_checkpoint is not None:
        initial = torch.load(
            args.initial_checkpoint, map_location="cpu", weights_only=True
        )
        model.mods.masknet.load_state_dict(initial["masknet"], strict=True)
    for name in ("encoder", "decoder"):
        model.mods[name].eval()
        for parameter in model.mods[name].parameters():
            parameter.requires_grad_(False)
    model.mods.masknet.train()
    optimizer = torch.optim.AdamW(
        model.mods.masknet.parameters(), lr=args.learning_rate, weight_decay=1e-4
    )
    before = _evaluate(
        model,
        pools,
        crop_samples=crop_samples,
        pairs=args.validation_pairs,
        seed=args.seed + 1,
        device=device,
    )
    started = time.perf_counter()
    losses: list[float] = []
    for step in range(1, args.steps + 1):
        mixture, target, pair_metadata = _pair(
            pools, split="train", crop_samples=crop_samples, rng=rng
        )
        mixture = mixture.to(device)
        target = target.to(device)
        optimizer.zero_grad(set_to_none=True)
        estimate = model.separate_batch(mixture)
        loss = -_pit_score(estimate, target).mean()
        if not torch.isfinite(loss):
            raise RuntimeError(f"Non-finite loss at step {step}")
        loss.backward()
        gradient_norm = torch.nn.utils.clip_grad_norm_(
            model.mods.masknet.parameters(), max_norm=5.0
        )
        optimizer.step()
        losses.append(float(loss.item()))
        if step == 1 or step % 10 == 0 or step == args.steps:
            print(
                json.dumps(
                    {
                        "step": step,
                        "loss": round(float(loss.item()), 4),
                        "gradient_norm": round(float(gradient_norm), 4),
                        "elapsed_sec": round(time.perf_counter() - started, 3),
                        "pair": pair_metadata,
                    },
                    ensure_ascii=False,
                ),
                flush=True,
            )
    after = _evaluate(
        model,
        pools,
        crop_samples=crop_samples,
        pairs=args.validation_pairs,
        seed=args.seed + 1,
        device=device,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    result = {
        "schema_version": 1,
        "model_source": "speechbrain/resepformer-wsj02mix",
        "initial_checkpoint": (
            str(args.initial_checkpoint) if args.initial_checkpoint else None
        ),
        "dataset": "google/fleurs",
        "configuration": "az_az",
        "training_split": "train",
        "holdout_policy": "stable 10% filename-hash partition within train split",
        "device": str(device),
        "steps": args.steps,
        "seconds": args.seconds,
        "learning_rate": args.learning_rate,
        "seed": args.seed,
        "pool_sizes": {key: len(value) for key, value in pools.items()},
        "before": before,
        "after": after,
        "mean_training_loss": round(sum(losses) / len(losses), 4),
        "elapsed_sec": round(time.perf_counter() - started, 3),
    }
    torch.save(
        {
            "masknet": {
                key: value.detach().cpu()
                for key, value in model.mods.masknet.state_dict().items()
            },
            "metadata": result,
        },
        args.output,
    )
    args.output.with_suffix(".json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
