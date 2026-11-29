from __future__ import annotations

import argparse
import json
from collections import Counter
from difflib import SequenceMatcher
from pathlib import Path

from azcall.evaluation import evaluation_words


def _words(prediction: dict) -> list[dict]:
    return [
        word
        for segment in prediction.get("transcript", {}).get("segments", [])
        for word in segment.get("words", [])
    ]


def _tokens(words: list[dict]) -> list[str]:
    return evaluation_words(" ".join(str(word.get("text", "")) for word in words))


def _mean_probability(words: list[dict]) -> float:
    probabilities = [
        float(word["probability"])
        for word in words
        if isinstance(word.get("probability"), (int, float))
    ]
    return sum(probabilities) / len(probabilities) if probabilities else 0.0


def _speaker_similarity(words: list[dict]) -> tuple[float, list[int]]:
    by_speaker: dict[str, list[dict]] = {}
    for word in words:
        by_speaker.setdefault(str(word.get("speaker", "unknown")), []).append(word)
    counts = sorted((len(value) for value in by_speaker.values()), reverse=True)
    if len(by_speaker) < 2:
        return 1.0, counts
    two_largest = sorted(by_speaker.values(), key=len, reverse=True)[:2]
    similarity = SequenceMatcher(
        None, _tokens(two_largest[0]), _tokens(two_largest[1])
    ).ratio()
    return similarity, counts


def analyze(*, local: Path, candidate: Path) -> dict:
    local_prediction = json.loads(local.read_text(encoding="utf-8"))
    candidate_prediction = json.loads(candidate.read_text(encoding="utf-8"))
    local_words = _words(local_prediction)
    candidate_words = _words(candidate_prediction)
    local_tokens = _tokens(local_words)
    candidate_tokens = _tokens(candidate_words)
    speaker_similarity, speaker_counts = _speaker_similarity(candidate_words)
    candidate_counts = Counter(candidate_tokens)
    duplicate_tokens = sum(max(0, count - 1) for count in candidate_counts.values())
    return {
        "call_id": candidate.stem,
        "local_word_count": len(local_words),
        "candidate_word_count": len(candidate_words),
        "word_count_ratio": round(len(candidate_words) / max(len(local_words), 1), 4),
        "local_mean_probability": round(_mean_probability(local_words), 4),
        "candidate_mean_probability": round(_mean_probability(candidate_words), 4),
        "probability_delta": round(
            _mean_probability(candidate_words) - _mean_probability(local_words), 4
        ),
        "local_candidate_token_agreement": round(
            SequenceMatcher(None, local_tokens, candidate_tokens).ratio(), 4
        ),
        "candidate_speaker_token_similarity": round(speaker_similarity, 4),
        "candidate_speaker_word_counts": speaker_counts,
        "candidate_speaker_balance": round(
            min(speaker_counts[:2]) / max(speaker_counts[:2])
            if len(speaker_counts) >= 2 and max(speaker_counts[:2])
            else 0.0,
            4,
        ),
        "candidate_duplicate_ratio": round(
            duplicate_tokens / max(len(candidate_tokens), 1), 4
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--local-dir", type=Path, required=True)
    parser.add_argument("--candidate-dir", type=Path, required=True)
    parser.add_argument("--calls", nargs="+")
    args = parser.parse_args()
    calls = args.calls or sorted(path.stem for path in args.candidate_dir.glob("*.json"))
    result = [
        analyze(
            local=args.local_dir / f"{call_id}.json",
            candidate=args.candidate_dir / f"{call_id}.json",
        )
        for call_id in calls
    ]
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
