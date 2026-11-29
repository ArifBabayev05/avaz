"""Small, model-free guards for text-feature recipes and honest validation splits."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path


def text_for_tokenizer(text: str, normalizer, *, fix_dotless_i: bool) -> str:
    from cb_models import chatterbox_text
    return normalizer(chatterbox_text(text) if fix_dotless_i else text)


def ensure_feature_recipe(feature_dir: Path, manifest: Path, *, language: str, fix_dotless_i: bool) -> dict:
    recipe = {"schema": 1, "manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
              "language_token": language, "fix_dotless_i": fix_dotless_i}
    path = feature_dir/"feature_recipe.json"
    if path.exists():
        previous = json.loads(path.read_text())
        if any(previous.get(k) != v for k, v in recipe.items()):
            raise ValueError("feature recipe changed; use a fresh --feature-dir instead of mixing text tokens")
        return previous
    has_legacy = next(feature_dir.glob("*.pt"), None) is not None
    if has_legacy and fix_dotless_i:
        raise ValueError("unmarked legacy features use old tokenization; choose a fresh --feature-dir for the ı fix")
    recipe["provenance"] = "unverified_legacy" if has_legacy else "fresh"
    path.write_text(json.dumps(recipe, indent=2)+"\n", encoding="utf-8")
    return recipe


def partition_rows(rows: list[dict], repeat: dict[str, int], source_repeat: dict[str, int] | None = None) -> tuple[list[str], list[str]]:
    source_repeat = source_repeat or {}
    ids = [r["id"] for r in rows]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate clip IDs in feature manifest")
    if any(k < 1 for k in [*repeat.values(), *source_repeat.values()]):
        raise ValueError("speaker oversampling must be positive")
    training_sources = {r.get("source") for r in rows if r["split"] == "train"}
    if source_repeat.keys()-training_sources:
        raise ValueError("oversampled source has no training examples")
    train = [r["id"] for r in rows if r["split"] == "train"
             for _ in range(repeat.get(r["speaker"], 1)*source_repeat.get(r.get("source"), 1))]
    val = [r["id"] for r in rows if r["split"] == "val"]
    if not train or not val:
        raise ValueError("need separate nonempty train and val features; training examples cannot substitute for validation")
    return train, val


def speech_training_ids(tokens: list[int], *, start_token: int, stop_token: int,
                        max_len: int, recipe: str = 'bos-v1') -> list[int]:
    """Match T3 inference's externally supplied BOS without changing cached features.

    precompute_tokens stores content+EOS. T3.forward does NOT prepend BOS, while
    inference initializes speech with BOS. Teacher-forcing must therefore use
    BOS+content+EOS so shifted labels include the first content token too.
    """
    if recipe=='legacy-no-bos':return list(tokens[:max_len])
    if recipe!='bos-v1':raise ValueError('unknown speech sequence recipe')
    raw=list(tokens)
    if (not raw or raw[-1]!=stop_token or raw.count(stop_token)!=1
            or any(type(t) is not int or t<0 or t>=min(start_token,stop_token) for t in raw[:-1])):
        raise ValueError('bos-v1 expects raw content tokens followed by exactly one EOS, without BOS')
    if len(raw)<2:raise ValueError('need at least one content token before EOS')
    if len(raw)+1>max_len:
        raise ValueError('BOS+content+EOS exceeds max speech length; curate or increase budget, do not silently truncate')
    return [start_token,*raw]


def validate_training_sequence_resume(out: Path, recipe: str) -> None:
    """Never silently resume a legacy run with a changed supervision alignment."""
    path=out/'run_config.json'
    if path.exists():
        previous=json.loads(path.read_text()).get('speech_sequence_recipe','legacy-no-bos')
        if previous!=recipe:
            raise ValueError('speech sequence recipe changed; preserve the old run and choose a fresh output directory')
