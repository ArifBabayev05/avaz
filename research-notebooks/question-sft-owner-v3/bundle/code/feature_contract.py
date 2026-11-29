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
