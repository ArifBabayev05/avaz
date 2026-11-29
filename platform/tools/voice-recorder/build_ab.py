"""Collect the blind A/B sample sets: work/ab/systems.json = {system: {sentence_key: wav_path}} plus sentence texts.
Every system synthesised the same test_sentences.txt (key t00..t09) and dialogue_sentences.txt (d00..d09) with the
owner's reference voice. Re-run after adding a system (the A/B server reloads the file on every request).
Systems come from the hard-coded SETS/LONG below plus work/ab/registry.json ({system: {"t": dir, "d": dir, "l": dir}},
repo-relative or absolute dirs of NN.wav), which scripts/local/tts_eval_suite.py fills. A system needs >= MIN_CLIPS
clips to be listed. On a name clash the hard-coded entry wins while it has >= MIN_CLIPS clips (the existing systems never
change); a hard-coded name whose dirs do not exist (yet), e.g. chatterbox-v3-dpo, is taken from the registry instead.
Malformed registry entries are skipped with a warning; an unreadable registry aborts without touching systems.json.
systems.json is replaced atomically and only when its content changes.
Usage: python3 tools/voice-recorder/build_ab.py [--dry-run] [--registry work/ab/registry.json] [--out work/ab/systems.json]
"""
import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
EVAL = ROOT / "work" / "tts-eval"
CODE = ROOT / "training" / "tts" / "chatterbox"
SETS = {  # system -> (test dir, dialogue dir); dirs hold NN.wav
    "chatterbox-v2": (EVAL / "az-t3-v2-step2250" / "arif", EVAL / "dialogue-v2-2250" / "arif"),
    "chatterbox-v3": (EVAL / "az-t3-v3-step2250" / "arif", EVAL / "dialogue-v3-2250-retry" / "arif"),
    "chatterbox-v4": (EVAL / "az-t3-v4-step10000" / "arif", EVAL / "dialogue-v4-10000" / "arif"),
    "voxcpm2-pilot": (EVAL / "pilot-voxcpm2" / "samples" / "test_sentences", EVAL / "pilot-voxcpm2" / "samples" / "dialogue_sentences"),
    "chatterbox-v3-dpo": (EVAL / "az-t3-v3-dpo-best" / "arif", EVAL / "dialogue-v3-dpo" / "arif"),
    "voxcpm2-full": (EVAL / "voxcpm2-az-v1" / "test_sentences", EVAL / "voxcpm2-az-v1" / "dialogue_sentences"),
    "chatterbox-v3-expr": (EVAL / "none", EVAL / "none"),
    # chatterbox-v3-expr-slow (WSOLA tempo 0.9) retired 2026-10-13: lost 0/7, owner: "too slow, echoey"
    "chatterbox-v3-expr65": (EVAL / "none", EVAL / "none"),  # long passages, exaggeration 0.65 (more intonation?)
    "chatterbox-v4-expr": (EVAL / "none", EVAL / "none"),    # v4 (225 h) at exaggeration 0.5  # long passages only, exaggeration 0.5 (owner: "no intonation")
}

LONG = {  # 8 long passages (2-4 sentences); Chatterbox: per-sentence synthesis joined (scripts/local/tts_long_set.sh)
    "chatterbox-v2": EVAL / "long-az-t3-v2" / "arif",
    "chatterbox-v3": EVAL / "long-az-t3-v3" / "arif",
    "chatterbox-v4": EVAL / "long-az-t3-v4" / "arif",
    "voxcpm2-pilot": EVAL / "pilot-voxcpm2" / "samples" / "long_sentences",
    "chatterbox-v3-expr": EVAL / "long-az-t3-v3-ex05" / "arif",
    "chatterbox-v3-expr65": EVAL / "long-az-t3-v3-ex065" / "arif",
    "chatterbox-v4-expr": EVAL / "long-az-t3-v4-ex05" / "arif",
    "voxcpm2-full": EVAL / "voxcpm2-az-v1" / "long_sentences",
}
REGISTRY = ROOT / "work" / "ab" / "registry.json"  # written by scripts/local/tts_eval_suite.py
SYSTEMS = ROOT / "work" / "ab" / "systems.json"    # read by tools/voice-recorder/server.py on every request
MIN_CLIPS = 8  # a system with fewer clips is not offered in the A/B


def warn(msg: str) -> None:
    print(f"build_ab: {msg}", file=sys.stderr, flush=True)


def clips(tdir, ddir, ldir) -> dict:
    """{t00..t09, d00..d09, l00..l09: str(wav path)} for the NN.wav files that exist in the given dirs (None = no set)."""
    files = {}
    for prefix, d in (("t", tdir), ("d", ddir), ("l", ldir)):
        if d is None:
            continue
        for i in range(10):
            p = Path(d) / f"{i:02d}.wav"
            if p.exists():
                files[f"{prefix}{i:02d}"] = str(p)
    return files


def hardcoded(system: str) -> tuple | None:
    """(test dir, dialogue dir, long dir or None) of a hard-coded system, None when the name is not hard-coded."""
    if system not in SETS and system not in LONG:
        return None
    tdir, ddir = SETS.get(system, (None, None))
    return tdir, ddir, LONG.get(system)


def load_registry(path: Path = REGISTRY) -> dict:
    """{system: (t dir, d dir, l dir)} from the registry; malformed entries are skipped with a warning. An unreadable
    file raises SystemExit: rebuilding without it would silently drop registered systems from the running A/B."""
    if not path.is_file():
        return {}
    try:
        reg = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        raise SystemExit(f"build_ab: cannot read {path} ({e}); systems.json left unchanged") from e
    if not isinstance(reg, dict):
        raise SystemExit(f"build_ab: {path} is not a JSON object; systems.json left unchanged")
    out = {}
    for system, dirs in reg.items():
        if not isinstance(dirs, dict) or not dirs or not all(k in ("t", "d", "l") and (v is None or isinstance(v, str))
                                                             for k, v in dirs.items()):
            warn(f"registry entry {system!r} skipped: expected {{\"t\"|\"d\"|\"l\": dir}}, got {dirs!r}"[:300])
            continue
        out[system] = tuple(ROOT / dirs[k] if dirs.get(k) else None for k in ("t", "d", "l"))  # ROOT / abs = abs
    return out


def sources(registry: Path = REGISTRY) -> dict:
    """system -> (test dir, dialogue dir, long dir or None): hard-coded SETS/LONG first, then the registry."""
    out = {system: (tdir, ddir, LONG.get(system)) for system, (tdir, ddir) in SETS.items()}
    for system, dirs in load_registry(registry).items():
        if system in out or system in LONG:
            n = len(clips(*hardcoded(system)))
            if n >= MIN_CLIPS:
                warn(f"registry entry {system} ignored: the hard-coded entry has {n} clips (pick another --name)")
                continue
        out[system] = dirs
    return out


def build(registry: Path = REGISTRY) -> dict:
    texts = {}
    for prefix, name in (("t", "test_sentences.txt"), ("d", "dialogue_sentences.txt"), ("l", "long_sentences.txt")):
        for i, line in enumerate(l.strip() for l in (CODE / name).read_text(encoding="utf-8").splitlines() if l.strip()):
            texts[f"{prefix}{i:02d}"] = line
    systems = {}
    for system, dirs in sources(registry).items():
        files = clips(*dirs)
        if len(files) >= MIN_CLIPS:
            systems[system] = files
    return {"texts": texts, "systems": systems}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dry-run", action="store_true", help="print the system clip counts, write nothing")
    ap.add_argument("--registry", type=Path, default=REGISTRY)
    ap.add_argument("--out", type=Path, default=SYSTEMS)
    args = ap.parse_args()
    out = build(args.registry)
    text = json.dumps(out, ensure_ascii=False, indent=1)
    if not args.dry_run:
        dest = args.out
        old = dest.read_text(encoding="utf-8") if dest.is_file() else None
        if text != old:  # atomic replace: the running A/B server reads this file on every request
            dest.parent.mkdir(parents=True, exist_ok=True)
            tmp = dest.with_name(f".{dest.name}.{os.getpid()}.tmp")
            tmp.write_text(text, encoding="utf-8")
            os.replace(tmp, dest)
    print({s: len(f) for s, f in out["systems"].items()})


if __name__ == "__main__":
    main()
