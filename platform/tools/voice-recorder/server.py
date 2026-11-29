"""AzCall voice recorder: a local page for reading Azerbaijani call-center prompts aloud.

Run:  python3 tools/voice-recorder/server.py   then open http://localhost:8765
Stage B (calm operator voice, 2026-10-13): AZCALL_REC_DATASET=owner-voice-v2 AZCALL_REC_PROMPTS=work/datasets/owner-voice-v2/prompts-stageB.jsonl
Recordings land in work/datasets/owner-voice-v1/audio/<speaker>/ with a manifest.jsonl
that training reads directly. "Azure-a göndər" copies the folder to the azcall-data
blob container (raw/owner-voice-v1/) with the signed-in Azure CLI account.
"""
from __future__ import annotations

import base64
import os
import hashlib
import json
import random
import re
import subprocess
import threading
import time
import wave
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
DATASET = os.environ.get("AZCALL_REC_DATASET", "owner-voice-v1")  # Stage B: AZCALL_REC_DATASET=owner-voice-v2
PROMPT_FILE = os.environ.get("AZCALL_REC_PROMPTS")  # optional JSONL of {id, role, text, kind, context}: replaces the built-in list
DATA = ROOT / "work" / "datasets" / DATASET
AUDIO = DATA / "audio"
MANIFEST = DATA / "manifest.jsonl"
SKIPS = DATA / "skips.jsonl"
AZ = Path.home() / ".azure-cli-venv" / "bin" / "az"
STORAGE_ACCOUNT = "azcallmlstorage13197c0ed"
CONTAINER = "azcall-data"
LOCK = threading.Lock()

DIGITS = ["sıfır", "bir", "iki", "üç", "dörd", "beş", "altı", "yeddi", "səkkiz", "doqquz"]
TENS = ["", "on", "iyirmi", "otuz", "qırx", "əlli", "altmış", "yetmiş", "səksən", "doxsan"]
MONTHS = ["yanvar", "fevral", "mart", "aprel", "may", "iyun", "iyul", "avqust",
          "sentyabr", "oktyabr", "noyabr", "dekabr"]
NAMES = ["Aysel", "Rəşad", "Günay", "Elvin", "Nərmin", "Tural", "Ləman", "Orxan", "Səbinə",
         "Kamran", "Fidan", "Ramil", "Aytən", "Murad", "Könül", "Vüsal", "Zəhra", "Elşən"]
SURNAMES = ["Məmmədov", "Əliyeva", "Həsənov", "Quliyeva", "İsmayılov", "Hüseynova",
            "Abbasov", "Nəsirova", "Cəfərov", "Rzayeva", "Kərimov", "Babayeva"]
STREETS = ["Nizami", "Füzuli", "Azadlıq prospekti", "Həsən bəy Zərdabi", "Nərimanov",
           "Səməd Vurğun", "Bakıxanov", "Tbilisi prospekti", "Ataturk prospekti"]


def number_words(value: int) -> str:
    if value < 10:
        return DIGITS[value]
    if value < 100:
        tens, ones = divmod(value, 10)
        return TENS[tens] + (" " + DIGITS[ones] if ones else "")
    if value < 1000:
        hundreds, rest = divmod(value, 100)
        head = "yüz" if hundreds == 1 else f"{DIGITS[hundreds]} yüz"
        return head + (" " + number_words(rest) if rest else "")
    thousands, rest = divmod(value, 1000)
    head = "min" if thousands == 1 else f"{number_words(thousands)} min"
    return head + (" " + number_words(rest) if rest else "")


def phone_words(rng: random.Random) -> str:
    prefix = rng.choice(["050", "051", "055", "070", "077", "099", "010", "012"])
    groups = [rng.randint(100, 999), rng.randint(0, 99), rng.randint(0, 99)]
    spoken_prefix = "sıfır " + number_words(int(prefix))
    spoken = [number_words(groups[0])] + [
        ("sıfır " + DIGITS[g]) if g < 10 else number_words(g) for g in groups[1:]
    ]
    return ", ".join([spoken_prefix] + spoken)


def drill_prompts(count: int = 1500, seed: int = 20261005) -> list[dict]:
    rng = random.Random(seed)
    templates = [
        lambda: ("customer", f"Nömrəm {phone_words(rng)}."),
        lambda: ("operator", f"Nömrənizi təkrarlayıram: {phone_words(rng)}, düzdür?"),
        lambda: ("customer", f"Kartın son dörd rəqəmi {' '.join(DIGITS[rng.randint(0, 9)] for _ in range(4))}."),
        lambda: ("operator", f"Borcunuz {number_words(rng.randint(2, 950))} manat {number_words(rng.randint(1, 99))} qəpikdir."),
        lambda: ("customer", f"Ödənişi {number_words(rng.randint(1, 28))} {rng.choice(MONTHS)} etmişəm."),
        lambda: ("operator", f"Sifariş nömrəniz {number_words(rng.randint(1000, 99999))}, yazın zəhmət olmasa."),
        lambda: ("customer", f"Adım {rng.choice(NAMES)}, soyadım {rng.choice(SURNAMES)}."),
        lambda: ("customer", f"Ünvan {rng.choice(STREETS)} küçəsi, ev {number_words(rng.randint(1, 180))}, mənzil {number_words(rng.randint(1, 120))}."),
        lambda: ("operator", f"Usta sabah saat {number_words(rng.randint(9, 18))} ilə {number_words(rng.randint(10, 20))} arası gələcək."),
        lambda: ("customer", f"Hə, bir dəqiqə... yazıram. {number_words(rng.randint(10, 99))}, {number_words(rng.randint(10, 99))}, {number_words(rng.randint(10, 99))}."),
    ]
    prompts = []
    for index in range(count):
        role, text = rng.choice(templates)()
        prompts.append({"id": f"drill-{index:04d}", "role": role, "text": text, "kind": "number_drill"})
    return prompts


def dialogue_prompts() -> list[dict]:
    prompts: list[dict] = []
    files = sorted(DATA.glob("prompt-dialogues*.json")) + [
        ROOT / "work" / "datasets" / "azure-tts-dialogues-smoke-v1" / "dialogues.json"]
    for path in files:
        if not path.is_file():
            continue
        for dialogue in json.loads(path.read_text(encoding="utf-8")).get("dialogues", []):
            for index, turn in enumerate(dialogue["turns"]):
                prompts.append({
                    "id": f"{dialogue['dialogue_id']}-t{index + 1:02d}",
                    "role": turn["role"],
                    "text": turn["text"],
                    "kind": "dialogue_turn",
                    "context": [t["text"] for t in dialogue["turns"][max(0, index - 1):index]],
                })
    return prompts


def all_prompts() -> list[dict]:
    if PROMPT_FILE:
        return read_jsonl(Path(PROMPT_FILE))
    dialogues = dialogue_prompts()
    drills = drill_prompts()
    # Interleave: two dialogue turns, then one number drill.
    mixed: list[dict] = []
    while dialogues or drills:
        mixed.extend(dialogues[:2]); dialogues = dialogues[2:]
        mixed.extend(drills[:1]); drills = drills[1:]
    return mixed


def read_jsonl(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def safe_speaker(value: str) -> str:
    slug = re.sub(r"[^a-z0-9_-]+", "-", value.strip().lower()).strip("-")
    return slug[:32] or "owner"


def stats(speaker: str) -> dict:
    rows = read_jsonl(MANIFEST)
    mine = [row for row in rows if row["speaker"] == speaker]
    return {
        "speaker": speaker,
        "clips": len(mine),
        "minutes": round(sum(row["duration"] for row in mine) / 60, 1),
        "all_clips": len(rows),
        "all_minutes": round(sum(row["duration"] for row in rows) / 60, 1),
        "speakers": sorted({row["speaker"] for row in rows}),
    }


def next_prompt(speaker: str) -> dict | None:
    done = {row["prompt_id"] for row in read_jsonl(MANIFEST) if row["speaker"] == speaker}
    done |= {row["prompt_id"] for row in read_jsonl(SKIPS) if row["speaker"] == speaker}
    for prompt in all_prompts():
        if prompt["id"] not in done:
            return prompt
    return None


def save_recording(payload: dict) -> dict:
    speaker = safe_speaker(payload.get("speaker", ""))
    if not payload.get("consent"):
        raise ValueError("Razılıq qeyd olunmayıb")
    audio = base64.b64decode(payload["wav_base64"])
    if len(audio) < 16000:
        raise ValueError("Yazı çox qısadır")
    digest = hashlib.sha1(audio).hexdigest()[:12]
    relative = Path("audio") / speaker / f"{payload['prompt_id']}-{digest}.wav"
    path = DATA / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(audio)
    with wave.open(str(path)) as handle:
        duration = handle.getnframes() / handle.getframerate()
    text = " ".join(str(payload.get("text", "")).split())
    row = {
        "audio": f"{DATASET}/{relative.as_posix()}",
        "text": text,
        "source": DATASET,
        "speaker": speaker,
        "role": payload.get("role"),
        "prompt_id": payload["prompt_id"],
        "kind": payload.get("kind"),
        "edited": bool(payload.get("edited")),
        # Hold one speaker-independent slice out for validation.
        "split": "validation" if int(digest, 16) % 20 == 0 else "train",
        "duration": round(duration, 3),
        "recorded_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "consent": True,
    }
    with LOCK, MANIFEST.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    return stats(speaker)


def undo_last(speaker: str) -> dict:
    with LOCK:
        rows = read_jsonl(MANIFEST)
        for index in range(len(rows) - 1, -1, -1):
            if rows[index]["speaker"] == speaker:
                removed = rows.pop(index)
                (DATA / removed["audio"].removeprefix(f"{DATASET}/")).unlink(missing_ok=True)
                MANIFEST.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
                break
    return stats(speaker)


def sync_to_azure() -> dict:
    command = [str(AZ), "storage", "blob", "upload-batch", "--account-name", STORAGE_ACCOUNT,
               "--destination", CONTAINER, "--destination-path", f"raw/{DATASET}",
               "--source", str(DATA), "--pattern", "*", "--overwrite", "true",
               "--auth-mode", "login", "--only-show-errors", "-o", "none"]
    result = subprocess.run(command, capture_output=True, text=True, timeout=1800)
    if result.returncode != 0:
        raise RuntimeError(result.stderr.strip()[-400:] or "upload failed")
    return {"synced": True, "at": time.strftime("%H:%M:%S")}


# ---------------------------------------------------------------- blind A/B listening test (2026-10-13)
AB_DIR = ROOT / "work" / "ab"
AB_SYSTEMS = AB_DIR / "systems.json"   # built by tools/voice-recorder/build_ab.py
AB_VOTES = AB_DIR / "votes.jsonl"
AB_PENDING: dict[str, dict] = {}       # token -> {"sentence", "a", "b"}; system names never reach the page


def ab_load() -> dict:
    return json.loads(AB_SYSTEMS.read_text(encoding="utf-8")) if AB_SYSTEMS.is_file() else {"texts": {}, "systems": {}}


def ab_stats() -> dict:
    votes = read_jsonl(AB_VOTES)
    table: dict[str, dict] = {}
    for v in votes:
        for side in ("a", "b"):
            t = table.setdefault(v[side], {"wins": 0, "losses": 0, "ties": 0})
            if v["choice"] == "tie":
                t["ties"] += 1
            elif v["choice"] == side:
                t["wins"] += 1
            else:
                t["losses"] += 1
    for t in table.values():
        n = t["wins"] + t["losses"] + t["ties"]
        t["score"] = round((t["wins"] + 0.5 * t["ties"]) / n, 3) if n else None
        t["n"] = n
    return {"votes": len(votes), "systems": table}


def ab_next(only: set[str] | None = None) -> dict | None:
    """only: restrict the pairs to these systems (/ab?only=a,b,c - a focused decision, e.g. product vs candidates)."""
    data = ab_load()
    systems = data["systems"]
    if only:
        systems = {k: v for k, v in systems.items() if k in only}
    if len(systems) < 2:
        return None
    counts: dict[tuple, int] = {}
    for v in read_jsonl(AB_VOTES):
        key = tuple(sorted((v["a"], v["b"])))
        counts[key] = counts.get(key, 0) + 1
    names = sorted(systems)
    pairs = [(x, y) for i, x in enumerate(names) for y in names[i + 1:] if set(systems[x]) & set(systems[y])]  # only pairs that share a text
    if not pairs:
        return None
    rng = random.Random()
    least = min(counts.get(pr, 0) for pr in pairs)
    pair = rng.choice([pr for pr in pairs if counts.get(pr, 0) == least])
    common = sorted(set(systems[pair[0]]) & set(systems[pair[1]]))
    long_keys = [k for k in common if k.startswith("l")]  # owner asked for longer texts: prefer the 2-4 sentence passages
    sentence = rng.choice(long_keys if long_keys and rng.random() < 0.8 else common)
    a, b = rng.sample(pair, 2)
    token = hashlib.sha1(f"{time.time()}-{rng.random()}".encode()).hexdigest()[:16]
    AB_PENDING[token] = {"sentence": sentence, "a": a, "b": b}
    return {"token": token, "text": data["texts"].get(sentence, ""), "sentence": sentence}


def ab_audio(token: str, side: str) -> Path | None:
    item = AB_PENDING.get(token)
    if not item or side not in ("a", "b"):
        return None
    return Path(ab_load()["systems"][item[side]][item["sentence"]])


def ab_vote(payload: dict) -> dict:
    item = AB_PENDING.pop(payload.get("token", ""), None)
    if not item:
        raise ValueError("Bu cüt artıq səs verilib və ya köhnədir")
    choice = payload.get("choice")
    if choice not in ("a", "b", "tie"):
        raise ValueError("Seçim a, b və ya tie olmalıdır")
    row = {**item, "choice": choice, "listener": safe_speaker(payload.get("listener", "owner")),
           "reason": str(payload.get("reason", ""))[:200], "at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    AB_DIR.mkdir(parents=True, exist_ok=True)
    with LOCK, AB_VOTES.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    return {"votes": ab_stats()["votes"]}


# ---------------------------------------------------------------- loanword pronunciation teaching (/lexicon, 2026-10-14)
# The owner hears one operator sentence twice: the loanword as written (kollektivimiz) and a Baku spoken respelling
# (kalektivimiz), in random A/B order. His verdicts edit training/tts/chatterbox/spoken_lexicon.tsv, which the TTS
# front-end (az_tts_text.spoken_form) re-reads by mtime. Candidates + audio: tools/voice-recorder/build_lexicon.py.
import difflib  # noqa: E402

LEX_CANDIDATES = HERE / "lexicon_candidates.jsonl"
LEX_AUDIO = Path(os.environ.get("AZCALL_LEX_AUDIO", str(Path.home() / "AzCallLocal" / "lexicon")))  # {written,spoken}/NN.wav
LEX_DIR = ROOT / "work" / "lexicon"
LEX_VOTES = LEX_DIR / "votes.jsonl"
LEX_TSV = ROOT / "training" / "tts" / "chatterbox" / "spoken_lexicon.tsv"
LEX_KEEP = HERE / "lexicon_keep_written.txt"
LEX_KEEP_HEADER = ("# Loanwords the owner wants said exactly as written (the /lexicon page writes this file).\n"
                   "# One written stem per line; they are not asked again and get no respelling.\n")
LEX_PENDING: dict[str, dict] = {}  # token -> {"id", "a", "b"}; which side is respelled never reaches the page
AZ_LETTERS = "a-zçəğıöşüqx"


def az_low(text: str) -> str:
    return text.replace("I", "ı").replace("İ", "i").lower()


def lex_candidates() -> list[dict]:
    return read_jsonl(LEX_CANDIDATES)


def lex_has_audio(cand: dict) -> bool:
    return all((LEX_AUDIO / variant / f"{cand['id']}.wav").is_file() for variant in ("written", "spoken"))


def lex_keep_read() -> list[str]:
    if not LEX_KEEP.is_file():
        return []
    return [l.strip() for l in LEX_KEEP.read_text(encoding="utf-8").splitlines() if l.strip() and not l.startswith("#")]


def lex_keep_write(stems: list[str]) -> None:
    unique = list(dict.fromkeys(stems))
    LEX_KEEP.write_text(LEX_KEEP_HEADER + "".join(s + "\n" for s in unique), encoding="utf-8")


def lex_lines() -> list[str]:
    return LEX_TSV.read_text(encoding="utf-8").splitlines() if LEX_TSV.is_file() else []


def lex_is_rule(line: str) -> bool:
    return bool(line.strip()) and not line.lstrip().startswith("#") and len(line.split("\t")) >= 2


def lex_rules(lines: list[str]) -> list[tuple[str, str]]:
    rules = [(az_low(l.split("\t")[0].strip()), az_low(l.split("\t")[1].strip())) for l in lines if lex_is_rule(l)]
    return sorted([r for r in rules if r[0] and r[1]], key=lambda r: -len(r[0]))


def lex_speak(word: str, rules: list[tuple[str, str]]) -> str:
    """Same rule as az_tts_text.spoken_form for one lower-case word: the longest matching stem wins."""
    for written, spoken in rules:
        if word.startswith(written):
            return spoken + word[len(written):]
    return word


def lex_set(lines: list[str], stem: str, spoken: str | None, note: str) -> list[str]:
    """Replace / add / (spoken=None) remove the rule for one written stem; comments and other lines stay as they are."""
    out, placed = [], False
    for line in lines:
        if lex_is_rule(line) and az_low(line.split("\t")[0].strip()) == stem:
            if spoken is not None and not placed:
                out.append(f"{stem}\t{spoken}\t{note}")
                placed = True
            continue
        out.append(line)
    if spoken is not None and not placed:
        out.append(f"{stem}\t{spoken}\t{note}")
    return out


def lex_reconcile(lines: list[str], note: str) -> list[str]:
    """A kept-as-written stem must not be caught by a shorter rule (poçt -> paçt would turn poçtalyon into paçtalyon):
    add an identity line (stem<TAB>stem) where needed, drop our identity lines that are no longer needed."""
    for stem in lex_keep_read():
        own = [l for l in lines if lex_is_rule(l) and az_low(l.split("\t")[0].strip()) == stem]
        others = lex_rules([l for l in lines if l not in own])
        needed = lex_speak(stem, others) != stem
        if needed:
            lines = lex_set(lines, stem, stem, note)
        elif own and all(az_low(l.split("\t")[1].strip()) == stem and l.split("\t")[2:3] and
                         l.split("\t")[2].startswith("owner") for l in own):
            lines = lex_set(lines, stem, None, note)
    return lines


def lex_write(lines: list[str]) -> None:
    tmp = LEX_TSV.with_suffix(".tsv.tmp")
    tmp.write_text("\n".join(lines).rstrip("\n") + "\n", encoding="utf-8")
    os.replace(tmp, LEX_TSV)  # new mtime -> az_tts_text reloads it on the next synthesis


def lex_typed_stem(typed: str, cand: dict) -> str | None:
    """The owner may type the whole word ("kalektivimiz") or just the stem ("kalektiv"): return the spoken stem."""
    tokens = re.findall(rf"[{AZ_LETTERS}]+", az_low(typed))
    if len(tokens) != 1:  # several words = a comment, not a pronunciation (owner wrote remarks there, 2026-10-14)
        return None
    word = az_low(cand["word"])
    token = max(tokens, key=lambda t: max(difflib.SequenceMatcher(None, t, w).ratio()
                                          for w in (word, az_low(cand["spoken_word"]))))
    if max(difflib.SequenceMatcher(None, token, w).ratio() for w in (word, az_low(cand["spoken_word"]))) < 0.5:
        return None  # not a form of this word: treat as a comment
    suffix = word[len(cand["written"]):]
    stem = token[:-len(suffix)] if suffix and token.endswith(suffix) and len(token) - len(suffix) >= 2 else token
    if len(stem) < 2:
        raise ValueError("Sözü tam yazın, zəhmət olmasa")
    return stem


def lex_apply(cand: dict, decision: str | None) -> None:
    """decision: a spoken stem, "" = keep as written, None = no change (tie). Caller holds LOCK."""
    stem = cand["written"]
    note = f"owner {time.strftime('%Y-%m-%d')}"
    if decision is None:
        return
    keep = [s for s in lex_keep_read() if s != stem]
    lines = lex_lines()
    if decision and decision != stem:
        lines = lex_set(lines, stem, decision, note)
    else:
        lines = lex_set(lines, stem, None, note)
        keep.append(stem)
    lex_keep_write(keep)
    lex_write(lex_reconcile(lines, note))


def lex_done_ids() -> set[str]:
    keep = set(lex_keep_read())
    done = {v["id"] for v in read_jsonl(LEX_VOTES)}
    return done | {c["id"] for c in lex_candidates() if c["written"] in keep}


def lex_learned() -> dict:
    rules = [l.split("\t") for l in lex_lines() if lex_is_rule(l)]
    learned = [{"written": r[0], "spoken": r[1]} for r in rules
               if len(r) > 2 and r[2].startswith("owner") and r[0].strip() != r[1].strip()]
    return {"learned": learned, "keep_written": lex_keep_read()}


def lex_progress() -> dict:
    cands = lex_candidates()
    done = lex_done_ids()
    return {"done": sum(c["id"] in done for c in cands), "total": len(cands), **lex_learned()}


def lex_next() -> dict | None:
    done = lex_done_ids()
    for cand in lex_candidates():
        if cand["id"] in done or not lex_has_audio(cand):
            continue
        a, b = random.sample(["written", "spoken"], 2)
        token = hashlib.sha1(f"{time.time()}-{random.random()}".encode()).hexdigest()[:16]
        LEX_PENDING[token] = {"id": cand["id"], "a": a, "b": b}
        return {"token": token, "sentence": cand["sentence"], "word": cand["word"]}
    return None


def lex_audio(token: str, side: str) -> Path | None:
    item = LEX_PENDING.get(token)
    if not item or side not in ("a", "b"):
        return None
    return LEX_AUDIO / item[side] / f"{item['id']}.wav"


def lex_vote(payload: dict) -> dict:
    item = LEX_PENDING.get(payload.get("token", ""))
    if not item:
        raise ValueError("Bu söz artıq qiymətləndirilib və ya səhifə köhnədir - yeniləyin")
    choice = payload.get("choice")
    if choice not in ("a", "b", "tie"):
        raise ValueError("Seçim a, b və ya tie olmalıdır")
    cand = next(c for c in lex_candidates() if c["id"] == item["id"])
    typed = " ".join(str(payload.get("typed", "")).split())[:80]
    typed_stem = lex_typed_stem(typed, cand) if typed else None
    winner = "tie" if choice == "tie" else item[choice]
    if typed_stem:  # a typed form overrides the A/B choice
        decision = "" if typed_stem == cand["written"] else typed_stem
    else:
        decision = {"spoken": cand["spoken"], "written": "", "tie": None}[winner]
    LEX_PENDING.pop(payload["token"], None)
    row = {"id": cand["id"], "written": cand["written"], "proposed": cand["spoken"], "word": cand["word"],
           "kind": cand["kind"], "a": item["a"], "b": item["b"], "choice": choice, "winner": winner,
           "typed": typed, "typed_stem": typed_stem,
           "result": None if decision is None else (decision or cand["written"]),
           "listener": safe_speaker(payload.get("listener", "owner")),
           "at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    with LOCK:
        LEX_DIR.mkdir(parents=True, exist_ok=True)
        with LEX_VOTES.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        lex_apply(cand, decision)
    return {"result": {"written": cand["written"], "spoken": row["result"], "winner": winner}, **lex_progress()}


def lex_undo() -> dict:
    """Take back the last verdict: the word is asked again and its lexicon line goes back to how it was."""
    with LOCK:
        votes = read_jsonl(LEX_VOTES)
        if not votes:
            raise ValueError("Geri alınacaq seçim yoxdur")
        last = votes.pop()
        LEX_VOTES.write_text("".join(json.dumps(v, ensure_ascii=False) + "\n" for v in votes), encoding="utf-8")
        cand = next((c for c in lex_candidates() if c["id"] == last["id"]), None)
        if cand is not None:
            stem = cand["written"]
            lex_keep_write([s for s in lex_keep_read() if s != stem])
            lines = lex_lines()
            own = [l for l in lines if lex_is_rule(l) and az_low(l.split("\t")[0].strip()) == stem]
            if all(l.split("\t")[2:3] and l.split("\t")[2].startswith("owner") for l in own):
                lines = lex_set(lines, stem, None, "")
            lex_write(lex_reconcile(lines, f"owner {time.strftime('%Y-%m-%d')}"))
            previous = [v for v in votes if v["id"] == cand["id"]]
            if previous and previous[-1]["result"] is not None:
                lex_apply(cand, "" if previous[-1]["result"] == stem else previous[-1]["result"])
    return {"undone": last["word"], **lex_progress()}


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args) -> None:  # quiet console
        pass

    def _json(self, value: object, status: int = 200) -> None:
        body = json.dumps(value, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        url = urlparse(self.path)
        query = parse_qs(url.query)
        speaker = safe_speaker(query.get("speaker", ["owner"])[0])
        if url.path in {"/", "/index.html"}:
            body = (HERE / "index.html").read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        elif url.path in {"/ab", "/ab.html"}:
            body = (HERE / "ab.html").read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        elif url.path in {"/lexicon", "/lexicon.html"}:
            body = (HERE / "lexicon.html").read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        elif url.path == "/api/lex/next":
            self._json({"item": lex_next(), **lex_progress()})
        elif url.path == "/api/lex/progress":
            self._json(lex_progress())
        elif url.path == "/api/lex/audio":
            path = lex_audio(query.get("token", [""])[0], query.get("side", [""])[0])
            if not path or not path.is_file():
                self._json({"error": "not found"}, 404)
                return
            body = path.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "audio/wav")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)
        elif url.path == "/api/ab/next":
            only = {x for x in query.get("only", [""])[0].split(",") if x}
            self._json({"pair": ab_next(only or None), "votes": ab_stats()["votes"]})
        elif url.path == "/api/ab/stats":
            self._json(ab_stats())
        elif url.path == "/api/ab/audio":
            path = ab_audio(query.get("token", [""])[0], query.get("side", [""])[0])
            if not path or not path.is_file():
                self._json({"error": "not found"}, 404)
                return
            body = path.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "audio/wav")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)
        elif url.path == "/api/next":
            self._json({"prompt": next_prompt(speaker), "stats": stats(speaker)})
        elif url.path == "/api/stats":
            self._json(stats(speaker))
        else:
            self._json({"error": "not found"}, 404)

    def do_POST(self) -> None:
        length = int(self.headers.get("Content-Length", "0"))
        payload = json.loads(self.rfile.read(length) or b"{}")
        try:
            if self.path == "/api/save":
                self._json(save_recording(payload))
            elif self.path == "/api/skip":
                speaker = safe_speaker(payload.get("speaker", ""))
                with LOCK, SKIPS.open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps({"speaker": speaker, "prompt_id": payload["prompt_id"]}) + "\n")
                self._json(stats(speaker))
            elif self.path == "/api/undo":
                self._json(undo_last(safe_speaker(payload.get("speaker", ""))))
            elif self.path == "/api/lex/vote":
                self._json(lex_vote(payload))
            elif self.path == "/api/lex/undo":
                self._json(lex_undo())
            elif self.path == "/api/ab/vote":
                self._json(ab_vote(payload))
            elif self.path == "/api/sync":
                self._json(sync_to_azure())
            else:
                self._json({"error": "not found"}, 404)
        except Exception as error:  # surfaced in the page
            self._json({"error": str(error)}, 400)


if __name__ == "__main__":
    AUDIO.mkdir(parents=True, exist_ok=True)
    server = ThreadingHTTPServer(("127.0.0.1", 8765), Handler)
    print("AzCall voice recorder on http://localhost:8765", flush=True)
    server.serve_forever()
