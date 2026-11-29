"""Stage B prompt list for the owner's calm operator voice (training/tts/PLAN.md "Target voice").

Picks operator turns from the azsyn prompt dialogues that are long enough to carry natural pauses (2+ sentences,
14-40 words), adds a few phonetics / numbers / long-sentence drills, and writes work/datasets/owner-voice-v2/prompts-stageB.jsonl
in reading order. ~15 min of speech ≈ 70-90 prompts; the list holds more so the session can continue later.
Usage: python3 tools/voice-recorder/make_stageb_prompts.py
"""
import json
import random
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "work" / "datasets" / "owner-voice-v2" / "prompts-stageB.jsonl"
SOURCES = [ROOT / "work" / "tts-data" / "owner-voice-v1" / "prompt-dialogues.json",
           ROOT / "work" / "tts-data" / "owner-voice-v1" / "prompt-dialogues-2.json"]
HARD = [  # phonetics, letters, numbers, one long sentence read in clauses
    "Şuşada günəşli bir çərşənbə axşamı, saat on dörd otuz beşdə, üç müəllimə və iki şagird Əzizbəyov küçəsindəki kitabxanada idi.",
    "Müxtəliflik, özgürlük, yağış, çörək, ürək və şəfəq sözlərini düzgün tələffüz etməyi məşq edirdilər.",
    "Ə, ı, ö, ü, ğ, ş və ç hərfləri Azərbaycan dilinin xüsusi hərfləridir.",
    "Nömrənizi təkrarlayıram: sıfır əlli, beş yüz iyirmi üç, qırx beş, altmış yeddi. Düzdür?",
    "Ödəniş məbləği yüz qırx səkkiz manat əlli qəpikdir. Son ödəniş tarixi iyirmi beş oktyabrdır.",
    "Sifarişiniz sabah, saat on birdən on dördə qədər, Nizami küçəsi, ev on səkkiz, mənzil qırx üç ünvanına çatdırılacaq.",
    "Kartınızın son dörd rəqəmi yeddi, iki, sıfır, doqquzdur. Bloklama əməliyyatını təsdiq edirsiniz?",
    "Görüş vaxtı: iyirmi doqquz oktyabr, çərşənbə axşamı, saat on altı otuzda. Zəhmət olmasa, on dəqiqə əvvəl gəlin.",
    "Hörmətli müştəri, müraciətiniz qeydə alındı. İki iş günü ərzində sizə geri dönüş olunacaq. Sağ olun.",
    "Gözləyin, zəhmət olmasa... Bəli, tapdım. Hesabınızda dörd yüz on iki manat otuz qəpik qalıq var.",
]


def sentences(t: str) -> int:
    return len([s for s in re.split(r"[.!?…]+", t) if s.strip()])


def main() -> None:
    rng = random.Random(13)
    pool, seen = [], set()
    for path in SOURCES:
        if not path.is_file():
            continue
        for d in json.loads(path.read_text(encoding="utf-8"))["dialogues"]:
            turns = d["turns"]
            for i, t in enumerate(turns):
                text = " ".join(t["text"].split())
                n = len(text.split())
                if t["role"] != "operator" or not (14 <= n <= 40) or sentences(text) < 2:
                    continue
                if re.search(r"\d", text):  # digits must be spoken as words: the dialogues already spell them out, skip any leftovers
                    continue
                key = re.sub(r"[^\wəğıöüçş ]", "", text.lower())
                if key in seen:
                    continue
                seen.add(key)
                pool.append({"id": f"stageb-{d['dialogue_id']}-t{i + 1:02d}", "role": "operator", "text": text, "kind": "stageB_operator",
                             "context": [" ".join(turns[i - 1]["text"].split())] if i else [], "domain": d.get("domain", "")})
    rng.shuffle(pool)
    rows = []
    hard = [{"id": f"stageb-hard-{k:02d}", "role": "operator", "text": h, "kind": "stageB_hard", "context": []} for k, h in enumerate(HARD)]
    # reading order: 6 calm operator turns, then one drill, repeat; the first prompt is an easy greeting-style turn
    while pool or hard:
        rows.extend(pool[:6]); pool = pool[6:]
        rows.extend(hard[:1]); hard = hard[1:]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    words = [len(r["text"].split()) for r in rows]
    print(f"{len(rows)} prompts -> {OUT} | words per prompt median {sorted(words)[len(words) // 2]}, "
          f"≈{sum(words) / 2.3 / 60:.0f} min of speech at 2.3 words/s")


if __name__ == "__main__":
    main()
