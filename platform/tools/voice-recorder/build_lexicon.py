"""Loanword pronunciation teaching (/lexicon page): candidate list + pre-synthesised written/spoken pairs.

The owner listens to the same operator sentence twice - once with the loanword as written (kollektivimiz), once with a
Baku spoken respelling (kalektivimiz) - and picks the more natural one; server.py turns the verdicts into lines of
training/tts/chatterbox/spoken_lexicon.tsv. This script owns the candidate list and the audio:

  build_lexicon.py candidates   # (re)write tools/voice-recorder/lexicon_candidates.jsonl from CANDIDATES below + checks
  build_lexicon.py synth        # two batched synth_local runs (written: AZCALL_TTS_RESPELL=0, spoken: respelled text)
                                # -> ~/AzCallLocal/lexicon/{written,spoken}/NN.wav

Run with work/venvs/local-ai/bin/python (needs az_tts_text). "synth" holds the MPS lock (scripts/local/with_mps_lock.sh).
To add words later: append to CANDIDATES (new ids only - existing NN.wav files are keyed by id), run both steps.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
CB = ROOT / "training" / "tts" / "chatterbox"
OUT_JSONL = HERE / "lexicon_candidates.jsonl"
AUDIO_ROOT = Path.home() / "AzCallLocal" / "lexicon"
sys.path.insert(0, str(CB))

# (written stem, proposed spoken stem, inflected word as it appears in the sentence, sentence, kind, domain)
# kind "candidate": Russian loan with an unstressed (mostly pretonic) o -> a (akanye), like the confirmed komand -> kamand.
# kind "control": the o is stressed (or the written form is believed right) - the owner is expected to keep the spelling.
CANDIDATES: list[tuple[str, str, str, str, str, str]] = [
    ("kollektiv", "kalektiv", "kollektivimiz", "Bizim kollektivimiz sizə uğurlar arzulayır.", "candidate", "general"),
    ("kolleqa", "kaleqa", "kolleqama", "Sualınızı kolleqama yönləndirirəm, bir dəqiqə gözləyin.", "candidate", "call-center"),
    ("konsert", "kansert", "Konsertə", "Konsertə biletlər artıq satışdadır.", "candidate", "general"),
    ("kod", "kad", "kodu", "Mesajla gələn kodu daxil edin, zəhmət olmasa.", "control", "banking"),
    ("korporativ", "karparativ", "Korporativ", "Korporativ müştərilər üçün ayrıca tarif var.", "candidate", "telecom"),
    ("kosmetika", "kasmetika", "kosmetika", "Sifarişinizdə iki kosmetika məhsulu var.", "candidate", "delivery"),
    ("kommersiya", "kamersiya", "kommersiya", "Bu sual kommersiya şöbəsinə aiddir.", "candidate", "call-center"),
    ("kommunikasiya", "kamunikasiya", "Kommunikasiya", "Kommunikasiya xidmətləri üzrə müraciətiniz qeydə alındı.", "candidate", "telecom"),
    ("mobil", "mabil", "Mobil", "Mobil nömrənizi təsdiqləyin, zəhmət olmasa.", "control", "telecom"),
    ("komitə", "kamitə", "komitəsinə", "Sənədləri gömrük komitəsinə təqdim etməlisiniz.", "candidate", "general"),
    ("kontor", "kantor", "kontora", "Sayğac məsələsi üçün kontora yaxınlaşın.", "candidate", "utilities"),
    ("konfrans", "kanfrans", "konfransa", "Sabahkı konfransa qeydiyyat açıqdır.", "candidate", "general"),
    ("konvert", "kanvert", "konvertdə", "Kartınızın şifrəsi möhürlü konvertdə veriləcək.", "candidate", "banking"),
    ("doktor", "daktor", "Doktor", "Doktor sizi saat beşdə qəbul edəcək.", "control", "medical"),
    ("kondisioner", "kandisioner", "Kondisionerin", "Kondisionerin quraşdırılması üçün usta sabah gələcək.", "candidate", "service"),
    ("konfet", "kanfet", "konfet", "Bayram dəstinə konfet və şirniyyat daxildir.", "candidate", "delivery"),
    ("koridor", "karidor", "koridorun", "Həkimin otağı koridorun sonundadır.", "candidate", "medical"),
    ("kostyum", "kastyum", "Kostyumunuz", "Kostyumunuz kimyəvi təmizləmədən hazırdır.", "candidate", "service"),
    ("polis", "palis", "polisinizin", "Sığorta polisinizin müddəti bitib.", "control", "insurance"),
    ("kompleks", "kampleks", "kompleksinin", "Yaşayış kompleksinin ünvanını deyə bilərsiniz?", "candidate", "delivery"),
    ("kolbasa", "kalbasa", "kolbasa", "Sifarişinizdən kolbasa çatışmırdı, üzr istəyirik.", "candidate", "delivery"),
    ("kotlet", "katlet", "Kotletlər", "Kotletlər isti çatdırılacaq.", "candidate", "delivery"),
    ("koronavirus", "karanavirus", "Koronavirus", "Koronavirus testinin nəticəsi sabah hazır olacaq.", "candidate", "medical"),
    ("modem", "madem", "Modemi", "Modemi söndürüb yenidən yandırın.", "control", "telecom"),
    ("proses", "prases", "prosesi", "Kartın yenilənməsi prosesi üç gün çəkir.", "candidate", "banking"),
    ("proqnoz", "praqnoz", "proqnozuna", "Hava proqnozuna görə çatdırılma gecikə bilər.", "candidate", "delivery"),
    ("professional", "prafessional", "professional", "Ustalarımız professional avadanlıqla işləyir.", "candidate", "service"),
    ("profilaktika", "prafilaktika", "profilaktika", "Sabah şəbəkədə profilaktika işləri aparılacaq.", "candidate", "telecom"),
    ("ofis", "afis", "Ofisimiz", "Ofisimiz şənbə günü də açıqdır.", "control", "call-center"),
    ("promokod", "pramakod", "Promokodu", "Promokodu səbətdə daxil edin, endirim avtomatik tətbiq olunacaq.", "candidate", "delivery"),
    ("protez", "pratez", "protezi", "Diş protezi üçün həkimə növbə yazdım.", "candidate", "medical"),
    ("operativ", "aperativ", "operativ", "Müraciətinizə operativ baxılacaq.", "candidate", "call-center"),
    ("optimal", "aptimal", "optimal", "Sizin üçün ən optimal tarif budur.", "candidate", "telecom"),
    ("telefon", "telefan", "Telefonunuzu", "Telefonunuzu söndürüb yenidən yandırın.", "control", "telecom"),
    ("orqanizasiya", "arqanizasiya", "orqanizasiyası", "Tədbirin orqanizasiyası ilə bağlı sualınız var?", "candidate", "general"),
    ("ortoped", "artaped", "Ortoped", "Ortoped həkimin qəbulu cümə günüdür.", "candidate", "medical"),
    ("onkoloq", "ankoloq", "Onkoloq", "Onkoloq həkimə növbəniz təsdiqləndi.", "candidate", "medical"),
    ("stomatoloq", "stamatoloq", "Stomatoloqun", "Stomatoloqun qəbulu saat üçdədir.", "candidate", "medical"),
    ("bonus", "banus", "Bonuslarınızı", "Bonuslarınızı növbəti alışda istifadə edə bilərsiniz.", "control", "banking"),
    ("tomoqrafiya", "tamaqrafiya", "Tomoqrafiya", "Tomoqrafiya müayinəsi üçün ac gəlməlisiniz.", "candidate", "medical"),
    ("dokument", "dakument", "dokumentləri", "Lazımi dokumentləri özünüzlə gətirin.", "candidate", "general"),
    ("doqovor", "daqavor", "Doqovoru", "Doqovoru imzalamaq üçün filiala gəlməlisiniz.", "candidate", "banking"),
    ("dostavka", "dastavka", "Dostavka", "Dostavka bu gün axşama qədər pulsuzdur.", "candidate", "delivery"),
    ("korpus", "karpus", "korpusda", "Hansı korpusda yaşayırsınız?", "control", "delivery"),
    ("depozit", "depazit", "Depozitiniz", "Depozitiniz üzrə faizlər hər ay ödənilir.", "candidate", "banking"),
    ("bankomat", "bankamat", "bankomatın", "Ən yaxın bankomatın ünvanını göndərirəm.", "candidate", "banking"),
    ("lotereya", "latereya", "Lotereyanın", "Lotereyanın qalibləri sabah elan olunacaq.", "candidate", "banking"),
    ("model", "madel", "modelini", "Cihazınızın modelini deyə bilərsiniz?", "candidate", "telecom"),
    ("kofe", "kafe", "Kofe", "Kofe aparatı sifarişiniz yoldadır.", "control", "delivery"),
    ("motor", "mator", "Motorun", "Motorun səsi normal deyil, ustaya göstərin.", "candidate", "service"),
    ("motosikl", "matasikl", "Motosikllə", "Motosikllə çatdırılma daha tez olur.", "candidate", "delivery"),
    ("pomidor", "pamidor", "Pomidor", "Pomidor bu gün stokda yoxdur.", "candidate", "delivery"),
    ("şokolad", "şakalad", "Şokoladlı", "Şokoladlı tort sifarişiniz qəbul olundu.", "candidate", "delivery"),
    ("profil", "prafil", "Profilinizdə", "Profilinizdə ünvanı yeniləyin.", "control", "telecom"),
    ("rozetka", "razetka", "rozetkaya", "Cihazı başqa rozetkaya qoşub yoxlayın.", "candidate", "telecom"),
    ("montaj", "mantaj", "Montaj", "Montaj işləri iki saat çəkəcək.", "candidate", "service"),
    ("poçtalyon", "paçtalyon", "Poçtalyon", "Poçtalyon bağlamanı sabah gətirəcək.", "candidate", "delivery"),
    ("posılka", "pasılka", "Posılkanız", "Posılkanız artıq Bakıya çatıb.", "candidate", "delivery"),
    ("poçt", "paçt", "poçtdan", "Bağlamanı poçtdan götürə bilərsiniz.", "control", "delivery"),
    ("monitorinq", "manitorinq", "monitorinq", "Əməliyyatlar monitorinq şöbəsində yoxlanılır.", "candidate", "banking"),
    ("nominal", "naminal", "Nominal", "Nominal faiz dərəcəsi illik on iki faizdir.", "candidate", "banking"),
    ("obyekt", "abyekt", "Obyektə", "Obyektə usta göndərilib.", "candidate", "service"),
    ("tovar", "tavar", "Tovar", "Tovar anbarda var, sabah göndərəcəyik.", "candidate", "delivery"),
    ("loqistika", "laqistika", "Loqistika", "Loqistika şöbəsi sizinlə əlaqə saxlayacaq.", "candidate", "delivery"),
    ("kontent", "kantent", "Kontent", "Kontent paketinə qoşulmaq üçün bir rəqəmini sıxın.", "candidate", "telecom"),
    ("pozisiya", "pazisiya", "pozisiya", "Bu pozisiya üzrə vakansiya bağlanıb.", "candidate", "general"),
    ("komendant", "kamendant", "komendantı", "Binanın komendantı ilə danışın.", "candidate", "utilities"),
]


def respell_word(word: str, written: str, spoken: str) -> str:
    """kollektivimiz -> kalektivimiz (keeps the suffix and a capital first letter)."""
    from az_tts_text import az_lower  # noqa: PLC0415

    low = az_lower(word)
    assert low.startswith(written), (word, written)
    out = spoken + low[len(written):]
    return out[0].upper() + out[1:] if word[0] != low[0] else out


def build_rows() -> list[dict]:
    from az_tts_text import _spoken_rules, normalize, spoken_form  # noqa: PLC0415

    existing = {w for w, _ in _spoken_rules()}
    rows, errors, seen = [], [], set()
    for index, (written, spoken, word, sentence, kind, domain) in enumerate(CANDIDATES):
        if written in seen:
            errors.append(f"duplicate stem {written}")
        seen.add(written)
        if written in existing:
            errors.append(f"{written}: already in spoken_lexicon.tsv (confirmed) - drop it")
        if word not in sentence:
            errors.append(f"{written}: word {word!r} not in sentence")
            continue
        spoken_word = respell_word(word, written, spoken)
        spoken_sentence = sentence.replace(word, spoken_word, 1)
        n_written, n_spoken = normalize(sentence), normalize(spoken_sentence)
        from az_tts_text import az_lower  # noqa: PLC0415
        # the front-end must keep both words untouched, and no confirmed lexicon rule may fire elsewhere in the sentence
        if az_lower(word) not in n_written.split(" ") and az_lower(word) not in re.findall(r"\w+", n_written):
            errors.append(f"{written}: normalize() changed the written word: {n_written}")
        if az_lower(spoken_word) not in re.findall(r"\w+", n_spoken):
            errors.append(f"{written}: normalize() changed the spoken word: {n_spoken}")
        if spoken_form(n_written) != n_written:
            errors.append(f"{written}: a confirmed lexicon rule fires in the sentence: {spoken_form(n_written)}")
        if spoken_form(n_spoken) != n_spoken:
            errors.append(f"{written}: a confirmed lexicon rule rewrites the spoken text: {spoken_form(n_spoken)}")
        rows.append({"id": f"{index:02d}", "written": written, "spoken": spoken, "word": word,
                     "spoken_word": spoken_word, "sentence": sentence, "spoken_sentence": spoken_sentence,
                     "kind": kind, "domain": domain, "normalized_written": n_written, "normalized_spoken": n_spoken})
    if errors:
        raise SystemExit("\n".join(errors))
    return rows


def cmd_candidates() -> None:
    rows = build_rows()
    OUT_JSONL.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    kinds = {k: sum(r["kind"] == k for r in rows) for k in ("candidate", "control")}
    print(json.dumps({"written": str(OUT_JSONL), "rows": len(rows), **kinds}))


def cmd_synth() -> None:
    rows = [json.loads(l) for l in OUT_JSONL.read_text(encoding="utf-8").splitlines() if l.strip()]
    py = ROOT / "work" / "venvs" / "local-ai" / "bin" / "python"
    for variant, key, respell in (("written", "sentence", "0"), ("spoken", "spoken_sentence", "1")):
        run = AUDIO_ROOT / f"run-{variant}"
        final = AUDIO_ROOT / variant
        final.mkdir(parents=True, exist_ok=True)
        todo = [r for r in rows if not (final / f"{r['id']}.wav").is_file()]
        if not todo:
            print(f"{variant}: all {len(rows)} present", flush=True)
            continue
        run.mkdir(parents=True, exist_ok=True)
        (run / "sentences.txt").write_text("".join(r[key] + "\n" for r in todo), encoding="utf-8")
        (run / "ids.json").write_text(json.dumps([r["id"] for r in todo]), encoding="utf-8")
        cmd = [str(ROOT / "scripts" / "local" / "with_mps_lock.sh"), str(py), str(CB / "synth_local.py"),
               "--ref", "arif=work/tts-data/chatterbox-v1/refs/arif.wav", "--ckpt", "work/tts-eval/ckpt-az-t3-v4-best",
               "--language-token", "az", "--sentences", str(run / "sentences.txt"), "--out", str(run), "--device", "auto",
               "--exaggeration", "0.5", "--cfg-weight", "0.5", "--repetition-guard", "relaxed", "--retries", "3"]
        print(f"{variant}: {len(todo)} sentences", flush=True)
        subprocess.run(cmd, cwd=ROOT, check=True, env={**os.environ, "AZCALL_TTS_RESPELL": respell})
        for k, r in enumerate(todo):
            shutil.move(run / "arif" / f"{k:02d}.wav", final / f"{r['id']}.wav")
        shutil.copy(run / "results.jsonl", final / f"results-{len(list(final.glob('results-*.jsonl'))):02d}.jsonl")


if __name__ == "__main__":
    {"candidates": cmd_candidates, "synth": cmd_synth}[(sys.argv[1:] or ["candidates"])[0]]()
