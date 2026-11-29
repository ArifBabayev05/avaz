"""Latency rules of the live agent (2026-10-26): the short first TTS chunk (cb_first_split / cb_opener_ok) and the
end-point hold for audibly unfinished sentences (unfinished)."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import server  # noqa: E402


def first(text: str, max_first: int = 6) -> list[str]:
    return [c for c, _ in server.cb_first_split([(text, None), ("növbəti.", 300)], max_first)]


def test_long_first_chunk_cut_at_first_clause() -> None:
    assert first("Aydındır, narahat olmayın, indi yoxlayıram, bir az gözləyin.")[:2] == [
        "Aydındır, narahat olmayın,", "indi yoxlayıram, bir az gözləyin."]


def test_short_first_chunk_untouched() -> None:
    assert first("Bəli, olar.") == ["Bəli, olar.", "növbəti."]


def test_one_word_opener_stands_alone() -> None:
    assert first("Aydındır. Bakı daxilində çatdırılma bir-iki iş günü çəkir.")[0] == "Aydındır."


def test_too_short_word_is_not_an_opener() -> None:
    # "Hə." alone is the least reliable T3 generation: it stays with its sentence
    assert first("Hə. Bakı daxilində çatdırılma bir-iki iş günü çəkir.")[0].startswith("Hə. Bakı")


def test_never_cut_inside_spoken_enumeration() -> None:
    out = first("Hissəli ödəniş üç, altı, on iki aya mümkündür, şəxsiyyət vəsiqəsi ilə.")
    assert out[0] == "Hissəli ödəniş üç, altı, on iki aya mümkündür, şəxsiyyət vəsiqəsi ilə."


def test_sentence_end_before_enumeration_is_a_valid_cut() -> None:
    assert first("Hə, olar. Hissəli ödəniş üç, altı, on iki və on səkkiz aya mümkündür.")[0] == "Hə, olar."


def test_switch_off() -> None:
    text = "Aydındır, narahat olmayın, indi yoxlayıram, bir az gözləyin."
    assert first(text, max_first=0)[0] == text


def test_opener_ok() -> None:
    assert server.cb_opener_ok("Bəli, olar.")
    assert server.cb_opener_ok("Əlbəttə.")
    assert not server.cb_opener_ok("Hə.")
    assert not server.cb_opener_ok("")


def test_unfinished() -> None:
    for text in ("Salam. Mən...", "bilmək istəyirəm ki...", "Moyka", "mən də istəyirəm ki", "Bakıdayam, amma"):
        assert server.unfinished(text), text
    for text in ("Bəli.", "Sifariş nömrəsi 123.", "Yaxşı, sağ olun.", "Bəs bu telefonu hissə-hissə ödəmək olar?", "", None):
        assert not server.unfinished(text), text


def test_telefon_is_not_a_number_cue() -> None:
    assert "telefon" not in server.NUMBER_CUES and "nömrə" in server.NUMBER_CUES
