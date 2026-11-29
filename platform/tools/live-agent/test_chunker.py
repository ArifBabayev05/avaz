"""Chunker fed token by token: first-clause flush, micro-sentence merge, list/abbreviation guards, 18-word cap,
[[SON]] and truncation handling."""
from __future__ import annotations

import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import server  # noqa: E402


def tokens(text: str) -> list[str]:
    return re.findall(r"\S+|\s+", text)


def run(text: str, finish: str | None = "stop", first_clause_words: int = 5):
    c = server.Chunker(first_clause_words=first_clause_words)
    timeline = []  # (pieces emitted, text fed so far)
    fed = ""
    for tok in tokens(text):
        fed += tok
        for piece in c.feed(tok):
            timeline.append((piece, fed))
    for piece in c.finish(finish):
        timeline.append((piece, fed))
    return c, timeline


def test_first_clause_flush_before_final_period() -> None:
    text = "Bəli, sifarişinizi yoxladım, kuryer bu gün axşama qədər çatdıracaq."
    _, timeline = run(text)
    pieces = [p for p, _ in timeline]
    assert pieces[0] == ("Bəli, sifarişinizi yoxladım,", "CLAUSE")
    assert not timeline[0][1].endswith(".")  # emitted before the final '.' arrived
    assert pieces[1] == ("kuryer bu gün axşama qədər çatdıracaq.", None)
    assert len(pieces) == 2


def test_opener_is_never_held() -> None:
    # the first micro-sentence reaches TTS immediately (synth()'s 300 ms ACK merge may still join it)
    _, timeline = run("Bəli. Sifarişiniz yoldadır.")
    assert [p for p, _ in timeline] == [("Bəli.", None), ("Sifarişiniz yoldadır.", None)]
    assert timeline[0][1].strip() == "Bəli."  # emitted before any of sentence 2 arrived
    _, timeline = run("Aydındır, indi baxıram. Sifariş nömrənizi deyə bilərsiniz?")
    pieces = [p for p, _ in timeline]
    assert pieces[0] == ("Aydındır, indi baxıram.", None)
    assert pieces[1] == ("Sifariş nömrənizi deyə bilərsiniz?", None)


def test_mid_reply_micro_sentence_keeps_terminator() -> None:
    _, timeline = run("Sifarişiniz yoldadır. Bəli. Sabah çatacaq.")
    assert [p for p, _ in timeline] == [("Sifarişiniz yoldadır.", None), ("Bəli. Sabah çatacaq.", None)]


def test_short_question_is_not_held() -> None:
    _, timeline = run("4-5-7-2-1, düzdür? Bir saniyə, yoxlayıram.")
    pieces = [p for p, _ in timeline]
    assert pieces[0] == ("4-5-7-2-1, düzdür?", None)
    assert pieces[1] == ("Bir saniyə, yoxlayıram.", None)
    assert server.classify(pieces[0][0], False, False) == "QUESTION"


def test_no_clause_cut_inside_enumeration() -> None:
    for text in ("Bəli, 3, 6 və 12 aya var.", "Bəli, 3, 6, 12 və 18 aya var."):
        _, timeline = run(text)
        assert [p for p, _ in timeline] == [(text, None)]
    _, timeline = run("Bəli, sifarişinizi yoxladım, 3 gün ərzində çatacaq.")
    pieces = [p for p, _ in timeline]
    assert all(not p[0].rstrip(",").endswith("yoxladım") or not pieces[pieces.index(p) + 1][0][0].isdigit() for p in pieces[:-1])
    assert "".join(p[0] for p in pieces).count("3 gün") == 1


def test_clause_cut_needs_three_words() -> None:
    _, timeline = run("Bəli, bu model anbarda var, sabah göndərə bilərik.")
    pieces = [p for p, _ in timeline]
    assert pieces[0] != ("Bəli,", "CLAUSE")
    assert len(pieces[0][0].split()) >= 3


def test_classify_salamat_is_not_a_greeting() -> None:
    assert server.classify("Salamat qalın.", False, False) != "GREETING"
    assert server.classify("Salam, buyurun.", False, False) == "GREETING"


def test_list_markers_are_deleted() -> None:
    _, timeline = run("1. Çatdırılma 2. Qaytarma")
    pieces = [p for p, _ in timeline]
    assert pieces
    for text, _hint in pieces:
        assert not re.match(r"^\d+\.", text)
        assert "1." not in text.split()[0]


def test_abbreviation_guard() -> None:
    _, timeline = run("Zəmanət, qaytarma və s. Başqa sual?", first_clause_words=100)
    pieces = [p for p, _ in timeline]
    assert len(pieces) == 1
    assert pieces[0][0] == "Zəmanət, qaytarma və s. Başqa sual?"
    # with the first-clause flush active the split still never lands after 'və s.'
    _, timeline = run("Zəmanət, qaytarma və s. Başqa sual?")
    assert all(not p[0].endswith("və s.") for p, _ in timeline)


def test_long_sentence_is_capped() -> None:
    words = ["söz"] * 25
    words[11] = "söz,"
    text = " ".join(words) + "."
    _, timeline = run(text, first_clause_words=100)
    pieces = [p for p, _ in timeline]
    assert len(pieces) == 2
    for text_, _ in pieces:
        assert 5 <= len(text_.split()) <= 14


def test_sanitize_markdown_and_quotes() -> None:
    assert server.sanitize('**Bəli**, "sifariş" - yoldadır') == "Bəli, sifariş, yoldadır"
    assert server.sanitize("- Çatdırılma pulsuzdur") == "Çatdırılma pulsuzdur"
    assert server.sanitize("2) Qaytarma 14 gündür") == "Qaytarma 14 gündür"


def test_son_marker_sets_ended_and_is_stripped() -> None:
    c, timeline = run("Başqa sualınız yoxdursa, xoş gün arzulayıram, sağ olun. [[SON]]")
    pieces = [p for p, _ in timeline]
    assert c.ended
    assert all("[[" not in p[0] for p in pieces)
    assert "".join(p[0] for p in pieces).endswith("sağ olun.")


def test_son_marker_token_by_token() -> None:
    c = server.Chunker()
    out = []
    for tok in ["Sağ", " olun.", " [[", "SON", "]]"]:
        out += c.feed(tok)
    out += c.finish("stop")
    assert c.ended
    assert out == [("Sağ olun.", None)]


def test_truncation_drops_short_fragment() -> None:
    c, timeline = run("Sifarişiniz bu gün kuryerdədir, axşama qədər çatacaq. Əlavə olaraq", finish="length")
    pieces = [p for p, _ in timeline]
    assert c.truncated
    assert pieces[-1][0].endswith("çatacaq.")
    assert all("Əlavə" not in p[0] for p in pieces)


def test_remainder_after_cut() -> None:
    c = server.Chunker()
    out = c.feed("Bəli. Sifarişiniz yoldadır, sabah")
    assert out == [("Bəli.", None)]
    assert c.remainder() == "Sifarişiniz yoldadır, sabah"
    c = server.Chunker()
    c.feed("Sifarişiniz yoldadır. Bəli. Sabah")
    assert c.remainder() == "Bəli. Sabah"
