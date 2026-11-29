"""dedupe_prelude() (no second acknowledgement after a filler clip), filler_redundant() / the deferred filler decision
in end_point() (no 'bir saniyə' before a goodbye), neutral clips before a caller's question, and the telephone /
loanword persona rules. Cases come from work/live-qa/round1 and its review."""
from __future__ import annotations

import asyncio
import json
import re
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import server  # noqa: E402

# server.py reads AZCALL_LIVE_TTS (and the voice / native-clip switches) once at import, so a shell with
# AZCALL_LIVE_TTS=chatterbox used to send reply() down the Chatterbox path (no model in the test venv -> 2 failures).
# These tests are about the text, not the engine: every test runs against the Azure-default module state and env.
DEFAULT_ENGINE_STATE = {"LOCAL_TTS": "azure", "VOICE": "az-AZ-BanuNeural", "CLIP_VOICE": "az-AZ-BanuNeural",
                        "NATIVE_CLIPS": False}


@pytest.fixture(autouse=True)
def default_engine(monkeypatch: pytest.MonkeyPatch) -> None:
    import os  # noqa: PLC0415

    for name in [n for n in os.environ if n.startswith("AZCALL_LIVE_")]:
        monkeypatch.delenv(name)
    for name, value in DEFAULT_ENGINE_STATE.items():
        monkeypatch.setattr(server, name, value)

# (filler clip, first Chunker piece, ACK-merged follower, expected first piece)
OBSERVED = [
    ("Bəli.", "Bəli, göndəririk.", "Gəncəyə 3-5 iş gününə çatır.", "Göndəririk."),
    ("Hə.", "Aydındır, dəqiqləşdirim.", "Rasprotika ilə hansı məhsulu nəzərdə tutursunuz?", "Dəqiqləşdirim."),
    ("Hə.", "Bəli, olar.", "İlkin ödəniş olmur.", "Olar."),
]


@pytest.mark.parametrize("prelude,piece,tail,expected", OBSERVED)
def test_observed_double_acknowledgements(prelude: str, piece: str, tail: str, expected: str) -> None:
    assert server.dedupe_prelude(piece, prelude, tail=tail) == expected


@pytest.mark.parametrize("prelude,piece,tail,expected", [
    # an affirmative filler already said yes: any acknowledgement opener goes, a 1-word remainder is fine ("Hə. Olar.")
    ("Hə.", "Bəli, olar.", "", "Olar."),
    ("Bəli.", "Hə, olar.", "", "Olar."),
    ("Bəli.", "Bəli, olar.", "", "Olar."),
    ("Bəli.", "Əlbəttə ki, kömək edərəm.", "", "Kömək edərəm."),
    ("Bəli.", "Təbii ki, olar.", "", "Olar."),
    ("Bəli, bir saniyə.", "Bəli, indi baxıram.", "", "İndi baxıram."),            # Azerbaijani capital İ
    ("Bəli.", "Bəli, aydındır, baxıram.", "", "Baxıram."),
    ("Hə.", "Bəli.", "", "Bəli."),                                                # never strip to nothing
    ("Hə.", "Bəli.", "Göndəririk, Gəncəyə 3-5 gün.", ""),                         # ... unless the follower stands alone
    ("Bəli.", "Bəli. Bəli.", "", "Bəli."),
    # the separator is mandatory: these openers are content
    ("Bəli.", "Yaxşı olar ki, çeki də gətirəsiniz.", "", "Yaxşı olar ki, çeki də gətirəsiniz."),
    ("Bəli.", "Yaxşı ki, vaxtında zəng etdiniz.", "", "Yaxşı ki, vaxtında zəng etdiniz."),
    ("Bəli.", "Təbii dəri çantadır.", "", "Təbii dəri çantadır."),
    ("Hə.", "Həmin gün çatacaq.", "", "Həmin gün çatacaq."),                      # whole word only
    ("Hə.", "Bəli?", "", "Bəli?"),
    ("Hə.", "Bəli…", "", "Bəli…"),
    ("Hə.", "Sifarişiniz yoldadır.", "", "Sifarişiniz yoldadır."),
    ("Bəli.", "Yox, çek mütləq lazımdır.", "", "Yox, çek mütləq lazımdır."),
    # after a non-affirmative filler the LLM's 'Bəli'/'Düzdür'/'Oldu' IS the answer
    ("Bir saniyə.", "Bəli.", "Başqa sualınız var?", "Bəli."),
    ("Bir saniyə, baxıram.", "Düzdür.", "Bazar ertəsi saat 10-dan açığıq.", "Düzdür."),
    ("Bir saniyə.", "Oldu.", "Sabah zəng edərik.", "Oldu."),
    ("Bir saniyə.", "Düzdür, 050 712 34 56, qeyd etmişəm.", "", "Düzdür, 050 712 34 56, qeyd etmişəm."),
    ("Bir saniyə.", "Yaxşı olar ki, çeki də gətirəsiniz.", "", "Yaxşı olar ki, çeki də gətirəsiniz."),
    ("Bir saniyə.", "Baş üstə, müraciətinizi qeyd etdim.", "", "Baş üstə, müraciətinizi qeyd etdim."),
    ("Bir saniyə.", "Əlbəttə ki, kömək edərəm.", "", "Əlbəttə ki, kömək edərəm."),
    # a literal repeat of the filler's words goes after any filler, 1-3 words up to a separator
    ("Bir saniyə, baxıram.", "Baxıram, sabah kuryer zəng edəcək.", "", "Sabah kuryer zəng edəcək."),
    ("Bir saniyə.", "Bir saniyə, yoxlayıram.", "", "Yoxlayıram."),
    ("Hə, bir saniyə.", "Hə, bir saniyə, baxıram.", "", "Baxıram."),
    ("Bəli, təşəkkür edirəm.", "Təşəkkür edirəm. Sizə geri zəng ediləcək.", "", "Sizə geri zəng ediləcək."),
    ("Bir saniyə, baxıram.", "Bir dəqiqə, yoxlayıram.", "", "Bir dəqiqə, yoxlayıram."),   # not all words repeated
    ("Bir saniyə, baxıram.", "Baxıram.", "", "Baxıram."),
    (None, "Bəli, göndəririk.", "Gəncəyə çatır.", "Bəli, göndəririk."),           # no filler was played
    ("Hə.", "", "x", ""),
])
def test_dedupe_guards(prelude: str | None, piece: str, tail: str, expected: str) -> None:
    assert server.dedupe_prelude(piece, prelude, tail=tail) == expected


@pytest.mark.parametrize("text,redundant", [
    # closings and short acknowledgements: a 'bir saniyə' before them is absurd
    ("Yaxşı, sağ olun.", True),
    ("Yaxşı, onda sabah zəng edərəm.", True),
    ("Aydındır, spasibo.", True),
    ("Aydındır, təşəkkür.", True),
    ("Çox sağ olun, hələlik, görüşərik.", True),
    ("Yaxşı, onda gələrəm mağazaya.", True),
    ("Yaxşı, gözləyirəm zəngi.", True),
    ("Sağ olun.", True),
    ("Hə, düzdür.", True),
    ("Hə, düzdür, elədir.", True),
    ("Hə, Bakıdayam, Yasamalda.", True),
    ("Yox.", True),
    ("", True),
    # questions are never redundant, with or without the '?' the STT may drop
    ("Bəs zəmanət neçə aydır?", False),                                           # round 1: the filler there was good
    ("Bəs zəmanət neçə aydır.", False),
    ("Çatdırılma neçə günə olur?", False),
    ("Yaxşı, bəs neçə günə olur", False),
    ("Telefon yaxşı işləmir, zəmanətə düşür?", False),
    ("Sifarişim gəldi, amma qutu əzik oldu, indi nə edim?", False),
    ("İlkin ödəniş olmasa da olar?", False),
    ("Təşəkkür edirəm, bəs çatdırılma neçə günə olur?", False),
    ("Yaxşı, onda mənə deyin, hissəli ödənişə hansı sənədlər lazımdır və neçə aya olur?", False),
    ("Yaxşı, bəs mənim sifarişim niyə gəlməyib, iki həftədir gözləyirəm?", False),
    ("Hə, mənim soyuducum iki həftədir təmirdədir, heç kim məlumat vermir, nə edim?", False),
    # long statements: the ack word is a discourse marker, not the message
    ("Bəli, 4 5 7 2 1, sifariş nömrəm budur, baxın zəhmət olmasa", False),
    ("Oldu, onda mən sabah mağazaya gələrəm, çeki də götürərəm.", False),
    ("Mənim soyuducum iki həftədir təmirdədir, heç kim məlumat vermir.", False),
    ("Karoçe, bir də mənə Rasprotika haqqında deyin.", False),
    ("Çeki var, qutusu da var qaytara bilərəm.", False),
    ("Zəmanət var", False),
    ("Yoxlayın zəhmət olmasa, sifarişim niyə hələ gəlməyib.", False),            # 'yox' is not 'yoxlayın'
    ("Bəlkə sabah gətirərsiniz, mən evdə olmayacam axı.", False),                 # 'bəli' is not 'bəlkə'
])
def test_filler_redundant(text: str, redundant: bool) -> None:
    assert server.filler_redundant(text) is redundant


def test_speculative_text_is_read_only_when_done() -> None:
    loop = asyncio.new_event_loop()
    try:
        pending = loop.create_future()
        assert server.speculative_text(pending) is None            # a pending decode is never awaited
        done = loop.create_future()
        done.set_result(("Yaxşı, sağ olun.", 0.1, 900.0))
        assert server.speculative_text(done) == "Yaxşı, sağ olun."
        failed = loop.create_future()
        failed.set_exception(RuntimeError("decode"))
        assert server.speculative_text(failed) is None
        cancelled = loop.create_future()
        cancelled.cancel()
        assert server.speculative_text(cancelled) is None
        assert server.speculative_text(None) is None
    finally:
        loop.close()


def test_persona_telephone_and_loanword_rules() -> None:
    prompt = server.system_prompt()
    assert "zəng edə bilərsiniz" in prompt and "mağazaya yaxınlaşa bilərsiniz" in prompt
    assert "RUS SÖZLƏRİ" in prompt and "rassroçka və ya raskroçka = hissəli ödəniş" in prompt
    assert '"Rasprotika", "raskroçka", "rasroçka" = rassroçka' in prompt       # canonical form, then the variants
    for word in ("kredit", "brak", "abmen", "perezvon", "dastavka", "karoçe", "spasibo"):
        assert re.search(rf"(?<![\w]){word}(?![\w])", prompt), word


def test_fewshot_demonstrates_the_corrupted_loanword() -> None:
    users = [m["content"] for m in server.FEWSHOT if m["role"] == "user"]
    assert any("Rasprotika" in u for u in users)                      # the STT corruption that failed, not the clean word
    i = [m["content"] for m in server.FEWSHOT].index("Karoçe, Rasprotika haqqında deyin.")
    answer, previous = server.FEWSHOT[i + 1], server.FEWSHOT[i - 1]
    assert answer["role"] == "assistant" and "hissəli ödəniş" in answer["content"]
    assert not re.search(r"\d", answer["content"])  # terms (months, amounts) come only from FAKTLAR
    assert answer["content"].split(",")[0] != previous["content"].split(",")[0]  # different opener
    assert server.split_sentences(answer["content"])[-1] != server.split_sentences(previous["content"])[-1]
    assert "Karoçe, Rasprotika haqqında deyin." in server.PERSONA_AZ  # mirrored in NÜMUNƏLƏR


def test_pick_neutral_never_affirms(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(server, "CLIPS", {name: [server.Clip(t, b"", 0.1) for t in texts]
                                          for name, (_k, texts) in server.CLIP_SETS.items()})
    short = {server.pick("ACK_SHORT", neutral=True).text for _ in range(200)}
    long_ = {server.pick("ACK_LONG", neutral=True).text for _ in range(200)}
    assert short == {"Bir saniyə.", "İndi baxıram."} and long_ == {"Bir saniyə, baxıram.", "Bir saniyə, yoxlayıram."}
    assert {server.pick("ACK_SHORT", avoid="Bir saniyə.", neutral=True).text for _ in range(50)} == {"İndi baxıram."}
    # a set without a neutral clip keeps its clips; without the flag nothing changes
    assert {server.pick("AFTER_ANSWER", neutral=True).text for _ in range(200)} == set(server.CLIP_SETS["AFTER_ANSWER"][1])
    assert {server.pick("ACK_SHORT").text for _ in range(200)} == set(server.CLIP_SETS["ACK_SHORT"][1])


class FakeSocket:
    def __init__(self) -> None:
        self.messages: list[dict] = []
        self.frames = 0

    async def send_text(self, text: str) -> None:
        self.messages.append(json.loads(text))

    async def send_bytes(self, data: bytes) -> None:
        self.frames += 1


def test_reply_speaks_and_shows_the_deduped_text(monkeypatch: pytest.MonkeyPatch) -> None:
    """End to end through reply(): filler 'Bəli.' then the LLM's 'Bəli, göndəririk. Gəncəyə ...' -> one synthesis document
    without the second 'Bəli', the same text in agent_text, and 'Bəli.' + spoken text in the history."""
    synthesised: list[str] = []

    def fake_stream(history, stop, prelude=None, holder=None):
        assert prelude == "Bəli."
        for delta in ["Bəli, ", "göndəririk.", " Gəncəyə 3-5 iş gününə", " çatır."]:
            yield delta
        yield ("__finish__", "stop")

    def fake_tts(ssml: str) -> bytes:
        synthesised.append(ssml)
        return bytes(2 * 2400)

    monkeypatch.setattr(server, "llm_stream", fake_stream)
    monkeypatch.setattr(server, "tts", fake_tts)
    monkeypatch.setattr(server, "PACE_LEAD_S", 100.0)

    async def main() -> tuple[FakeSocket, server.Call]:
        sock = FakeSocket()
        call = server.Call(sock, asyncio.get_running_loop())
        call.first_turn = False
        await call.reply("Bölgələrə də göndərirsiniz?", "Bəli.")
        return sock, call

    sock, call = asyncio.run(main())
    agent_text = [m["text"] for m in sock.messages if m["type"] == "agent_text"]
    assert agent_text == ["Göndəririk. Gəncəyə 3-5 iş gününə çatır."]
    assert len(synthesised) == 1 and "Bəli" not in synthesised[0] and "Göndəririk" in synthesised[0]
    assert call.history[-1] == {"role": "assistant", "content": "Bəli. Göndəririk. Gəncəyə 3-5 iş gününə çatır."}
    assert sock.messages[-1]["type"] == "agent_done" and "error" not in sock.messages[-1]


def test_reply_keeps_the_answer_after_a_neutral_filler(monkeypatch: pytest.MonkeyPatch) -> None:
    """Filler 'Bir saniyə.' then the LLM's 'Bəli. Başqa sualınız var?': the 'Bəli' is the answer, ACK-merged with its
    follower, and must reach the SSML, agent_text and the history."""
    synthesised: list[str] = []

    def fake_stream(history, stop, prelude=None, holder=None):
        for delta in ["Bəli.", " Başqa sualınız", " var?"]:
            yield delta
        yield ("__finish__", "stop")

    def fake_tts(ssml: str) -> bytes:
        synthesised.append(ssml)
        return bytes(2 * 2400)

    monkeypatch.setattr(server, "llm_stream", fake_stream)
    monkeypatch.setattr(server, "tts", fake_tts)
    monkeypatch.setattr(server, "PACE_LEAD_S", 100.0)

    async def main() -> tuple[FakeSocket, server.Call]:
        sock = FakeSocket()
        call = server.Call(sock, asyncio.get_running_loop())
        call.first_turn = False
        await call.reply("Sabah gətirə bilərsiniz?", "Bir saniyə.")
        return sock, call

    sock, call = asyncio.run(main())
    assert [m["text"] for m in sock.messages if m["type"] == "agent_text"] == ["Bəli. Başqa sualınız var?"]
    assert len(synthesised) == 1 and "Bəli" in synthesised[0]
    assert call.history[-1] == {"role": "assistant", "content": "Bir saniyə. Bəli. Başqa sualınız var?"}


# ---------------------------------------------------------------- end_point: filler decision
DECODE_MARK = "__decode__"


def run_end_point(monkeypatch: pytest.MonkeyPatch, text: str, speech_ms: float, last_sentence: str = "Sabah çatacaq.",
                  spec_text: str | None = None, turn_idx: int = 2, ema_first_audio_ms: float = 700.0):
    """Drive Call.end_point() with a faked decode (records DECODE_MARK in the message list when it runs), the clip
    texts of CLIP_SETS as clips, and a faked reply() that records its (user_text, prelude). Returns (socket, replies)."""
    replies: list[tuple[str, str | None]] = []
    sock = FakeSocket()

    def fake_decode(audio):
        sock.messages.append({"type": DECODE_MARK})
        return text, 0.1, 1200.0

    async def fake_reply(self, user_text, prelude=None, resume_pieces=None):
        replies.append((user_text, prelude))

    monkeypatch.setattr(server, "decode", fake_decode)
    monkeypatch.setattr(server.Call, "reply", fake_reply)
    monkeypatch.setattr(server, "CLIPS", {name: [server.Clip(t, b"", 0.1) for t in texts]
                                          for name, (_k, texts) in server.CLIP_SETS.items()})

    async def main() -> None:
        call = server.Call(sock, asyncio.get_running_loop())
        call.first_turn = False
        call.turn_idx = turn_idx  # end_point increments it; 3 is not a skipped (every third) turn
        call.last_agent_sentence = last_sentence
        call.ema_first_audio_ms = ema_first_audio_ms
        call.speaking, call.speech_ms = True, speech_ms
        call.buffer = np.zeros(int(server.SR * speech_ms / 1000), dtype=np.float32)
        call.last_speech_idx = len(call.buffer)
        if spec_text is not None:
            call.spec_job = asyncio.get_running_loop().create_future()
            call.spec_job.set_result((spec_text, 0.1, 1200.0))
        await call.end_point("DEFAULT", 500.0)
        if call.reply_task is not None:
            await call.reply_task

    asyncio.run(main())
    return sock, replies


def fillers(sock: FakeSocket) -> list[str]:
    """Texts of the acknowledgement clips (agent_start kind K_FILLER), not the UNHEARD clips which are also 'filler'."""
    out, kind = [], None
    for m in sock.messages:
        if m["type"] == "agent_start":
            kind = m["kind"]
        elif m["type"] == "agent_text" and m.get("filler") and kind == server.K_FILLER:
            out.append(m["text"])
    return out


def test_short_closing_gets_no_filler(monkeypatch: pytest.MonkeyPatch) -> None:
    # round 1: 'Yaxşı, sağ olun.' -> 'Bir saniyə. | Baş üstə...'; the decision now waits for the text
    sock, replies = run_end_point(monkeypatch, "Yaxşı, sağ olun.", speech_ms=1200)
    assert fillers(sock) == [] and replies == [("Yaxşı, sağ olun.", None)]
    sock, replies = run_end_point(monkeypatch, "Yaxşı, onda sabah zəng edərəm.", speech_ms=2000, last_sentence="Hansı modelə baxırsınız?")
    assert fillers(sock) == [] and replies == [("Yaxşı, onda sabah zəng edərəm.", None)]


def test_short_question_gets_a_late_filler(monkeypatch: pytest.MonkeyPatch) -> None:
    sock, replies = run_end_point(monkeypatch, "Bəs zəmanət neçə aydır?", speech_ms=1400)
    assert len(fillers(sock)) == 1 and replies == [("Bəs zəmanət neçə aydır?", fillers(sock)[0])]
    types = [m["type"] for m in sock.messages]
    assert types.index(DECODE_MARK) < types.index("agent_start") < types.index("user_text")  # after STT, before user_text
    assert sock.messages[types.index("agent_start")]["kind"] == server.K_FILLER
    assert not server.AFFIRMATIVE_RE.search(fillers(sock)[0])  # the caller asked: no 'Bəli.' before the answer


def test_long_utterance_gets_the_filler_before_stt(monkeypatch: pytest.MonkeyPatch) -> None:
    sock, replies = run_end_point(monkeypatch, "Mənim soyuducum iki həftədir təmirdədir, heç kim məlumat vermir.", speech_ms=3000)
    assert len(fillers(sock)) == 1 and replies[0][1] == fillers(sock)[0]
    types = [m["type"] for m in sock.messages]
    assert types.index("agent_start") < types.index(DECODE_MARK) < types.index("user_text")


def test_finished_speculative_decode_decides_at_once(monkeypatch: pytest.MonkeyPatch) -> None:
    sock, replies = run_end_point(monkeypatch, "Yaxşı, sağ olun.", speech_ms=1200, spec_text="Yaxşı, sağ olun.")
    assert fillers(sock) == [] and replies == [("Yaxşı, sağ olun.", None)] and DECODE_MARK not in [m["type"] for m in sock.messages]
    sock, replies = run_end_point(monkeypatch, "Bəs zəmanət neçə aydır?", speech_ms=1400, spec_text="Bəs zəmanət neçə aydır?")
    assert len(fillers(sock)) == 1 and replies[0][1] == fillers(sock)[0]


def test_answer_to_the_agents_question(monkeypatch: pytest.MonkeyPatch) -> None:
    # 'Hə, düzdür.' after '..., düzdür?': no 'Bəli, təşəkkür edirəm.' clip before the LLM's own 'Təşəkkür edirəm.'
    sock, replies = run_end_point(monkeypatch, "Hə, düzdür.", speech_ms=1000, last_sentence="050 712 34 56, düzdür?")
    assert fillers(sock) == [] and replies == [("Hə, düzdür.", None)]
    # a substantive answer to the agent's question may take an affirmative AFTER_ANSWER clip
    seen = set()
    for _ in range(30):
        sock, replies = run_end_point(monkeypatch, "Nömrəsi üç iki yeddi səkkiz bir.", speech_ms=1000,
                                      last_sentence="Sifariş nömrənizi deyə bilərsiniz?")
        assert len(fillers(sock)) == 1 and replies[0][1] == fillers(sock)[0]
        seen.add(fillers(sock)[0])
    assert seen <= set(server.CLIP_SETS["AFTER_ANSWER"][1]) and any(server.AFFIRMATIVE_RE.search(t) for t in seen)


def test_callers_own_turn_gets_only_neutral_clips(monkeypatch: pytest.MonkeyPatch) -> None:
    # 'Çek olmasa qaytarmaq olar?' -> 'Bəli. | Yox, çek lazımdır.' must not happen: the agent did not ask anything
    seen = set()
    for speech_ms, ema in ((1500, 700.0), (3000, 700.0), (3000, 2000.0)):
        for _ in range(20):
            sock, _replies = run_end_point(monkeypatch, "Çek olmasa qaytarmaq olar?", speech_ms=speech_ms, ema_first_audio_ms=ema)
            seen.update(fillers(sock))
    assert seen == {"Bir saniyə.", "İndi baxıram.", "Bir saniyə, baxıram.", "Bir saniyə, yoxlayıram."}


def test_filler_skip_rules_still_hold(monkeypatch: pytest.MonkeyPatch) -> None:
    sock, replies = run_end_point(monkeypatch, "Bəs zəmanət neçə aydır?", speech_ms=1400, turn_idx=0)   # caller's first turn
    assert fillers(sock) == [] and replies[0][1] is None
    sock, replies = run_end_point(monkeypatch, "Bəs zəmanət neçə aydır?", speech_ms=1400, turn_idx=1)   # every third turn
    assert fillers(sock) == [] and replies[0][1] is None
    sock, replies = run_end_point(monkeypatch, "Bəs zəmanət neçə aydır?", speech_ms=700)                # very short speech
    assert fillers(sock) == [] and replies[0][1] is None
    sock, replies = run_end_point(monkeypatch, "Davam edin.", speech_ms=1000)                           # backchannel
    assert fillers(sock) == [] and replies == [] and sock.messages[-1]["type"] == "listening"
    sock, replies = run_end_point(monkeypatch, "", speech_ms=1000)                                      # nothing heard
    assert fillers(sock) == [] and replies == [] and sock.messages[-1]["type"] == "listening"
    assert [m["kind"] for m in sock.messages if m["type"] == "agent_start"] == [server.K_UNHEARD]       # only the apology
