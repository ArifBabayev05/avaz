"""build_ssml(): well-formed XML for every class, clamps hold, deterministic seed jitter."""
from __future__ import annotations

import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import server  # noqa: E402
from az_tts_norm import speakable  # noqa: E402

SAMPLES = {
    "GREETING": "Salam, Kontakt çağrı mərkəzi, Ayseləm, buyurun.",
    "QUESTION": "Sifariş nömrənizi deyə bilərsiniz?",
    "APOLOGY": "Bağışlayın, bu barədə dəqiq məlumatım yoxdur.",
    "ACK": "Bəli, aydındır.",
    "NUMBERS": "Çatdırılma 3 gün çəkir, 25 manat olur.",
    "CLAUSE": "Bəli, sifarişinizi yoxladım,",
    "DEFAULT": "Sifarişiniz bu gün kuryerdədir, axşama qədər çatacaq.",
}
NS = {"s": "http://www.w3.org/2001/10/synthesis", "mstts": "http://www.w3.org/2001/mstts"}


def _rate(ssml: str) -> int:
    root = ET.fromstring(ssml)
    prosody = root.find(".//s:prosody", NS)
    assert prosody is not None
    return int(prosody.get("rate").rstrip("%"))


@pytest.mark.parametrize("kind", list(SAMPLES))
def test_every_class_is_well_formed(kind: str) -> None:
    body = speakable(SAMPLES[kind])
    ssml = server.build_ssml(body, kind, seed="x")
    root = ET.fromstring(ssml)
    assert root.tag == "{http://www.w3.org/2001/10/synthesis}speak"
    voice = root.find("s:voice", NS)
    assert voice is not None and voice.get("name") == server.VOICE
    assert len(root.findall(".//mstts:silence", NS)) == 3
    prosody = root.find(".//s:prosody", NS)
    rate = int(prosody.get("rate").rstrip("%"))
    base = server.PROSODY[kind][0]
    if kind in ("NUMBERS", "ACK"):
        assert rate == base
    else:
        assert abs(rate - base) <= 1
    assert -12 <= rate <= 10
    pitch = prosody.get("pitch")
    if pitch is not None:
        assert -6 <= int(pitch.rstrip("%")) <= 6
    assert "".join(prosody.itertext()).strip()


def test_classify() -> None:
    assert server.classify("Salam, buyurun.", False, False) == "GREETING"
    assert server.classify("Nə isə.", True, True) == "GREETING"
    assert server.classify(SAMPLES["QUESTION"], False, False) == "QUESTION"
    assert server.classify(SAMPLES["APOLOGY"], False, False) == "APOLOGY"
    assert server.classify("Bəli, aydındır.", False, False) == "ACK"
    assert server.classify(SAMPLES["NUMBERS"], False, False) == "NUMBERS"
    assert server.classify("Sifarişinizi indi yoxlayıram sizin üçün, bir saniyə,", False, False, "CLAUSE") == "CLAUSE"
    assert server.classify(SAMPLES["DEFAULT"], False, False) == "DEFAULT"
    assert server.classify("Çatdırılma pulsuzdur, bəli, hə, aydın.", False, False, changed=True) == "NUMBERS"


def test_seed_determinism() -> None:
    a = server.build_ssml("Aydındır.", "DEFAULT", seed="Aydındır.|1")
    b = server.build_ssml("Aydındır.", "DEFAULT", seed="Aydındır.|1")
    assert a == b
    rates = {_rate(server.build_ssml("Aydındır.", "DEFAULT", seed=f"Aydındır.|{i}")) for i in range(30)}
    assert rates <= {3, 4, 5} and len(rates) > 1


def test_clamping(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(server.PROSODY, "DEFAULT", (40, 20, 0))
    monkeypatch.setitem(server.PROSODY, "APOLOGY", (-40, -20, -1))
    hi = ET.fromstring(server.build_ssml("Salam.", "DEFAULT", seed="s")).find(".//s:prosody", NS)
    lo = ET.fromstring(server.build_ssml("Salam.", "APOLOGY", seed="s")).find(".//s:prosody", NS)
    assert hi.get("rate") == "+10%" and hi.get("pitch") == "+6%"
    assert lo.get("rate") == "-12%" and lo.get("pitch") == "-6%" and lo.get("volume") == "-6"


def test_breaks_survive_and_env_toggles(monkeypatch: pytest.MonkeyPatch) -> None:
    body = speakable("Nömrəniz 4-5-7-2-1, düzdür?")
    ssml = server.build_ssml(body, "QUESTION", seed="n")
    root = ET.fromstring(ssml)
    assert len(root.findall(".//s:break", NS)) == 4
    monkeypatch.setenv("AZCALL_LIVE_MSTTS", "0")
    monkeypatch.setenv("AZCALL_LIVE_SSML_PROSODY", "0")
    flat = server.build_ssml("Salam.", "APOLOGY", seed="n")
    root = ET.fromstring(flat)
    assert not root.findall(".//mstts:silence", NS)
    prosody = root.find(".//s:prosody", NS)
    assert prosody.get("rate") == "+4%" and prosody.get("pitch") is None and prosody.get("volume") is None


def test_volume_attribute_has_no_unit():
    import server as S
    ssml = S.build_ssml("Bağışlayın, eşitmədim.", "APOLOGY", seed="x")
    assert "dB" not in ssml
    assert 'volume="-6"' in ssml
