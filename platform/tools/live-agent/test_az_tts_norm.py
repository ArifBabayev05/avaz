"""Table test for az_tts_norm.speakable / speech_register.  Run: python -m pytest tools/live-agent -q"""
from __future__ import annotations

import re
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from az_tts_norm import speakable, speech_register  # noqa: E402

B160 = '<break time="160ms"/>'
B90 = '<break time="90ms"/>'

CASES = [
    ("5-də", "beşdə"),
    ("2-ci", "ikinci"),
    ("6-cı", "altıncı"),
    ("20-ci", "iyirminci"),
    ("10-cu", "onuncu"),
    ("3-cü", "üçüncü"),
    ("4-cü", "dördüncü"),
    ("100-cü", "yüzüncü"),
    ("1000-ci", "mininci"),
    ("9-cu", "doqquzuncu"),
    ("1-ci", "birinci"),
    ("11-ci", "on birinci"),
    ("10-dan", "ondan"),
    ("5-dən", "beşdən"),
    ("2-yə", "ikiyə"),
    ("5-ə", "beşə"),
    ("6-ya", "altıya"),
    ("3-ü", "üçü"),
    ("2-si", "ikisi"),
    ("5-i", "beşi"),
    ("6-sı", "altısı"),
    ("2 450", "iki min dörd yüz əlli"),
    ("1200", "min iki yüz"),
    ("100", "yüz"),
    ("1000", "min"),
    ("2450 manat", "iki min dörd yüz əlli manat"),
    ("25.99 AZN", "iyirmi beş manat doxsan doqquz qəpik"),
    ("25,5 manat", "iyirmi beş manat əlli qəpik"),
    ("25 manat", "iyirmi beş manat"),
    ("25 AZN", "iyirmi beş manat"),
    ("%20", "iyirmi faiz"),
    ("20 %", "iyirmi faiz"),
    ("055 712 34 56", f"sıfır əlli beş {B160} yeddi yüz on iki {B160} otuz dörd {B160} əlli altı"),
    ("0557123456", f"sıfır əlli beş {B160} yeddi yüz on iki {B160} otuz dörd {B160} əlli altı"),
    ("+994 50 123 45 67", f"sıfır əlli {B160} yüz iyirmi üç {B160} qırx beş {B160} altmış yeddi"),
    ("050 012 05 00", f"sıfır əlli {B160} sıfır bir iki {B160} sıfır beş {B160} sıfır sıfır"),
    ("4-5-7-2-1", f"dörd {B90} beş {B90} yeddi {B90} iki {B90} bir"),
    ("12.05.2026", "on iki may iki min iyirmi altı"),
    ("12 may 2026", "on iki may iki min iyirmi altı"),
    ("12 may", "on iki may"),
    ("09:00", "saat doqquz"),
    ("09:30", "doqquz otuz"),
    ("18:45", "on səkkiz qırx beş"),
    ("KT-48213", f"ka te {B90} dörd {B90} səkkiz {B90} iki {B90} bir {B90} üç"),
    ("1234567", "bir iki üç dörd beş altı yeddi"),
    ("3 gün", "üç gün"),
    ("Bəli, 3, 6 və 12 aya var.", "Bəli, üç, altı və on iki aya var."),
    ("Sifarişiniz 5-də çatacaq, 25 manat ödəyəcəksiniz.", "Sifarişiniz beşdə çatacaq, iyirmi beş manat ödəyəcəksiniz."),
    ("Qiymət 5 & 6", "Qiymət beş &amp; altı"),
    ("a < b", "a &lt; b"),
    ("Sifarişiniz yoldadır.", "Sifarişiniz yoldadır."),
    ("Aydındır, indi baxıram.", "Aydındır, indi baxıram."),
    # times with case suffixes, 'saat' said once, leading zero minutes
    ("İş saatlarımız 10:00-dan 22:00-dək.", "İş saatlarımız ondan iyirmi ikiyədək."),
    ("Saat 10:00-da açılırıq.", "Saat onda açılırıq."),
    ("Mağaza 10:00-da açılır.", "Mağaza saat onda açılır."),
    ("12:05", "on iki sıfır beş"),
    ("Saat 12:05-də gəlin.", "Saat on iki sıfır beşdə gəlin."),
    # day of month after a genitive noun takes the possessive
    ("Sifarişiniz ayın 15-də çatacaq.", "Sifarişiniz ayın on beşində çatacaq."),
    ("Mayın 12-də gələcək.", "Mayın on ikisində gələcək."),
    ("ayın 1-dən", "ayın birindən"),
    ("mayın 12-sində", "mayın on ikisində"),
    ("ayın 15-ində", "ayın on beşində"),
    ("3 gün 5-də", "üç gün beşdə"),
    # grouped thousands in money
    ("Qiyməti 1 299 manat.", "Qiyməti min iki yüz doxsan doqquz manat."),
    ("2 450 manat", "iki min dörd yüz əlli manat"),
    ("1.299 manat", "min iki yüz doxsan doqquz manat"),
    ("1 299,50 manat", "min iki yüz doxsan doqquz manat əlli qəpik"),
    ("2 450.", "iki min dörd yüz əlli."),
    # hyphen-joined number words are read like a digit readback
    ("Dörd-beş-yeddi-iki-bir, düzdür?", f"dörd {B90} beş {B90} yeddi {B90} iki {B90} bir, düzdür?"),
    ("iki-üç gün", "iki-üç gün"),
]

# Call-center inputs (2026-10-14 front-end wave): the same spoken forms as training/tts/chatterbox/az_tts_text.py.
CALL_CENTER_CASES = [
    # phones: parentheses, Baku local 7-digit numbers, a case suffix after the last group, sentence-final 10 digits
    ("(012) 404-00-00", f"sıfır on iki {B160} dörd yüz dörd {B160} sıfır sıfır {B160} sıfır sıfır"),
    ("404 00 00 nömrəsinə", f"dörd yüz dörd {B160} sıfır sıfır {B160} sıfır sıfır nömrəsinə"),
    ("050 123 45 67-yə yazın.", f"sıfır əlli {B160} yüz iyirmi üç {B160} qırx beş {B160} altmış yeddiyə yazın."),
    ("Zəng edin: 0501234567.", f"Zəng edin: sıfır əlli {B160} yüz iyirmi üç {B160} qırx beş {B160} altmış yeddi."),
    # USSD: 3 digits as a number, 4 in pairs, '#' = diyez
    ("*100# yığın.", "ulduz yüz diyez yığın."),
    ("*1234#", "ulduz on iki otuz dörd diyez"),
    ("*100*1#", "ulduz yüz ulduz bir diyez"),
    # cards and codes: last-4 / OTP in pairs after nömrə/kod/rəqəm, card numbers digit by digit in fours
    ("Kartınızın son dörd rəqəmi 4521.", f"Kartınızın son dörd rəqəmi qırx beş {B160} iyirmi bir."),
    ("Kartın son 4 rəqəmi 0087-dir.", f"Kartın son dörd rəqəmi sıfır sıfır {B160} səksən yeddidir."),
    ("Təsdiq kodu: 482193.", f"Təsdiq kodu: qırx səkkiz {B160} iyirmi bir {B160} doxsan üç."),
    ("**** 4521 ilə bitən kart", f"qırx beş {B160} iyirmi bir ilə bitən kart"),
    ("4169 7388 1234 5678", f"dörd bir altı doqquz {B160} yeddi üç səkkiz səkkiz {B160} bir iki üç dörd {B160} beş altı yeddi səkkiz"),
    ("Sifariş nömrəniz 4589217.", "Sifariş nömrəniz dörd beş səkkiz doqquz iki bir yeddi."),
    ("Hesab nömrəsi 38010012345678.",
     f"Hesab nömrəsi üç səkkiz sıfır bir {B160} sıfır sıfır bir iki {B160} üç dörd beş altı {B160} yeddi səkkiz."),
    ("IBAN AZ21NABZ00000000137010001944",
     f"IBAN a ze iki bir {B160} en a be ze {B160} sıfır sıfır sıfır sıfır {B160} sıfır sıfır sıfır sıfır {B160} "
     f"bir üç yeddi sıfır {B160} bir sıfır sıfır sıfır {B160} bir doqquz dörd dörd"),
    ("KT48213-dür", f"ka te {B90} dörd {B90} səkkiz {B90} iki {B90} bir {B90} üçdür"),
    ("Sifariş #12345", "Sifariş nömrə bir iki üç dörd beş"),
    ("Müqavilə № 2024/117", "Müqavilə № iki min iyirmi dörd drob yüz on yeddi"),
    ("24/7 xidmət", "iyirmi dörd yeddi xidmət"),
    # money: ₼/AZN before the amount, 0 manat, suffixes, dot-thousands with decimal comma, dollars
    ("Borcunuz 45,25 AZN-dir.", "Borcunuz qırx beş manat iyirmi beş qəpikdir."),
    ("Məbləğ 120 ₼.", "Məbləğ yüz iyirmi manat."),
    ("₼15,50 ödəyin.", "on beş manat əlli qəpik ödəyin."),
    ("Balansınız 3 manat 40 qəpikdir.", "Balansınız üç manat qırx qəpikdir."),
    ("Komissiya 0,50 AZN", "Komissiya əlli qəpik"),
    ("Qiyməti 1.299,99 ₼.", "Qiyməti min iki yüz doxsan doqquz manat doxsan doqquz qəpik."),
    ("Kurs 1.7 manatdır.", "Kurs bir manat yetmiş qəpikdir."),
    ("Yəni 100 $.", "Yəni yüz dollar."),
    # percent, decimals, units, minus
    ("Faiz dərəcəsi 12,5% təşkil edir.", "Faiz dərəcəsi on iki tam onda beş faiz təşkil edir."),
    ("Endirim 20%-dir.", "Endirim iyirmi faizdir."),
    ("Qiymət 2.5 dəfə artıb.", "Qiymət iki tam onda beş dəfə artıb."),
    ("Məsafə 3,75 km-dir.", "Məsafə üç tam yüzdə yetmiş beş kilometrdir."),
    ("Paket 10 GB", "Paket on qiqabayt"),
    ("Hava -5 °C olacaq.", "Hava mənfi beş dərəcə olacaq."),
    # dates and time ranges
    ("2026-10-14 tarixində", "on dörd oktyabr iki min iyirmi altı tarixində"),
    ("14/10/2026", "on dörd oktyabr iki min iyirmi altı"),
    ("İş saatları 09:00-18:00.", "İş saatları doqquzdan on səkkizə qədər."),
    ("Filial 09:30-18:30 işləyir.", "Filial saat doqquz otuzdan on səkkiz otuza qədər işləyir."),
    ("Filial 09:00-18:00 arası işləyir.", "Filial saat doqquzla on səkkiz arası işləyir."),
    # ordinals with a case suffix, copula after numbers, ranges, a year with an ordinal after 'nömrə'
    ("3-cüdə görüşək", "üçüncüdə görüşək"),
    ("25-dir", "iyirmi beşdir"),
    ("Zəng 3-5 dəqiqə çəkəcək.", "Zəng üç-beş dəqiqə çəkəcək."),
    ("Nömrəniz 2026-cı ildə verilib.", "Nömrəniz iki min iyirmi altıncı ildə verilib."),
    ("mən. 12", "mənzil on iki"),
    # review round 2: '#' after USSD, grouped / round quantities, years and house numbers after 'nömrə', dot times,
    # fractions, ordinals after a slash number, suffixes after dates / foreign money / decimals, 'qəpiyə'
    ("*100# 1 düyməsini sıxın.", "ulduz yüz diyez bir düyməsini sıxın."),
    ("Kredit məbləği 1 500 000-dək", "Kredit məbləği bir milyon beş yüz minədək"),
    ("Şəhərdə 2000000 adam yaşayır.", "Şəhərdə iki milyon adam yaşayır."),
    ("Ödəniş AZN 1 500 000.", "Ödəniş bir milyon beş yüz min manat."),
    ("Endirim % 1 500", "Endirim min beş yüz faiz"),
    ("Kartınızın nömrəsi 2027 ilədək etibarlıdır.", "Kartınızın nömrəsi iki min iyirmi yeddi ilədək etibarlıdır."),
    ("Ev nömrəsi 1234.", "Ev nömrəsi min iki yüz otuz dörd."),
    ("Rəqəmsal bankçılıq 2023 ildə başladı.", "Rəqəmsal bankçılıq iki min iyirmi üç ildə başladı."),
    ("Zəng 3 -5 dəqiqə", "Zəng üç-beş dəqiqə"),
    ("Qiyməti 100 USD-dir.", "Qiyməti yüz dollardır."),
    ("Ödəniş 31.12.2026-dək", "Ödəniş otuz bir dekabr iki min iyirmi altıyadək"),
    ("İş vaxtı: 09.00-18.00", "İş vaxtı: saat doqquzdan on səkkizə qədər"),
    ("Saat 14.30-da gəlin.", "Saat on dörd otuzda gəlin."),
    ("Qiymət 1.50-dən 2.50-yə qədər", "Qiymət bir tam yüzdə əllidən iki tam yüzdə əlliyə qədər"),
    ("Kreditin 3/4 hissəsi", "Kreditin dörddə üç hissəsi"),
    ("Sənəd 2024/117-ci bənd", "Sənəd iki min iyirmi dörd drob yüz on yeddinci bənd"),
    ("Qiymət 0,50 AZN-ə endi.", "Qiymət əlli qəpiyə endi."),
    ("Tel.: 012 404 00 00", f"telefon: sıfır on iki {B160} dörd yüz dörd {B160} sıfır sıfır {B160} sıfır sıfır"),
    ("Babək pr. 12", "Babək prospekti on iki"),
    ("yəni mən. 2013-cü ildə", "yəni mən. iki min on üçüncü ildə"),  # the pronoun, not 'mənzil'
]


@pytest.mark.parametrize("text,expected", CASES + CALL_CENTER_CASES)
def test_speakable(text: str, expected: str) -> None:
    assert speakable(text) == expected


@pytest.mark.parametrize("text,expected", CASES + CALL_CENTER_CASES)
def test_output_is_xml(text: str, expected: str) -> None:
    ET.fromstring(f"<s>{speakable(text)}</s>")


def _chatterbox_chain(text: str) -> str:
    """What the live agent's Chatterbox path speaks: speech_register(speakable()) -> short SSML breaks as commas
    (server.cb_plan) -> az_tts_text.normalize."""
    from az_tts_text import normalize  # noqa: PLC0415

    plain = re.sub(r'\s*<break time="\d+ms"/>\s*', ", ", speech_register(speakable(text)))
    return normalize(plain.replace("&amp;", "&").replace("&lt;", "<").replace("&gt;", ">"))


def test_same_spoken_form_as_training_normaliser() -> None:
    """Both front-ends agree on every call-center case of test_az_tts_text.py; the only allowed difference is the
    pause between the digits of a letter+digit code (speakable keeps its 90 ms digit breaks) and the hyphen of a number
    range ("üç-beş" vs "üç beş")."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "training" / "tts" / "chatterbox"))
    from test_az_tts_text import CASES as TRAINING_CASES  # noqa: PLC0415

    bad = []
    for raw, want in TRAINING_CASES:
        got = _chatterbox_chain(raw)
        code = re.search(r"\b[A-ZƏÖÜĞİŞÇ]{1,4}-?\d{3,}", raw)
        if code:
            got, want = got.replace(", ", " "), want.replace(", ", " ")
        if re.search(r"\d\s*-\d", raw):  # a range "3-5": speakable says "üç-beş", the training normaliser "üç beş"
            got = got.replace("-", " ")
        if got != want:
            bad.append((raw, got, want))
    assert not bad, "\n".join(f"{r!r}\n  live {g!r}\n  want {w!r}" for r, g, w in bad)


REGISTER_CASES = [
    ("lakin", "amma"),
    ("Lakin sabah gələcək.", "Amma sabah gələcək."),
    ("Bu model mövcuddur.", "Bu model var."),
    ("Bu rəng mövcud deyil.", "Bu rəng yoxdur."),
    ("həmçinin zəmanət var", "həm də zəmanət var"),
    ("Hörmətli müştəri, sifarişiniz yoldadır.", "sifarişiniz yoldadır."),
    ("Sizə necə kömək edə bilərəm?", "Necə kömək edə bilərəm?"),
    ("Əlbəttə ki, əlbəttə", "Əlbəttə"),
    ("Sifariş № 5", "Sifariş nömrə 5"),
    ("lakinlər", "lakinlər"),  # whole-word only
    # the written-channel idiom becomes a call; writing an 'ərizə' or a 'şikayət' is a real procedure and stays
    ("İstəsəniz, sabah bizə yenə yaza bilərsiniz.", "İstəsəniz, sabah bizə yenə zəng edə bilərsiniz."),
    ("Bizə yaza bilərsiniz.", "Bizə zəng edə bilərsiniz."),
    ("Mesaj yazın.", "Zəng edin."),
    ("Mağazaya yaxınlaşıb ərizə yaza bilərsiniz.", "Mağazaya yaxınlaşıb ərizə yaza bilərsiniz."),
    ("Şikayətinizi yaza bilərsiniz.", "Şikayətinizi yaza bilərsiniz."),
    ("Zəmanət yazın sonuna qədərdir.", "Zəmanət yazın sonuna qədərdir."),  # the noun 'yazın'
    ("Nömrənizi yazın.", "Nömrənizi yazın."),
    ("Çekdə yazılıb, yazınız gəlib.", "Çekdə yazılıb, yazınız gəlib."),
]


@pytest.mark.parametrize("text,expected", REGISTER_CASES)
def test_register(text: str, expected: str) -> None:
    assert speech_register(text) == expected


def test_env_bypass(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AZCALL_LIVE_TTS_NORM", "0")
    assert speakable("5 manat & 6") == "5 manat &amp; 6"
    monkeypatch.setenv("AZCALL_LIVE_REGISTER", "0")
    assert speech_register("lakin") == "lakin"
