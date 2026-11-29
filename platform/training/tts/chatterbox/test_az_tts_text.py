"""Call-center table test for az_tts_text.normalize (the Chatterbox TTS front-end).

Each case is a realistic operator / IVR input and the spoken Azerbaijani form a Baku call-center operator would say.
Run: .venv/bin/python -m pytest -q training/tts/chatterbox/test_az_tts_text.py   (or any python: python3 <this file>)
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import az_tts_text as T  # noqa: E402
from az_tts_text import normalize  # noqa: E402

CASES = [
    # --- phone numbers: Baku grouping 0XX, XXX, XX, XX; "+994 50" is said as the domestic "sıfır əlli"
    ("Nömrəmiz +994 50 123 45 67.", "nömrəmiz sıfır əlli, yüz iyirmi üç, qırx beş, altmış yeddi."),
    ("050-123-45-67 nömrəsinə zəng edin.", "sıfır əlli, yüz iyirmi üç, qırx beş, altmış yeddi nömrəsinə zəng edin."),
    ("Ofis nömrəsi 012 404 00 00.", "ofis nömrəsi sıfır on iki, dörd yüz dörd, sıfır sıfır, sıfır sıfır."),
    ("Bizə (012) 404-00-00 nömrəsindən zəng edin.",
     "bizə sıfır on iki, dörd yüz dörd, sıfır sıfır, sıfır sıfır nömrəsindən zəng edin."),
    ("+994 12 404 00 00", "sıfır on iki, dörd yüz dörd, sıfır sıfır, sıfır sıfır"),
    ("0501234567", "sıfır əlli, yüz iyirmi üç, qırx beş, altmış yeddi"),
    ("404 00 00 nömrəsinə zəng edin.", "dörd yüz dörd, sıfır sıfır, sıfır sıfır nömrəsinə zəng edin."),
    ("050 123 45 67-yə yazın.", "sıfır əlli, yüz iyirmi üç, qırx beş, altmış yeddiyə yazın."),
    # short numbers and USSD codes
    ("Qaynar xətt 196.", "qaynar xətt yüz doxsan altı."),
    ("Təcili yardım 103, yanğın 101.", "təcili yardım yüz üç, yanğın yüz bir."),
    ("*1234# yığın.", "ulduz on iki otuz dörd diyez yığın."),
    ("Balansı *100# ilə yoxlayın.", "balansı ulduz yüz diyez ilə yoxlayın."),
    ("*100*1# yığın.", "ulduz yüz ulduz bir diyez yığın."),
    # --- cards, last-4 digits, OTP codes (pairs), card numbers (digit by digit, groups of four)
    ("Kartınızın son dörd rəqəmi 4521.", "kartınızın son dörd rəqəmi qırx beş, iyirmi bir."),
    ("Kartın son 4 rəqəmi 0087-dir.", "kartın son dörd rəqəmi sıfır sıfır, səksən yeddidir."),
    ("Kart nömrəsi 4169 7388 1234 5678.",
     "kart nömrəsi dörd bir altı doqquz, yeddi üç səkkiz səkkiz, bir iki üç dörd, beş altı yeddi səkkiz."),
    ("**** 4521 ilə bitən kartınız bloklanıb.", "qırx beş, iyirmi bir ilə bitən kartınız bloklanıb."),
    ("Təsdiq kodu: 482193.", "təsdiq kodu, qırx səkkiz, iyirmi bir, doxsan üç."),
    # --- money: manat/qəpik, ₼ and AZN before or after the amount
    ("Borcunuz 45,25 AZN-dir.", "borcunuz qırx beş manat iyirmi beş qəpikdir."),
    ("Məbləğ 120 ₼.", "məbləğ yüz iyirmi manat."),
    ("₼15,50 ödəyin.", "on beş manat əlli qəpik ödəyin."),
    ("Balansınız 3 manat 40 qəpikdir.", "balansınız üç manat qırx qəpikdir."),
    ("Komissiya 0,50 AZN təşkil edir.", "komissiya əlli qəpik təşkil edir."),
    ("Ödəniş 1 500 manat.", "ödəniş min beş yüz manat."),
    ("Limit 10 000 AZN-dir.", "limit on min manatdır."),
    ("Qiyməti 1.299,99 ₼.", "qiyməti min iki yüz doxsan doqquz manat doxsan doqquz qəpik."),
    ("Kurs 1.7 manatdır.", "kurs bir manat yetmiş qəpikdir."),
    ("Yüz dollar, yəni 100 $.", "yüz dollar, yəni yüz dollar."),
    # --- percent and decimals (comma and dot)
    ("Faiz dərəcəsi 12,5% təşkil edir.", "faiz dərəcəsi on iki tam onda beş faiz təşkil edir."),
    ("Endirim 20%-dir.", "endirim iyirmi faizdir."),
    ("%15 endirim var.", "on beş faiz endirim var."),
    ("Qiymət 2.5 dəfə artıb.", "qiymət iki tam onda beş dəfə artıb."),
    ("Məsafə 3,75 km-dir.", "məsafə üç tam yüzdə yetmiş beş kilometrdir."),
    # --- dates
    ("Ödəniş 14.10.2026 tarixinə qədər.", "ödəniş on dörd oktyabr iki min iyirmi altı tarixinə qədər."),
    ("14 oktyabr tarixində gəlin.", "on dörd oktyabr tarixində gəlin."),
    ("2026-cı il üçün.", "iki min iyirmi altıncı il üçün."),
    ("Müqavilə 2026-10-14 tarixində bağlanıb.", "müqavilə on dörd oktyabr iki min iyirmi altı tarixində bağlanıb."),
    # --- times and ranges
    ("Saat 14:35-də zəng edəcəyik.", "saat on dörd otuz beşdə zəng edəcəyik."),
    ("9:05-də başlayır.", "doqquz sıfır beşdə başlayır."),
    ("Görüş 15:00-da olacaq.", "görüş saat on beşdə olacaq."),
    ("İş saatları 09:00-18:00.", "iş saatları doqquzdan on səkkizə qədər."),
    ("Filial 09:30-18:30 işləyir.", "filial saat doqquz otuzdan on səkkiz otuza qədər işləyir."),
    ("Filial 09:00-18:00 arası işləyir.", "filial saat doqquzla on səkkiz arası işləyir."),
    ("Zənglər 10:00-dan 22:00-dək qəbul olunur.", "zənglər saat ondan iyirmi ikiyədək qəbul olunur."),
    ("Saat 10-15 arası gəlin.", "saat on on beş arası gəlin."),  # ranges as in the training text
    ("Zəng 3-5 dəqiqə çəkəcək.", "zəng üç beş dəqiqə çəkəcək."),
    # --- ordinals and case suffixes after numbers
    ("5-ci gün.", "beşinci gün."),
    ("1-ci mərtəbə.", "birinci mərtəbə."),
    ("Ayın 15-i.", "ayın on beşi."),
    ("Paketi 2-ə bölün.", "paketi ikiyə bölün."),
    # --- IBAN, account, order and contract numbers
    ("IBAN: AZ21NABZ00000000137010001944.",
     "iban, a ze iki bir, en a be ze, sıfır sıfır sıfır sıfır, sıfır sıfır sıfır sıfır, bir üç yeddi sıfır, "
     "bir sıfır sıfır sıfır, bir doqquz dörd dörd."),
    ("IBAN AZ21 NABZ 0000 0000 1370 1000 1944",
     "iban a ze iki bir, en a be ze, sıfır sıfır sıfır sıfır, sıfır sıfır sıfır sıfır, bir üç yeddi sıfır, "
     "bir sıfır sıfır sıfır, bir doqquz dörd dörd"),
    ("Hesab nömrəsi 38010012345678.", "hesab nömrəsi üç səkkiz sıfır bir, sıfır sıfır bir iki, üç dörd beş altı, yeddi səkkiz."),
    ("Sifariş nömrəsi AB-12345.", "sifariş nömrəsi a be, bir iki üç dörd beş."),
    ("Sifariş nömrəniz KT48213-dür.", "sifariş nömrəniz ka te, dörd səkkiz iki bir üçdür."),
    ("Müqavilə № 2024/117.", "müqavilə nömrə iki min iyirmi dörd drob yüz on yeddi."),
    ("Sifariş #12345.", "sifariş nömrə bir iki üç dörd beş."),
    # --- emails and websites
    ("Email: info@kapitalbank.az", "imeyl, info et kapitalbank nöqtə a ze"),
    ("Yazın: ad.soyad@gmail.com", "yazın, ad nöqtə soyad et cimeyl nöqtə kom"),
    ("Saytımız kapitalbank.az", "saytımız kapitalbank nöqtə a ze"),
    ("www.abb-bank.az saytına daxil olun.", "ve ve ve nöqtə a be be tire bank nöqtə a ze saytına daxil olun."),
    ("https://www.kapitalbank.az/kredit səhifəsinə baxın.",
     "ve ve ve nöqtə kapitalbank nöqtə a ze slaş kredit səhifəsinə baxın."),
    # --- Latin brands, products and loanwords
    ("Kontakt Home mağazası.", "kontakt hom mağazası."),
    ("Kapital Bank tətbiqi.", "kapital bank tətbiqi."),
    ("WhatsApp vasitəsilə yazın.", "vatsap vasitəsilə yazın."),
    ("WhatsApp-a mesaj gəldi.", "vatsapa mesaj gəldi."),
    ("iPhone 15 Pro var.", "ayfon on beş pro var."),
    ("Samsung Galaxy S24 Ultra.", "samsunq qalaksi es iyirmi dörd ultra."),
    ("Wi-Fi şifrəsi.", "vay-fay şifrəsi."),
    ("Online müraciət edin.", "onlayn müraciət edin."),
    ("Deadline sabahdır.", "dedlayn sabahdır."),
    ("Visa və Mastercard kartları.", "viza və masterkard kartları."),
    ("Azercell, Bakcell və Nar.", "azersel, baksel və nar."),
    ("OK, yoxlayıram.", "okey, yoxlayıram."),
    ("Wolt kuryeri gəldi.", "volt kuryeri gəldi."),
    ("Birbank tətbiqində QR kodu skan edin.", "birbank tətbiqində kyu ar kodu skan edin."),
    # --- acronyms
    ("SIM kartınızı dəyişin.", "sim kartınızı dəyişin."),
    ("PIN kodu daxil edin.", "pin kodu daxil edin."),
    ("PIN-i heç kimə deməyin.", "pini heç kimə deməyin."),
    ("OTP kodu SMS ilə gələcək.", "o te pe kodu es em es ilə gələcək."),
    ("SMS-lə təsdiqləyin.", "es em eslə təsdiqləyin."),
    ("ASAN xidmət mərkəzinə gedin.", "asan xidmət mərkəzinə gedin."),
    ('"Azercell Telecom" MMC.', '"azersel telekom" em em ce.'),
    ('"Bank Respublika" ASC.', '"bank respublika" a es ce.'),
    ("«Kapital Bank» ASC", '"kapital bank" a es ce'),
    ("ATM-dən pul çıxarın.", "a te emdən pul çıxarın."),
    ("ƏDV daxil.", "ə de ve daxil."),
    ("VÖEN-i daxil edin.", "vöeni daxil edin."),
    ("Status: ELM 218.", "status, e el em iki yüz on səkkiz."),
    # --- abbreviations (text and address)
    ("Bakı ş., Nizami küç. 45, mən. 12.", "bakı şəhəri, nizami küçəsi qırx beş, mənzil on iki."),
    ("Məs. pasport.", "məsələn, pasport."),
    ("Kitab, dəftər və s. lazımdır.", "kitab, dəftər və sair lazımdır."),
    ("Telefon, noutbuk və s.", "telefon, noutbuk və sair."),
    ("Hörmətli c. Məmmədov, xoş gəlmisiniz.", "hörmətli cənab məmmədov, xoş gəlmisiniz."),
    ("m. Nərimanov yaxınlığında.", "metro nərimanov yaxınlığında."),
    # --- lone letters: consonants by name, vowels in a letter list said with "hərfi" (STT read-back proxy)
    ("ə, ı, ö, ü, ğ, ş, ç hərfləri.", "ə hərfi, ı hərfi, ö hərfi, ü hərfi, ğe, şe, çe hərfləri."),
    ("Azərbaycan əlifbasında ə, ı, ö, ü hərfləri var.", "azərbaycan əlifbasında ə hərfi, ı hərfi, ö hərfi, ü hərfi var."),
    ("Soyadınızda ı və i hərflərini qarışdırmayın.", "soyadınızda ı hərfi və i hərfini qarışdırmayın."),
    ("Adınızda ı, yoxsa i var?", "adınızda ı, yoxsa i var?"),  # no "hərf..." after it: kept as said
    ("Soyadınız ü hərfi ilə yazılır.", "soyadınız ü hərfi ilə yazılır."),
    ('"Ə" hərfi ilə.', '"ə" hərfi ilə.'),
    ("O, sabah gələcək.", "o, sabah gələcək."),
    ("A, başa düşdüm.", "a, başa düşdüm."),
    # --- symbols, quotes, dashes, ellipsis
    ("Sənəd №5.", "sənəd nömrə beş."),
    ("50% + 10%.", "əlli faiz plyus on faiz."),
    ("Ana & Ata.", "ana və ata."),
    ("Kredit/debet kart.", "kredit debet kart."),  # as in the training text (no inserted "və ya")
    ("7/24 xidmət.", "yeddi iyirmi dörd xidmət."),
    ("CEO və CV.", "si i o və si vi."),  # spelled letters are not a letter list
    ("Paket 10 GB/ay.", "paket on qiqabayt ayda."),
    ('"Bəli" — dedi o...', '"bəli", dedi o.'),
    ("Gözləyin...", "gözləyin."),
    ("Bir dəqiqə… yoxlayıram.", "bir dəqiqə, yoxlayıram."),
    ("Hava -5 °C olacaq.", "hava mənfi beş dərəcə olacaq."),
    # --- ordinary text keeps its old normalisation
    ("Salam, bankın dəstək xidmətidir.", "salam, bankın dəstək xidmətidir."),
    ("İSTANBUL və BAKI.", "istanbul və bakı."),
    ("Sifarişiniz 3 gün ərzində çatdırılacaq.", "sifarişiniz üç gün ərzində çatdırılacaq."),
    ("Borcunuz 45,25 AZN-dir, 12.10.2026 tarixində saat 14:30-da 050 123 45 67 nömrəsinə zəng edin.",
     "borcunuz qırx beş manat iyirmi beş qəpikdir, on iki oktyabr iki min iyirmi altı tarixində saat on dörd otuzda "
     "sıfır əlli, yüz iyirmi üç, qırx beş, altmış yeddi nömrəsinə zəng edin."),
    ("Mağaza 11:00-da açılır, 3-cüdə görüşək.", "mağaza saat on birdə açılır, üçüncüdə görüşək."),
    ("Bu ǝsas mäsələdir.", "bu əsas məsələdir."),
    # --- review round 2: big quantities are cardinals (separators = a quantity; ungrouped only when round / counted)
    ("Kredit məbləği 1 500 000-dək.", "kredit məbləği bir milyon beş yüz minədək."),
    ("Bonus 1 000 000 xal.", "bonus bir milyon xal."),
    ("1.000.000 istifadəçi.", "bir milyon istifadəçi."),
    ("Şəhərdə 2000000 adam yaşayır.", "şəhərdə iki milyon adam yaşayır."),
    ("1250000 nəfər qeydiyyatdan keçib.", "bir milyon iki yüz əlli min nəfər qeydiyyatdan keçib."),
    ("Məbləğ 1 500 000,50 AZN.", "məbləğ bir milyon beş yüz min manat əlli qəpik."),
    ("Ödəniş AZN 1 500 000.", "ödəniş bir milyon beş yüz min manat."),
    ("1 000 000-cu müştəri.", "bir milyonuncu müştəri."),
    ("Sifariş nömrəniz 4589217.", "sifariş nömrəniz dörd beş səkkiz doqquz iki bir yeddi."),  # still a code
    ("Hesab 1234567.", "hesab bir iki üç dörd beş altı yeddi."),
    # code context: not a year, not a house number; "ilə" = "with" keeps the code
    ("Kartınızın nömrəsi 2027 ilədək etibarlıdır.", "kartınızın nömrəsi iki min iyirmi yeddi ilədək etibarlıdır."),
    ("Rəqəmsal bankçılıq 2023 ildə başladı.", "rəqəmsal bankçılıq iki min iyirmi üç ildə başladı."),
    ("Ev nömrəsi 1234.", "ev nömrəsi min iki yüz otuz dörd."),
    ("Kartınızın nömrəsi 4521 ilə bitir.", "kartınızın nömrəsi qırx beş, iyirmi bir ilə bitir."),
    ("Kodunuz: 2024.", "kodunuz, iyirmi, iyirmi dörd."),
    # titles keep the name in the same phrase; address abbreviations pause with a comma; letter lists stay letters
    ("dr. Məmmədova sizi gözləyir.", "doktor məmmədova sizi gözləyir."),
    ("Hörmətli prof. Əliyev, xoş gəlmisiniz.", "hörmətli professor əliyev, xoş gəlmisiniz."),
    ("Bakı ş. Nizami küç. 5", "bakı şəhəri, nizami küçəsi beş"),
    ("Ünvan: Nizami küç.", "ünvan, nizami küçəsi."),
    ("Xətai ray., Babək pr. 12, 3-cü döng.", "xətai rayonu, babək prospekti on iki, üçüncü döngəsi."),
    ("Telefon, noutbuk və s. Başqa nə lazımdır?", "telefon, noutbuk və sair. başqa nə lazımdır?"),
    ("x. Əliyeva gözləyir.", "xanım əliyeva gözləyir."),
    ("Hörmətli c. Nərgiz, buyurun.", "hörmətli cənab nərgiz, buyurun."),
    ("Hərflər: a, b, c. Sonra ç gəlir.", "hərflər, a, be, ce. sonra çe gəlir."),
    ("Hərflər k, l, m. Sonra n gəlir.", "hərflər ka, el, em. sonra en gəlir."),
    # a missing space after a full stop is not a website; a real bare domain still is
    ("Sağ olun.Az sonra zəng edəcəyik.", "sağ olun. az sonra zəng edəcəyik."),
    ("İlkin.az saytı.", "ilkin nöqtə a ze saytı."),
    # USSD before a digit, a range typed with a space, suffixes after dates / foreign money / currency words
    ("*100# 1 düyməsini sıxın.", "ulduz yüz diyez bir düyməsini sıxın."),
    ("10 -15 dəqiqə gözləyin.", "on on beş dəqiqə gözləyin."),
    ("Qiyməti 100 USD-dir.", "qiyməti yüz dollardır."),
    ("Ödəniş 31.12.2026-dək.", "ödəniş otuz bir dekabr iki min iyirmi altıyadək."),
    ("Limit 500 manatadək.", "limit beş yüz manatadək."),
    ("Ödəniş 45,25 manata qədər.", "ödəniş qırx beş manat iyirmi beş qəpiyə qədər."),
    ("Qiymət 0,50 AZN-ə endi.", "qiymət əlli qəpiyə endi."),
    # clock times written with a dot; prices and versions stay decimals
    ("İş vaxtı: 09.00-18.00.", "iş vaxtı, saat doqquzdan on səkkizə qədər."),
    ("Saat 14.30-da gəlin.", "saat on dörd otuzda gəlin."),
    ("Filial 10.00-da açılır.", "filial saat onda açılır."),
    ("Qiymət 1.50-dən 2.50-yə qədər dəyişir.", "qiymət bir tam yüzdə əllidən iki tam yüzdə əlliyə qədər dəyişir."),
    ("Versiya 2.15 çıxıb.", "versiya iki tam yüzdə on beş çıxıb."),
    # fractions vs document / address numbers, an ordinal after a slash number
    ("Kreditin 3/4 hissəsi ödənilib.", "kreditin dörddə üç hissəsi ödənilib."),
    ("1/2 saat gözləyin.", "ikidə bir saat gözləyin."),
    ("Ev 3/4, mənzil 5.", "ev üç drob dörd, mənzil beş."),
    ("Sənəd 2024/117-ci bənd.", "sənəd iki min iyirmi dörd drob yüz on yeddinci bənd."),
    # --- capital I is the capital of ı, İ of i; a word-initial I is decided by the word (az_lower)
    ("Ildırım çaxdı, ıslaq yola diqqət edin.", "ıldırım çaxdı, ıslaq yola diqqət edin."),
    ("İldırım çaxdı.", "ildırım çaxdı."),
    ("ISLAQ YOL SÜRÜŞKƏNDİR.", "ıslaq yol sürüşkəndir."),
    ("Ilıq hava, Islaq küçələr.", "ılıq hava, ıslaq küçələr."),
    ("ILIQ SU VAR.", "ılıq su var."),
    ("Indi baxıram, Iş saatı bitib.", "indi baxıram, iş saatı bitib."),  # mistyped İ: front vowel
    ("Ilham bəy, Internet işləyir?", "ilham bəy, internet işləyir?"),
    ("I hərfi və İ hərfi fərqlidir.", "ı hərfi və i hərfi fərqlidir."),  # the letter I named as a letter
]


def test_normalize() -> None:
    bad = [(raw, normalize(raw), want) for raw, want in CASES if normalize(raw) != want]
    assert not bad, "\n".join(f"{raw!r}\n   got  {got!r}\n   want {want!r}" for raw, got, want in bad)


def test_case_count() -> None:
    assert len(CASES) >= 60


def test_idempotent() -> None:
    """The live agent normalises text that may already be normalised; synth_local scores normalize(normalize(x))."""
    bad = [want for _, want in CASES if normalize(want) != want]
    assert not bad, bad


def test_output_alphabet() -> None:
    for raw, _ in CASES:
        assert not T.unknown_chars(normalize(raw)), raw


def test_training_text_is_not_rewritten() -> None:
    """normalize() also runs on training transcripts: no words the speaker did not say for repeated pronouns,
    hesitations, foreign words or "24/7"; English words keep their spelling."""
    for raw, want in [("O, o dedi ki, gələcək.", "o, o dedi ki, gələcək."), ("Ə, ə, bilmirəm.", "ə, ə, bilmirəm."),
                      ("A-a, yox.", "a-a, yox."), ("Nie wiem, a to jest dobre.", "nie wiem, a to jest dobre."),
                      ("between the lines", "between the lines"), ("24/7 açığıq.", "iyirmi dörd yeddi açığıq."),
                      ("olacaq x. Qaydası belədir", "olacaq xe. qaydası belədir"),  # a lone letter, not "xanım"
                      ("Dedi ki, C. Sonra getdi.", "dedi ki, ce. sonra getdi."),
                      ("başladım mən. 9-cu sinifdə", "başladım mən. doqquzuncu sinifdə"),  # the pronoun, not "mənzil"
                      ("1.65-əm mən. 1.50-di.", "bir tam yüzdə altmış beşəm mən. bir tam yüzdə əllidi."),
                      ("bir metr, bir m. Bədii üslub", "bir metr, bir em. bədii üslub")]:  # a metre, not "metro"
        assert normalize(raw) == want, (raw, normalize(raw))


def test_capital_i() -> None:
    """az_lower: I -> ı and İ -> i; a word-initial I is ı only in a word whose next vowel is ı or that starts with a
    native ı-root, else i (English words and mistyped İ dominate real text: 491 training transcripts have a word-initial
    I, mostly "I", "I'm", "it", "Instagramda"; the rule changes 11 of them: "Ilıcalı", "Iıı", "Innıs")."""
    for raw, want in [("BAKI", "bakı"), ("Ildırım", "ıldırım"), ("İldırım", "ildırım"), ("Islaq", "ıslaq"),
                      ("Irmaq", "ırmaq"), ("Işıq", "ışıq"), ("Iğdır", "ığdır"), ("Ilıcalı", "ılıcalı"), ("Iıı", "ııı"),
                      ("Indi", "indi"), ("Iş", "iş"), ("Ilk", "ilk"), ("Ilham", "ilham"), ("Iran", "iran"),
                      ("Internet", "internet"), ("Instagramda", "instagramda"), ("I'm", "i'm"), ("it", "it"),
                      ("I think", "i think"), ("I", "i"), ("I hərfi", "ı hərfi"), ('"I" hərfi', '"ı" hərfi'),
                      ("İ", "i"), ("İSTANBUL", "istanbul"), ("ıslaq", "ıslaq"), ("", "")]:
        assert T.az_lower(raw) == want, (raw, T.az_lower(raw), want)
    # English and code-switched training text keeps its i
    for raw, want in [("I think, it is fine.", "i think, it is fine."), ("Instagramda yazdım.", "instagramda yazdım."),
                      ("Mən dedim ki, I'm busy.", "mən dedim ki, i'm busy.")]:
        assert normalize(raw) == want, (raw, normalize(raw))


def test_spoken_form():
    """Baku spoken forms of loanwords for the synthesiser only (spoken_lexicon.tsv)."""
    import os
    from az_tts_text import spoken_form
    assert spoken_form("texniki komandamız") == "texniki kamandamız"
    assert spoken_form("operatorun adı, problem yoxdur") == "aperatorun adı, prablem yoxdur"
    assert spoken_form("Kontakt Home") == "Kantakt Home"
    assert spoken_form("kod, mobil, telefon") == "kod, mobil, telefon"  # owner kept these as written
    os.environ["AZCALL_TTS_RESPELL"] = "0"
    try:
        assert spoken_form("texniki komandamız") == "texniki komandamız"
    finally:
        del os.environ["AZCALL_TTS_RESPELL"]


def test_chatterbox_first_letter() -> None:
    """cb_models.chatterbox_text / punc_norm: chatterbox's punc_norm upper-cases the first letter and its tokenizer
    lower-cases with str.lower(), so "ıldırım" became "ildırım". The fix must keep ı and change nothing else."""
    import cb_models  # noqa: PLC0415

    import os  # noqa: PLC0415

    if cb_models.FIX_DOTLESS_I_ENV not in os.environ:
        assert cb_models.dotless_i_fix_default() is False  # off on v4 (measured, see dotless_i_fix_default)
    assert cb_models.chatterbox_text("ıldırım çaxdı.") == " ıldırım çaxdı."
    assert cb_models.chatterbox_text("ı") == " ı"
    for text in ("ilk addım.", "ə hərfi.", "Ildırım.", " ıldırım.", "", ",", "salam"):
        assert cb_models.chatterbox_text(text) == text, text
    try:
        from chatterbox import mtl_tts  # noqa: PLC0415
    except ImportError:  # system python: the model package lives in work/venvs/local-ai
        print("     (chatterbox not installed: punc_norm part skipped)")
        return
    upstream = getattr(mtl_tts, "_azcall_upstream_punc_norm", mtl_tts.punc_norm)
    assert upstream("ıldırım çaxdı") == "Ildırım çaxdı."  # the bug
    assert cb_models.punc_norm("ıldırım çaxdı") == "ıldırım çaxdı."
    assert cb_models.punc_norm("ı") == "ı."
    for text in ("salam, necəsiniz", "ilk addım...", "ə hərfi", " boşluq  var ", "bəli - xeyr", "", "?"):
        assert cb_models.punc_norm(text) == upstream(text), text
    before = (mtl_tts.punc_norm, getattr(mtl_tts, "_azcall_punc_norm_fix", None))
    try:
        cb_models.fix_punc_norm_case(True)
        assert mtl_tts.punc_norm("ıslaq yol") == "ıslaq yol."
        cb_models.fix_punc_norm_case(False)
        assert mtl_tts.punc_norm("ıslaq yol") == "Islaq yol." and mtl_tts.punc_norm("texniki komandamız") == "Texniki kamandamız."  # wrapper: spoken forms always
    finally:
        mtl_tts.punc_norm = before[0]
        if before[1] is None:
            del mtl_tts._azcall_punc_norm_fix
        else:
            mtl_tts._azcall_punc_norm_fix = before[1]


def test_internal_markers_do_not_leak() -> None:
    for raw, _ in CASES:
        out = normalize(raw, lower=False)
        assert T.SEP not in out and T.MARK not in out and T.QTY not in out, raw


def test_helpers() -> None:
    assert T.attach("iki", "ə") == "ikiyə"
    assert T.attach("iki", "i") == "ikisi"
    assert T.attach("beş", "si") == "beşi"
    assert T.attach("on", "da") == "onda"
    assert T.attach("iyirmi iki", "dək") == "iyirmi ikiyədək"
    assert T.attach("qəpik", "dır") == "qəpikdir"
    assert T.pairs("4521") == "qırx beş, iyirmi bir"
    assert T.pairs("0500") == "sıfır beş, sıfır sıfır"
    assert T.digit_groups("123456789") == "bir iki üç dörd, beş altı yeddi səkkiz, doqquz"
    assert T.digits("050") == "sıfır əlli"
    assert T.ordinal(2026) == "iki min iyirmi altıncı"
    assert [T._pronounceable(w) for w in ("NAR", "VIP", "ADA", "ABB", "ASC", "MMC", "BANK")] == [True, True, True, False, False, False, True]
    assert T.has_foreign_script("Привет") and not T.has_foreign_script("Salam, ə")


def test_own_cardinal_matches_num2words_tables() -> None:
    for n, want in [(0, "sıfır"), (15, "on beş"), (100, "yüz"), (1000, "min"), (1500, "min beş yüz"),
                    (2026, "iki min iyirmi altı"), (1_000_000, "bir milyon")]:
        assert T._own_cardinal(n) == want


if __name__ == "__main__":
    failures = 0
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print(f"ok   {name}")
            except AssertionError as exc:
                failures += 1
                print(f"FAIL {name}\n{exc}")
    print(f"{len(CASES)} cases, {failures} failing test(s)")
    sys.exit(1 if failures else 0)
