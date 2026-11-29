"""Azerbaijani text normalisation for TTS: the same function must run on training text and at inference.

Digits -> words (cardinals via num2words lang="az" when installed, else the tables in engine/azcall/az_itn.py),
ordinal suffixes ("5-ci" -> "beşinci"), case suffixes after numbers with vowel harmony and buffer consonants
("11:00-da" -> "on birdə", "2-ə" -> "ikiyə", "22:00-dək" -> "iyirmi ikiyədək"), manat/qəpik and other currency
(₼/AZN before or after the amount, "0,50 AZN" -> "əlli qəpik"), percent, decimals, dates, clock times and time ranges
("09:00-18:00" -> "saat doqquzdan on səkkizə qədər"), number ranges ("3-5" -> "üç beş"), units.
Call-center inputs: phone numbers in the Baku grouping ("+994 50 123 45 67" -> "sıfır əlli, yüz iyirmi üç, qırx beş,
altmış yeddi"), USSD codes ("*100#" -> "ulduz yüz diyez"), card last-4 digits and OTP/PIN codes in pairs
("4521" after "rəqəmi"/"kodu" -> "qırx beş, iyirmi bir"), IBAN / account / card numbers digit by digit in groups of four,
letter+digit order codes ("AB-12345" -> "a be, bir iki üç dörd beş"), emails and websites ("info@kapitalbank.az" ->
"info et kapitalbank nöqtə a ze"), Latin brands and loanwords respelled for an Azerbaijani reader (WhatsApp -> vatsap,
iPhone -> ayfon, Wi-Fi -> vay-fay), acronyms (SMS -> es em es, MMC -> em em ce, PIN -> pin), text and address
abbreviations (məs., və s., Bakı ş., küç., mən. 12), lone letters in letter lists, look-alike letters, İ/ı casing
(I -> ı, İ -> i; a word-initial I by the word, see az_lower).
Usage: az_tts_text.py "Borcunuz 45,25 AZN-dir, 12.10.2026 tarixində saat 14:30-da 050 123 45 67 nömrəsinə zəng edin."
Tests: training/tts/chatterbox/test_az_tts_text.py (pytest, or run it with any python).
"""
from __future__ import annotations

import functools
import importlib.util
import json
import os
import re
import sys
import unicodedata
from pathlib import Path

_AZ_ITN = Path(__file__).resolve().parents[3] / "engine" / "azcall" / "az_itn.py"
MARK = "\u0001"  # stands for a hyphen between a number/unit and its case suffix until the number is spelled out
SEP = "\u00b7"  # joins the letters of a spelled acronym / link ("si·i·o") so they are not taken for a letter list
QTY = "\u0002"  # stands before a number written with thousands separators ("1 500 000"): a quantity, never a code

LOOKALIKES = str.maketrans({
    "ǝ": "ə", "Ǝ": "Ə", "\xe4": "ə", "\xc4": "Ə", "ș": "ş", "Ș": "Ş", "ţ": "t",
    "а": "a", "е": "e", "о": "o", "р": "p", "с": "c", "х": "x", "у": "y", "і": "i", "ј": "j",
    "’": "'", "‘": "'", "`": "'", "\xb4": "'", "\xab": '"', "\xbb": '"', "“": '"', "„": '"', "”": '"',
    "\xa0": " ", " ": " ", " ": " ", " ": " ", "\xad": "", "​": "",
    "–": "-", "—": "-", "‐": "-", "‑": "-", "−": "-", "…": ",",
})
MONTHS = ["yanvar", "fevral", "mart", "aprel", "may", "iyun", "iyul", "avqust", "sentyabr", "oktyabr", "noyabr", "dekabr"]
CURRENCY = {"azn": ("manat", "qəpik"), "₼": ("manat", "qəpik"), "manat": ("manat", "qəpik"),
            "usd": ("dollar", "sent"), "$": ("dollar", "sent"), "eur": ("avro", "sent"), "€": ("avro", "sent"),
            "rub": ("rubl", "qəpik"), "₽": ("rubl", "qəpik"), "try": ("lirə", "quruş"), "₺": ("lirə", "quruş"),
            "gbp": ("funt", "pens"), "£": ("funt", "pens")}
CURRENCY_PREFIX = ["₼", "$", "€", "£", "₺", "₽", "AZN", "USD", "EUR", "RUB", "GBP"]  # may stand before the amount ("manat 40" may not)
UNITS = {"km": "kilometr", "kq": "kiloqram", "kg": "kiloqram", "qr": "qram", "m": "metr", "sm": "santimetr",
         "mm": "millimetr", "l": "litr", "ml": "millilitr", "kvt": "kilovat", "mb": "meqabayt", "gb": "qiqabayt",
         "qb": "qiqabayt", "°c": "dərəcə", "dəq": "dəqiqə", "san": "saniyə", "kv.m": "kvadrat metr"}
PER_UNIT = {"ay": "ayda", "il": "ildə", "gün": "gündə", "saat": "saatda", "dəq": "dəqiqədə"}  # "10 GB/ay" -> "... ayda"
UPPER = "A-ZÇĞİÖŞÜƏ"
LETTERS = "a-zəğıöüçş"
WORD = rf"[{LETTERS}{UPPER}]"
VOWELS = "aıoueəiöü"
# Text and address abbreviations: (regex, expansion, case-insensitive, what happens to the abbreviation's dot).
# "sentence": kept at the end of the text or before a capital (the dot also ended the sentence: "..., və s. Sonra");
# "pause": kept at the end of the text, a comma before a capital (an address: "Bakı ş. Nizami küç. 5" -> "bakı şəhəri,
# nizami küçəsi beş"); "never": a title or prefix, the name follows ("dr. Məmmədova" -> "doktor məmmədova").
# "c." / "x." are cənab / xanım only before a surname or after "hörmətli"/"əziz"; a one-letter rule never fires inside a
# letter list ("a, b, c. Sonra ç gəlir").
SURNAME = rf"[{UPPER}][{LETTERS}]*(?:ov|ova|ev|eva|yev|yeva|li|lı|lu|lü|zadə|zade)\b"
HONORIFIC = r"(?:(?<=[Hh]örmətli )|(?<=[Əə]ziz ))"
# "m." is "metro" only before a Baku station ("m. Nərimanov"; "bir m." in speech is a metre).
METRO = (r"(?:İçərişəhər|Sahil|28 May|Gənclik|Nəriman|Nərimanov|Ulduz|Koroğlu|Qara Qarayev|Neftçilər|Xalqlar|"
         r"Əhmədli|Həzi|Nizami|Elmlər|İnşaatçılar|20 Yanvar|Memar|Nəsimi|Azadlıq|Dərnəgül|Cəfər|Şah İsmayıl|Xətai|"
         r"Avtovağzal|8 Noyabr|Xocəsən|Bakmil|Hövsan|Badamdar)\b")
# "mən." is "mənzil" in an address ("küç. 45, mən. 12"), not the pronoun ending a sentence ("başladım mən. 9-cu sinifdə").
FLAT = r"(?:^|(?<=\d, )|(?<=\d,)|(?<=\d ))mən\.(?=\s*\d{1,4}(?![\d-]|[.,]\d))"
ABBREVIATION_RULES = [
    (r"\bvə s\.", "və sair", True, "sentence"), (r"\bvə b\.", "və başqaları", True, "sentence"),
    (r"\bməs\.", "məsələn,", True, "never"), (r"\btəxm\.", "təxminən", True, "never"),
    (r"\bprof\.", "professor", True, "never"), (r"\bküç\.", "küçəsi", True, "pause"),
    (r"\bqəs\.", "qəsəbəsi", True, "pause"), (r"\bray\.", "rayonu", True, "pause"), (r"\br-nu\b", "rayonu", True, "never"),
    (r"\bdr\.(?=\s*[" + UPPER + "])", "doktor", True, "never"), (r"\bprosp?\.(?=\s*[\d,])", "prospekti", False, "never"),
    (r"(?<=[" + LETTERS + r"] )pr\.(?=\s*[\d,])", "prospekti", False, "never"), (r"\bdöng\.", "döngəsi", True, "pause"),
    (FLAT, "mənzil", True, "never"), (r"\btel\.(?=\s*[:\d+(])", "telefon", True, "never"),
    (r"\bmob\.(?=\s*[:\d+(])", "mobil", True, "never"), (r"\bnöm\.(?=\s*\d)", "nömrə", True, "never"),
    (r"(?<=[" + LETTERS + r"] )ş\.", "şəhəri", False, "pause"),          # "Bakı ş., ..." -> "Bakı şəhəri, ..."
    (r"(?<!\d)(?<!\d )\bm\.\s*(?=" + METRO + ")", "metro ", False, "never"),  # "m. Nərimanov" (not "5 m.")
    (r"(?:\bc\.\s*(?=" + SURNAME + ")|" + HONORIFIC + r"c\.\s*(?=[" + UPPER + "]))", "cənab ", False, "never"),
    (r"(?:\bx\.\s*(?=" + SURNAME + ")|" + HONORIFIC + r"x\.\s*(?=[" + UPPER + "]))", "xanım ", False, "never"),
    ("№", " nömrə ", False, "never"), ("&", " və ", False, "never"),
]
LETTER_LIST_END = re.compile(rf"(?:^|[^{LETTERS}])[{LETTERS}](?:\s*,\s*|\s+(?:və|ya|yoxsa)\s+)$", re.I)
ABBREVIATIONS = {"və s.": "və sair", "məs.": "məsələn", "təxm.": "təxminən", "dr.": "doktor", "prof.": "professor",
                 "№": " nömrə ", "&": " və "}  # kept for importers; ABBREVIATION_RULES is what normalize() applies
# Latin brands and loanwords respelled the way a Baku operator says them (whole words, any case; a suffix after "-" or "'"
# is re-harmonised: "WhatsApp-a" -> "vatsapa"). Other Latin words are left alone: English/Polish speech in the training
# transcripts keeps its spelling, so the model knows them that way.
LATIN_WORDS = {
    "whatsapp": "vatsap", "wi-fi": "vay-fay", "wifi": "vayfay", "iphone": "ayfon", "ipad": "aypad", "macbook": "makbuk",
    "airpods": "eyrpods", "apple pay": "eppl pey", "google pay": "qugl pey", "apple": "eppl", "google": "qugl",
    "samsung": "samsunq", "galaxy": "qalaksi", "xiaomi": "şaomi", "huawei": "huavey", "youtube": "yutub",
    "instagram": "instaqram", "facebook": "feysbuk", "telegram": "teleqram", "messenger": "mesencer", "zoom": "zum",
    "windows": "vindovs", "bluetooth": "blutuz", "online": "onlayn", "offline": "oflayn", "deadline": "dedlayn",
    "e-mail": "imeyl", "email": "imeyl", "feedback": "fidbek", "cashback": "keşbek", "home": "hom",
    "telecom": "telekom", "azercell": "azersel", "bakcell": "baksel", "mastercard": "masterkard", "visa": "viza",
    "max": "maks", "netflix": "netfliks", "mall": "mol", "playstation": "pleysteyşn", "okay": "okey", "ok": "okey",
    "pasha": "paşa", "accessbank": "aksesbank", "smartphone": "smartfon", "laptop": "leptop", "ios": "ay o es",
    "call center": "kol sentr", "service": "servis", "wolt": "volt", "sms": "es em es", "otp": "o te pe",
}
# Claude-generated Baku spoken forms of ~500 foreign brands / models / terms (latin_lexicon_claude.json, 2026-10-16); the
# hand-written table above wins on overlap. AZCALL_TTS_LATIN_LEXICON=0 switches the extension off.
def _load_latin_extension() -> dict[str, str]:
    path = Path(__file__).with_name("latin_lexicon_claude.json")
    if os.environ.get("AZCALL_TTS_LATIN_LEXICON", "1") == "0" or not path.is_file():
        return {}
    try:
        return {k: v for k, v in json.loads(path.read_text(encoding="utf-8")).items() if k not in LATIN_WORDS}
    except (OSError, ValueError):
        return {}


# Upper-case acronyms: the spoken form ("PIN" is said as a word, "SMS" letter by letter with the names used in acronyms).
ACRONYMS = {
    "PIN": "pin", "SIM": "sim", "SİM": "sim", "IBAN": "iban", "VIP": "vip", "POS": "pos", "VÖEN": "vöen", "ASAN": "asan",
    "OTP": "o te pe", "SMS": "es em es", "MMC": "em em ce", "ASC": "a es ce", "QSC": "qe es ce", "ATM": "a te em",
    "USB": "u es be", "ƏDV": "ə de ve", "ABŞ": "a be şe", "BMT": "be em te", "ID": "ay di", "IT": "ay ti", "AI": "ey ay",
    "IP": "ay pi", "IOS": "ay o es", "CV": "si vi", "TV": "te ve", "QR": "kyu ar", "PDF": "pe de ef", "GPS": "ci pi es",
    "URL": "yu ar el", "CEO": "si i o", "HR": "eyç ar", "PR": "pi ar", "PC": "pi si", "DVD": "di vi di", "OK": "okey",
    "VISA": "viza", "ABB": "a be be", "ADY": "a de ye", "BMW": "be em ve", "LED": "led", "CVV": "si vi vi",
    "İT": "i te", "UI": "yu ay", "UX": "yu eks",
}
SPELLED_ACRONYMS = set(ACRONYMS)  # kept for importers
# acronyms keep their own table ("ATM" -> "a te em"); short all-letter keys are left to the acronym / spelling rules
LATIN_WORDS.update({k: v for k, v in _load_latin_extension().items()
                    if k.upper() not in ACRONYMS and not (len(k) <= 3 and k.isalpha())})
CURRENCY_CODES = {"AZN": "manat", "USD": "dollar", "EUR": "avro", "RUB": "rubl", "GBP": "funt"}
# Alphabet letter names (lone letters, letter lists). Acronyms and codes use es/ef for S/F ("ASC" -> "a es ce").
LETTER_NAMES = {"a": "a", "b": "be", "c": "ce", "ç": "çe", "d": "de", "e": "e", "ə": "ə", "f": "fe", "g": "ge", "ğ": "ğe",
                "h": "he", "x": "xe", "ı": "ı", "i": "i", "j": "je", "k": "ka", "q": "qe", "l": "el", "m": "em", "n": "en",
                "o": "o", "ö": "ö", "p": "pe", "r": "er", "s": "se", "ş": "şe", "t": "te", "u": "u", "ü": "ü", "v": "ve",
                "y": "ye", "z": "ze", "w": "dabl yu"}
ACRONYM_LETTER_NAMES = {**LETTER_NAMES, "s": "es", "f": "ef", "w": "ve"}
# A vowel letter said on its own (letter lists: "ə, ı, ö, ü hərfləri") is hard for the T3 decoder (owner test
# 2026-10-13). "bare" keeps the letter, "named" says "ı hərfi". STT read-back, v4 step 10000, 4 seeds x 3 sentences:
# which vowel is heard is a tie (19/32 both), but "named" keeps the letters in the list (29/32 slots vs 23/32; 0 vs 2
# takes lost the whole list). It does not fix the vowel identity (ı is often heard as i); see work/tts-eval/wave1-frontend.md.
VOWEL_LETTER_STYLE = "named"
LINK_WORDS = {"www": "ve ve ve", "com": "kom", "az": "a ze", "org": "orq", "net": "net", "ru": "ru", "info": "info",
              "gov": "qov", "edu": "edu", "io": "ay o", "gmail": "cimeyl", "mail": "meyl", "yahoo": "yahu",
              "outlook": "autluk", "tr": "te er", "http": "", "https": ""}
TLDS = "az|com|net|org|ru|tr|info|edu|gov|io|me|biz|co|uk|de|us|ge|kz|ua|eu|app|dev|online|store|shop"
ORDINAL_SUFFIX = re.compile(rf"(\d+)[-{MARK}]?(?:ıncı|inci|uncu|üncü|ncı|nci|ncu|ncü|cı|ci|cu|cü)([{LETTERS}]*)\b", re.I)
ALLOWED = set("abcçdeəfgğhxıijkqlmnoöprsştuüvwyz' ,.?!-\"") | set("àáâãèéêëìíîïñòóôõùúûýÿæœßāēīōū")
# A word that announces a code ("nömrəsi", "kodunuz", "rəqəmləri"; not "rəqəmsal"), up to two words before the number.
CODE_WORD = (rf"(?<![{LETTERS}])(?:nömrə|kod|şifrə|parol|rəqəm|pin|otp|cvv)(?:l[əa]r)?"
             rf"(?:[ıiuü]?n[ıiuü]z|[ıiuü]?m[ıiuü]z|s?[ıiuü]|[ıiuü]?m)?(?:n?[ıiuü]n?|n|y?[əa]|d[əa])?(?![{LETTERS}])")
CODE_CONTEXT = re.compile(rf"{CODE_WORD}[\s:,-]*(?:[{LETTERS}]+\s+){{0,2}}$", re.I)
# ... but a house / flat / bus number is a number ("Ev nömrəsi 1234"), and so is a year ("nömrəsi 2027 ilədək").
NUMBER_PLACE = re.compile(r"(?:^|[^\w])(?:ev|mənzil|bina|otaq|korpus|blok|mərtəbə|kabinet|məktəb|bağça|filial|avtobus|"
                          r"marşrut|kassa|palata)\s*$", re.I)
YEAR_AFTER = re.compile(r"\s+(?:il(?:in|ini|i|də|dən|lər|lərdə|ində|indən|inə|ədək)?\b|ilə\s+(?:qədər|kimi|dək))", re.I)
# A long number without separators is an account / order number, unless it is round and counts something
# ("2000000 adam" -> "iki milyon"); written with separators ("1 500 000") it is always a quantity.
QUANTITY_NOUNS = re.compile(r"\s+(?:nəfər|adam|ədəd|xal|bal|istifadəçi|abunəçi|müştəri|sakin|tamaşaçı|izləyici|"
                            r"dəfə|ton|manat|dollar|avro|baxış|kilometr|metr|litr|kvadrat)", re.I)
# Fractions "3/4" -> "dörddə üç" (small, numerator below denominator), unless a document / address number precedes.
NUMBER_LABEL = re.compile(r"(?:№|#|nömrə\w*|ev|bina|mənzil|küç\w*|döngə|korpus|blok|sənəd|müqavilə|qərar|əmr|"
                          r"məktub|ərizə|akt|protokol|maddə|bənd)\s*$", re.I)
TIME_WORDS = re.compile(r"(?:saat|vaxt|qrafik|iş\s+rejim)\w*\W*(?:\w+\W+){0,2}$", re.I)


@functools.lru_cache(maxsize=1)
def _load_itn_tables() -> tuple[dict, dict, dict]:
    spec = importlib.util.spec_from_file_location("az_itn", _AZ_ITN)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.UNITS, module.TENS, module.SCALES


def _own_cardinal(n: int) -> str:
    units, tens, scales = _load_itn_tables()
    unit_words = {v: k for k, v in units.items()}
    ten_words = {v: k for k, v in tens.items()}
    if n < 0:
        return "mənfi " + _own_cardinal(-n)
    if n < 10:
        return unit_words[n]
    if n < 100:
        return ten_words[n - n % 10] + (" " + unit_words[n % 10] if n % 10 else "")
    for word, value in sorted(scales.items(), key=lambda kv: -kv[1]):
        if n >= value:
            count, rest = divmod(n, value)
            head = word if count == 1 and value <= 1000 else _own_cardinal(count) + " " + word
            return head + (" " + _own_cardinal(rest) if rest else "")
    raise ValueError(n)


@functools.lru_cache(maxsize=4096)
def cardinal(n: int) -> str:
    try:
        from num2words import num2words  # noqa: PLC0415

        return num2words(n, lang="az")
    except ImportError:
        return _own_cardinal(n)


def harmonize(word: str, suffix: str) -> str:
    """Re-harmonise a case/copula suffix to the word it now follows ("on bir" + "da" -> "də", "qəpik" + "dır" -> "dir")."""
    # progressive: each suffix vowel follows the vowel before it ("dörd" + "dadır" -> "dədir", not "dədür")
    last = next((c for c in reversed(word.lower()) if c in VOWELS), "ə")
    out = []
    for c in suffix:
        if c in "aəıiuü":
            back, rounded = last in "aıou", last in "oöuü"
            c = ("a" if back else "ə") if c in "aə" else (("u" if rounded else "ı") if back else ("ü" if rounded else "i"))
            last = c
        out.append(c)
    return "".join(out)


def attach(word: str, suffix: str) -> str:
    """Glue a suffix written after a hyphen to the spoken word: harmony plus the buffer consonant a vowel needs
    ("iki" + "ə" -> "ikiyə", "iki" + "i" -> "ikisi", "beş" + "si" -> "beşi", "iyirmi iki" + "dək" -> "iyirmi ikiyədək")."""
    s = suffix.lower()
    if word.endswith("qəpik") and s[:1] in VOWELS:  # "qəpik" + "ə" -> "qəpiyə" (k -> y before a vowel)
        word = word[:-1] + "y"
    ends_vowel = word[-1:].lower() in VOWELS
    if s in ("dək", "dak", "yədək", "yadək", "ədək", "adək"):
        return word + ("y" if ends_vowel else "") + harmonize(word, "a") + "dək"
    if ends_vowel and s[:1] in VOWELS:
        s = ("y" if s in ("a", "ə") else "n" if s in ("ın", "in", "un", "ün") else "s") + s
    elif not ends_vowel and len(s) > 1 and s[0] in "ys" and s[1] in VOWELS and (s in ("ya", "yə") or s[1] in "ıiuü"):
        s = s[1:]
    out = harmonize(word, s)
    if re.search(r"k[ıiuü]$", out):  # "-kı/-ki" has only two forms: "yutubdakı", not "yutubdaku"
        out = out[:-1] + ("ı" if harmonize(word, "a") == "a" else "i")
    return word + out


def ordinal(n: int) -> str:
    words = cardinal(n)
    suffix = harmonize(words, "ıncı")
    return words + (suffix[1:] if words[-1] in VOWELS else suffix)


def digits(s: str) -> str:
    """Spoken digit group: leading zeros one by one, the rest as one number ("050" -> "sıfır əlli")."""
    stripped = s.lstrip("0")
    zeros = ["sıfır"] * (len(s) - len(stripped))
    return " ".join(zeros + ([cardinal(int(stripped))] if stripped else []))


def digit_string(s: str) -> str:
    """Every digit on its own ("1370" -> "bir üç yeddi sıfır")."""
    return " ".join(cardinal(int(c)) for c in s if c.isdigit())


def digit_groups(s: str, size: int = 4) -> str:
    """Account / card / order numbers digit by digit; longer than 8 digits with a pause (comma) after every `size` digits."""
    if len(s) <= 8:
        return digit_string(s)
    return ", ".join(digit_string(s[i:i + size]) for i in range(0, len(s), size))


def pairs(s: str) -> str:
    """4- and 6-digit codes as a Baku operator reads them: "4521" -> "qırx beş, iyirmi bir", "0087" -> "sıfır sıfır, səksən yeddi"."""
    return ", ".join(digits(s[i:i + 2]) for i in range(0, len(s), 2))


def code_number(s: str) -> str:
    if len(s) <= 3:
        return _integer(s)
    return pairs(s) if len(s) in (4, 6) else digit_groups(s)


# Native words that start with ı and whose next vowel is not ı (the others are found by vowel harmony, see az_lower).
I_ROOTS = ("ıslaq", "ıslan", "ıslat", "ırmaq", "ırğala")
_I_WORD = re.compile(r"(?<![A-Za-zƏəĞğİıÖöÜüÇçŞş])I([A-Za-zƏəĞğİıÖöÜüÇçŞş]*)")
_LETTER_I = re.compile(r'\s*"?\s*hərf', re.I)  # "I hərfi": the letter I, i.e. ı


def az_lower(text: str) -> str:
    """Azerbaijani casing: İ -> i and I -> ı (the capital of ı is I, the capital of i is İ: "BAKI" -> "bakı",
    "Ildırım" -> "ıldırım"). A word-initial I is decided by the word, because most of them in real text are an English
    word or a mistyped İ (measured on the 13.5k chatterbox-v1 training transcripts: "I", "I'm", "it", "is", "in",
    "Instagramda", "Ilham" ...): it is ı when the word's next vowel is ı (vowel harmony of a native ı-word: "Ildırım",
    "Ilıq", "Işıq", "ILIQ") or the word starts with a native ı-root of I_ROOTS ("Islaq", "Irmaq"), and the letter I
    named as a letter ("I hərfi"); otherwise i ("Indi", "Iş", "Ilk", "Ilham", "Internet", "Instagram", "I am").
    Not decidable from spelling: a mistyped İ-word whose next vowel is ı ("Ildırım" for "İldırım" -> "ıldırım"; write İ)."""

    def initial(m: re.Match) -> str:
        rest = m.group(1)
        low = "ı" + rest.replace("İ", "i").replace("I", "ı").lower()
        vowel = next((c for c in low[1:] if c in VOWELS), "")
        if vowel == "ı" or low.startswith(I_ROOTS) or (not rest and _LETTER_I.match(m.string, m.end())):
            return m.group(0)  # -> ı below
        return "i" + rest

    text = _I_WORD.sub(initial, text)
    return text.replace("İ", "i").replace("I", "ı").lower()


def _spell(acronym: str) -> str:
    return SEP.join(ACRONYM_LETTER_NAMES.get(c, c) for c in az_lower(acronym))


def _pronounceable(word: str) -> bool:
    """A short Latin token can be read as a word (NAR, VIP, ADA) or must be spelled (ABB, ASC, MMC)."""
    w = az_lower(word)
    if not any(c in VOWELS for c in w):
        return False
    if len(w) <= 3:
        consonant = [c not in VOWELS for c in w]
        return not (len(w) == 3 and ((consonant[0] and consonant[1]) or (consonant[1] and consonant[2]))) and len(w) > 1
    return not re.search(rf"[^{VOWELS}]{{4,}}", w)


def _integer(s: str, quantity: bool = False) -> str:
    """A bare number: a cardinal; with 7+ digits (an account / order number) digit by digit unless it is a quantity;
    a leading zero is always read digit by digit."""
    if len(s) > 12 or (len(s) >= 7 and (not quantity or s.startswith("0"))):
        return digit_groups(s)
    if len(s) == 6 and not quantity:  # a six-digit number without a unit is an order / contract code: "772045" in pairs
        return pairs(s)
    if s.startswith("0") and len(s) > 1:
        return digit_string(s)
    return cardinal(int(s))


def _round_quantity(s: str, rest: str) -> bool:
    """An ungrouped 7+ digit number that is a quantity: 5+ trailing zeros ("2000000"), or 3+ before a counted noun."""
    zeros = len(s) - len(s.rstrip("0"))
    return not s.startswith("0") and (zeros >= 5 or (zeros >= 3 and bool(QUANTITY_NOUNS.match(rest))))


def _decimal(s: str) -> str:
    whole, _, frac = s.replace(",", ".").partition(".")
    if not frac:
        return _integer(whole, quantity=True)
    denominator = {1: "onda", 2: "yüzdə", 3: "mində"}.get(len(frac), "on mində")
    return f"{_integer(whole, quantity=True)} tam {denominator} {cardinal(int(frac))}"


def _money(whole: str, frac: str | None, unit: str) -> str:
    major, minor = CURRENCY[unit.lower()]
    cents = int(frac.ljust(2, "0")[:2]) if frac else 0
    if int(whole) == 0 and cents:
        return f"{cardinal(cents)} {minor}"
    out = f"{cardinal(int(whole))} {major}"
    if cents:
        out += f" {cardinal(cents)} {minor}"
    return out


def _date(day: str, month: str, year: str) -> str:
    if not 1 <= int(month) <= 12:
        return f"{_integer(day)} {_integer(month)} {_integer(year)}"
    return f"{cardinal(int(day))} {MONTHS[int(month) - 1]} {cardinal(int(year))}"


def _phone(groups: list[str]) -> str:
    return ", ".join(digits(g) for g in groups)


def _clock(hour: str, minute: str) -> str:
    return cardinal(int(hour)) + ("" if minute == "00" else " " + digits(minute))


def _previous_word(m: re.Match) -> str:
    before = m.string[:m.start()].split()
    return before[-1].lower() if before else ""


def _time(m: re.Match) -> str:
    """'saat' is said before a full hour unless the text already has it ("Mağaza 10:00-da" -> "saat onda")."""
    words = _clock(m.group(1), m.group(2))
    prev = _previous_word(m)  # not after "saat" and not for the second time of a range ("10:00-dan 22:00-dək")
    return ("saat " if m.group(2) == "00" and not prev.startswith("saat") and not re.search(r"\d:\d\d", prev) else "") + words


def _time_range(m: re.Match) -> str:
    first, second = _clock(m.group(1), m.group(2)), _clock(m.group(3), m.group(4))
    saat = "" if _previous_word(m).startswith("saat") else "saat "
    if re.match(r"\s*(?:arası|aralığında|arasında)", m.string[m.end():]):
        return f"{saat}{first}{MARK}la {second}"  # "saat doqquzla on səkkiz arası"
    return f"{saat}{first}{MARK}dan {second}{MARK}a qədər"


def _code_in_context(m: re.Match) -> str:
    """A bare 4+ digit number after nömrə/kod/şifrə/rəqəm... is a code, not a quantity (not a house number or a year)."""
    window = m.string[max(0, m.start() - 60):m.start()]
    context = CODE_CONTEXT.search(window)
    if not context or NUMBER_PLACE.search(window[:context.start()]):
        return m.group(0)
    if 1900 <= int(m.group(1)) <= 2100 and YEAR_AFTER.match(m.string, m.end()):
        return m.group(0)
    return code_number(m.group(1))


def _slash(m: re.Match) -> str:
    """"2024/117" (document / house number) -> "drob", "2024/117-ci" -> "... drob yüz on yeddinci", "3/4" -> "dörddə üç";
    "24/7" stays two numbers."""
    a, b, ordinal_suffix, rest = m.group(1), m.group(2), m.group(3), m.group(4) or ""
    if {a, b} == {"24", "7"} and not ordinal_suffix:
        return m.group(0)
    if (not ordinal_suffix and a[0] != "0" and b[0] != "0" and 0 < int(a) < int(b) <= 10
            and not NUMBER_LABEL.search(m.string[max(0, m.start() - 30):m.start()])):
        return f"{attach(cardinal(int(b)), 'də')} {cardinal(int(a))}"
    second = ordinal(int(b)) + rest if ordinal_suffix else _integer(b)
    return f"{_integer(a)} drob {second}"


def _dot_times(text: str, cur: str, units: str) -> str:
    """Clock times written with a dot ("09.00-18.00", "saat 14.30", "10.00-da") -> "09:00-18:00" ... Decimals and prices
    stay decimals: a dot time needs "saat" (or a schedule word) before it, or round minutes (00/15/30/45) in a range or
    before a case suffix, and no currency / unit / percent after it."""
    hour, minute = r"([01]?\d|2[0-4])", r"([0-5]\d)"
    no_amount = rf"(?![.,]?\d)(?!\s*(?:(?:{cur}|{units})(?![{LETTERS}])|%))"
    round_minutes = {"00", "15", "30", "45"}

    def dot_range(m: re.Match) -> str:
        timed = TIME_WORDS.search(m.string[max(0, m.start() - 40):m.start()])
        if timed or {m.group(2), m.group(4)} <= round_minutes:
            return f"{m.group(1)}:{m.group(2)}-{m.group(3)}:{m.group(4)}"
        return m.group(0)

    text = re.sub(rf"(?<![\d.,]){hour}\.{minute}\s*-\s*{hour}\.{minute}{no_amount}", dot_range, text, flags=re.I)
    text = re.sub(rf"(?<![\d.,])(saat\s+){hour}\.{minute}{no_amount}", r"\1\2:\3", text, flags=re.I)
    return re.sub(rf"(?<![\d.,]){hour}\.(00|15|30|45)(?={MARK}(?:da|də|dan|dən|dək|a|ə|ya|yə)\b)", r"\1:\2", text)


def _ussd(m: re.Match) -> str:
    parts = [cardinal(int(p)) if len(p) <= 3 else code_number(p) for p in m.group(1).split("*")]
    return " ulduz ".join(["", *parts]).strip().replace(",", "") + (" diyez" if m.group(2) else "")


def _code_chunk(chunk: str) -> str:
    return " ".join(digit_string(p) if p.isdigit() else _spell(p) for p in re.findall(r"\d+|\D+", chunk))


def _iban(m: re.Match) -> str:
    s = m.group(1).replace(" ", "")
    return ", ".join(_code_chunk(s[i:i + 4]) for i in range(0, len(s), 4))


def _replace_numbers(text: str) -> str:
    cur = "|".join(re.escape(c) for c in sorted(CURRENCY, key=len, reverse=True))
    cur_prefix = "|".join(re.escape(c) for c in CURRENCY_PREFIX)
    units = "|".join(re.escape(u) for u in sorted(UNITS, key=len, reverse=True))
    suffix = rf"(?=[{LETTERS}]{{1,6}}\b)"
    not_letter = rf"(?![{LETTERS}])"
    # IBAN "AZ21NABZ00000000137010001944" / "AZ21 NABZ 0000 ..." -> groups of four, letters spelled, digits one by one.
    text = re.sub(r"\b([A-Z]{2}\d{2}(?: ?[A-Z0-9]{4}){3,7}(?: ?[A-Z0-9]{1,3})?)\b", _iban, text)
    # A hyphenated suffix after a number, percent, currency or unit is re-attached (with harmony) once words exist.
    text = re.sub(rf"(?<=[\d%₼$€£₺₽])-{suffix}", MARK, text)
    text = re.sub(rf"\b({cur}|{units})-{suffix}", rf"\1{MARK}", text, flags=re.I)
    # Phones: "+994 50 123 45 67" (said as the domestic 0XX number), "050-123-45-67", "(012) 404 00 00", "0501234567",
    # local "404 00 00". Groups separated by commas = the pauses an operator makes.
    text = re.sub(r"\+?(?<!\d)994[\s-]?\(?(\d{2})\)?[\s-]?(\d{3})[\s-]?(\d{2})[\s-]?(\d{2})(?!\d)",
                  lambda m: _phone(["0" + m.group(1), *m.groups()[1:]]), text)
    text = re.sub(r"(?<![\d+])\(?(0\d{2})\)?[\s-]?(\d{3})[\s-]?(\d{2})[\s-]?(\d{2})(?!\d)", lambda m: _phone(list(m.groups())), text)
    text = re.sub(r"(?<![\d.,])(\d{3})[\s-](\d{2})[\s-](\d{2})(?![\d.,])", lambda m: _phone(list(m.groups())), text)
    # USSD "*100#", "*1234#", "*100*1#"; "#123" -> "nömrə 123".
    text = re.sub(r"(?<![\w*])\*(\d+(?:\*\d+)*)(#?)", _ussd, text)
    text = re.sub(r"#\s*(?=\d)", " nömrə ", text)
    # Card numbers "4169 7388 1234 5678", masked "**** 4521", letter+digit codes "AB-12345", "KT48213", model "S24".
    text = re.sub(r"(?<!\d)(\d{4})[ -](\d{4})[ -](\d{4})[ -](\d{4})(?!\d)", lambda m: ", ".join(digit_string(g) for g in m.groups()), text)
    text = re.sub(r"(?:[*•]{2,}[ -]?)+(\d{4})(?!\d)", lambda m: pairs(m.group(1)), text)
    text = re.sub(rf"\b([{UPPER}]{{1,4}})-?(\d{{3,}})\b", lambda m: f"{_spell(m.group(1))}, {code_number(m.group(2)) if len(m.group(2)) in (4, 6) else digit_groups(m.group(2))}", text)
    text = re.sub(rf"\b([{UPPER}]{{1,3}})(\d{{1,2}})\b", lambda m: f"{_spell(m.group(1))} {m.group(2)}", text)
    text = text.replace("+", " plyus ")
    # Minus sign before a number ("-5 °C"); "10 -15" is a range typed with a space, not a negative number.
    text = re.sub(r"(?:(?<=\s)|^)-(?=\d)", lambda m: "-" if re.search(r"\d\s+$", m.string[:m.start()]) else "mənfi ", text)
    # Space-separated digit groups with at least one 4-digit group ("1048 2376 59", "7730 1185": account / contract /
    # order numbers as typed by an operator) -> each group in pairs, the way a Baku operator dictates them. Exactly
    # three-digit groups after a short lead stay thousands ("12 000") - handled next.
    text = re.sub(r"(?<![\d.,])\d{2,4}(?: \d{2,4}){1,5}(?![\d.,])",
                  lambda m: ", ".join(pairs(g) if len(g) > 2 else digits(g) for g in m.group(0).split())
                  if any(len(g) == 4 for g in m.group(0).split()) else m.group(0), text)
    # Thousands groups "1.500", "12 000", "1.299,99" -> plain digits (exactly three-digit groups); a grouped integer is
    # marked as a quantity ("1 500 000" -> "bir milyon beş yüz min", never an account number).
    text = re.sub(r"\b(\d{1,3})((?:[. ]\d{3})+),(\d{1,2})\b", lambda m: m.group(1) + re.sub(r"\D", "", m.group(2)) + "," + m.group(3), text)
    text = re.sub(r"\b(\d{1,3})(?:[. ](\d{3}))+\b(?![.,]\d)", lambda m: QTY + re.sub(r"\D", "", m.group(0)), text)
    # Dates "12.10.2026", "12/10/2026", "2026-10-12".
    text = re.sub(r"\b(\d{1,2})[./](\d{1,2})[./](\d{4})\b", lambda m: _date(m.group(1), m.group(2), m.group(3)), text)
    text = re.sub(r"\b(\d{4})-(\d{1,2})-(\d{1,2})\b", lambda m: _date(m.group(3), m.group(2), m.group(1)), text)
    # Clock time ranges "09:00-18:00" and times "14:30", "9:05", "11:00" (also written with a dot: "09.00-18.00").
    text = _dot_times(text, cur, units)
    text = re.sub(r"\b([01]?\d|2[0-3]):([0-5]\d)\s*-\s*([01]?\d|2[0-4]):([0-5]\d)\b", _time_range, text)
    text = re.sub(r"\b([01]?\d|2[0-3]):([0-5]\d)\b", _time, text)
    # Slashes: "2024/117", "45/12" (document / house numbers) -> "drob", fractions "3/4" -> "dörddə üç" ("24/7" stays two
    # numbers); "10 GB/ay" -> "ayda".
    text = re.sub(rf"(?<![\d/])(\d+)/(\d+)(?![\d/])(?:{MARK}(ıncı|inci|uncu|üncü|ncı|nci|ncu|ncü|cı|ci|cu|cü)([{LETTERS}]*))?",
                  _slash, text)
    text = re.sub(r"/(ay|il|gün|saat|dəq)\b", lambda m: " " + PER_UNIT[m.group(1)], text)

    # Currency: "45,25 AZN", "45.50 manatdır", "₼45,25", "20 manat", "$5". A suffix glued to the unit is re-harmonised.
    def money(whole: str, frac: str | None, unit: str, tail: str = "") -> str:
        words = _money(whole, frac, unit)
        return attach(words, tail) if tail else words

    text = re.sub(rf"(\d+)[.,](\d{{1,2}})\s*({cur})([{LETTERS}]*){not_letter}", lambda m: money(m.group(1), m.group(2), m.group(3), m.group(4)), text, flags=re.I)
    text = re.sub(rf"({cur_prefix})\s*{QTY}?(\d+)[.,](\d{{1,2}})\b", lambda m: money(m.group(2), m.group(3), m.group(1)), text)
    text = re.sub(rf"(\d+)\s*({cur})([{LETTERS}]*){not_letter}", lambda m: money(m.group(1), None, m.group(2), m.group(3)), text, flags=re.I)
    text = re.sub(rf"({cur_prefix})\s*{QTY}?(\d+)\b", lambda m: money(m.group(2), None, m.group(1)), text)
    # Percent, ordinals ("5-ci", "2026-cı il", "3-cüdə"), units ("5 km", "10kq"), decimals ("3,5").
    # "0% faizlə" already names the unit: the word is absorbed so it is not spoken twice ("sıfır faizlə").
    text = re.sub(rf"(\d+(?:[.,]\d+)?)\s*%(?:\s*faiz(?=[{LETTERS}]*))?|%\s*{QTY}?(\d+(?:[.,]\d+)?)",
                  lambda m: _decimal(m.group(1) or m.group(2)) + " faiz", text, flags=re.I)
    text = ORDINAL_SUFFIX.sub(lambda m: ordinal(int(m.group(1))) + m.group(2), text)
    text = re.sub(rf"(\d+(?:[.,]\d+)?)\s*({units})(?![{LETTERS}])", lambda m: _decimal(m.group(1)) + " " + UNITS[m.group(2).lower()], text, flags=re.I)
    text = re.sub(r"\b(\d+)[.,](\d+)\b", lambda m: _decimal(m.group(0)), text)
    # Codes after nömrə/kod/rəqəm ("son dörd rəqəmi 4521", "kodu: 482193", "nömrəniz 12345").
    text = re.sub(rf"(?<![\d,.{QTY}])(\d{{4,}})(?!\d|[,.]\d)", _code_in_context, text)
    # Remaining integers; "23ü" (no hyphen), digit read-backs "4-5-7-2-1", ranges "3-5" / "3 -5" -> "üç beş" (as in
    # training text).
    text = re.sub(rf"(\d){suffix}", rf"\1{MARK}", text)
    text = re.sub(r"(?<![\d-])\d(?:-\d){2,}(?![\d-])", lambda m: ", ".join(digit_string(d) for d in m.group(0).split("-")), text)
    text = re.sub(r"(\d+) ?-(\d+)", r"\1 \2", text)
    text = re.sub(rf"({QTY})?(\d+)", lambda m: _integer(m.group(2), bool(m.group(1)) or _round_quantity(m.group(2), m.string[m.end():])), text)
    text = text.replace(QTY, "")
    text = re.sub(rf"([{LETTERS}]+){MARK}([{LETTERS}]+)", lambda m: attach(m.group(1), m.group(2)), text, flags=re.I)
    return text.replace(MARK, "-")  # a suffix after a bare symbol ("%-i" with no number) keeps its hyphen


def _abbreviations(text: str) -> str:
    for pattern, expansion, ignore_case, stop in ABBREVIATION_RULES:
        def expand(m: re.Match, expansion: str = expansion, stop: str = stop) -> str:
            if re.fullmatch(rf"[{LETTERS}]\.\s*", m.group(0), re.I) and LETTER_LIST_END.search(m.string[:m.start()]):
                return m.group(0)  # a letter of a letter list, not an abbreviation
            rest = m.string[m.end():]
            if stop == "never" or not m.group(0).rstrip().endswith("."):
                return expansion
            if not rest.strip():
                return expansion + "."
            if re.match(rf"\s+[{UPPER}]", rest):
                return expansion + ("." if stop == "sentence" else ",")
            return expansion

        text = re.sub(pattern, expand, text, flags=re.I if ignore_case else 0)
    return text


def _say_label(label: str) -> str:
    out: list[str] = []
    for part in re.split(r"([-_])", label):
        low = az_lower(part)
        if part == "-":
            out.append("tire")
        elif part == "_":
            out.append("alt xətt")
        elif low in LINK_WORDS or low in LATIN_WORDS:
            out.append(LINK_WORDS.get(low, LATIN_WORDS.get(low)))
        else:
            for chunk in re.findall(r"\d+|\D+", low):
                if chunk.isdigit():
                    out.append(cardinal(int(chunk)) if len(chunk) <= 2 and not chunk.startswith("0") else digit_string(chunk))
                else:
                    out.append(chunk if _pronounceable(chunk) else _spell(chunk))
    return " ".join(w for w in out if w)


def _say_host(host: str) -> str:
    return " nöqtə ".join(_say_label(label) for label in host.split(".") if _say_label(label))


def _links(text: str) -> str:
    """Emails and websites as an operator dictates them: "info@kapitalbank.az" -> "info et kapitalbank nöqtə a ze"."""
    text = re.sub(r"(?<![\w.@-])([\w.+-]+)@([\w-]+(?:\.[\w-]+)*\.[A-Za-z]{2,})\b",
                  lambda m: f"{_say_host(m.group(1))} et {_say_host(m.group(2))}".replace(" ", SEP), text)

    def url(m: re.Match) -> str:
        host = m.group(1)
        tld = host.rsplit(".", 1)[-1]
        if not re.match(r"(?:https?://|www\.)", m.group(0), re.I) and not (tld.islower() or host.isupper()):
            return m.group(0)  # "Sağ olun.Az sonra": a missing space after a full stop, not a website
        path = [p for p in re.split(r"[/?=&]", m.group(2) or "") if p]
        return " slaş ".join([_say_host(m.group(1)), *(_say_host(p) for p in path)]).replace(" ", SEP)

    return re.sub(rf"(?<![\w@./-])(?:https?://)?((?:[\w-]+\.)+(?:{TLDS}))(?![\w-])(/[\w./?=&%-]*[\w/])?", url, text, flags=re.I)


def _latin_key(word: str) -> str:
    """Dictionary key of a matched Latin word: "İphone".lower() is "i̇phone" (i + combining dot) in Python, so dotted
    capital İ and plain I both fold to "i" (Latin/English words), and stray combining dots are dropped."""
    return word.replace("İ", "i").replace("I", "i").lower().replace("\u0307", "")


def _latin_words(text: str) -> str:
    keys = "|".join(re.escape(k) for k in sorted(LATIN_WORDS, key=len, reverse=True))
    text = re.sub(rf"(?<![\w-])({keys})(?:[-']([{LETTERS}]{{1,6}}))?(?![\w-])",
                  lambda m: (attach(LATIN_WORDS.get(_latin_key(m.group(1)), m.group(1)), m.group(2)) if m.group(2)
                             else LATIN_WORDS.get(_latin_key(m.group(1)), m.group(1))),
                  text, flags=re.I)
    # A currency code away from any amount ("AZN-lə ödəyin"); next to a number the money rules read it.
    text = re.sub(rf"(?<![\d\w])(?<!\d )({'|'.join(CURRENCY_CODES)})(?:[-']([{LETTERS}]{{1,6}}))?(?![\w-])(?!\s*\d)",
                  lambda m: attach(CURRENCY_CODES[m.group(1)], m.group(2)) if m.group(2) else CURRENCY_CODES[m.group(1)], text)
    acronyms = "|".join(re.escape(k) for k in sorted(ACRONYMS, key=len, reverse=True))
    spoken = {k: v.replace(" ", SEP) for k, v in ACRONYMS.items()}
    return re.sub(rf"(?<![\w-])({acronyms})(?:[-']([{LETTERS}]{{1,6}}))?(?![\w-])",
                  lambda m: attach(spoken[m.group(1)], m.group(2)) if m.group(2) else spoken[m.group(1)], text)


def _acronyms(text: str) -> str:
    """Unknown upper-case tokens: spelled when they cannot be read as a word (no vowel, "ABB", "ASC"); skipped in
    text that is mostly upper case (an all-caps SMS is words, not acronyms)."""
    letters = [c for c in text if c.isalpha()]
    if letters and sum(c.isupper() for c in letters) / len(letters) > 0.6:
        return text

    def one(m: re.Match) -> str:
        word, tail = m.group(1), m.group(2)
        if _pronounceable(word):
            return m.group(0)
        spoken = _spell(word)
        return attach(spoken, tail) if tail else spoken

    return re.sub(rf"\b([{UPPER}]{{2,5}})(?:[-']([{LETTERS}]{{1,6}}))?\b", one, text)


def _lone_letters(text: str) -> str:
    """Single letters: consonants by their name ("ş" -> "şe"; the T3 decoder derails on bare one-letter tokens).
    Vowels keep their sound. With VOWEL_LETTER_STYLE="named" a vowel of an explicit letter list - two or more different
    single letters followed by "hərf..." ("ə, ı, ö, ü hərfləri") - is said as "ı hərfi"; when the list ends with a vowel
    the plural noun turns singular too ("ə hərfi, ı hərfi, ö hərfi, ü hərfi var", "ı hərfi və i hərfini", not "... ü
    hərfləri"). Nothing else changes, because this function also runs on training transcripts (the pronoun "o", the
    hesitation "ə, ə", Polish "a" stay)."""
    single = re.compile(rf"(?<![{LETTERS}'{SEP}\d])([{LETTERS}])(?![{LETTERS}'{SEP}\d])", re.I)
    spans = list(single.finditer(text))
    linker = re.compile(r'^[\s,"]*(?:(?:və|ya|yoxsa|və ya|həm|nə)[\s,"]+)?[\s,"]*$', re.I)
    groups: list[list[re.Match]] = []  # chains of single letters joined by commas / "və" / "yoxsa"
    for m in spans:
        if groups and linker.match(text[groups[-1][-1].end():m.start()]):
            groups[-1].append(m)
        else:
            groups.append([m])
    hərf = re.compile(r'\s*"?\s*hərf', re.I)
    plural = re.compile(r'\s*"?\s*(hərflər)(?=[iİ])', re.I)  # "hərfləri", "hərflərini", "hərfləri ilə"
    named, edits = set(), []  # edits: (start, end, replacement)
    if VOWEL_LETTER_STYLE == "named":
        for g in groups:
            if len({az_lower(x.group(1)) for x in g}) >= 2 and hərf.match(text[g[-1].end():]):
                named.update(x.start() for x in g if not hərf.match(text[x.end():]))
                tail = plural.match(text, g[-1].end())
                if tail and az_lower(g[-1].group(1)) in VOWELS:
                    edits.append((tail.start(1), tail.end(1), tail.group(1)[:4]))  # "hərflər" -> "hərf"
    for m in spans:
        letter = m.group(1)
        low = az_lower(letter)
        if low not in VOWELS:
            spoken = LETTER_NAMES.get(low, letter)
        else:
            spoken = f"{letter} hərfi" if m.start() in named else letter
        edits.append((m.start(), m.end(), spoken))
    out, pos = [], 0
    for start, end, spoken in sorted(edits):
        out.append(text[pos:start] + spoken)
        pos = end
    return "".join(out) + text[pos:]


def normalize(text: str, lower: bool = True) -> str:
    """Full TTS front-end normalisation. Output is lower-case Azerbaijani Latin with , . ? ! - ' and quotes only."""
    text = unicodedata.normalize("NFC", text).translate(LOOKALIKES)
    text = _abbreviations(text)
    text = _links(text)
    text = _latin_words(text)
    text = _replace_numbers(text)
    text = _acronyms(text)
    text = _lone_letters(text).replace(SEP, " ")
    text = az_lower(text) if lower else text
    text = re.sub(r"[()\[\]{}/\\|*_#@~<>=^]", " ", text)
    text = re.sub(r"[;:]", ",", text)
    text = "".join(c if c in ALLOWED or not lower else " " for c in text)
    text = re.sub(r"\s*([,.?!])\s*", r"\1 ", text)
    text = re.sub(r"([,.?!])(?:\s*[,.?!])+", r"\1", text)
    text = re.sub(r"\s+-\s+", ", ", text)
    return " ".join(text.split()).strip(" ,-")


def unknown_chars(text: str) -> set[str]:
    return {c for c in text if c not in ALLOWED}


def has_foreign_script(text: str) -> bool:
    """True when the raw text contains letters outside Latin script (Arabic, Cyrillic...), which would be silently dropped."""
    text = unicodedata.normalize("NFC", text).translate(LOOKALIKES)
    return any(unicodedata.category(c).startswith("L") and ord(c) > 0x024F and c not in "əƏ" for c in text)


if __name__ == "__main__":
    for line in sys.argv[1:] or sys.stdin:
        print(normalize(line.rstrip("\n")))


# ---------------------------------------------------------------- spoken forms of loanwords (owner, 2026-10-14)
SPOKEN_LEXICON = Path(__file__).with_name("spoken_lexicon.tsv")
_SPOKEN_CACHE: dict = {}


def _spoken_rules() -> list[tuple[str, str]]:
    """(written stem, spoken stem) pairs from spoken_lexicon.tsv, longest stem first; reloaded when the file changes."""
    try:
        mtime = SPOKEN_LEXICON.stat().st_mtime
    except OSError:
        return []
    if _SPOKEN_CACHE.get("mtime") != mtime:
        rules = []
        for line in SPOKEN_LEXICON.read_text(encoding="utf-8").splitlines():
            if not line.strip() or line.lstrip().startswith("#"):
                continue
            cols = line.split("\t")
            if len(cols) >= 2 and cols[0].strip() and cols[1].strip():
                rules.append((az_lower(cols[0].strip()), az_lower(cols[1].strip())))
        _SPOKEN_CACHE.update(mtime=mtime, rules=sorted(rules, key=lambda r: -len(r[0])))
    return _SPOKEN_CACHE["rules"]


def spoken_form(text: str) -> str:
    """Rewrite loanword stems to their Baku spoken form (komandamız -> kamandamız) for the SYNTHESISER only. Works on
    normalised (lower-case) text; a stem matches at the start of a word, the suffix is kept. Disabled with
    AZCALL_TTS_RESPELL=0. Never use it for transcripts, STT scoring or training text."""
    if os.environ.get("AZCALL_TTS_RESPELL", "1").strip().lower() in ("0", "false", "no", "off"):
        return text
    rules = _spoken_rules()
    if not rules:
        return text

    def word(m: re.Match) -> str:
        w = m.group(0)
        lw = az_lower(w)
        for written, spoken in rules:
            if lw.startswith(written):
                return spoken + lw[len(written):] if w == lw else spoken.capitalize() + lw[len(written):]
        return w

    return re.sub(rf"[{LETTERS}]+", word, text, flags=re.I)
