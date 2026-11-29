"""Azerbaijani text -> speakable text for Azure TTS.

`speakable(text)` escapes XML, then rewrites digits (money, phone numbers, dates, times, ordinals and
case-suffixed numbers, codes) into number words so the neural voice never has to guess how to read
"5-də" or "055 712 34 56". Call-center forms follow training/tts/chatterbox/az_tts_text.py (the Chatterbox
front-end; test_az_tts_norm.py checks both agree): USSD "*100#" -> "ulduz yüz diyez", last-4 / OTP codes after
nömrə/kod/rəqəm in pairs, IBAN and card numbers in groups of four, "₼15,50" / "0,50 AZN", decimals and decimal
percent, time ranges "09:00-18:00" / "09.00-18.00" -> "saat doqquzdan on səkkizə qədər", "2024/117" -> "drob",
fractions "3/4" -> "dörddə üç", grouped quantities "1 500 000-dək" -> "bir milyon beş yüz minədək", units, "-5" -> "mənfi". Inserted `<break time="…"/>` tags are SSML and must survive, which is
why escaping happens FIRST. `speech_register(text)` is a tiny whole-word dictionary that moves the
LLM's occasional formal register into spoken Azerbaijani ("lakin" -> "amma").

Only the TTS text goes through this module; the UI keeps the LLM's digits.
Env: AZCALL_LIVE_TTS_NORM=0 bypasses `speakable` (escape only), AZCALL_LIVE_REGISTER=0 bypasses
`speech_register`.
"""
from __future__ import annotations

import importlib.util
import os
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent


def _load_tables() -> tuple[dict, dict, dict]:
    """Number tables from engine/azcall/az_itn.py (loaded by path so the engine package __init__,
    which pulls in the whole pipeline, is not imported). Falls back to a local copy."""
    try:
        path = HERE.parents[1] / "engine" / "azcall" / "az_itn.py"
        spec = importlib.util.spec_from_file_location("azcall_az_itn", path)
        if spec is None or spec.loader is None:
            raise ImportError(path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module.UNITS, module.TENS, module.SCALES
    except (ImportError, OSError, AttributeError):
        # Local copy of engine/azcall/az_itn.py tables; keep in sync with that file.
        units = {"sıfır": 0, "bir": 1, "iki": 2, "üç": 3, "dörd": 4, "beş": 5, "altı": 6,
                 "yeddi": 7, "səkkiz": 8, "doqquz": 9}
        tens = {"on": 10, "iyirmi": 20, "otuz": 30, "qırx": 40, "əlli": 50, "altmış": 60,
                "yetmiş": 70, "səksən": 80, "doxsan": 90}
        scales = {"yüz": 100, "min": 1000, "milyon": 1_000_000, "milyard": 1_000_000_000}
        return units, tens, scales


UNITS, TENS, SCALES = _load_tables()
N2W = {v: k for k, v in {**UNITS, **TENS, **SCALES}.items()}

MONTHS = ["yanvar", "fevral", "mart", "aprel", "may", "iyun", "iyul", "avqust", "sentyabr",
          "oktyabr", "noyabr", "dekabr"]
# Letter names for spelled codes, as in acronyms ("ASC" -> "a es ce", "MMC" -> "em em ce"); same table as
# training/tts/chatterbox/az_tts_text.ACRONYM_LETTER_NAMES.
LETTER_NAMES = {"A": "a", "B": "be", "C": "ce", "Ç": "çe", "D": "de", "E": "e", "Ə": "ə", "F": "ef",
                "G": "ge", "Ğ": "ğe", "H": "he", "X": "xe", "I": "ı", "İ": "i", "J": "je", "K": "ka",
                "Q": "qe", "L": "el", "M": "em", "N": "en", "O": "o", "Ö": "ö", "P": "pe", "R": "er",
                "S": "es", "Ş": "şe", "T": "te", "U": "u", "Ü": "ü", "V": "ve", "Y": "ye", "Z": "ze",
                "W": "ve"}
BREAK_PHONE = '<break time="160ms"/>'
BREAK_DIGIT = '<break time="90ms"/>'
VOWELS = "aıoueəiöü"
BACK = set("aıou")
ROUNDED = set("ouöü")


# ---------------------------------------------------------------- cardinals and suffixes
def _under_thousand(n: int) -> str:
    parts: list[str] = []
    hundreds, rest = divmod(n, 100)
    if hundreds:
        parts.append("yüz" if hundreds == 1 else f"{N2W[hundreds]} yüz")
    tens, units = divmod(rest, 10)
    if tens:
        parts.append(N2W[tens * 10])
    if units:
        parts.append(N2W[units])
    return " ".join(parts)


def cardinal(n: int) -> str:
    """0..999_999_999 -> words. 'yüz' and 'min' take no 'bir' prefix."""
    if n == 0:
        return N2W[0]
    if n < 0:
        return "mənfi " + cardinal(-n)
    parts: list[str] = []
    for value in (1_000_000_000, 1_000_000, 1000):
        if n >= value:
            q, n = divmod(n, value)
            if value == 1000 and q == 1:
                parts.append(N2W[1000])
            else:
                parts.append(f"{_under_thousand(q) if q < 1000 else cardinal(q)} {N2W[value]}")
    if n:
        parts.append(_under_thousand(n))
    return " ".join(parts)


def digits(s: str, sep: str = " ") -> str:
    return sep.join(N2W[int(ch)] for ch in s if ch.isdigit())


def _last_vowel(word: str) -> str:
    for ch in reversed(word.lower()):
        if ch in VOWELS:
            return ch
    return "ə"


def _h4(v: str) -> str:
    """Four-way harmony vowel for -ıncı/-inci/-uncu/-üncü and possessive -ı/-i/-u/-ü."""
    if v in BACK:
        return "u" if v in ROUNDED else "ı"
    return "ü" if v in ROUNDED else "i"


def _h2(v: str) -> str:
    """Two-way harmony vowel for -da/-də, -dan/-dən, -a/-ə."""
    return "a" if v in BACK else "ə"


def with_suffix(word: str, suffix: str) -> str:
    """Attach a case/ordinal suffix written after a hyphen ('5-də') to a rendered number word."""
    if word.endswith("qəpik") and suffix.lower()[:1] in VOWELS + "y":  # 'qəpik' + 'ə' -> 'qəpiyə' (k -> y)
        word, suffix = word[:-1] + "y", suffix.lstrip("yY") or suffix
    v4, v2 = _h4(_last_vowel(word)), _h2(_last_vowel(word))
    ends_vowel = word[-1].lower() in VOWELS
    s = suffix.lower()
    if s in ("ci", "cı", "cu", "cü", "ncı", "nci", "ncu", "ncü"):
        return word + ("n" if ends_vowel else v4 + "n") + "c" + v4
    if s in ("da", "də"):
        return word + "d" + v2
    if s in ("dan", "dən"):
        return word + "d" + v2 + "n"
    if s in ("a", "ə", "ya", "yə"):
        return word + ("y" if ends_vowel else "") + v2
    if s in ("ı", "i", "u", "ü", "sı", "si", "su", "sü"):
        return word + ("s" if ends_vowel else "") + v4
    if s == "dək":
        return word + ("y" if ends_vowel else "") + v2 + "dək"
    if s in ("dır", "dir", "dur", "dür"):
        return word + "d" + v4 + "r"
    if s in ("la", "lə", "yla", "ylə"):
        return word + ("y" if ends_vowel else "") + "l" + v2
    if s == "dəki":
        return word + "d" + v2 + "ki"
    if s in ("ində", "ında", "sində", "sında", "indən", "ından", "sindən", "sından"):
        return possessive_locative(word, ablative=s.endswith("n"))
    return word + suffix


def possessive_locative(word: str, ablative: bool = False) -> str:
    """Day-of-month after a genitive noun: 'ayın 15-də' -> 'ayın on beşində', 'mayın 12-dən' -> 'on ikisindən'."""
    v4, v2 = _h4(_last_vowel(word)), _h2(_last_vowel(word))
    ends_vowel = word[-1].lower() in VOWELS
    return word + ("s" if ends_vowel else "") + v4 + "nd" + v2 + ("n" if ablative else "")


GENITIVE_STOP = {"üçün", "gün", "bütün", "mümkün", "min", "yaxın", "ilkin", "qalın", "sakin", "maşın", "zamin",
                 "dün", "qoşun", "uzun", "yun", "için", "bunun", "onun"}
_GENITIVE_RE = re.compile(r"^\w{2,}(?:n[ıiuü]n|[ıiuü]n)$")


def is_genitive(word: str) -> bool:
    """'ayın', 'mayın', 'həftənin', 'iyunun' ... (a day number after these takes the possessive: 'on beşində')."""
    w = re.sub(r"[^\w]", "", word.lower())
    if not w or w in GENITIVE_STOP:
        return False
    return bool(_GENITIVE_RE.match(w))


# ---------------------------------------------------------------- rules
SUFFIX_RE = re.compile(r"(?<![\w-])(\d+)-(sindən|sından|indən|ından|sində|sında|ində|ında|ci|cı|cu|cü|ncı|nci|ncu|ncü"
                       r"|dan|dən|dır|dir|dur|dür|da|də|dək|dəki|ya|yə|a|ə|sı|si|su|sü|ı|i|u|ü)\b")
CASE_TAIL = r"(?:-(dır|dir|dur|dür|dan|dən|da|də|ya|yə|a|ə))?"  # a case/copula suffix after money, percent, codes
# hyphen-joined number WORDS ('Dörd-beş-yeddi-iki-bir') are read like a digit readback, with 90 ms breaks
_WORDNUM = "sıfır|bir|iki|üç|dörd|beş|altı|yeddi|səkkiz|doqquz"
WORD_READBACK_RE = re.compile(rf"(?<![\w-])(?:{_WORDNUM})(?:-(?:{_WORDNUM})){{2,}}(?![\w-])", re.IGNORECASE)
READBACK_RE = re.compile(r"(?<!\d)\d(?:-\d){2,}(?!\d)")
PHONE_RE = re.compile(r"(?<!\d)(?:\+?994[\s-]?\(?(\d{2})\)?[\s-]?(\d{3})[\s-]?(\d{2})[\s-]?(\d{2})"
                      r"|\(?(0\d{2})\)?[\s-]?(\d{3})[\s-]?(\d{2})[\s-]?(\d{2}))(?!\d)"
                      r"(?:-(dan|dən|da|də|ya|yə|a|ə|dır|dir|dur|dür)\b)?")
LOCAL7_RE = re.compile(r"(?<![\d.,])(\d{3})[\s-](\d{2})[\s-](\d{2})(?!\d|[.,]\d)")  # Baku local '404 00 00'
TENDIGIT_RE = re.compile(r"(?<![\d.,])(0\d{9})(?!\d|[.,]\d)")  # a sentence-final '.' may follow
IBAN_RE = re.compile(r"\b([A-Z]{2}\d{2}(?: ?[A-Z0-9]{4}){3,7}(?: ?[A-Z0-9]{1,3})?)\b")
CARD_RE = re.compile(r"(?<!\d)(\d{4})[ -](\d{4})[ -](\d{4})[ -](\d{4})(?!\d)")
MASKED_RE = re.compile(r"(?:[*•]{2,}[ -]?)+(\d{4})(?!\d)")  # '**** 4521'
STAR_RE = re.compile(r"(?<![\w*])\*(\d+(?:\*\d+)*)(#?)")  # USSD '*100#', '*1234#', '*100*1#'
DATE_TAIL = r"(?:-(dək|dan|dən|da|də|ya|yə|a|ə|dır|dir|dur|dür)\b)?"  # '31.12.2026-dək' -> '... altıyadək'
DATE_NUM_RE = re.compile(rf"(?<!\d)(\d{{1,2}})[./](\d{{1,2}})[./](\d{{4}})(?!\d){DATE_TAIL}")
DATE_ISO_RE = re.compile(rf"(?<![\d-])(\d{{4}})-(\d{{1,2}})-(\d{{1,2}})(?!\d|-\d){DATE_TAIL}")
TIME_RANGE_RE = re.compile(r"(?<!\d)(\d{1,2}):(\d{2})\s*-\s*(\d{1,2}):(\d{2})(?![\d-])")
# contract / house numbers '2024/117' -> 'drob', '2024/117-ci' -> '... yeddinci', fractions '3/4' -> 'dörddə üç'
SLASH_NUM_RE = re.compile(r"(?<![\d/])(\d+)/(\d+)(?![\d/])(?:-(ci|cı|cu|cü|ncı|nci|ncu|ncü)([a-zəğıöüçş]*))?")
NUMBER_LABEL_RE = re.compile(r"(?:№|#|nömrə\w*|ev|bina|mənzil|küç\w*|döngə|korpus|blok|sənəd|müqavilə|qərar|əmr|"
                             r"məktub|ərizə|akt|protokol|maddə|bənd)\s*$", re.IGNORECASE)
# A word that announces a code ('nömrəsi', 'kodunuz', 'rəqəmləri'; not 'rəqəmsal'), up to two words before the number;
# same rules as az_tts_text.CODE_CONTEXT / NUMBER_PLACE / YEAR_AFTER.
_AZ = "a-zəğıöüçş"
CODE_CONTEXT_RE = re.compile(rf"(?<![{_AZ}])(?:nömrə|kod|şifrə|parol|rəqəm|pin|otp|cvv)(?:l[əa]r)?"
                             rf"(?:[ıiuü]?n[ıiuü]z|[ıiuü]?m[ıiuü]z|s?[ıiuü]|[ıiuü]?m)?(?:n?[ıiuü]n?|n|y?[əa]|d[əa])?(?![{_AZ}])"
                             rf"[\s:,-]*(?:\w+\s+){{0,2}}$", re.IGNORECASE)
NUMBER_PLACE_RE = re.compile(r"(?:^|[^\w])(?:ev|mənzil|bina|otaq|korpus|blok|mərtəbə|kabinet|məktəb|bağça|filial|"
                             r"avtobus|marşrut|kassa|palata)\s*$", re.IGNORECASE)  # 'Ev nömrəsi 1234' is a number
YEAR_AFTER_RE = re.compile(r"\s+(?:il(?:in|ini|i|də|dən|lər|lərdə|ində|indən|inə|ədək)?\b|ilə\s+(?:qədər|kimi|dək))",
                           re.IGNORECASE)  # 'nömrəsi 2027 ilədək' is a year
QUANTITY_NOUNS_RE = re.compile(r"\s+(?:nəfər|adam|ədəd|xal|bal|istifadəçi|abunəçi|müştəri|sakin|tamaşaçı|izləyici|dəfə|"
                               r"ton|manat|dollar|avro|baxış|kilometr|metr|litr|kvadrat)", re.IGNORECASE)
TIME_WORDS_RE = re.compile(r"(?:saat|vaxt|qrafik|iş\s+rejim)\w*\W*(?:\w+\W+){0,2}$", re.IGNORECASE)
CODE_NUM_RE = re.compile(rf"(?<![\d.,])(\d{{4,6}}){CASE_TAIL}(?![\w-])(?![.,]\d)")
DECIMAL_RE = re.compile(r"(?<![\d.,])(\d+)[.,](\d+)(?!\d|[.,]\d)")
DATE_WORD_RE = re.compile(r"(?<!\d)(\d{1,2}) (yanvar|fevral|mart|aprel|may|iyun|iyul|avqust|sentyabr|oktyabr|noyabr|dekabr) (\d{4})(?!\d)")
TIME_RE = re.compile(r"(?<!\d)(\d{1,2}):(\d{2})(?!\d)(?:-(dan|dən|da|də|dək|dəki|a|ə|ya|yə)\b)?")
_SEP = "[ \u2009\u00a0]"  # space, thin space, no-break space (thousands separators)
_AMOUNT = rf"(\d{{1,3}}(?:(?:{_SEP}|\.)\d{{3}})+|\d+)"  # plain digits or grouped thousands ('1 299', '1.299')
GLUED_TAIL = r"(?:-?(dır|dir|dur|dür|dan|dən|da|də|ya|yə|a|ə))?"  # 'manatdır', 'AZN-dir'
MONEY_DEC_RE = re.compile(rf"(?<![\d.,]){_AMOUNT}[.,](\d{{1,2}})\s*(AZN|manat|₼){GLUED_TAIL}(?![\w])")
MONEY_RE = re.compile(rf"(?<![\d.,]){_AMOUNT}\s*(AZN|₼)(?![\w]){CASE_TAIL}|(?<![\d.,]){_AMOUNT}\s*(manat)\b")
OTHER_MONEY_RE = re.compile(rf"(?<![\d.,])(\d+)\s*(\$|USD|€|EUR)(?![\w]){CASE_TAIL}|(\$|€)\s?(\d+)(?![\d.,])")
UNIT_WORDS = {"km": "kilometr", "kq": "kiloqram", "kg": "kiloqram", "qr": "qram", "m": "metr", "sm": "santimetr",
              "mm": "millimetr", "l": "litr", "ml": "millilitr", "kvt": "kilovat", "mb": "meqabayt", "gb": "qiqabayt",
              "°c": "dərəcə", "dəq": "dəqiqə", "san": "saniyə"}  # same table as az_tts_text.UNITS
UNIT_RE = re.compile(rf"(?<![\w.,])(\d+(?:[.,]\d+)?)\s*(°C|{'|'.join(sorted((u for u in UNIT_WORDS if u != '°c'), key=len, reverse=True))})"
                     rf"(?![\w]){CASE_TAIL}", re.IGNORECASE)
MINUS_RE = re.compile(r"(?:(?<=\s)|^)-(?=\d)")  # not after a number: '10 -15' is a range typed with a space
SPACED_RANGE_RE = re.compile(r"(?<=\d)\s+-(?=\d)")
ORDINAL_CASE_RE = re.compile(r"(?<![\w-])(\d+)-(?:ci|cı|cu|cü|ncı|nci|ncu|ncü)([a-zəğıöüçş]{1,5})\b")
HASH_RE = re.compile(r"#\s*(?=\d)")
# address 'küç. 45, mən. 12' -> 'mənzil 12' (not the pronoun ending a sentence: 'başladım mən. 9-cu sinifdə');
# same rule as az_tts_text.FLAT
FLAT_RE = re.compile(r"(?:^|(?<=\d, )|(?<=\d,)|(?<=\d ))mən\.\s*(?=\d{1,4}(?![\d-]|[.,]\d))", re.IGNORECASE)
# abbreviations that az_tts_text only recognises before a digit, expanded here while the digits are still digits:
# 'Babək pr. 12' -> 'prospekti', 'tel.: 012 ...' -> 'telefon', 'mob. 050 ...' -> 'mobil', 'nöm. 5' -> 'nömrə'
DIGIT_ABBR = [(re.compile(r"(?<=[a-zəğıöüçş] )pr\.\s*(?=[\d,])|\bprosp?\.\s*(?=[\d,])"), "prospekti "),
              (re.compile(r"\btel\.\s*(?=[:\d+(])", re.IGNORECASE), "telefon "),
              (re.compile(r"\bmob\.\s*(?=[:\d+(])", re.IGNORECASE), "mobil "),
              (re.compile(r"\bnöm\.\s*(?=\d)", re.IGNORECASE), "nömrə ")]
MONEY_PREFIX_RE = re.compile(rf"(?<![\w])(₼|AZN)\s?{_AMOUNT}(?:[.,](\d{{1,2}}))?(?![\d])")  # '₼15,50', 'AZN 1 500 000'
_GROUPED_NUM = rf"\d{{1,3}}(?:{_SEP}\d{{3}})+"
PERCENT_RE = re.compile(rf"%\s?({_GROUPED_NUM}|\d+(?:[.,]\d+)?)|({_GROUPED_NUM}|\d+(?:[.,]\d+)?)\s*%{CASE_TAIL}")
DECIMAL_TAIL_RE = re.compile(r"(?<![\d.,])(\d+)[.,](\d+)-(dan|dən|da|də|dək|ya|yə|a|ə|dır|dir|dur|dür)\b")  # '1.50-dən'
CODE_RE = re.compile(r"\b([A-ZƏÖÜĞİŞÇ]{1,4})-?(\d{3,})\b(?:-(dan|dən|da|də|ya|yə|a|ə|dır|dir|dur|dür)\b)?")
_ANY_TAIL = (r"(?:-(sindən|sından|indən|ından|sində|sında|ində|ında|ci|cı|cu|cü|ncı|nci|ncu|ncü|dan|dən|dır|dir|dur|dür"
             r"|da|də|dək|dəki|ya|yə|a|ə|sı|si|su|sü|ı|i|u|ü)\b)?")
GROUPED_RE = re.compile(rf"(?<![\d.,])(\d{{1,3}}(?:{_SEP}\d{{3}})+)(?!\d)(?![.,]\d){_ANY_TAIL}")
DOT_GROUPED_RE = re.compile(rf"(?<![\d.,])(\d{{1,3}}(?:\.\d{{3}})+)(?!\d)(?![.,]\d){_ANY_TAIL}")  # '1.299' (dates go first)
LONGDIGITS_RE = re.compile(r"(?<![\d.,])(\d{7,})(?!\d|[.,]\d)")
PLAIN_RE = re.compile(r"(?<![\w.,])(\d+)(?![\w])")
BREAK_TAG_RE = re.compile(r"<break time=\"\d+ms\"/>")


def _group(g: str) -> str:
    """One phone-number group. A group starting with 0 (or '00') is read digit by digit."""
    if g.startswith("0"):
        return digits(g)
    return cardinal(int(g))


def _phone(operator: str, a: str, b: str, c: str) -> str:
    # The operator code 0XX is said as 'sıfır' + the two-digit number ('055' -> 'sıfır əlli beş').
    op = operator if operator.startswith("0") else "0" + operator
    first = N2W[0] + " " + (digits(op[1:]) if op[1:].startswith("0") else cardinal(int(op[1:])))
    return f" {BREAK_PHONE} ".join([first, _group(a), _group(b), _group(c)])


def _phone_sub(m: re.Match) -> str:
    if m.group(1):
        out = _phone(m.group(1), m.group(2), m.group(3), m.group(4))
    else:
        out = _phone(m.group(5), m.group(6), m.group(7), m.group(8))
    return with_suffix(out, m.group(9)) if m.group(9) else out


def _local7_sub(m: re.Match) -> str:
    return f" {BREAK_PHONE} ".join(_group(g) for g in m.groups())


def _tendigit_sub(m: re.Match) -> str:
    s = m.group(1)
    return _phone(s[:3], s[3:6], s[6:8], s[8:10])


def _pairs(s: str, sep: str = " ") -> str:
    """4- and 6-digit codes in pairs, as a Baku operator reads them ('4521' -> 'qırx beş iyirmi bir')."""
    return sep.join(_group(s[i:i + 2]) for i in range(0, len(s), 2))


def _star_sub(m: re.Match) -> str:
    """USSD: 'ulduz yüz diyez' (*100#), 'ulduz on iki otuz dörd diyez' (*1234#)."""
    parts = [cardinal(int(p)) if len(p) <= 3 else _pairs(p) if len(p) in (4, 6) else digits(p) for p in m.group(1).split("*")]
    return "ulduz " + " ulduz ".join(parts) + (" diyez" if m.group(2) else "")


def _spell(letters: str) -> str:
    return " ".join(LETTER_NAMES.get(ch, ch.lower()) for ch in letters)


def _iban_sub(m: re.Match) -> str:
    """'AZ21NABZ0000...' -> groups of four (letters spelled, digits one by one) with phone-group pauses."""
    s = m.group(1).replace(" ", "")
    chunks = [s[i:i + 4] for i in range(0, len(s), 4)]
    return f" {BREAK_PHONE} ".join(" ".join(digits(p) if p.isdigit() else _spell(p) for p in re.findall(r"\d+|\D+", c))
                                    for c in chunks)


def _card_sub(m: re.Match) -> str:
    return f" {BREAK_PHONE} ".join(digits(g) for g in m.groups())


def _masked_sub(m: re.Match) -> str:
    return _pairs(m.group(1), f" {BREAK_PHONE} ")


def _date_iso_sub(m: re.Match) -> str:
    year, month, day = int(m.group(1)), int(m.group(2)), int(m.group(3))
    if not 1 <= month <= 12 or not 1 <= day <= 31:
        return m.group(0)
    return f"{cardinal(day)} {MONTHS[month - 1]} {_tail(cardinal(year), m.group(4))}"


def _clock(hour: int, minute: int) -> str:
    return cardinal(hour) + ("" if minute == 0 else " " + ("sıfır " if minute < 10 else "") + cardinal(minute))


def _time_range_sub(m: re.Match) -> str:
    """'09:00-18:00' -> 'saat doqquzdan on səkkizə qədər'; before 'arası' -> 'saat doqquzla on səkkiz arası'."""
    h1, m1, h2, m2 = (int(g) for g in m.groups())
    if h1 > 24 or h2 > 24 or m1 > 59 or m2 > 59:
        return m.group(0)
    before = m.string[:m.start()].split()
    saat = "" if before and re.sub(r"[^\w]", "", before[-1].lower()).startswith("saat") else "saat "
    first, second = _clock(h1, m1), _clock(h2, m2)
    if re.match(r"\s*(?:arası|aralığında|arasında)", m.string[m.end():]):
        return f"{saat}{with_suffix(first, 'la')} {second}"
    return f"{saat}{with_suffix(first, 'dan')} {with_suffix(second, 'a')} qədər"


def _slash_num_sub(m: re.Match) -> str:
    a, b, ordinal_suffix, rest = m.group(1), m.group(2), m.group(3), m.group(4) or ""
    if {a, b} == {"24", "7"} and not ordinal_suffix:  # '24/7' is round the clock, not a document number
        return f"{cardinal(int(a))} {cardinal(int(b))}"
    if (not ordinal_suffix and a[0] != "0" and b[0] != "0" and 0 < int(a) < int(b) <= 10
            and not NUMBER_LABEL_RE.search(m.string[max(0, m.start() - 30):m.start()])):
        return f"{with_suffix(cardinal(int(b)), 'də')} {cardinal(int(a))}"  # a fraction: '3/4' -> 'dörddə üç'
    second = cardinal(int(b)) if int(b) < 1_000_000_000 else digits(b)
    return f"{_plain_sub(m)} drob {with_suffix(second, 'ci') + rest if ordinal_suffix else second}"


def _code_context(m: re.Match) -> bool:
    """A number after nömrə/kod/şifrə/rəqəm... is a code, unless a house / flat number or a year ('2027 ilədək')."""
    window = m.string[max(0, m.start() - 60):m.start()]
    context = CODE_CONTEXT_RE.search(window)
    if not context or NUMBER_PLACE_RE.search(window[:context.start()]):
        return False
    return not (1900 <= int(m.group(1)) <= 2100 and YEAR_AFTER_RE.match(m.string, m.end()))


def _round_quantity(s: str, rest: str) -> bool:
    """An ungrouped 7+ digit number that is a quantity: 5+ trailing zeros ('2000000'), or 3+ before a counted noun."""
    zeros = len(s) - len(s.rstrip("0"))
    return not s.startswith("0") and (zeros >= 5 or (zeros >= 3 and bool(QUANTITY_NOUNS_RE.match(rest))))


def _dot_times(text: str) -> str:
    """Clock times written with a dot ('09.00-18.00', 'saat 14.30', '10.00-da') -> colon form; same rules as
    az_tts_text._dot_times (decimals and prices stay decimals)."""
    hour, minute = r"([01]?\d|2[0-4])", r"([0-5]\d)"
    units = "|".join(sorted((re.escape(u) for u in UNIT_WORDS), key=len, reverse=True))
    no_amount = rf"(?![.,]?\d)(?!\s*(?:(?:AZN|manat|₼|\$|USD|€|EUR|RUB|GBP|{units})(?![\w])|%))"
    round_minutes = {"00", "15", "30", "45"}

    def dot_range(m: re.Match) -> str:
        timed = TIME_WORDS_RE.search(m.string[max(0, m.start() - 40):m.start()])
        if timed or {m.group(2), m.group(4)} <= round_minutes:
            return f"{m.group(1)}:{m.group(2)}-{m.group(3)}:{m.group(4)}"
        return m.group(0)

    text = re.sub(rf"(?<![\d.,]){hour}\.{minute}\s*-\s*{hour}\.{minute}{no_amount}", dot_range, text, flags=re.IGNORECASE)
    text = re.sub(rf"(?<![\d.,])(saat\s+){hour}\.{minute}{no_amount}", r"\1\2:\3", text, flags=re.IGNORECASE)
    return re.sub(rf"(?<![\d.,]){hour}\.(00|15|30|45)(?=-(?:da|də|dan|dən|dək|a|ə|ya|yə)\b)", r"\1:\2", text)


def _code_num_sub(m: re.Match) -> str:
    """A bare 4-6 digit number after nömrə/kod/şifrə/rəqəm... is a code: pairs ('son dörd rəqəmi 4521')."""
    if not _code_context(m):
        return m.group(0)
    s = m.group(1)
    words = _pairs(s, f" {BREAK_PHONE} ") if len(s) in (4, 6) else digits(s)
    return _tail(words, m.group(2))


def _tail(words: str, suffix: str | None) -> str:
    return with_suffix(words, suffix) if suffix else words


def _decimal(whole: str, frac: str) -> str:
    denominator = {1: "onda", 2: "yüzdə", 3: "mində"}.get(len(frac), "on mində")
    return f"{cardinal(int(whole))} tam {denominator} {cardinal(int(frac))}"


def _decimal_sub(m: re.Match) -> str:
    return _decimal(m.group(1), m.group(2))


def _money_prefix_sub(m: re.Match) -> str:
    whole, frac = _amount(m.group(2)), m.group(3)
    qepik = int(frac) * (10 if len(frac) == 1 else 1) if frac else 0
    if whole == 0 and qepik:
        return f"{cardinal(qepik)} qəpik"
    return f"{cardinal(whole)} manat" + (f" {cardinal(qepik)} qəpik" if qepik else "")


def _date_num_sub(m: re.Match) -> str:
    day, month, year = int(m.group(1)), int(m.group(2)), int(m.group(3))
    if not 1 <= month <= 12 or not 1 <= day <= 31:
        return m.group(0)
    return f"{cardinal(day)} {MONTHS[month - 1]} {_tail(cardinal(year), m.group(4))}"


def _date_word_sub(m: re.Match) -> str:
    return f"{cardinal(int(m.group(1)))} {m.group(2)} {cardinal(int(m.group(3)))}"


def _time_sub(m: re.Match) -> str:
    hour, minute, suffix = int(m.group(1)), int(m.group(2)), m.group(3)
    if hour > 24 or minute > 59:
        return m.group(0)
    before = m.string[:m.start()].split()
    prev = re.sub(r"[^\w:]", "", before[-1].lower()) if before else ""
    # 'saat' is said once: not after 'saat'/'saatlarımız', and not for the second time of a range ('10:00-dan 22:00-dək')
    say_saat = minute == 0 and not prev.startswith("saat") and not re.search(r"\d:\d\d", prev)
    hour_w = cardinal(hour)
    if minute == 0:
        body = with_suffix(hour_w, suffix) if suffix else hour_w
        return f"saat {body}" if say_saat else body
    mins = ("sıfır " if minute < 10 else "") + cardinal(minute)  # '12:05' -> 'on iki sıfır beş'
    return f"{hour_w} {with_suffix(mins, suffix) if suffix else mins}"


def _amount(s: str) -> int:
    return int(re.sub(r"\D", "", s))


def _money_dec_sub(m: re.Match) -> str:
    whole, frac = _amount(m.group(1)), m.group(2)
    qepik = int(frac) * (10 if len(frac) == 1 else 1)
    if whole == 0:  # '0,50 AZN' -> 'əlli qəpik'
        return _tail(f"{cardinal(qepik)} qəpik", m.group(4))
    return _tail(f"{cardinal(whole)} manat {cardinal(qepik)} qəpik", m.group(4))


def _other_money_sub(m: re.Match) -> str:
    amount, unit = (m.group(1), m.group(2)) if m.group(1) else (m.group(5), m.group(4))
    return _tail(f"{cardinal(int(amount))} {'dollar' if unit in ('$', 'USD') else 'avro'}", m.group(3))


def _unit_sub(m: re.Match) -> str:
    whole, _, frac = m.group(1).replace(",", ".").partition(".")
    words = _decimal(whole, frac) if frac else cardinal(int(whole))
    return _tail(f"{words} {UNIT_WORDS[m.group(2).lower()]}", m.group(3))


def _ordinal_case_sub(m: re.Match) -> str:
    return with_suffix(cardinal(int(m.group(1))), "ci") + m.group(2)


def _money_sub(m: re.Match) -> str:
    whole = m.group(1) or m.group(4)
    return _tail(f"{cardinal(_amount(whole))} manat", m.group(3))


def _percent_sub(m: re.Match) -> str:
    value = re.sub(_SEP, "", m.group(1) or m.group(2))
    whole, _, frac = value.replace(",", ".").partition(".")
    words = _decimal(whole, frac) if frac else cardinal(int(whole))
    return _tail(f"{words} faiz", m.group(3))


def _readback_sub(m: re.Match) -> str:
    return f" {BREAK_DIGIT} ".join(N2W[int(ch)] for ch in m.group(0) if ch.isdigit())


def _word_readback_sub(m: re.Match) -> str:
    return f" {BREAK_DIGIT} ".join(w.lower() for w in m.group(0).split("-"))


def _code_sub(m: re.Match) -> str:
    letters = " ".join(LETTER_NAMES.get(ch, ch.lower()) for ch in m.group(1))
    spoken = [N2W[int(ch)] for ch in m.group(2)]
    if m.group(3):
        spoken[-1] = with_suffix(spoken[-1], m.group(3))
    return letters + f" {BREAK_DIGIT} " + f" {BREAK_DIGIT} ".join(spoken)


def _suffix_sub(m: re.Match) -> str:
    number, suffix = cardinal(int(m.group(1))), m.group(2).lower()
    if suffix in ("da", "də", "dan", "dən"):
        before = m.string[:m.start()].split()
        if before and is_genitive(before[-1]):  # 'ayın 15-də' -> 'ayın on beşində', 'mayın 12-dən' -> 'on ikisindən'
            return possessive_locative(number, ablative=suffix.endswith("n"))
    return with_suffix(number, suffix)


def _grouped_sub(m: re.Match) -> str:
    """Thousands separators mark a quantity: '1 500 000-dək' -> 'bir milyon beş yüz minədək'."""
    return _tail(cardinal(int(re.sub(r"\D", "", m.group(1)))), m.group(2))


def _longdigits_sub(m: re.Match) -> str:
    """Account / order numbers digit by digit; longer than 8 digits with a pause after every four. A round number
    outside a code context is a quantity ('2000000 adam' -> 'iki milyon adam')."""
    s = m.group(1)
    if len(s) <= 12 and not _code_context(m) and _round_quantity(s, m.string[m.end():]):
        return cardinal(int(s))
    if len(s) <= 8:
        return digits(s)
    return f" {BREAK_PHONE} ".join(digits(s[i:i + 4]) for i in range(0, len(s), 4))


def _plain_sub(m: re.Match) -> str:
    n = int(m.group(1))
    return cardinal(n) if n < 1_000_000_000 else digits(m.group(1))


def escape_xml(text: str) -> str:
    return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def speakable(text: str) -> str:
    """XML-escape, then expand digits into Azerbaijani words with SSML breaks where a human pauses."""
    out = escape_xml(text)
    if os.environ.get("AZCALL_LIVE_TTS_NORM", "1") == "0":
        return out
    out = WORD_READBACK_RE.sub(_word_readback_sub, out)
    if not re.search(r"\d", out):
        return out
    out = FLAT_RE.sub("mənzil ", out)
    for pattern, word in DIGIT_ABBR:
        out = pattern.sub(lambda m, w=word: w.rstrip() if m.string[m.end():m.end() + 1] in ":," else w, out)
    out = MINUS_RE.sub(lambda m: "-" if re.search(r"\d\s+$", m.string[:m.start()]) else "mənfi ", out)
    out = SPACED_RANGE_RE.sub("-", out)
    out = IBAN_RE.sub(_iban_sub, out)
    out = CARD_RE.sub(_card_sub, out)
    out = MASKED_RE.sub(_masked_sub, out)
    out = PHONE_RE.sub(_phone_sub, out)
    out = TENDIGIT_RE.sub(_tendigit_sub, out)
    out = LOCAL7_RE.sub(_local7_sub, out)
    out = STAR_RE.sub(_star_sub, out)
    out = HASH_RE.sub("nömrə ", out)  # after USSD: '*100# 1' keeps its 'diyez'
    out = DATE_NUM_RE.sub(_date_num_sub, out)
    out = DATE_ISO_RE.sub(_date_iso_sub, out)
    out = DATE_WORD_RE.sub(_date_word_sub, out)
    out = _dot_times(out)
    out = TIME_RANGE_RE.sub(_time_range_sub, out)
    out = TIME_RE.sub(_time_sub, out)
    out = MONEY_DEC_RE.sub(_money_dec_sub, out)
    out = MONEY_RE.sub(_money_sub, out)
    out = MONEY_PREFIX_RE.sub(_money_prefix_sub, out)
    out = OTHER_MONEY_RE.sub(_other_money_sub, out)
    out = PERCENT_RE.sub(_percent_sub, out)
    out = READBACK_RE.sub(_readback_sub, out)
    out = CODE_RE.sub(_code_sub, out)
    out = SLASH_NUM_RE.sub(_slash_num_sub, out)
    out = CODE_NUM_RE.sub(_code_num_sub, out)
    out = GROUPED_RE.sub(_grouped_sub, out)
    out = DOT_GROUPED_RE.sub(_grouped_sub, out)
    out = DECIMAL_TAIL_RE.sub(lambda m: _tail(_decimal(m.group(1), m.group(2)), m.group(3)), out)
    out = ORDINAL_CASE_RE.sub(_ordinal_case_sub, out)
    out = SUFFIX_RE.sub(_suffix_sub, out)
    out = UNIT_RE.sub(_unit_sub, out)
    out = DECIMAL_RE.sub(_decimal_sub, out)
    out = LONGDIGITS_RE.sub(_longdigits_sub, out)
    out = PLAIN_RE.sub(_plain_sub, out)
    return re.sub(r"[ \t]{2,}", " ", out).strip()


# ---------------------------------------------------------------- spoken register
REGISTER: dict[str, str] = {
    "lakin": "amma",
    "həmçinin": "həm də",
    "mövcuddur": "var",
    "mövcud deyil": "yoxdur",
    "xahiş edirik": "xahiş edirəm",
    "AZN": "manat",
    "№": "nömrə",
    "və s.": "və sair",
    "hissəli öd.": "hissəli ödəniş",
    "çatd.": "çatdırılma",
    "Hörmətli müştəri,": "",
    "Sizə necə kömək edə bilərəm?": "Necə kömək edə bilərəm?",
    "Əlbəttə ki, əlbəttə": "Əlbəttə",
    # a telephone call, not a chat: the persona forbids the written-channel idiom, this is the safety net. Only the
    # idiom itself ("bizə yaza bilərsiniz", "mesaj yazın"): "ərizə yaza bilərsiniz" is the real in-store procedure and
    # "yazın" alone is also a noun ("zəmanət yazın sonuna qədər").
    "bizə yaza bilərsiniz": "bizə zəng edə bilərsiniz",
    "bizə yenə yaza bilərsiniz": "bizə yenə zəng edə bilərsiniz",
    "yenə bizə yaza bilərsiniz": "yenə bizə zəng edə bilərsiniz",
    "bizə yazın": "bizə zəng edin",
    "mesaj yaza bilərsiniz": "zəng edə bilərsiniz",
    "mesaj yazın": "zəng edin",
    "mesaj göndərə bilərsiniz": "zəng edə bilərsiniz",
}
_REGISTER_RE = re.compile(
    "|".join(rf"(?<![\w]){re.escape(k)}(?![\w])" for k in sorted(REGISTER, key=len, reverse=True)),
    re.IGNORECASE)
_REGISTER_LOWER = {k.lower(): v for k, v in REGISTER.items()}


def _register_sub(m: re.Match) -> str:
    source = m.group(0)
    target = _REGISTER_LOWER.get(source.lower(), source)
    if target and source[:1].isupper() and target[:1].islower():
        target = target[0].upper() + target[1:]
    rest = m.string[m.end():]
    if source.endswith(".") and target and not target.endswith(".") and (not rest.strip() or re.match(r"\s+[A-ZƏİÖÜÇŞĞ]", rest)):
        target += "."  # the abbreviation's dot also ended the sentence
    return target


def speech_register(text: str) -> str:
    """Whole-word, case-preserving rewrite of a few formal words into the spoken register."""
    if os.environ.get("AZCALL_LIVE_REGISTER", "1") == "0":
        return text
    out = _REGISTER_RE.sub(_register_sub, text)
    return re.sub(r"[ \t]{2,}", " ", out).strip()
