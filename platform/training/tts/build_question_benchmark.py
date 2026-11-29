"""Write the versioned 240-item held-out question benchmark. Never use it for training.

60 yes/no + 70 wh + 30 alternative/tag/echo + 40 statement/question minimal pairs.
Labels are hand-authored task labels, not acoustic gold. Echo/tag items need context
and are reported separately, not passed to a generic final-rise scorer.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import unicodedata

YN = {
    "bank": ["Kartınızı artıq aktivləşdirmisiniz?", "Ödənişi bu gün edə bilərsiniz?", "Bu hesab sizin adınızadır?",
             "Köçürmə bildirişi sizə çatıb?", "Məbləği mobil tətbiqdə görürsünüz?", "Yeni kart üçün müraciət etmisiniz?",
             "Şəxsiyyət vəsiqəniz yanınızdadır?", "Müqaviləni elektron imza ilə təsdiqləyirsiniz?",
             "Son əməliyyatı özünüz aparmısınız?", "Qəbzi elektron poçtunuza göndərim?"],
    "clinic": ["Sabah səhər qəbulda ola bilərsiniz?", "Həkimin yazdığı dərmanı qəbul etmisiniz?",
               "Bu vaxt sizin üçün uyğundurmu?", "Daha əvvəl klinikamıza gəlmisiniz?", "Analiz cavabları sizdədir?",
               "Son günlər hərarətiniz olub?", "Sığorta kartınız qüvvədədir?", "Qəbul vaxtını təsdiqləyirsiniz?",
               "Xatırlatma mesajı almaq istəyirsiniz?", "Sizi qeydiyyat şöbəsinə yönləndirim?"],
    "delivery": ["Kuryer gələndə ünvanda olacaqsınız?", "Sifarişi özünüz təhvil alacaqsınız?",
                 "Qapının kodunu qeyd etmisiniz?", "Paketin üzərində adınız düzgündür?", "Ünvanı dəyişmək istəyirsiniz?",
                 "Məhsulu artıq təhvil almısınız?", "Çatdırılmanı sabaha keçirək?", "Kuryer sizinlə əlaqə saxlayıb?",
                 "Bu nömrəyə zəng etmək olar?", "Gəlişdən əvvəl sizə xəbər verim?"],
    "telecom": ["Modemin üzərində yaşıl işıq yanır?", "İnternet bağlantısı indi işləyir?",
                "Cihazı yenidən işə salmısınız?", "Digər telefonda da eyni problem var?", "Tarifi dəyişmək istəyirsiniz?",
                "Balans artımı tətbiqdə görünür?", "Mobil interneti söndürüb yandırmısınız?",
                "Ev telefonunuz işləyir?", "Texniki mütəxəssis bu gün gələ bilər?", "Yeni şifrəni yadda saxlamısınız?"],
    "address": ["Binanın əsas girişindəsiniz?", "Ünvanınız sistemdə düzgün yazılıb?", "Lift hazırda işləyir?",
                "Yaxınlıqda dayanacaq varmı?", "Sağdakı qapı sizinkidir?", "Mənzilin nömrəsini düzgün qeyd etmişəm?",
                "Bu küçədən keçmək mümkündür?", "Giriş həyət tərəfdəndir?", "Məkanın yerini xəritədə görürsünüz?",
                "Qarşıdakı dayanacaqda gözləyə bilərsiniz?"],
    "daily": ["Bu axşam danışmağa vaxtınız olacaq?", "Mənim səsimi aydın eşidirsiniz?", "Bir az gözləyə bilərsiniz?",
              "Söhbətimizi buradan davam etdirək?", "Bu məlumat sizə kömək etdi?", "Başqa sualınız varmı?",
              "Sabah yenidən əlaqə saxlayaq?", "Mənə bir dəqiqə vaxt verərsiniz?", "Dediyimi qeyd edə bildiniz?",
              "Zəngi indi bitirə bilərik?"],
}
WH = {
    "bank": ["Kartı hansı filialdan götürmək istəyirsiniz?", "Ödənişi nə vaxt etmisiniz?", "Hesabın sahibi kimdir?",
             "Köçürmənin məbləği nə qədərdir?", "Qəbzi hansı ünvana göndərək?", "Bu əməliyyat sizdə necə görünür?",
             "Təsdiq kodu hansı nömrəyə gəlməlidir?", "Gecikmə barədə kimə müraciət etmisiniz?",
             "Kartın son rəqəmləri hansılardır?", "Ödənişdən sonra nə baş verdi?"],
    "clinic": ["Sizi ən çox nə narahat edir?", "Qəbula nə vaxt gəlmək istəyirsiniz?", "Hansı həkimə yazılmısınız?",
               "Narahatlıq neçə gündür davam edir?", "Analizləri harada vermisiniz?", "Sizi bizə kim yönləndirib?",
               "Qəbul üçün hansı gün sizə uyğundur?", "Bu məlumatı kimdən almısınız?", "Özünüzü indi necə hiss edirsiniz?",
               "Nəticələri hansı üsulla almaq istəyirsiniz?"],
    "delivery": ["Sifarişinizin nömrəsi nədir?", "Paket nə vaxt çatmalıdır?", "Kuryer sizi harada gözləsin?",
                 "Sifarişi kimin adına qeyd edək?", "Çatdırılma üçün hansı saat uyğundur?", "Məhsulda hansı problem var?",
                 "Paket sizə necə təhvil verilib?", "Ünvanı niyə dəyişmək istəyirsiniz?", "Yeni ünvan haradadır?",
                 "Sifarişdən neçə məhsul çatışmır?"],
    "telecom": ["İnternet nə vaxtdan işləmir?", "Modemin üzərində hansı işıq yanır?", "Hansı cihazdan qoşulursunuz?",
                "Bağlantı günün hansı vaxtı kəsilir?", "Sürəti necə yoxlamısınız?", "Texniki xidmətə nə vaxt yazmısınız?",
                "Tarifi niyə dəyişmək istəyirsiniz?", "Yeni nömrəni kimin adına qeyd edək?",
                "Problemi hansı otaqda müşahidə edirsiniz?", "Ekranda nə yazılır?"],
    "address": ["Hazırda hansı küçədəsiniz?", "Binanın girişi haradadır?", "Mənziliniz neçənci mərtəbədədir?",
                "Yaxınlıqda hansı tanınmış yer var?", "Qapının kodu nədir?", "Sizə hansı tərəfdən yaxınlaşaq?",
                "Bu ünvana necə gəlmək olar?", "Xəritədə hansı nöqtəni qeyd etmisiniz?", "Ünvanı kimdən almısınız?",
                "Kuryer harada dayansın?"],
    "time": ["Sabah saat neçədə görüşək?", "Zəngi nə vaxta təyin edək?", "Siz nə vaxt boş olacaqsınız?",
             "Bu iş neçə dəqiqə çəkəcək?", "Görüş hansı tarixə keçirilib?", "İş gününüz saat neçədə bitir?",
             "Əvvəlki danışığımız nə vaxt olub?", "Nəticəni nə vaxta qədər gözləyək?", "Hansı gün yenidən zəng edim?",
             "Gecikmə barədə nə vaxt xəbər tutmusunuz?"],
    "daily": ["Sizə necə kömək edə bilərəm?", "Sizinlə necə əlaqə saxlayaq?", "Məlumatı kimə ötürüm?",
              "Söhbətimizi haradan davam etdirək?", "Bu barədə nə düşünürsünüz?", "Hansı variantı seçirsiniz?",
              "Nəyi yenidən izah edim?", "Sizi niyə düzgün eşitmirəm?", "Bu sualı kim vermişdi?",
              "Mənə nə demək istəyirdiniz?"],
}
OTHER = {
    "Q_ALT": ["Sizə səhər zəng edək, yoxsa axşam?", "Ödənişi kartla edirsiniz, yoxsa nağd?",
              "Sifarişi evə gətirək, yoxsa ofisə?", "Qəbula bu gün gələcəksiniz, yoxsa sabah?",
              "Qəbzi mesajla göndərək, yoxsa elektron poçtla?", "Problem modemdədir, yoxsa telefonda?",
              "Əsas girişdəsiniz, yoxsa həyət tərəfdə?", "Məbləği tam ödəyirsiniz, yoxsa hissə ilə?",
              "Bu nömrəni saxlayaq, yoxsa yenisini qeyd edək?", "Görüşü indi keçirək, yoxsa bir az sonra?"],
    "Q_TAG": ["Sabah gələcəksiniz, elə deyil?", "Sifarişi artıq almısınız, düzdür?",
              "Ünvan dəyişməyib, elə deyil?", "Bu nömrə sizindir, düzdür?", "Qəbul səhərdir, deyilmi?",
              "Məbləğ hesabınıza qayıdıb, elə deyil?", "İnternet indi işləyir, düzdür?",
              "Sizi düzgün başa düşmüşəm, elə deyil?", "Söhbəti davam etdirə bilərik, deyilmi?",
              "Kuryer artıq yoldadır, düzdür?"],
    "Q_ECHO": ["Siz bu gün gəlirsiniz?", "Ödəniş iki dəfə çıxılıb?", "Kuryer ünvana gəlməyib?",
               "Sifariş tamamilə ləğv olunub?", "Qəbul vaxtı dəyişdirilib?", "İnternet yenə kəsilib?",
               "Siz başqa ünvandasınız?", "Hesab sizin adınıza deyil?", "Paket boş gəlib?",
               "Siz artıq müraciət etmisiniz?"],
}
PAIRS = [
    ("bank", "Kartınız artıq hazırdır"), ("bank", "Ödəniş hesabınıza daxil olub"),
    ("bank", "Köçürməni özünüz etmisiniz"), ("bank", "Bu hesab yalnız sizin adınızadır"),
    ("bank", "Qəbz elektron poçtunuza göndərilib"), ("bank", "Müqaviləni təsdiqləmisiniz"),
    ("clinic", "Qəbulunuz sabah səhərdir"), ("clinic", "Analiz cavabları hazırdır"),
    ("clinic", "Sizi həkim yönləndirib"), ("clinic", "Sığortanız qüvvədədir"),
    ("clinic", "Bu dərmanı əvvəl qəbul etmisiniz"), ("clinic", "Qəbul vaxtı sizə uyğundur"),
    ("delivery", "Kuryer artıq yola çıxıb"), ("delivery", "Sifarişi özünüz alacaqsınız"),
    ("delivery", "Ünvan sistemdə düzgün qeyd olunub"), ("delivery", "Paket sizə çatıb"),
    ("delivery", "Çatdırılma sabaha keçirilib"), ("delivery", "Qapının kodunu yazmısınız"),
    ("telecom", "İnternet indi işləyir"), ("telecom", "Modemi yenidən işə salmısınız"),
    ("telecom", "Yeni tarif aktivləşib"), ("telecom", "Problem bütün cihazlarda görünür"),
    ("telecom", "Texniki xidmət sizinlə danışıb"), ("telecom", "Balans tətbiqdə yenilənib"),
    ("address", "Hazırda binanın əsas girişindəsiniz"), ("address", "Mənzil sağ tərəfdədir"),
    ("address", "Lift işləyir"), ("address", "Dayanacaq yaxınlıqdadır"),
    ("address", "Ünvan xəritədə düzgün görünür"), ("address", "Binaya giriş həyət tərəfdəndir"),
    ("time", "Sabah eyni saatda danışırıq"), ("time", "Görüş artıq başlayıb"),
    ("time", "Bu vaxt sizin üçün uyğundur"), ("time", "İşiniz axşam bitir"),
    ("time", "Zəng sabaha təyin edilib"), ("daily", "Səsimi aydın eşidirsiniz"),
    ("daily", "Verdiyim məlumat sizə kömək etdi"), ("daily", "Bir neçə dəqiqə gözləyə bilərsiniz"),
    ("daily", "Mən sizi düzgün başa düşdüm"), ("daily", "Söhbətimizi davam etdiririk"),
]


def build() -> list[dict]:
    rows = []
    def add(text, kind, domain, group, pair_id=None):
        digest = hashlib.sha256(unicodedata.normalize("NFC", text).encode()).hexdigest()
        rows.append({"id": f"qv1-{len(rows):03d}-{digest[:8]}", "text": text, "question_type": kind,
                     "domain": domain, "group": group, "pair_id": pair_id, "text_sha256": digest,
                     "split": "held_out_eval", "label_source": "authored_text",
                     "context": "Əvvəlki cavabı təəccüblə dəqiqləşdirirsiniz." if kind == "Q_ECHO" else None})
    for kind, data in (("Q_YN", YN), ("Q_WH", WH)):
        for domain, texts in data.items():
            for text in texts:
                add(text, kind, domain, "standalone")
    for kind, texts in OTHER.items():
        for i, text in enumerate(texts):
            add(text, kind, ["time", "bank", "delivery", "clinic", "daily", "telecom", "address"][i % 7], "contextual")
    for i, (domain, stem) in enumerate(PAIRS):
        for suffix, kind in ((".", "DECL"), ("?", "Q_YN")):
            add(stem + suffix, kind, domain, "minimal_pair", f"mp-{i:02d}")
    assert len(rows) == 240
    assert len({r["text_sha256"] for r in rows}) == 240
    assert Counter(r["question_type"] for r in rows) == {"Q_YN": 100, "Q_WH": 70, "Q_ALT": 10,
                                                        "Q_TAG": 10, "Q_ECHO": 10, "DECL": 40}
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    payload = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in build())
    if args.out.exists() and args.out.read_text() != payload:
        raise SystemExit("refusing to replace a different benchmark; version the filename")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(payload, encoding="utf-8")
    print(json.dumps({"path": str(args.out), "rows": 240, "sha256": hashlib.sha256(payload.encode()).hexdigest()}))


if __name__ == "__main__":
    main()
