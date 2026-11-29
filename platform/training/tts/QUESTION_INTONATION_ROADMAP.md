# Avaz TTS — təbiilik və sual intonasiyası roadmap-i

Tarix: 2026-10-19  
Başlanğıc model: `avaz-5-s1250`, `exaggeration=0.5`, `cfg=0.5`, native pace, Bakı danışıq leksikonu. Bu fayl sual intonasiyasının texniki alt-planıdır; ümumi icra və resurs büdcəsi `NATURALNESS_ROADMAP_2026-10-19.md` faylındadır.

## Diaqnoz

Hazırkı modelin ümumi səsi və sürəti yaxşıdır, amma qiymətləndirmə əsasən WER, ümumi F0 diapazonu, pauza və sürət üzərində qurulub. Sualın növünü və düzgün melodik konturu ayrıca ölçən test yoxdur. Modelə də “bəli/xeyr sualı”, “sual sözlü sual” və “adi xəbər cümləsi” kimi açıq idarə siqnalı verilmir.

Azərbaycan dilində bütün suallar eyni konturla oxunmur:

- Bəli/xeyr sualı: son fraza daha yüksəkdir və adi xəbər cümləsindəki kimi yekun eniş olmur.
- `kim`, `nə`, `hara`, `nə vaxt`, `niyə`, `necə`, `hansı`, `neçə` sualları: sual sözü melodik vurğu alır, cümlə sonu adətən enir.
- Alternativ, təsdiq və təəccüb sualları ayrıca nümunələrdir; bunları sadəcə son `?` işarəsi ilə eyni sinfə salmaq olmaz.

Əsas nəticə: problem vokoderdə deyil, mətn → semantik/prozodik token mərhələsindədir. S3Gen-i dəyişmədən əvvəl T3 və seçim/reranking qatını düzəltmək lazımdır.

## Uğur meyarları

Mövcud məhsul səsi “control” olaraq dondurulur. Yeni variant yalnız aşağıdakı qapılardan keçəndə məhsula keçir:

1. 120–200 görünməmiş sualda dinləyici qiyməti: düzgün sual intonasiyası ≥ 85%.
2. Modelin sual və xəbər cümləsini yalnız səsdən ayırd etmə testi ≥ 90%.
3. Bəli/xeyr suallarında son fraza yüksəklik göstəricisi control-dan yaxşı; `wh` suallarında sual sözündə pik və sonda eniş.
4. Ümumi test/dialogue/long WER mövcud məhsuldan 1.5 faiz bəndindən çox pisləşmir.
5. Sürət 7.0–7.9 heca/s, pauza nisbəti 0.17–0.24 aralığında qalır; regional/dartılmış danışıq yaranmır.
6. Arifin kor A/B testində yeni variant mövcud məhsulu ən az 60/40 keçir; ən az 30 müqayisə.

## Mərhələ 0 — ölçmə bazası (PC qoşulan kimi, 1 gün)

- `question_eval_v1.jsonl`: 240 cümlə.
  - 60 bəli/xeyr sualı.
  - 70 sual sözlü sual.
  - 30 alternativ/təsdiq/echo sualı.
  - 80 minimal cüt: eyni sözlərdən xəbər və sual variantı.
- Mövzu balansı: bank, klinika, çatdırılma, telekom, ünvan, tarix/saat və gündəlik danışıq.
- `prosody_stats.py` genişləndirilir:
  - son 500 ms F0 maili;
  - son frazanın median F0-sı / cümlə medianı;
  - sual sözünün zaman aralığında F0 pikinin mövqeyi;
  - pauza, heca/s və WER.
- 3–5 Bakı danışanı 40 real sualı oxuyur. Bunlar modelə verilməyən akustik “gold contour” olur.

Çıxış: mövcud modelin hansı sual sinfində səhv etdiyi rəqəmlə görünür; “hər sual sonda qalxsın” kimi yanlış ümumi qayda tətbiq edilmir.

## Mərhələ 1 — təlimsiz sürətli yaxşılaşdırma (1–2 gün)

- Mətn frontendi sual növünü müəyyən edir: `DECL`, `Q_YN`, `Q_WH`, `Q_ALT`, `Q_ECHO`.
- Offline və keşlənən cümlələr üçün 4–6 namizəd yaradılır; hazırkı WER scorer-ə sual-kontur balı əlavə edilir.
- `Q_YN`: son frazanın yüksək qalması, kəskin final enişin olmaması mükafatlandırılır.
- `Q_WH`: sual sözündə lokal pik və sonda təbii eniş mükafatlandırılır.
- WER, sürət və pauza sərt qoruyucu olaraq qalır; prosodiya balı heç vaxt anlaşılmayan variantı seçə bilməz.
- Canlı agentdə gecikməni artırmamaq üçün `best_of=1`; tez-tez deyilən suallar əvvəlcədən `best_of=5` hazırlanıb keşlənir.

Bu mərhələ mövcud checkpoint-i riskə atmadan ilk A/B nəticəsini verir.

## Mərhələ 2 — sual datası (2–4 gün)

- Hədəf kişi səsindən 60–90 dəqiqə xüsusi sual sessiyası yazılır:
  - 250–400 minimal cüt;
  - hər sual növü üçün eyni məzmunun xəbər/sual variantı;
  - qısa və uzun call-center dialoqları;
  - sual sözü əvvəl, orta və sonda olan nümunələr.
- Mövcud Söhbətgah/YouTube korpusundan `?` və leksik işarələrlə 5–10 saat namizəd çıxarılır, amma hər klip insan tərəfindən “həqiqi sualdır / deyil” və sual növü üzrə yoxlanır.
- Səs keyfiyyəti, mətn dəqiqliyi, tək danışan, 3–15 saniyə və lisenziya filtrləri saxlanır.
- Sual datası ayrıca shard olur; ümumi model datasına qarışdırılıb izini itirmir.

## Mərhələ 3 — Chatterbox sual-SFT pilotları (Kaggle, 2–3 gün)

Mövcud məhsuldan üç kiçik pilot:

- A: yalnız balanslı sual datası + 70–80% ümumi replay; yeni token yoxdur.
- B: eyni data, mətnin əvvəlində xüsusi `Q_YN/Q_WH/Q_ALT/Q_ECHO/DECL` tokeni.
- C: B variantı + sual minimal-cütlərini 2–3 dəfə çəkiləndirən sampler.

T3-only davam təlimi, aşağı LR, qısa checkpoint intervalları. S3Gen/vokoder və speaker encoder dondurulur. Son checkpoint deyil, hər checkpoint Mərhələ 0 testinə görə seçilir. Məhsul checkpoint-i dəyişdirilmir.

Kaggle istifadəsi:

- P100 və ya 2×T4: feature hazırlığı, qısa SFT, bütün checkpoint-lərin batch sintezi.
- `Save & Run All`, resumable checkpoint və 12 saatlıq sessiyaya uyğun hissələr.
- Dataset və modellər version-lanmış private Kaggle Dataset kimi saxlanılır; minlərlə kiçik fayl əvəzinə shard/tar istifadə olunur.

## Mərhələ 4 — sual yönümlü preference optimization (1–2 gün)

- Ən yaxşı SFT checkpoint-dən hər sual üçün pace-matched 4–6 namizəd.
- Cüt seçimi: əvvəl WER və erkən dayanma, sonra düzgün sual konturu, sonda insan A/B-si.
- DPO yalnız sual intonasiyası və aydınlıq üçün; sürəti aşağı çəkmək üçün mükafat verilmir.
- 50/100/150 addım checkpoint-lər ayrıca qiymətləndirilir. Keçmişdə 300 addımlıq DPO-nun regional və dartılmış danışıq yaratdığına görə uzun run avtomatik qəbul edilmir.

## Mərhələ 5 — alternativ model pilotları (paralel yoxlama, 3–7 gün)

- Chatterbox Multilingual V3: əvvəlcə mövcud data ilə uyğunluq və sual konturu benchmark-i. Rəsmi V3 daha sabit və danışıqvari nəsil vəd etdiyi üçün ən yaxın miqrasiya namizədidir.
- VoxCPM2: artıq Azərbaycan dili üzrə yaxşı WER və intonasiya göstərib; sual-zəng datası ilə LoRA/full-SFT pilotu, Bakı leksikonu inference-dən əvvəl tətbiq edilir.
- Qwen3-TTS: rəsmi single-speaker fine-tune artıq mövcuddur; 1.7B yalnız güclü GPU olan Colab/A100 və ya ödənişli GPU-da pilot edilir. Azərbaycan dili sıfırdan öyrədildiyi üçün əsas yol deyil, keyfiyyət tavanı yoxlamasıdır.
- F5-TTS checkpoint-lərinin kommersiya lisenziyası CC-BY-NC olduğuna görə ictimai kommersiya MVP-si üçün əsas model edilmir.
- StyleTTS2/FastPitch yalnız Chatterbox/VoxCPM nəticəsi tavana çatanda düşünülür: onlar F0/duration üzərində daha açıq nəzarət verir, amma yeni Azərbaycan frontend və daha ağır təlim borcu yaradır.

## Resurs bölgüsü

- Yerli PC: dataset QA, F0/pauza analizi, dinləmə paneli, xidmət və gecə boyu inference.
- Kaggle: davamlı və reproduktiv preprocessing, T4/P100 SFT/DPO, checkpoint synthesis. Free sessiya maksimum 12 saat olduğu üçün bütün iş resumable olmalıdır.
- Colab Pro/A100: yalnız 1.7B+ model pilotu və böyük full-SFT; daimi server kimi istifadə edilmir, çünki resurs və sessiya limitləri dinamikdir.
- Drive/Kaggle Dataset: immutable data shard-ları, checkpoint manifesti, SHA-256 və run metadata.

## İlk icra paketi

PC qoşulandan sonra ardıcıllıq:

1. Hazırkı məhsul serverini qaldır və checkpoint/hash-i dondur.
2. `question_eval.jsonl` və 40 real “gold” sual konturunu hazırla.
3. Baseline-i bütün sual sinifləri üzrə sintez et və hesabat çıxar.
4. Question-aware reranker prototipini işə sal; ilk kor A/B.
5. Xüsusi sual yazı sessiyası üçün recording səhifəsini aç.
6. A/B qalibi yoxdursa SFT A/B/C pilotlarını Kaggle-a göndər.
7. Qalib SFT-yə qısa, pace-matched question-DPO tətbiq et.
8. Yalnız bütün uğur qapıları keçəndə Studio modelini dəyiş.

## Əsas mənbələr

- Azerbaijani prosody overview: https://www.cambridge.org/core/journals/journal-of-the-international-phonetic-association/article/azerbaijani/EC9EF0910D4B8B6C24937E5C49F59A82
- ProsodyFM (terminal intonation and phrase breaks): https://arxiv.org/abs/2412.11795
- NVIDIA NeMo FastPitch (explicit F0 conditioning): https://docs.nvidia.com/nemo-framework/user-guide/26.02/nemotoolkit/tts/models.html
- Controllable TTS with pitch/range/duration/energy: https://arxiv.org/abs/2009.06775
- Chatterbox official repository: https://github.com/resemble-ai/chatterbox
- Qwen3-TTS official fine-tuning: https://github.com/QwenLM/Qwen3-TTS/blob/main/finetuning/README.md
- VoxCPM official fine-tuning: https://voxcpm.readthedocs.io/en/latest/finetuning/finetune.html
- Kaggle Notebook/GPU specifications: https://www.kaggle.com/docs/notebooks
- Google Colab resource policy: https://research.google.com/colaboratory/faq.html
