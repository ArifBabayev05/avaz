# Avaz — daha təbii TTS üçün dəqiq icra roadmap-i

Tarix: 2026-10-19  
Məhsul control-u: `avaz-5-s1250` (`exaggeration=0.5`, `cfg=0.5`, native pace)  
Səs: `arif-hybrid`; S3Gen reference və vokoder bu mərhələdə dondurulur.

## 1. Məqsəd və qəbul qapıları

Əsas hədəf yalnız WER-i azaltmaq deyil. Səs üç ayrı oxda yaxşılaşmalıdır: mətnin düzgün oxunması, insan kimi prozodiya və ardıcıl səs kimliyi.

Yeni model yalnız aşağıdakı beş qapının hamısını keçəndə məhsula keçir:

1. 240 görünməmiş sualda sual intonasiyası insan qiymətləndirməsində ən azı 85% düzgün, sual/xəbər ayırdetməsi ən azı 90% olur.
2. 120 ümumi dialoq cümləsində kor A/B-də control-u ən azı 60/40 keçir; hər müqayisədə minimum 30 etibarlı səs verilir.
3. `test`, `dialogue` və `long` WER-lərinin heç biri control-dan 1.5 faiz bəndindən çox pisləşmir.
4. Heca sürəti 7.0–7.9/s, pauza nisbəti 0.17–0.24, octave-corrected F0 diapazonu control-un ən azı 90%-i olaraq qalır.
5. 100 uzun və çətin cümlədə erkən dayanma, söz təkrarı, səs kimliyinin dəyişməsi və artefaktların cəmi 2%-dən aşağı olur.

`avaz-5-s1250` hash-i, inference parametrləri və bütün benchmark səsləri immutable control kimi saxlanılır. Son checkpoint avtomatik qalib sayılmır.

## 2. Hazırkı resurs inventarı

2026-10-19 tarixində hesab panellərində görünən vəziyyət:

| Resurs | Hazırkı vəziyyət | Avaz üçün rolu |
|---|---:|---|
| Kaggle GPU | 30 saat/həftə limitindən 5:51 işlənib, **24:09 qalıb** | T3 SFT/DPO, batch sintez, reproduktiv run-lar |
| Kaggle TPU | **20:00 qalıb** | Yalnız JAX/TPU uyğun challenger; mövcud PyTorch pipeline üçün məcburi deyil |
| Kaggle private storage | 214.75 GB dataset + 214.75 GB model limiti | Version-lanmış shard, checkpoint və run artefaktları |
| Kaggle AI Models | $10/gün, $100/ay görünür; istifadə $0 | Mətn annotasiyası və adjudication köməyi; audio təlim GPU-su deyil |
| Google AI Pro | 5 TB-dan təxminən **4.2 TB boş** | Əsas uzunmüddətli dataset/checkpoint arxivi |
| Colab | AI Pro hesabında Colab Pro aktivdir; rəsmi paket **200 compute unit/ay** verir | A100 olduqda 1.7B challenger və ağır pilotlar |
| Colab cari balansı | UI əlaqə qurulmadan dəqiq rəqəmi göstərmir; son məlum balans 2026-10-15-də 0 idi | Yeni aylıq vahidlər görünənədək “0” kimi planlanır; kredit borcuna güvənilmir |
| Google Cloud | Developer Program Premium ilə $10/ay kredit | Vertex-də yalnız smoke test/batch inference; tam təlim büdcəsi deyil |
| Yerli PC | RTX 4070 SUPER, 12 GB VRAM; uzun yükdə keçmiş hard-reset riski var | Live inference, QA, F0/WER analizi, qısa və nəzarətli sintez |

Colab-da şəxsi AI Pro hesabı istifadə edilir; `code.edu.az` hesabında 0 compute unit var. GPU/TPU tipi və mövcudluğu Google tərəfindən dinamik verilir. Vertex AI ayrıca Cloud project, billing və GPU quota tələb edir; AI Pro 5 TB planı birbaşa pulsuz Vertex GPU təmin etmir.

## 3. Dataset planı

### 3.1 Dondurulmuş test seti

`question_eval_v1.jsonl` — cəmi 240 mətn:

- 60 bəli/xeyr sualı (`Q_YN`);
- 70 sual sözlü sual (`Q_WH`);
- 30 alternativ, təsdiq, echo və təəccüb sualı (`Q_ALT/Q_TAG/Q_ECHO`);
- 80 minimal cüt: eyni leksik məzmunun xəbər və sual variantı.

Mövzular bərabər paylanır: bank, klinika, çatdırılma, telekom, ünvan, tarix/saat və gündəlik dialoq. Test mətnlərinin heç biri SFT və DPO-ya düşmür. Split mətn hash-i ilə yoxlanır.

Əlavə olaraq 120 ümumi dialoq, 50 uzun cümlə və 50 Bakı danışıq/leksikon cümləsi regression seti olur.

### 3.2 İnsan “gold” prosodiyası

- 3–5 Bakı danışanı eyni 80–120 sualı sakit otaqda oxuyur.
- Hər sinif üçün ən az 20 nümunə, hər danışan üçün eyni mikrofon məsafəsi.
- Bunlar təlimə daxil edilmir; yalnız F0 konturu, duration və pauza norması üçündür.
- Speaker medianına görə pitch normallaşdırılır; kişi/qadın absolut Hz müqayisə edilmir.

### 3.3 Hədəf səs datası

- `arif-hybrid` səsindən 60–90 dəqiqə xüsusi yazı;
- 300–500 xəbər/sual minimal cütü;
- sual sözü başlanğıc, orta və son mövqedə;
- qısa cavab gözləyən call-center sualları və 2–3 cümləlik kontekstli replika;
- hər cümlə 2 variant: neytral və bir qədər canlı, amma teatrallaşdırılmamış.

### 3.4 Mədənlənmiş danışıq datası

Söhbətgah və mövcud lisenziyalı korpusdan 8–15 saat real sual namizədi çıxarılır. Avtomatik `?` filtri yalnız namizəd yaradır; hər klip insan tərəfindən `question_type`, transcript, tək danışan, clipping/noise və həqiqi sual olub-olmamasına görə yoxlanır.

İlk SFT üçün data qarışığı iki variantda yoxlanır:

- Mix-1: 75% ümumi conversational replay + 15% mədənlənmiş sual + 10% hədəf səs sualı;
- Mix-2: 60% ümumi conversational replay + 25% mədənlənmiş sual + 15% hədəf səs sualı.

Replay datası modelin ümumi təbiiliyini və səs kimliyini qoruyur. Question subset ayrıca shard və manifest olaraq qalır.

## 4. Ölçmə pipeline-ı

Hər generasiya üçün JSONL qeyd olunur: model/hash, seed, mətn, sual tipi, audio yolu, latency, WER, duration, syllables/s, pause ratio və F0 metrikləri.

Sual metrikləri:

- `Q_YN`: son 400–600 ms F0 maili; son frazanın median F0-sı / cümlə medianı; sərt final enişinə cəza.
- `Q_WH`: sual sözünün zaman intervalında lokal F0 piki; cümlə sonunda təbii eniş; bütün cümlənin süni qalxmasına cəza.
- `Q_ALT/Q_TAG/Q_ECHO`: ayrıca kontur şablonu; generic “sonu qaldır” qaydası yoxdur.
- Minimal cüt: eyni sözlər üçün xəbər və sual audio-sunu kor dinləyici yalnız səsdən ayırd edir.

WER və erkən dayanma sərt filtrdir. Prosodiya balı anlaşılmayan və ya yarımçıq audionu heç vaxt seçə bilməz.

Kompozit offline seçim balı ilk pilotda belə başlanır:

`score = 0.40*prosody + 0.20*naturalness_proxy + 0.15*speaker_similarity + 0.10*pace + 0.10*pause + 0.05*energy`

`WER > control + 0.015`, erkən dayanma və ya duration ratio 0.75–1.35 xaricindədirsə namizəd ləğv edilir. Çəkilər 60 insan A/B-si ilə kalibrasiya olunur, test setinə görə optimallaşdırılmır.

## 5. Dəqiq run matrisi

### Mərhələ A — təlimsiz reranker, 1–2 gün

1. Frontend `DECL/Q_YN/Q_WH/Q_ALT/Q_TAG/Q_ECHO` sinifini qaytarır.
2. 240 sualın hər biri üçün control-dan 6 seed yaradılır.
3. Avtomatik guardrail + prosodiya scorer ən yaxşı namizədi seçir.
4. Control `best_of=1` ilə reranker qalibi arasında 60 kor A/B edilir.

Qəbul: sual düzgünlüyündə ən az +10 faiz bəndi və median gecikmədə məhsul online yoluna təsir yoxdur. Live agent `best_of=1` qalır; yalnız tez-tez işlənən suallar `best_of=5/6` ilə əvvəlcədən keşlənir.

### Mərhələ B — T3 question-SFT, 3 qısa run

Hamısı `avaz-5-s1250`-dən başlayır; T3 trainable, S3Gen/vokoder və speaker encoder frozen:

| Run | Data | LR | Addım | Effektiv batch | Yoxlama |
|---|---|---:|---:|---:|---|
| SFT-A | Mix-1, xüsusi token yoxdur | `1e-6` | 1,500 | 32 | hər 150 addım |
| SFT-B | Mix-1, typed token | `1e-6` | 1,500 | 32 | hər 150 addım |
| SFT-C | Mix-2, typed token + minimal-pair 2x sampler | `7.5e-7` | 2,000 | 32 | hər 200 addım |

Gradient accumulation VRAM-a görə dəyişə bilər, amma effektiv batch 32 sabit qalır. Hər checkpoint 60 sual + 30 regression cümləsində sintez edilir. Loss ən aşağı olduğu üçün deyil, qəbul qapılarına görə seçim edilir. Regression WER qapısını pozan run dərhal dayandırılır.

### Mərhələ C — qısa question-DPO

Yalnız ən yaxşı SFT üzərində:

- 200 train sual × 6 seed = 1,200 namizəd;
- avtomatik filtrdən sonra minimum 300 güclü chosen/rejected cüt;
- ən az 100 cüt insan tərəfindən təsdiqlənir;
- cütlər duration baxımından ±8% pace-matched olur;
- `beta=0.1`, `lr=1e-7`, checkpoint 50/100/150 addımda;
- 150-dən sonrakı addımlar ayrıca yeni dəlil olmadan işə salınmır.

Keçmiş 300 addımlıq DPO pauzanı və F0-u yastıladığı üçün stop-loss: pause ratio 0.15-dən aşağı, octave-corrected F0 control-un 90%-indən aşağı və ya heca sürəti 6.8/s-dən aşağı düşən kimi run dayandırılır.

### Mərhələ D — challenger modellər

Prioritet sırası:

1. Chatterbox Multilingual V3: mövcud code/data ilə ən aşağı miqrasiya riski.
2. VoxCPM2: yaxşı tembr və mümkün daha yaxşı intonasiya; Bakı spoken-form leksikonu mütləq tətbiq olunur.
3. Qwen3-TTS 1.7B: yalnız Colab A100 mövcud olduqda və əvvəlki iki yol qəbul qapısını keçmədikdə.

Hər challenger əvvəl 30–45 dəqiqə data və 60 suallıq smoke benchmark ilə başlayır. Smoke nəticəsi control-u ən azı 55/45 keçmirsə tam run edilmir. Qeyri-kommersiya lisenziyalı checkpoint ictimai MVP-yə buraxılmır.

## 6. Hesablama büdcəsi

### Bu həftənin Kaggle GPU 24:09 büdcəsi

- 03:00 — data shard, forced alignment, F0 cache və smoke test;
- 09:00 — SFT-A/B/C (hərəsinə təxminən 3 saatlıq ilk limit);
- 04:00 — bütün checkpoint-lərin batch sintezi və regression ölçməsi;
- 03:00 — qalib üzərində 50/100/150 addım DPO;
- 05:09 — OOM, restart, export və ən yaxşı run-u uzatmaq üçün ehtiyat.

Run 12 saatlıq sessiyaya güvənmir: hər 150–200 addımda checkpoint, optimizer state və manifest private Kaggle Dataset-ə yazılır. Eyni vaxtda Drive-a manifest və seçilmiş checkpoint kopyalanır.

### Colab 200 compute unit/ay büdcəsi

Vahidlər hesaba düşəndən sonra, faktiki A100 sərfinə görə stop-loss ilə:

- maksimum 20% — Qwen/Vox environment və 30–45 dəqiqəlik smoke pilot;
- maksimum 30% — yalnız smoke qalibinə tam pilot;
- maksimum 10% — batch synthesis/eval;
- minimum 40% — ehtiyat və növbəti iterasiya.

Heç bir run aylıq vahidlərin 60%-ni təkbaşına istifadə edə bilməz. T4/P100-da edilə bilən iş A100-a göndərilmir.

### Yerli RTX 4070 SUPER

Live xidmət həmişə prioritetdir. Tam gecəlik training yoxdur. Yalnız inference, F0/WER, dataset QA və qısa checkpoint smoke testləri `scripts/pc/gpu_yield.sh` nəzarəti ilə işləyir; təlim/background işi 20 s iş / 10 s soyuma duty-cycle ilə və termal logla aparılır.

### Drive və Vertex

Drive strukturunda hər run immutable saxlanır:

`AzCall-backup/tts/{datasets,runs,checkpoints,reports}/YYYY-MM-DD/<run-id>/`

Hər qovluqda `manifest.json`, git commit, config, dataset hash-ləri, metriklər və SHA-256 checksum olur. 5 TB yaddaş təlim kompüteri deyil, etibarlı artefakt arxividir.

$10 aylıq Cloud krediti yalnız Vertex endpoint/batch-inference smoke testinə ayrılır. GPU quota təsdiqi və ayrıca büdcə olmadan Vertex training job açılmır.

## 7. Dörd həftəlik icra ardıcıllığı

### Həftə 1 — ölç və sürətli qazanc

- PC model/hash-i dondur;
- 240 sual + regression setlərini yarat;
- baseline hesabatını çıxar;
- typed question classifier və 6-seed reranker qur;
- ilk 60 A/B-ni topla.

Çıxış: hansı sual sinfinin niyə səhv olduğu və training-siz qazancın ölçüsü.

### Həftə 2 — düzgün data

- 3–5 danışandan gold contour;
- hədəf səsdən 60–90 dəqiqə minimal-pair recording;
- 8–15 saat real sual mədənlə, insan QA-dan keçir;
- Mix-1/Mix-2 shard və leakage hesabatı hazırla.

Çıxış: lisenziyalı, təmiz, typed və reproduktiv question dataset v1.

### Həftə 3 — SFT və DPO

- Kaggle-da SFT-A/B/C;
- checkpoint-level eval və kor A/B;
- yalnız qalibə qısa question-DPO;
- bütün regression qapılarını yenidən işə sal.

Çıxış: ən çox bir promotion candidate; qalib yoxdursa control qalır.

### Həftə 4 — challenger və təhlükəsiz buraxılış

- lazım olsa Chatterbox V3 və VoxCPM2 smoke;
- 10% tester traffic-də shadow/canary;
- error, latency, completion, user retry və opt-out izlənir;
- 48 saat problemsiz nəticədən sonra 50%, sonra 100%.

Rollback bir environment variable/checkpoint symlink ilə 5 dəqiqədən az olmalıdır.

## 8. PC qoşulan kimi konkret ilk işlər

1. `scripts/pc/run_pc.sh start` ilə xidmətləri qaldır.
2. `/health` nəticəsindən model adı, checkpoint yolu və hash-i hesabatda dondur.
3. `avaz-5-s1250` ilə 240 sual və regression baseline batch-i yarat.
4. F0/WER/prosodiya hesabatını çıxar və ilk 60 blind A/B-ni aç.
5. Yalnız baseline ölçüləndən sonra Kaggle SFT job-larını başlat.

Bu sıra vacibdir: ölçülməyən problemə daha çox GPU xərcləmək səsi mütləq yaxşılaşdırmır və mövcud 68%-lik məhsul qalibini itirə bilər.

## Mənbələr

- Azərbaycan dili intonasiyası: https://www.cambridge.org/core/journals/journal-of-the-international-phonetic-association/article/azerbaijani/EC9EF0910D4B8B6C24937E5C49F59A82
- Google AI Pro / Colab / Developer Program faydaları: https://support.google.com/googleone/answer/14534406?hl=en-en
- Colab resurs siyasəti: https://research.google.com/colaboratory/faq.html
- Kaggle Notebooks: https://www.kaggle.com/docs/notebooks
- ProsodyFM: https://arxiv.org/abs/2412.11795
- Chatterbox: https://github.com/resemble-ai/chatterbox
- Qwen3-TTS fine-tuning: https://github.com/QwenLM/Qwen3-TTS/blob/main/finetuning/README.md
- VoxCPM fine-tuning: https://voxcpm.readthedocs.io/en/latest/finetuning/finetune.html
