# Avaz v1: LinkedIn paylaşımları

## Post 1: Avaz v1-in təqdimatı

Avaz-a böyük bir planla başlamadım. Sadəcə çoxdan beynimdə bir sual var idi: Azərbaycan dilində danışan süni intellekt səsi nə vaxtsa doğma eşidilə bilərmi?

Bunu yoxlamaq üçün özüm başladım. İndi ilk ictimai versiyanı, **Avaz v1**-i sizinlə bölüşürəm.

Avaz mətni səsləndirə, nitqi mətnə çevirə, zəng yazısını təhlil edə və canlı danışıq agenti kimi işləyə bilir. Amma mənim üçün ən vacib hissə səsin təbii gəlməsidir. Məsələn, model sual cümləsini bəzən sual kimi səsləndirmir. Belə yerdə “hazırdır” deyib keçmək olmur. Yenidən qulaq asıb düzəltməyə davam edirəm.

Bu, son versiya deyil, Avaz-ın ilk ictimai versiyasıdır. Sınasanız, bir cümlə yazıb səsləndirin, sonra da necə gəldiyini mənə deyin. Kənardan dinləyənlərin fikri mənə çox kömək edər.

https://avaz-ai.vercel.app/

#Avaz #AzərbaycanTexnologiyası #AI

### Vizual

`assets/post-01-avaz-launch.png` adlı Avaz v1 təqdimat vizualı.

## Post 2: Avaz v1-in səs sistemi necə qurulub?

Səs modelinin keyfiyyətini təkcə modelin çəkiləri müəyyən etmir. Bunu Avaz üzərində işləyərkən bir neçə dəfə praktiki olaraq gördüm. Bəzən zəif nəticənin səbəbi data idi, bəzən Azərbaycan dilinə hazırlıq qatı, bəzən isə inference zamanı işləyən kod. Ona görə Avaz v1-ə bir modeldən çox, ölçülə bilən nitq sistemi kimi yanaşıram.

**Mətn hazırlığı → T3 autoreqressiv nitq tokenləri → S3Gen akustik dekoderi → 24 kHz audio**

T3 və S3Gen-i ilk dəfə görənlər üçün: T3 yazılmış mətndən nitqin kodlaşdırılmış ardıcıllığını yaradır. S3Gen həmin ardıcıllığı audio dalğasına çevirir. Bunu plan və ifa kimi düşünmək olar. T3 nitqin hansı tokenlərdən ibarət olacağını ardıcıl proqnozlaşdırır, S3Gen isə həmin tokenlərdən eşidilən səsi sintez edir. Buna görə T3-dəki dil və prosodiya problemi vokoderi dəyişməklə avtomatik həll olunmur.

Avaz-ın bazası Chatterbox Multilingual modelidir. Modeldə Azərbaycan dili üçün hazır dil kodu olmadığına görə, türk dili kodundan başlayaraq `[az]` tokenini əlavə etdim. Fine-tuning-i T3-də apardım, S3Gen-i və danışan kodlayıcısını dondurdum. Bu, həm Azərbaycan dilinə uyğunlaşmağa, həm də mövcud audio-generasiya hissəsini və səs referansı ilə işləmə qabiliyyətini qorumağa imkan verdi.

**Ən çətin hissələrdən biri modeldən əvvəl başlayır.** Rəqəm, tarix, valyuta, telefon, qısaltma və alınma sözlər danışıq formasına çevrilməlidir. “3 manat 40 qəpik” nümunəsindəki səhv əvvəlcə model xətası kimi göründü. Araşdıranda normallaşdırma qatının məbləği səhv formaya çevirdiyini tapdım. Düzəlişdən sonra bu sinif nümunələr üçün ayrıca testlər əlavə etdim. Beləliklə modelin real səhvini frontend səhvindən ayırmaq mümkün oldu.

Data tərəfdə ilk run təxminən 75 saatlıq danışıqla başladı. Kliplər transkript razılaşması, audio keyfiyyəti və danışan ardıcıllığı üzrə süzüldü. Sonrakı mərhələdə korpus təxminən 155 saata və 78 minə yaxın klipə çatdı. İlk run-da train loss azalırdı, amma modelin görmədiyi validation nümunələrində nəticə pisləşirdi. Bu, overfitting idi. Ən aşağı loss-u verən son checkpoint-i götürmək əvəzinə, daha erkən checkpoint seçdim. Daha çox data kömək etdi, amma sual intonasiyası və danışıq tempi ayrıca problem olaraq qaldı.

Referans səsini dəyişmək də gözlədiyim universal həll olmadı. Bir referans sabitliyi artırdı, digəri bəzi cümlələri kəsdi və ya prosodiyanı yastıladı. Nəticədə T3 conditioning və S3Gen üçün referansları ayrı seçdim. Bu, hər iki mərhələnin fərqli ehtiyacına uyğun seçim idi.

Preference tuning üçün DPO sınadım. İlk 300 addımlıq run WER-i bəzi testlərdə yaxşılaşdırdı, amma orta heca sürətini 7.31-dən 5.85-ə, pause ratio-nu 0.16-dan 0.04-ə saldı. F0 diapazonu da 16.2 semitondan 6.2-yə düşdü. Yəni transkript oxunaqlılığı bəzi setlərdə artarkən pauzalar və intonasiya pisləşdi, səs uzadılmış və regional gəldi. Bu checkpoint-i rədd etdim. Növbəti preference run-ları üçün tempi uyğunlaşdırılmış audio cütləri tələb etdim. Bu təcrübə mənə bir metrikə optimizasiya etməyin məhsul keyfiyyəti demək olmadığını göstərdi.

İkinci sinif problem inference qatında çıxdı. Bəzi cümlələr generasiya zamanı yarımçıq dayanırdı. Kök səbəb Chatterbox-un alignment stream analizatorunda təkrar token qaydasının qısa pauzanı bitiş kimi yozması idi. Qaydanı yumşaldandan sonra 40 sınaq audiosunda erkən dayanma 26-dan 0-a düşdü. Model çəkilərinə toxunmadan, decoding qaydasını düzəltməklə belə nəticə əldə olundu.

Qiymətləndirmədə TTS və ASR-i ayrı saxlayıram. TTS mətndən səs yaradır. ASR audionu mətnə çevirir. OpenRouter-də 24 eyni audio üzərində 10 əlavə ASR endpoint-i yoxladım. Ən yaxşı tək endpoint 86.53 faiz söz dəqiqliyinə çatdı, amma mövcud birləşdirilmiş ASR yolunu yalnız 24 klipdən birində üstələdi və 15 klipdə gerilədi. Ona görə production seçiminə daxil etmədim. Bu, Avaz-ın TTS mühərriki üçün deyil, nitqi tanıma komponenti üçün aparılan sınaq idi.

TTS çıxışını da ASR-proxy WER ilə ölçürəm: yaradılan səsi tanıdıb, nəticəni giriş mətni ilə müqayisə edirəm. Avaz v1-in kiçik daxili testlərində test, dialoq və uzun mətn dəstləri üzrə WER `0.030 / 0.032 / 0.054` olub. Aşağı WER daha az söz xətası deməkdir, amma bu ölçü təbii səslənməni və sual intonasiyasını qiymətləndirmir. Ona görə WER-i pauza, erkən dayanma, F0 və sürət analizi, üstəlik kor dinləmə ilə birlikdə nəzərdən keçirirəm.

Hazırda konkret boşluq sual prosodiyasıdır. Bəli və xeyr sualının son konturu ilə “kim, nə, hara” tipli sualların intonasiyası eyni deyil. Hamısına eyni yüksələn sonluq tətbiq etmək düzgün olmaz. Avaz v1 bu işin ilk ictimai versiyasıdır. Növbəti mərhələdə sualları növlərə ayırıb, yeni checkpoint-i yalnız kor A/B dinləməsi və əvvəlcədən müəyyən olunmuş ölçülərlə mövcud versiyadan üstün gələndə qəbul edəcəyəm.

https://avaz-ai.vercel.app/

#AIEngineering #TTS #ASR #AzərbaycanTexnologiyası

### Texniki karusel və animasiya

- 6 slaydlıq karusel: `assets/post-02-technical-carousel.pdf` və `assets/slide-01.png` ... `assets/slide-06.png`.
- Pipeline animasiyası: `assets/post-02-pipeline.gif`.
- Redaktə olunan generator mənbəyi: `generate_assets.py`.
