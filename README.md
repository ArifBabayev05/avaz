# Avaz

Azərbaycan dilində danışan səsli süni intellekt: nitqi mətnə çevirən (STT), mətni təbii səslə oxuyan (TTS) və telefon zənglərində müştəri ilə canlı danışan agent.

*Avaz is an open Azerbaijani speech stack: speech recognition, natural text-to-speech and a live voice agent for phone calls.*

**[Sayt](https://arifbabayev05.github.io/avaz/)** · **[Səs nümunələri](https://arifbabayev05.github.io/avaz/#voices)** · **[Modellər (Hugging Face)](https://huggingface.co/ArifBabayev)** · **[Kaggle](https://www.kaggle.com/models/arifbabayev0520025/avaz-tts)**

## Nə var

| Hissə | Qovluq | Qısa |
|---|---|---|
| Canlı səsli agent | `platform/tools/live-agent` | Müştəri danışır, agent ~1.5 s-də səslə cavab verir (STT → LLM → TTS, axın rejimində) |
| TTS server | `platform/tools/tts-server` | Chatterbox əsaslı Azərbaycan səsi, sürətli bf16 + CUDA graph dekodlama (`fast_t3.py`) |
| Studio | `platform/tools/demo`, `platform/worker` | Zəng yazısının transkripsiyası, danışanların ayrılması, səsləndirmə |
| Təlim | `platform/training` | TTS (SFT, DPO), STT (Whisper fine-tune), məlumat hazırlığı |
| PC pipeline | `pc/` | Bir RTX 4070 SUPER üzərində GPU növbəsi, qiymətləndirmə və kor A/B səhifələri |
| HF demo | `hf-space/` | Gradio + ZeroGPU demosu, öz Hugging Face hesabınızda işə salmaq üçün |
| Landinq | `landing/` | https://arifbabayev05.github.io/avaz/ |
| Tədqiqat | `research-notebooks/` | Sual intonasiyası və kodek eksperimentləri |

## Modellər

Model çəkiləri Hugging Face-dədir (lisenziya: **CC BY-NC 4.0**, yalnız qeyri-kommersiya):

- **[Avaz TTS](https://huggingface.co/ArifBabayev/avaz-tts)** (`avaz-5`): Chatterbox Multilingual üzərində Azərbaycan dilinə öyrədilmiş səs modeli və müəllifin öz səs nümunəsi.
- **[Avaz STT](https://huggingface.co/ArifBabayev/avaz-stt)** (`asr-soup-v124`): Azərbaycan dilinə öyrədilmiş Whisper, CTranslate2 formatında. FLEURS az test: WER 14.1% (baza model 20.5%).
- **[Avaz söhbət beyni](https://huggingface.co/ArifBabayev/avaz-brain-gemma4-e4b)** (Gemma 4 E4B + QLoRA): canlı agentin oflayn ehtiyat modeli.

Eyni modellər Kaggle-da da var: [avaz-tts](https://www.kaggle.com/models/arifbabayev0520025/avaz-tts), [avaz-stt](https://www.kaggle.com/models/arifbabayev0520025/avaz-stt), [avaz-brain-gemma4-e4b](https://www.kaggle.com/models/arifbabayev0520025/avaz-brain-gemma4-e4b).

Əsas ölçmələr və qərarlar `platform/training/tts/` sənədlərindədir.

## Məlumat və məsuliyyət

- Modellər açıq mənbələrdən (VOA, FLEURS), Azərbaycan dilli YouTube və podkast danışığından və müəllifin öz səs yazılarından öyrədilib. Üçüncü tərəfin audiosu bu repoda **yoxdur** və yayımlanmır.
- TTS modeli istənilən səsi klonlaya bilər. Başqa bir insanın səsini yalnız onun açıq razılığı ilə istifadə edin. Müəllifin öz səs nümunəsi onun razılığı ilə paylaşılır, onu da aldatma, saxtakarlıq və ya kiminsə adından danışmaq üçün istifadə etmək qadağandır.

## Başlamaq

```bash
# Platforma (Next.js + Python servisləri)
cd platform && pnpm install && pnpm dev

# Landinq
cd landing && npm ci && npm run dev
```

GPU serverləri üçün `platform/scripts/pc/run_pc.sh` və `platform/tools/tts-server/README.md`-ə baxın. Açarlar `.env` faylında saxlanılır (`platform/.env.example`). `pc/` qovluğundakı skriptlər müəllifin Windows + WSL kompüteri üçün yazılıb, yolları öz sisteminizə uyğunlaşdırın.

## Lisenziya

- Kod: [Apache 2.0](LICENSE)
- Model çəkiləri və `landing/public/samples` səs nümunələri: [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/)
- Əsas modellər öz lisenziyaları ilə: Chatterbox (MIT), Whisper (MIT), Gemma 4 (Apache 2.0).
