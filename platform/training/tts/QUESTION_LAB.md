# Avaz v1 question and naturalness lab

This is an offline experiment path. The deployed checkpoint and the live-agent
latency path do not change when this lab runs.

## What is implemented

- `benchmarks/question_eval_v1.jsonl`: 240 authored held-out texts. 60 yes/no,
  70 wh, 30 alternative/tag/echo, and 40 statement/question minimal pairs (80 rows).
  Text labels are not acoustic gold. Echo cases require context; the current
  text-only TTS interface does not receive that contextual conditioning.
- `question_prosody.py`: Azerbaijani question-type heuristics and terminal pitch
  measurements. pYIN and Praat must agree at both ends of the measured window.
  Abrupt terminal octave jumps and sparse voicing are uncertain, not bad scores.
- `question_lab.py`: resident-server synthesis, checkpoint/reference SHA-256,
  immutable run options, per-seed WAV/WS metadata, resumability, CPU analysis,
  experimental selection and a private blind listening page.
- `mine_question_data.py`: review candidates from existing training manifests,
  preserving source text and excluding lexical overlaps with the held-out texts.
  Punctuation overlays cannot change words. Candidates remain pending review.

The question-contour penalties are hypotheses. The linguistic reference below
describes Tabrizi Azerbaijani; it is not a calibrated Baku call-centre benchmark.
No generic "raise every question ending" rule is applied to production audio.

## Isolated CPU environment

Use a directory outside iCloud-backed Desktop for environments and generated audio.
Do not install these requirements into the serving environment.

```sh
python3 -m venv /Users/arif/AzCallLocal/quality-venv
/Users/arif/AzCallLocal/quality-venv/bin/pip install -r training/tts/requirements-quality.txt
/Users/arif/AzCallLocal/quality-venv/bin/pip install fastapi uvicorn httpx
NUMBA_NUM_THREADS=2 OMP_NUM_THREADS=2 /Users/arif/AzCallLocal/quality-venv/bin/python -m unittest discover -s training/tts -p 'test_question*.py' -v
```

## Resident PC synthesis

The runner uses the existing TTS WebSocket and never loads a second GPU model.
It waits for Studio/live/TTS queues to become idle before each request. New user
activity can still arrive while a chunk is in flight, so this is cooperative
yielding rather than GPU preemption. One benchmark request is submitted at a time.

```sh
python training/tts/build_question_benchmark.py --out training/tts/benchmarks/question_eval_v1.jsonl
python training/tts/question_lab.py synth \
  --manifest training/tts/benchmarks/question_eval_v1.jsonl \
  --limit 24 --seeds 0 1 2 --voice arif-hybrid \
  --reference-file work/tts-data/chatterbox-v1/refs/arif-clean.wav \
  --out /home/user/azcall/quality/question-control-20261019-seeds012
```

Requests disable caching and ASR verification, and use best-of-1. Server duration
retries remain active and are recorded; these are not raw no-retry samples.
Resuming requires identical text selection, seeds, options and model/assets.

## CPU analysis and listening

Copy the completed PC run outside iCloud, then:

```sh
NUMBA_NUM_THREADS=2 OMP_NUM_THREADS=2 /Users/arif/AzCallLocal/quality-venv/bin/python \
  training/tts/question_lab.py analyze \
  --out /Users/arif/AzCallLocal/question-lab/question-control-20261019-seeds012 \
  --stt-model /Users/arif/AzCallLocal/models/asr-soup-v124-ct2-quality --threads 2
/Users/arif/AzCallLocal/quality-venv/bin/python training/tts/question_lab.py report \
  --out /Users/arif/AzCallLocal/question-lab/question-control-20261019-seeds012
/Users/arif/AzCallLocal/quality-venv/bin/python training/tts/question_lab.py review \
  --out /Users/arif/AzCallLocal/question-lab/question-control-20261019-seeds012
```

`summary.json` explicitly retains pending human validation and disables automatic
promotion. The experimental selector only compares equally intelligible complete
takes, rejects clipping and guards relative duration, speed and pauses. Missing
pitch or disagreement falls back to the existing choice. A contour improvement
alone is not a naturalness win.

The review HTML randomizes A/B sides, requires both clips to finish before voting,
and keeps votes in browser storage until export. Serve it on loopback only. It is
not part of the public landing or public curation flow.

## Current evidence, 2026-10-19

- The archived 28-clip product suite contains only one unambiguous single-sentence
  yes/no question and two unambiguous wh examples under the conservative classifier.
  Five multi-sentence/mixed clips remain UNKNOWN. This suite cannot prove question
  intonation quality.
- Independent pitch trackers disagree on several phrase endings in those WAVs.
  Previously apparent approximately octave-sized falls must not be treated as
  trustworthy intonation labels.
- Mining the existing 21,280-clip selected corpus with the strict single-question,
  3–15 second filter yields 141 review candidates (0.385 h, 42 speakers): 33 yes/no,
  87 wh, 21 alternative. None has been accepted into question-SFT training yet.
- Kaggle UI shows no active events and 05:51 used of 30 weekly GPU hours
  (24:09 remaining). Existing local API credentials return 401; UI login works.
- The owner completed 24 blind pairs on the control probe. The export was saved
  verbatim and validated against run identity, actual WAV hashes and randomized
  side mapping with `import_question_votes.py`. There are 12 relative A/B picks
  and 12 "neither" votes; 18 notes. All four echo questions were "neither".
  Several selected takes still have explicit negative notes: relative preference
  MUST NOT be interpreted as absolute approval or converted to DPO pairs.
- These 24 feedback texts are now a development diagnostic set. They remain
  excluded from all training. Parameter selection on these texts is not held-out
  generalization evidence; the remaining 216 unreviewed texts are reserved for
  independent confirmation. Echo expectations need context conditioning, which
  the current text-only interface lacks.
- Controlled follow-ups separate reference changes (original/clean/hybrid),
  expression/CFG settings and S3Gen CFM steps. No production default is changed.
  A requested CFM-32 probe was rejected by the resident API (allowed 0–10),
  before generating any audio. Default 0 already means 10 steps. Preserve that
  failed directory for audit; do not raise the serving cap. A separate CFM-5
  probe measures the latency/quality trade-off, not a claim of extra quality.
- Existing quality evidence was joined to all 141 mined questions, with audio
  SHA-256 recorded. 46 have no triage flags (agreement >= .90, SNR >= 20 dB,
  DNSMOS overall >= 3, clipping <= .001). They are review priorities only,
  not accepted supervision. The frozen TTS checkpoint has not been retrained.
- Clean-reference pilot: on the 12 seed-0 texts shared with the hybrid control,
  mean per-utterance ASR WER is .1611 versus .0444 for the control (5 worse,
  1 better, 6 equal). This is a small diagnostic, not a population estimate;
  it is sufficient to withhold this reference-only change from production.
  The control/challenger journals and completed clean-reference analysis retain
  the exact text, audio and ASR provenance. Better recording quality alone did
  not establish better T3 conditioning.
- The current pronunciation lexicon rewrites `problem` to `prablem` and `modem`
  to `madem` before model tokenization. This is a plausible contributing factor
  to the owner's word-specific feedback, not proof of causation: different seeds
  share the same rewritten input. Do not change these rules without a matched
  frontend ablation. This does not explain all question-intonation failures.
- An independent Gemini 3.8 Flash audio judge was calibrated blind against all
  24 owner-reviewed pairs using a frozen rubric, independent A/B sides and
  stateless audio requests. It agreed on only 8/24 preferences, recognized only
  3/12 "neither" pairs, and strictly passed 5/24 human-rejected takes even with
  question/naturalness >= 4, confidence >= .8 and no reported artifacts/errors.
  It is REJECTED as an automatic naturalness or training-approval judge.
  No human feedback was included in its requests. Results are saved outside
  iCloud in `question-lab/judge-calibration-v1/calibration.json`.
- A private `natural-question-review-v1/review.html` contains 12 real corpus
  examples, balanced across the available question types. These are not synthetic
  preference pairs. Training acceptance requires listening and five explicit
  checks; `review_question_data.py import` verifies audio hashes and held-out
  separation. Original A/B votes and this source-audio review remain separate.

## Cross-setting listening without losing old votes

Do not overwrite the completed 24-case review page. Create a new comparison:

```sh
python training/tts/compare_question_runs.py \
  --control /Users/arif/AzCallLocal/question-lab/question-control-20261019-seeds012 \
  --challenger /Users/arif/AzCallLocal/question-lab/question-ex070-cfg035-20261019 \
  --out /Users/arif/AzCallLocal/question-lab/question-profile070-vs-control-20261019
```

This pairs identical text/seed and unchanged checkpoint/assets, blinds the sides,
preserves source run identities and copies hash-checked WAVs. Import exports with
`import_question_votes.py`. Parameter changes are NOT new trained checkpoints.

## Next acceptance evidence

1. Finish the multi-seed control and measure reliability/word errors by question type.
2. Review different seeds blind; collect reasons for intonation/artifact preferences.
3. Compare reference and decoder-quality settings on identical text/seed sets.
4. Review/align mined question audio, grow the clean question subset and audit
   training/evaluation separation before question-balanced SFT.
5. Evaluate every challenger against the frozen product, including general speech
   regression, latency, and human preferences. Keep the master naturalness gates.

Sources: [Azerbaijani, IPA illustration](https://www.cambridge.org/core/journals/journal-of-the-international-phonetic-association/article/azerbaijani/EC9EF0910D4B8B6C24937E5C49F59A82),
[official Chatterbox model variants](https://github.com/resemble-ai/chatterbox).
