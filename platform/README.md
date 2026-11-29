# AzCall Intelligence

Local-first pilot for speaker-aware Azerbaijani call-center transcription. The repository contains:

- `engine/` — PBX codec normalization, mono/stereo routing, diarization, adaptive Azerbaijani ASR, hallucination gate, bounded uncertainty mapping, role attribution, durable API/worker and gold evaluator;
- `app/` — anonymized benchmark dashboard;
- `public/data/benchmark.json` — PII- and transcript-free pilot metrics;
- `outputs/AzCall-pilot-report.md` — product architecture, benchmark findings and delivery plan.

No uploaded call audio is bundled or served by the web application.

## Dashboard

```powershell
pnpm install
pnpm dev
```

The public dashboard remains transcript-free. For local audio/transcript comparison, start the
token-protected review packet next to the dashboard:

```powershell
.\.venv\Scripts\azcall-review.exe work\dashboard-review-private-v05 --port 8766
.\.venv\Scripts\azcall-review.exe work\gold-review-targeted-v05-private --port 8767
.\.venv\Scripts\azcall-review.exe work\gold-review-representative-v04-private --port 8768
# Open http://localhost:3000/#calls
```

In **Anonymized benchmark**, click a call's **Səs** control to open Transcript Studio. The dashboard
automatically creates its loopback session, so no endpoint or token needs to be copied. The studio
provides call and model selectors, audio playback, transcript search, time-synchronized highlighting,
real-audio waveform, risk markers and click-to-seek.

Production validation:

```powershell
pnpm test
```

## Engine

Use Python 3.11+ and install `engine/pyproject.toml`. Models are intentionally local and not included.

```powershell
azcall input.wav `
  --segmentation-model path/to/segmentation.onnx `
  --embedding-model path/to/speaker-embedding.onnx `
  --output result.json
```

The pipeline outputs `accepted`, `retry_required`, or `review_required`. Low-confidence, high-overlap, uncertain-role or damaged audio is never silently presented as a guaranteed transcript.
Every result also exposes PII-free, time-bounded uncertainty regions so reviewers can prioritize the riskiest audio without first replaying the full call.

With `AZCALL_CLOUD_ENSEMBLE_ENABLED=true`, the selected production text route runs
Gemini 3.7 Flash audio, Gemini 3.5 Flash audio, Soniox async v5 and ElevenLabs Scribe v2 in
parallel. Their four transcripts feed a cross-validated weighted word-level ROVER stage; the
prior conservative consensus remains the automatic fallback when any required candidate fails. The local Azerbaijani
Whisper model remains an offline/provider-failure fallback and does not vote in healthy cloud
consensus. Scribe runs text-only as the fourth lexical candidate; Soniox supplies word timing and
native speaker candidates. Gemini 3.7 transfers role
and overlap labels onto the selected text at word level. Lightweight nano/lite role judges audit
remaining ambiguity; two independent context judges must agree before a supported boundary is reassigned.
Version 0.6.3 then runs the validated nine-candidate selector. Direct Gemini 3.5 transcription
and a Gemini 3.7 pass over a DC-removed, robust-level-normalized copy of the same audio run
concurrently with the initial providers, while a second Gemini 3.7 evidence pass runs after the
measured ensemble. The local selector never inserts words, never changes the acoustic
anchor's numeric surface, and preserves its roles, timestamps and diarization. Missing evidence,
source mismatches and unsafe edits all retain the v0.6.1 anchor.
Version 0.6.4 adds a second, more conservative selector stage. It uses two additional Gemini 3.5
views of the same audio: one with a fixed 13-term non-Gold retail/banking vocabulary and one with
native diarization plus word timestamps. A source-group-validated pairwise selector may propose
only aligned substitutions or deletions; near-spelling substitutions, final-word substitutions,
negation deletions and numeric changes are rejected. If either new Gemini view fails, v0.6.3 is
returned unchanged.
When an acoustic speaker map already contains a valid business role, a guarded propagation check
may resolve an `unknown` utterance only when the provider role and at least two of the three role
judges support the same role at confidence 0.65 or higher. In exactly two-speaker calls it may infer
the missing complementary role only when every utterance from that speaker passes the same gate.
It never changes text or propagates `system`, remains unverified pending human Gold, and abstains on
conflicting, partial or low-confidence evidence.
Overlap and real provider speaker boundaries remain protected. Unresolved words and roles
stay in review instead of being silently guessed.
Every cloud provider result also passes an absolute transcript-density gate before it can enter
the ensemble: more than `max(48 words, 6 words/audio-second)` fails closed as a provider error.
This catches catastrophic long-form hallucinations even if peer-relative consensus is unavailable.
The current 30-call targeted production baseline has zero violations; its maximum observed density
is 3.02 words/audio-second, so the guard does not rewrite or reject any measured baseline text.

### Latest representative owner-Gold research status (2026-09-01)

The source-separated representative blind set now contains 26 eligible clips and 601 normalized
reference words after equivalent spacing and detached numeric suffixes are canonicalized. The
former production anchor measures 70.88% text accuracy, 69.55% speaker-attributed accuracy and
72.15% numeric-entity accuracy. Version 0.6.1's guarded acoustic anchor measures 73.54% text,
72.55% speaker-attributed and 89.87% numeric accuracy. Version 0.6.3 freezes a nine-candidate
selector using source-group-held-out validation: it improves those figures to 75.21%, 74.21% and
89.87%. It reduces ten errors across eight source groups, harms none, and leaves numeric accuracy
unchanged. Version 0.6.4 was then validated on a 40-call, 25-source-group union containing 902
reference words: text accuracy moved from v0.6.3's 73.39% to 74.61%, with 11 clip wins, 29 ties
and zero losses. This is still an honest interim improvement;
the full-transcript 85% gate remains unmet.

The unchanged selector was also applied to the separate 30-call, 808-word targeted stress set.
Text accuracy moved from 71.91% to 72.77%, speaker-attributed accuracy from 71.41% to 72.28%, and
numeric accuracy stayed at 83.02%. It produced 5 clip wins, 25 ties and zero losses. Runtime Gold
is never used. Existing lexical slots change only when independent candidates supply strong
support; deletions require three agreeing candidates, gap insertions are disabled, numeric anchor
tokens are protected, and the anchor's role and timing evidence is retained. The level-normalized
Gemini 3.7 and direct Gemini 3.5 requests run concurrently with the initial provider fan-out.
The v0.6.4 cascade raises this same full 30-call set to 73.02% text and 72.52%
speaker-attributed accuracy while preserving 83.02% numeric accuracy; it records 2 wins, 28 ties
and zero losses against v0.6.3.

Post-deployment ablations did not justify a tenth production candidate. Adding the Pichilti
candidate raised representative source-held-out text accuracy to 75.71%, but the unchanged target
application fell to 72.28% and produced one clip loss; a stricter margin still reached only 72.40%,
below v0.6.3. Adding the older extra Gemini fusion reached 75.54% representative accuracy but
produced exactly the same 72.77% target output as v0.6.3. Both are rejected, so production keeps
the faster nine-candidate route. A token-slots-only retrain reproduced the exact frozen v0.6.3
weights and all 30 target transcripts, confirming that disabled gap insertion does not hide a gain.

The first deployed v0.6.2 API smoke exposed and fixed an intake race in which a worker could claim
a job before its validated audio path was atomically published. The repeat completed the full
measured route with zero provider failures: the selector saw all eight candidates, safely retained
its anchor, and the live call scored 28/31 words and 28/31 speaker-attributed words with no numeric
error. The cloud-selector stage reported 24.693 seconds and $0.04014377 from providers that expose
cost metadata; direct Google AI calls are not included in that dollar total. A one-call result is
an operational smoke check, not an aggregate accuracy claim. External providers retain limited
run-to-run variance, and every incomplete selector path fails closed instead of being marked ready.

The open `BHOSAI/Pichilti-base-v1` checkpoint remains rejected at 27.81% representative text
accuracy. It helped only a non-deployable Gold oracle; its earlier deletion selector collapsed the
independent blind set. Pichilti is not one of the nine production candidates.

A separate selective-acceptance shadow now measures whether the system can identify reliable
subsets without claiming that the full transcript is 85% accurate. The rule was fixed on the
301-word calibration set: all six independent candidate families must agree and Soniox word
confidence must be at least 0.60. It accepted 80 words there at 90.00% precision. Applied unchanged
to the 601-word representative set, it accepted 200 words (33.28% reference coverage) at 91.50%
precision; the 95% Wilson lower bound is 86.81%. The aggregate gate passes, but three of twelve
source groups with at least five accepted words remain below 85%, so source robustness fails. The
marker is therefore shadow metadata only: it does not rewrite, hide, certify or promote production
text.

A research-only acoustic adaptation pilot sampled 1,536 revision-pinned LocalDoc Azerbaijani
recordings across the full corpus index, derived 144 source groups and rendered 4,191 training plus
139 held-out 8 kHz telephone variants. Only Whisper's acoustic encoder was updated; its decoder and
language projection remained frozen. Held-out rendered-audio loss fell from 2.659933 to 0.589221.
On fixed owner-Gold calls 13 and 26, this raised the pinned LocalDoc base from 43.18% to 56.82% word
accuracy, but production remained at 77.27%. The candidate repaired none of production's ten wrong
aligned slots and harmed eight correct ones, so the fail-fast gate rejected a full packet run. It is
not enabled. The upstream corpus also lacks sufficient original-audio provenance to resolve its
licence-history concern, so this artifact remains research-only regardless of the measured gain.

A stricter follow-up used the completed Gold only for source-held-out acoustic-encoder training. The
first two unseen source groups fell to 36.45% word accuracy versus production's 71.03%, with no clip
win. The fail-fast gate stopped the run after five calls; this confirms that 30 Gold clips are useful
for evaluation and narrow calibration, but are too small to safely retune the full acoustic encoder.

On a deterministic 24-clip Google FLEURS `az_az` validation packet converted to 8 kHz mono,
the selected three-family text consensus reached 6.30% WER, 2.29% CER and 93.70% word
accuracy over 349 human-reference words. This public result covers Azerbaijani read-speech
text only. It does not certify private call-center WER, speaker-attributed WER, overlap or
operator/customer role accuracy; those require double annotation and adjudication.

A source-ID-verified OpenRouter screen on the same 24 clips rejected ten additional
transcription endpoints. The best, `openai/gpt-4o-transcribe`, reached 86.53% word accuracy
and beat the existing diagnostic fusion on only 1/24 clips (8 ties, 15 regressions).
`gpt-4o-mini-transcribe` reached 79.08%, Voxtral Small 75.93%, and the remaining seven
endpoints were lower. None is a production voter. Benchmark evaluators now require every
cached prediction's audio `source_id` to match the packet, preventing same-named clips from
another packet from producing a false score.

A historical v0.5.1 production API run on the owner-reviewed 30-clip targeted hard set produced
244 errors over 803 reference words, or 69.61% micro word accuracy. Mean/median WER were
37.17%/36.42%. It superseded the archived 73.23% selector aggregate at that time, but is itself
superseded by the source-verified v0.6.1/v0.6.3 results above. The archived run has no complete
prediction set and remains non-reproducible calibration history. The exact v0.5.1
30-result set is bound to SHA-256
`8ae51958944781b9f738867c5cba1156016dc431be29607b6be94fbfc21b20b2` in the v2 self-validation
report, so later model/fusion comparisons cannot silently reuse a different prediction set. Guarded role
propagation does not alter transcript text; on the same outputs it reduced
speaker-attributed errors from 282 to 257, raised speaker-attributed micro accuracy from 64.88% to
68.00%, reduced mean speaker-attributed WER from 44.31% to 40.70%, and reduced median non-overlap
DER from 12.69% to 10.41%, with no per-call regression in this packet.

A historical Soniox numeric-anchor postprocessor was staged in shadow mode. It changes only aligned columns
that contain numeric evidence and rejects the Soniox variant when it would reduce numeric coverage.
The direct owner-Gold diagnostic reduced total errors from 244/803 to 238/803 (70.36% accuracy) and
numeric errors from 25/104 to 18/104 (82.69% accuracy). Leave-one-original-source-group-out strategy
selection retained 239/803 total errors and 19/104 numeric errors. Because this is still targeted,
single-owner Gold, the candidate is stored for later comparison but never replaces live text until
independent review confirms the gain.

A separate acoustic-only Gemini 3.5 numeric verifier was rejected. It completed all 30 clips but
scored 28/104 numeric errors (73.08% accuracy), below production's 75.96% and Soniox's 81.73%.
Candidate-aware adjudication also regressed its three-call fail-fast screen, and one request required
roughly three minutes with retries. The reproducible verifier remains research-only; production does
not call it or pay its extra latency.

A stricter full-dialogue role experiment then required three independent text models to agree on
the two-speaker operator/customer mapping at confidence >=0.8. It accepted 6/22 eligible calls, but
produced zero wins, five ties and one loss: speaker-attributed errors increased from 257/803 to
259/803. Text and timings were unchanged. This experiment is rejected and is not part of production.

Direct Gemini 3.5 transcription reached 65.50%; source-group-held-out production/Gemini fusion
reached 68.99% and was rejected. Longer-context production and Gemini runs also regressed on the
14 reconstructable clips. The four current standalone candidate families cover 684/803 exact Gold
words (85.18%) only under an insertion-ignoring oracle that already knows the reference; this is not
an executable accuracy result. Under deployable guarded evidence, only 13 production errors had an
independently supported alternative. Reweighting the same providers is therefore not a credible
path to 85%.

The one clip that had repeatedly timed out in the Gemini 3.5 audio-adjudicator experiment was
retried with `gemini-3.7-flash`. It completed operationally, but worsened that 35-word owner-Gold
clip from 16 production errors to 22 errors, including eight insertions. The fail-fast screen is
rejected and production remains unchanged.

The text-only GPT-5.6 Sol Pro adjudicator now uses the same explicit certifi trust store and bounded
network retries as the other provider clients. On calls 13 and 26 it selected no changes and tied
production at 10/44 errors, so it is not enabled. Call 26 remains a Gold-review conflict because
three independent acoustic provider families support words omitted by the single-owner draft.

A current OpenRouter audio-catalog diff then screened two previously unmeasured general-audio
models on the same fail-fast calls. `google/gemini-3.5-flash` increased the two-call error count
from 10/44 to 17/44 and `google/gemini-3.1-pro-preview` increased it to 19/44. Both heard additional
speech at the disputed start of call 26, but their complete transcripts regressed and neither is a
production voter. A four-call `mistralai/voxtral-small-24b-2507` audio-chat screen failed the
absolute transcript-density gate on 4/4 clips after returning 136--585 words for 9--21 seconds of
audio, so it was stopped without a full paid run. The pairwise evaluator now also returns an exact
candidate unchanged before ROVER; this prevents a fail-closed duplicate/fallback from turning a
clock token such as `10:00` into `10 00` and manufacturing a false regression.

Google’s separate dedicated `gemini-3.5-transcribe-live` endpoint was also tested in Azerbaijani
`az-AZ` VERBATIM mode. It completed 30/30 clips but reached only 64.51% micro word accuracy and
78.85% numeric-entity accuracy. Source-group-held-out fusion with production reached 68.99%, with
0 clip wins, 28 ties and 2 losses, so it is not a production voter. This API supplies text without
word timing or diarization; those unsupported metrics are recorded as unavailable. Gemini Live
Translate is speech-to-speech translation and is not treated as an ASR candidate.
The endpoint's SMART mode was also rejected: it fell to 58.03% text and 68.27% numeric-entity
accuracy; production/SMART fusion reached 68.62%, with 0 wins, 26 ties and 4 losses.
A fixed 15-term retail/banking vocabulary did not rescue Live transcription. On a deterministic
one-clip-per-source-group screen, it reduced Live text accuracy from 70.85% to 66.40% and numeric
accuracy from 74.07% to 70.37%; production reached 76.52% on those same nine clips. A fresh matched
no-vocabulary repeat reproduced 72/247 errors and all nine per-clip Gold error counts, confirming
that the vocabulary regression was not just aggregate run variance.

The current Google audio catalog was then screened through the source-transcription fields of its
newer Live models on the fixed two-call hard gate. Gemini 3.1 Flash Live reached 56.82% word
accuracy, Gemini 3.5 Live Translate source transcription reached 20.45%, and Gemini 2.5 Flash
Native Audio fell to -31.82% because syllable splitting created severe insertions; production was
77.27% on the same 44 Gold words. Dedicated Gemini 3.5 Transcribe automatic language detection also
regressed to 34.09%, versus 54.55% for forced Azerbaijani. All four routes are rejected. A separate
text-only Gemini 3.5 Transcribe full run stopped after one call when the project quota was exhausted;
the runner now fails fast, and that incomplete configuration has no accuracy claim.

A fresh OpenRouter transcription-catalog diff found two previously unscreened model families.
Fish Audio Transcribe 1 produced 45/44 errors (-2.27% word accuracy), while Grok STT 1.0 produced
65/44 (-47.73%) with Turkish drift and repeated hallucinated phrases. Production remained at
10/44 errors (77.27%) on the same source-verified calls. Both routes are rejected before a full run.

A later live catalog refresh found Thinking Machines Inkling as a genuinely new native-audio
family. Its paid endpoint completed the same two hard clips for $0.00378065 but produced 31/44
errors (29.55% accuracy), versus production's 10/44; source-group-held-out fusion worsened to 11/44.
The free endpoint was not used because its published terms prohibit confidential inputs and log
prompts/outputs. The same refresh found no new provenance-complete North-Azerbaijani open ASR model:
an Azerbaijani Qwen3-ASR derivative omits its license, dataset and training provenance, so it was
excluded without downloading its 4.7 GB training artifact.

A later source-verified confirmation screen found no winner in the remaining dedicated routes.
`openai/gpt-4o-transcribe` returned only ten total words for the two hard clips and produced 41/44
errors; `mistralai/voxtral-small-24b-2507-stt` produced 28/44. Production stayed at 10/44, and
source-group-held-out fusion had zero wins and at least one loss for each route. Both are rejected
without another paid full run.

ElevenLabs `scribe_v2_realtime` was also integrated as a source- and
configuration-verified WebSocket candidate and screened separately from batch Scribe. Forced
Azerbaijani produced 40 errors over 44 Gold words; auto language classified both clips as Turkish
and produced 55 errors. Neither mode improved the production-anchored selector oracle, and the
realtime API returned no speaker labels, so this route is rejected and production is unchanged.

This set is deliberately enriched for model disagreement and its normalized Gold is still a
single-owner draft rather than independently double-annotated and adjudicated. These figures are
provisional diagnostics, not a claim about representative production traffic.

The stricter sequence-aligned six-candidate Gold oracle reaches 81.57% micro word accuracy even
when it is allowed to use the reference transcript to choose the best aligned token after the fact.
The looser 85.18% coverage figure above ignores insertions and sequence validity, which explains the
difference. Neither is deployable; together they show that the next accuracy gain must come from a
new independent acoustic model or domain adaptation evaluated on blind representative Gold.

An official Meta Omnilingual ASR screen did not supply that missing acoustic signal. Its v1 and v2
300M CTC models each reached 13.64% micro word accuracy on two owner-Gold telephony clips. Both the
language-conditioned 300M and 1B LLM v2 models reached 38.64%, versus 77.27% for the production
route on the same 44 reference words. The 1B checkpoint took 213.707 seconds on CPU for 22.06
seconds of audio (RTF 9.69) without improving the 300M aggregate score, so larger variants were not
expanded on this 16 GiB host. None of these candidates participates in production.

The newly published MIT-licensed NOESIS Whisper3 Darwin 99-language merge was also screened on the
same two source-verified calls. It produced 94/44 word errors (213.64% WER), including a two-word
deletion on call 13 and a long repeated hallucination on call 26; production remained at 10/44.
Source-group-held-out fusion worsened to 56/44 errors, so the correlated Whisper-family candidate
was rejected without spending a full 30-clip run.

The current open-model catalog was also checked for independent Azerbaijani acoustic families.
The pinned May 2026 `tahmaz/wav2vec2-large-mms-1b-azerbaijani` adapter produced 71/79 errors
(10.13% accuracy) on four representative hard clips. The Apache-2.0
`OpenVoiceOS/dolphin-small-onnx` E-Branchformer/ESPnet candidate produced 75/79 errors
(5.06%) and 13/17 numeric errors. The existing acoustic route produced 35/79 errors (55.70%) and
2/17 numeric errors on the identical clips. Both new screens therefore stopped before a full run;
neither changes production. Their runners pin the audio source, model revision and runtime revision
so future catalog updates cannot silently reuse stale results.

The pinned MIT-licensed GigaAM Multilingual 220M CTC checkpoint was also screened because its
acoustic encoder was pretrained across 70+ languages and performs strongly on nearby Turkic
languages. Its ASR decoder does not support Azerbaijani: it produced 44/44 errors on the same two
clips, returning one empty transcript and one Uzbek-like transcript. It is rejected despite its
0.357 MPS real-time factor.

A separate transcript-blind representative holdout is now prepared from 16 source calls not used
by the available targeted-Gold source audio: 30 non-overlapping 12-second clips and 360 seconds
total. All 30 clips pass audio-signal and prediction-metadata gates. The local review workflow
requires two independent blind drafts plus third-person adjudication before it can support an 85%
production claim. Promotion is fail-closed: representative adjudicated Gold must reach at least
85% overall micro word accuracy, 80% micro speaker-attributed word accuracy and 95% micro numeric
entity accuracy, in addition to the existing median, tail, overlap and diarization thresholds.

The worker defaults `AZCALL_REQUIRE_MEASURED_ROUTE=true`. The normal route requires Gemini 3.7,
Gemini 3.5, Soniox async v5 and text-only Scribe v2, with Soniox timing and measured ROVER. A single
explicit provider safety abstention can return `ready_with_guarded_provider_fallback` only when the
independently validated Scribe + Soniox gate accepts; all other incomplete routes remain
`degraded_review_required`. Cached batch outputs enforce the same contract, so deterministic safety
abstentions do not cause endless paid retries while transport/provider failures still fail closed.

The fixed 17-term ElevenLabs glossary was rechecked independently of the production selector. On
the 30 targeted clips it reduced text-only Scribe errors from 345/803 to 342/803 and numeric errors
from 43/104 to 37/104. The live route already uses this list. A 49-term expansion derived without
Gold from Kontakt's public catalog regressed the deterministic nine-source screen from 99/247 to
102/247 errors, so it is rejected and the production glossary is unchanged. The ElevenLabs HTTP
adapter now also uses an explicit CA trust store and bounded transient retries.

A source-independent training route is now staged for the next acoustic candidate. It converts a
licensed public Azerbaijani JSONL corpus into deterministic 8 kHz-band-limited, mu-law-companded,
and noisy Whisper inputs while forcing speaker/session groups to remain in one split. Both private
targeted and representative packets are mandatory deny-lists: matching source IDs or exact audio
hashes fail the build, and owner Gold labels are rejected. The companion Whisper trainer supports
CUDA, Apple MPS, and CPU; its dry-run validates every dataset/audio hash without downloading a
model. This is infrastructure, not a new accuracy claim—the resulting checkpoint must still pass
the independently adjudicated representative promotion gates before production can change.

The source-independent route now has a real pinned artifact rather than only code: official
FLEURS `az_az` train/dev produced 2,662 usable train recordings and 398 validation recordings after
five >30-second files were explicitly excluded. Three train augmentations plus one validation
render produced 8,384 hash-verified WAVs. Both current private packets contributed 85 protected
source IDs and 60 audio hashes; overlap was zero. A full encoder+decoder Apple-MPS smoke train over
the artifact succeeded and saved a checkpoint. The subsequent full epoch completed over all 7,986
augmented train examples and 398 held-out dev examples with validation loss 0.489507. On the pinned,
unseen 24-clip FLEURS test control it reduced WER from the base model's 53.51% to 32.97%, a real
20.54-point word-accuracy gain. That gain did not transfer to conversational call-center audio:
the checkpoint produced 894/803 errors without a prompt and 857/803 with the fixed public prompt,
versus production's 244/803. Source-group-held-out fusion worsened to 248/803 in both cases. The
candidate is therefore rejected and production remains unchanged.

The next credible acoustic step requires genuinely conversational telephone supervision, not more
read-speech augmentation. DataOcean lists `King-ASR-901`, a 50-hour Azerbaijani 8 kHz telephone
corpus with 53 speakers and advertised 95% transcript word accuracy. It is the closest public-market
fit found, but the page requires a quote and does not publish the commercial model-training,
derivative-checkpoint, consent or redistribution terms. No purchase or external contact has been
made. The required contract checks and the existing source-group-safe ingest interface are frozen in
`engine/experiments/telephony-data-acquisition-v1.json`; training must not start until those rights
are confirmed in writing. A ready-to-send quote, license and evaluation-sample request is available
at `engine/experiments/king-asr-901-procurement-request-v1.md`; it has not been sent externally.

When that four-provider route is unavailable, an independently gated Scribe v2 + Soniox async v5
fallback can improve the transcript without pretending the full route completed. It runs only when
the two providers have at least 0.85 token-sequence agreement and the local diarizer reports zero
overlap; otherwise the original local result is retained. The confidence fusion and threshold were
fixed on a 24-clip FLEURS validation packet, where the guarded route improved word accuracy from
77.56% to 88.92% with 15 clip wins, 9 ties and no losses. Without retuning, a separate 24-clip
FLEURS test split improved from 78.25% to 96.55% with 20 wins, 4 ties and no losses. A fresh live
run of the complete six-provider selector on that independent test packet measured 97.84% word
accuracy, 100% numeric accuracy, 17/24 exact clips, 24/24 measured routes ready and zero provider
failures. This is still public 8 kHz read-speech evidence, not a claim of representative call-center
role accuracy; the transcript-free aggregate is in
`public/data/fleurs-live-six-provider-holdout.json`. On the
six-call synthetic two-speaker packet, it improved every sequential call and retained the local
result for every full-overlap call. These are public read-speech and synthetic diagnostics, so the
ordinary missing-provider fallback remains `degraded_review_required` pending representative
adjudicated call-center Gold.

The overlap-aware Sortformer path uses one inference and three guarded postprocessings. The
`0.45/0.45` result may extend the conservative `0.55/0.45` timing only without adding a turn or
speaker. A `0.35/0.25` recovery may update diarization evidence only when it preserves both the
established speaker set and the exact turn count while extending activity; transcript words,
word-level speakers and roles stay fixed. Source-ID-verified evaluation across a 6-call development
packet and 12-call disjoint holdout improved nine calls, tied nine and regressed none across text,
speaker-attributed text, DER, non-overlap DER and overlap recall. On the holdout, macro DER fell
from 29.68% to 28.88%, non-overlap DER fell from 27.96% to 27.39%, and overlap recall rose from
30.53% to 33.22%.

Overlap and speaker-embedding experiments are also fail-closed. Direct soft probabilities from
the Pyannote segmentation model increased synthetic overlap recall from 18.03% to 36.70% on the
validation packet and from 16.73% to 34.01% on a disjoint test packet, but marking every added
region as ambiguous reduced speaker-attributed word accuracy from 32.45% to 31.86%. The
`AZCALL_OVERLAP_DETECTOR_ENABLED` flag therefore defaults to `false`. A mixed Chinese/English
CAMP++ embedding reduced validation DER from 46.02% to 44.33%, but its best holdout configuration
slightly increased sequential speaker confusion. The production worker consequently keeps the
original embedding. These candidates remain reproducible research tools, not silently promoted
runtime changes.

The legacy local v0.5 pilot uses an Azerbaijani-tuned turbo model first and loads full `large-v3` only when
critical word-confidence remains. All nine supplied mono 8 kHz calls now remain in review because
mono overlap and operator identity cannot be proven from lexical cues alone. Across these calls,
2,336 of 2,545 decoded word objects (91.8%) have an unambiguous diarized speaker; 207 overlap words
and two diarization-gap words are explicitly unassigned. This is attribution coverage, not WER.

The gold evaluator measures transcript and speaker timing separately. Only schema-v2 annotations
that passed double annotation and adjudication are marked eligible for production aggregate metrics.

The engine also includes a local-only gold review app. It combines multiple ASR candidates with
diarization turns, audio playback and editable operator/customer roles, while keeping raw audio and
transcript PII under ignored `work/` storage. Use `azcall-annotation-packet` to build the private
packet and `azcall-review` to open the token-protected loopback UI.
Two independent drafts are compared in the built-in adjudication screen. Only a third-person
adjudicated result can be evaluated by `azcall-review-eval` as production-eligible gold.
The dashboard reads live draft/adjudication progress from the 30-clip review server; it never
substitutes the nine-call production count for private gold completion.
Reviewer-specific local links may add `&annotator=reviewer-b`; the UI validates the identifier and
selects that isolated draft directory before loading a call, reducing the risk of overwriting the
first annotator's blind draft. Model candidates remain hidden unless explicitly revealed, which
marks that draft assisted and ineligible for production Gold.

For the local enterprise-style topology, set tenant keys and the local model directory, then run `docker compose up`. The API and inference worker are separate services. Results are PII-redacted by default; sensitive word timestamps require a separate tenant PII key.
Tenant result files are AES-256-GCM encrypted at rest with versioned per-tenant data keys; the Compose topology refuses to start without the data-key configuration.
Operator/customer labels are emitted only from authoritative PBX channel metadata or an accepted,
tenant-encrypted operator voiceprint. Otherwise the output remains `speaker_0`/`speaker_1` and
`review_required` instead of asserting a potentially swapped role.
Verified PBX/voiceprint roles are transferred onto the final cloud-ensemble words and cannot be
silently replaced by a cloud role guess; ambiguous overlap remains explicitly unresolved.

## New computer setup

Clone the repository, create a private local environment file, and install the
dashboard dependencies:

```bash
cp .env.example .env
pnpm install
```

Replace every `REPLACE_*` value in `.env`. Generate API/PII keys with a password manager and use a
cryptographically random 32-byte value encoded as Base64 for the active tenant data key.
Models, raw audio, transcripts and biometric voiceprints are intentionally not stored in Git.

On the first start, Compose downloads and checksum-verifies the official sherpa-onnx
diarization artifacts and NVIDIA Streaming Sortformer v2.1, then downloads the configured
CTranslate2 Whisper checkpoint into persistent Docker volumes. The model files therefore do not
need to be copied from the old computer:

Sortformer uses an overlap-sensitive timing pass guarded by a conservative pass from the same
inference. It can extend an existing speaker turn, but automatically falls back when the lower
threshold would invent a new turn or change the active speaker set.

```bash
npm run engine:up
docker compose ps
```

The default model volumes use roughly 5 GB and the first start can take several minutes. Later
starts reuse the Docker volumes. `AZCALL_ASR_MODEL_ID` selects the public
faster-whisper/CTranslate2 repository;
the Mac-friendly default is `deepdml/faster-whisper-large-v3-turbo-ct2`. Apple Silicon and Intel
Macs should use `AZCALL_DEVICE=cpu` and `AZCALL_COMPUTE_TYPE=int8`.

Start the dashboard with `npm run dev` or `npm start`. Both commands automatically validate Docker,
prepare/reuse the model volumes, and start the API and worker before launching the dashboard. The
dashboard proxy connects to the Compose API at `http://127.0.0.1:8080`.

The earlier audited `LocalDoc/azerbaijani-whisper-turbo` checkpoint can still be converted with
`azcall-prepare-model` for a controlled benchmark, but that conversion is optional and is no
longer required to run a real upload on a new computer.

## Privacy boundary

- Raw audio and exploratory transcripts remain outside the deployed app.
- The public dashboard uses anonymous call IDs and aggregate metrics.
- A test blocks names, common phone-number patterns and transcript phrase fields from the public benchmark.
