# AzCall Engine

AzCall Engine is the reproducible core extracted from the call-audio experiments in this workspace.
It is designed for 8/16 kHz mono or stereo Azerbaijani call-center recordings and keeps the original audio local.

The current pipeline performs:

1. Common PBX container/codec decoding and signal inspection.
2. Speech activity estimation.
3. Stereo channel routing or two-speaker mono diarization with overlap detection.
4. A context-preserving primary ASR pass.
5. Transcript quality and hallucination gating.
6. A bounded, text-free uncertainty-region map for targeted human review.
7. A diarization-window retry when the primary pass has a hard hallucination failure.
8. Optional conservative selective repair for weak-acoustic regions.
9. Optional full-model fallback when critical word-confidence remains.
10. Speaker/role attribution and a machine-readable final result.

The engine never labels a transcript as safe based on model token confidence alone. Repetition,
lexical entropy, prompt leakage, speech coverage and cross-pass agreement are part of the decision.
Selective repair is disabled by default: in the three real review-call experiments it produced no
material call-level status improvement. Enable it only as an audited experiment with
`--selective-repair` or `AZCALL_ENABLE_SELECTIVE_REPAIR=true`.

### Current production route

The measured cloud route uses a cross-validated weighted word-level ROVER over Gemini 3.7,
Gemini 3.5 Flash audio, Soniox async v5 and ElevenLabs Scribe v2. Scribe runs without diarization
as the fourth lexical candidate; Soniox provides word timing and an independent speaker signal, and
low-cost role audits only at uncertain boundaries. Gemini 3.7 transfers word-level role and
overlap labels after text selection. `LocalDoc/azerbaijani-whisper-turbo` remains the offline
provider-failure fallback, is explicitly marked degraded, and is excluded from healthy cloud
voting and production accuracy claims. Version 0.6.3 adds a frozen, local nine-candidate selector:
direct Gemini 3.5 transcription and Gemini 3.7 transcription of a validated level-normalized audio
variant run with the initial provider fan-out, and a second Gemini 3.7 evidence pass runs after the
measured ensemble. The selector performs no runtime training and sees no Gold. It permits no gap
insertion, requires three agreeing candidates for deletions, protects numeric anchor tokens, preserves role/timing evidence,
and retains the v0.6.1 anchor on missing, mismatched or unsafe input.

Version 0.6.4 adds a fail-closed semantic cascade using fixed pairwise weights trained with
leave-one-source-group-out validation. Two extra Gemini 3.5 Transcribe views provide a fixed
13-term non-Gold domain vocabulary signal and a native diarization/timestamp signal. The cascade
cannot insert words, protects numbers, negations, near-spelling variants and the final word, and
retains the complete v0.6.3 result if either extra view is missing or an edit is unsafe.

The latest source-separated representative blind owner-Gold diagnostic covers 26 clips and 601
normalized words after equivalent spacing and detached numeric suffixes are canonicalized.
The former production route measures 70.88% text, 69.55% speaker-attributed and 72.15% numeric
accuracy. The guarded v0.6.1 acoustic anchor measures 73.54%, 72.55% and 89.87%. Frozen
source-group-held-out v0.6.3 selection improves the same 26-clip representative set to 75.21% text
and 74.21% speaker-attributed accuracy while preserving 89.87% numeric accuracy. Eight source
groups improve and none is harmed. Applied unchanged to the separate 30-call, 808-word targeted
stress set, it moves text from 71.91% to 72.77% and speaker-attributed accuracy from 71.41% to
72.28%, preserves 83.02% numeric accuracy, and produces 5 wins, 25 ties and no losses. Both packets are
single-owner evidence; this is an interim production improvement and does not claim the still
unmet 85% full-transcript gate.

The v0.6.4 cascade was validated blind on a 40-call union spanning 25 source groups and 902 words:
text accuracy improves from v0.6.3's 73.39% to 74.61%, with 11 wins, 29 ties and no losses. Applied
unchanged to the complete 30-call stress set, it reaches 73.02% text, 72.52% speaker-attributed and
83.02% numeric accuracy, with 2 wins, 28 ties and no losses versus v0.6.3. Runtime inference uses
no Gold or language model derived from Gold.

A post-v0.6.4 residual audit found 246 incorrect anchor positions and 85 missing Gold gap words.
The existing candidates contain a correct alternative at 56 of those positions and eight gap
words, while a Gold-reading optimistic coverage diagnostic reaches 89.69%; this is candidate
availability, not deployable accuracy. Menhior CTC forced-alignment scores were therefore computed
for all 40 calls (995 seconds of audio), but source-group-held-out acoustic-aware selection tied the
v0.6.4 baseline at 229/902 errors. Direct acoustic preference produced only eight winning choices
and 78 losses. A Tahmaz fail-fast screen produced zero wins and eight losses on its first call.
Finally, a bounded Gemini 3.7 timestamped audio judge was tested on four high-opportunity calls: it
made no improvement, tied two calls, harmed two, and increased errors from 36 to 39. All three
acoustic-rescoring routes are research-only and are excluded from production.

Two post-v0.6.3 ablations remain rejected. Pichilti raised representative source-held-out text
accuracy to 75.71% but reduced the target result to 72.28% with one clip loss; a stricter margin
still trailed v0.6.3 at 72.40%. An older extra Gemini fusion reached 75.54% representative accuracy
but left the target output exactly unchanged at 72.77%, so its extra latency is unjustified. A
token-slots-only retrain reproduced the exact v0.6.3 weights and target transcript hashes.

The first deployed v0.6.2 smoke found an API/worker intake race and led to an atomic `intake` to
`queued` transition, so workers cannot claim a placeholder audio path. The repeat completed with
the measured route ready, all eight selector candidates present, zero provider failures and an
anchor-retained decision. That call scored 28/31 text and speaker-attributed words. The ensemble
stage took 24.693 seconds. Its reported $0.04014377 covers only providers that return cost metadata;
the direct Google AI calls remain unpriced in the result and `reported_cost_complete=false` makes
that explicit. External provider variance means fresh anchors from separate jobs need not match.

`BHOSAI/Pichilti-base-v1` remains rejected at 27.81% representative accuracy and is not one of the
nine production candidates. Its earlier deletion experiment collapsed the independent blind set;
the production selector instead uses the acoustic anchor plus high-support candidates only.

The fail-closed selective-acceptance shadow requires exact agreement from six candidate families
and at least 0.60 Soniox confidence. The threshold was fixed on 301 calibration words (80 accepted,
90.00% precision), then applied unchanged to the 601-word representative set (200 accepted,
33.28% reference coverage, 91.50% precision, 86.81% Wilson 95% lower bound). This passes the
aggregate shadow gate, but three of twelve sufficiently covered source groups remain below 85%, so
the source-robustness gate fails. `azcall.selective_acceptance` consequently emits shadow metadata
with `selected_for_production=false`; it never changes transcript words or claims full-call
accuracy.

The deterministic Google FLEURS `az_az` validation packet contains 24 human-transcribed clips,
243.36 seconds of 8 kHz mono read speech and 349 reference words. The selected three-family
consensus measured 6.30% micro WER, 2.29% micro CER and 93.70% word accuracy, with 14/24 exact
clip matches. This evidence covers Azerbaijani read-speech text only; it is not a private
call-center role, overlap or speaker-attributed WER claim.

A source-ID-verified OpenRouter screen on the same 24 clips rejected ten additional
transcription endpoints. The best, `openai/gpt-4o-transcribe`, reached 86.53% word accuracy
and beat the existing diagnostic fusion on only 1/24 clips (8 ties, 15 regressions).
`gpt-4o-mini-transcribe` reached 79.08%, Voxtral Small 75.93%, and the remaining seven
endpoints were lower. None is a production voter. Benchmark evaluators now require every
cached prediction's audio `source_id` to match the packet, preventing same-named clips from
another packet from producing a false score.

Role auditing uses lower-cost nano/lite models. Context reassignment is conservative: the
candidate must already have audit support and two independent context judges must agree. Overlap
and real provider speaker transitions cannot be overridden.
When the acoustic speaker map already contains a valid business role, a guarded propagation check
may resolve an `unknown` utterance only when the provider role and at least two of the three role
judges support the same role at confidence 0.65 or higher. In an exactly two-speaker call it may
infer the missing complementary role only when every utterance from that speaker passes the same
gate. It never changes text, never propagates `system`, stays `verified=false`, and abstains on
conflicting, partial or low-confidence evidence.

When the local pipeline has authoritative `pbx_channel` or `operator_voiceprint` identity, the
cloud ensemble keeps its measured text but transfers those verified roles onto exact/timed words
before finalization. Ambiguous overlap words remain `unknown` and review-required instead of being
forced onto the wrong person. This prevents cloud role guesses from overwriting a stronger PBX or
enrolled-voice identity contract.

A historical v0.5.1 production API run on the single-owner targeted hard set produced 244 word
errors over 803 reference words: 69.61% micro word accuracy. Mean/median WER were 37.17%/36.42%,
and mean numeric error was 21.82%. It superseded the archived 73.23% selector aggregate at that
time, but is now superseded by v0.6.1 and v0.6.2 above. The older run's complete predictions are
absent from the workspace, so it remains non-reproducible calibration history. The v0.5.1 set is bound to
SHA-256 `8ae51958944781b9f738867c5cba1156016dc431be29607b6be94fbfc21b20b2` in
`work/analysis/owner-gold-production-self-validation-v2.json`; future A/B reports use the same
content-addressed candidate identity. The guarded role propagation leaves all
transcript words unchanged. On
the same outputs it reduced exact speaker-attributed errors from 282 to 257, raised speaker-attributed
micro accuracy from 64.88% to 68.00%, reduced mean speaker-attributed WER from 44.31% to 40.70%,
and reduced median non-overlap DER from 12.69% to 10.41%. It changed 31 words across three calls,
with no per-call regression in this packet.

The already-paid Soniox result also supports a zero-extra-API-cost numeric shadow candidate. A
digit-normalized alignment changes only columns containing numeric evidence, and a coverage guard
retains production whenever Soniox would return fewer numeric entities. The direct diagnostic
reduced total errors from 244/803 to 238/803 (70.36%) and numeric errors from 25/104 to 18/104
(82.69%). Leave-one-original-source-group-out strategy selection retained 239/803 total errors and
19/104 numeric errors. It remains `shadow_only_pending_independent_gold`: selected production text
is unchanged, while future outputs retain the alternative under `numeric_anchor_shadow`.

An acoustic-only Gemini 3.5 numeric verifier was evaluated separately and rejected. It completed
30/30 clips but produced 28/104 numeric errors (73.08% accuracy), versus production's 25/104 and
Soniox's 19/104. Even a non-deployable per-call Gold oracle across production, Soniox, Scribe and
Gemini left 10/104 errors (90.38%), below the 95% numeric promotion gate. Candidate-aware
adjudication then regressed the three-call fail-fast screen, and one request required roughly three
minutes with bounded retries. The verifier is retained as a reproducible research CLI and is not
part of the live worker path.

A separate three-model full-dialogue speaker-role audit was tested on the source-verified production
outputs. It required unanimous complementary operator/customer mappings from GPT-5.4 Nano, Gemini
3.1 Flash Lite and Gemini 3.5 Flash Lite at confidence >=0.8. Only 6/22 eligible calls passed; five
tied the guarded baseline and one added two speaker-attributed errors. Aggregate speaker-attributed
errors rose from 257/803 to 259/803 while transcript text and timings remained unchanged. The route
is rejected and is not enabled. The runner now uses an explicit certifi trust store and bounded
transient-network retries; the reproducible result is
`work/analysis/owner-gold-global-speaker-role-audit-v1.json`.

The packet contains 30 deliberately difficult disagreement intervals and 803 normalized evaluation
tokens. Its Gold is a normalized single-owner blind draft rather than independent double annotation
plus adjudication, so both the baseline and the role gain remain provisional diagnostic evidence,
not a representative production-traffic certification. Direct Gemini 3.5 transcription reached
65.50% on all 30 clips; leave-one-source-group-out production/Gemini fusion reached 68.99% and was
rejected. On the 14 clips that could be reconstructed into longer source sequences, clip-level
production reached 72.13%, production full-context 70.06%, and Gemini full-context 68.74%; full-call
context was therefore also rejected.

DeepFilterNet 0.5.6 was screened as a source-verified preprocessing stage using its official Apple
ARM binary. Default enhancement worsened the two-call production text result from 10/44 to 14/44
errors; a bounded 6 dB attenuation variant produced 13/44. Enhanced-audio Gemini 3.7 role evidence
was then mapped onto the current text-preserving guarded-role baseline across all 30 clips. Naive
transfer raised speaker-attributed errors from 257 to 281. A fixed inference-only gate verified
source provenance, protected transcript text, and abstained on confident or weakly aligned calls;
it held the result at 257 errors with zero wins and zero losses. Because it added no measured role
gain, neither enhancement nor this role transfer is enabled in production. The reproducible report
is `work/analysis/owner-gold-deepfilter-role-transfer-v1.json`.

The dedicated Google `gemini-3.5-transcribe-live` ASR model was screened separately from the
non-streaming Gemini audio-chat candidate. Azerbaijani `az-AZ` VERBATIM mode completed all 30 clips
without API failure but produced 285/803 word errors (64.51% micro accuracy) and 22/104 numeric
entity errors (78.85% accuracy). Leave-one-source-group-out fusion with the production result
produced 249/803 errors (68.99%), with 0 clip wins, 28 ties and 2 losses. It is therefore rejected
from production. The endpoint returns text without word timestamps or speaker diarization, so the
canonical evaluator leaves time-stratified WER and diarization metrics unavailable instead of
fabricating full-duration alignment. Gemini Live Translate is a speech-to-speech translation API,
not a production ASR voter.

SMART mode looked promising on one of the two initial screen clips but failed the required full
run: it produced 337/803 word errors (58.03% accuracy) and 33/104 numeric-entity errors (68.27%
accuracy). Source-group-held-out production/SMART fusion reached 68.62%, with 0 wins, 26 ties and
4 losses. The full result supersedes the small screen and rejects SMART mode as well.

Live custom vocabulary was tested without reading Gold text: the fixed 15-term retail/banking list
already used by prior domain-context experiments was supplied to one deterministic first clip from
each of the nine original source groups. It reduced Live text accuracy from 70.85% to 66.40% and
numeric accuracy from 74.07% to 70.37%; production measured 76.52% on the same 247 reference words.
The vocabulary candidate won 2 clips, tied 3 and lost 4 against no-vocabulary Live, so a paid full
run was not justified. A fresh no-vocabulary pass on the same nine source-group clips reproduced
the original 72/247 error total and every per-clip Gold error count, providing a matched control for
the regression.

New Google audio routes were also evaluated through their source input-transcription outputs on the
same fixed two hard calls. Production produced 10/44 errors. Gemini 3.1 Flash Live produced 19/44,
Gemini 3.5 Live Translate produced 35/44, and Gemini 2.5 Flash Native Audio produced 58/44 because
of catastrophic syllable-spacing insertions. Dedicated Gemini 3.5 Transcribe automatic language
detection produced 29/44 errors versus 20/44 for forced `az-AZ`. None passed the expansion gate.
The text-only/no-vocabulary full Transcribe experiment remains incomplete after provider quota was
exhausted following one call; fatal quota errors now stop queued uploads immediately, and incomplete
mixed-configuration results are never evaluated. The reproducible decision record is
`work/analysis/google-audio-new-models-screen-v1.json`.

The live OpenRouter transcription catalog was also diffed against the audit registry. Two new
families were source-verified on the same hard gate: Fish Audio Transcribe 1 produced 45/44 errors
(-2.27% word accuracy), and Grok STT 1.0 produced 65/44 (-47.73%) with Turkish drift and repeated
hallucinations. Production produced 10/44 errors. Both are rejected; the decision record is
`work/analysis/openrouter-new-stt-screen-v1.json`. OpenRouter model discovery now uses an explicit
`certifi` trust store, and packet caches require exact audio hash, model and language configuration.

A fresh source-verified confirmation screen also rejected the dedicated
`openai/gpt-4o-transcribe` and `mistralai/voxtral-small-24b-2507-stt` routes. They produced 41/44
and 28/44 errors respectively on calls 13 and 26, versus 10/44 for production. GPT-4o returned only
ten total words across 22.06 seconds of difficult telephony, and held-out pairwise fusion supplied
no wins for either candidate, so neither was expanded or promoted.

The distinct ElevenLabs `scribe_v2_realtime` WebSocket path is implemented for auditable model
screening with exact source/config cache checks, manual final commits and provider word timestamps.
On the two hard owner-Gold clips, forced `aze` scored 40/44 errors and auto language drifted to
Turkish at 55/44 errors. It added zero recoverable errors to the production-anchored selector
oracle and exposes no speaker diarization, so it is explicitly rejected from production.

Reproduce or extend the private Live screen with cached, source-ID-verified outputs:

```text
azcall-gemini-live-transcribe ../work/gold-review-targeted-v05-private \
  --output-dir ../work/provider-candidates/gemini35-live-transcribe-screen-v1 \
  --env-file ../.env --mode verbatim
```

Across production, direct Gemini 3.5, Soniox and Scribe candidates, an insertion-ignoring reference
word coverage oracle finds at least one exact candidate for 684/803 words (85.18%). This is not an
executable accuracy score: it ignores candidate insertions, sequencing and the fact that the system
does not know which candidate is correct. Only 13 current production errors had independently
supported alternative words under the guarded evidence rules. Reweighting the same providers cannot
honestly establish 85% production accuracy; reaching it requires materially independent acoustic
evidence or Azerbaijani call-center adaptation, then blind representative Gold validation.

The current `representative_speech_time_v1` v04 holdout samples 30 fixed 12-second clips across 16
source calls without reading STT text or model disagreement. The earlier targeted Gold contains
nine original source IDs; two are present among the current 18 full calls and are excluded in their
entirety, while the other seven full source audios are not present in this workspace. The remaining
16 calls receive one to three clips approximately proportional to source-call duration. Windows
contain at least 45% diarized speech. The resulting private packet contains 360 seconds with 82.50%
mean detected speech occupancy. It has no accuracy claim until two independent blind drafts are
complete and a third person adjudicates them. The cached production anchor is clipped and ready for
a zero-new-cost baseline evaluation; its text remains hidden in the review UI by default.

Start the local-only review UI and save all clips independently as `reviewer-a` and `reviewer-b`.
Revealing model candidates marks that draft as assisted and makes it ineligible for the production
Gold gate. The adjudication page uses `reviewer-c` for the final decision:

```powershell
python -m azcall.review_cli `
  ../work/gold-review-representative-v04-private `
  --host 127.0.0.1 `
  --port 8766
```

Audit every clipped WAV and cached prediction metadata independently of STT text. The current
representative packet passes signal gates and metadata checks for 30/30 clips, with 22 high- and 8
medium-speech-density clips:

```powershell
python scripts/audit_packet_audio.py `
  ../work/gold-review-representative-v04-private `
  --output ../work/analysis/representative-v04-packet-audio-audit.json
```

Speech density and signal gates verify coverage, not intelligibility or transcript accuracy. Those
claims still require the blind human Gold evaluation.

After all 30 adjudicated Gold clips are saved, evaluate the cached production anchor. Omitting
`--owner-reviewer` deliberately requires adjudicated production Gold; passing a single owner is a
provisional diagnostic only:

```powershell
python scripts/evaluate_representative_holdout.py `
  ../work/gold-review-representative-v04-private `
  ../work/gold-review-representative-v04-private/predictions/production-anchor
```

The evaluator identifies this packet as `representative_speech_time_holdout`, even though the WAVs
are physically clipped and the packet retains `targeted=true`. It must not be mislabeled as the
difficulty-enriched disagreement packet.

Additional Gold-held-out safeguards did not justify another production change. Tahmaz MMS-1B CTC
forced alignment was tested both as a whole-call and per-word acoustic rescorer; the archived
selector aggregate remained best at 215/803 errors. Its complete predictions are no longer present,
so this comparison is historical calibration evidence rather than a reproducible production
baseline. Freezing its 1B encoder and adapting only the CTC head by
original-call group produced 588/803 errors at the least damaging fixed setting, versus 582/803 for
the unadapted head. A source-verified rerun corrected an earlier invalid denominator for the Gemini
3.5 audio-aware adjudicator: one provider-timeout clip had been omitted. On the explicit 29/30 subset,
the adjudicator and production each produced 228/768 errors; leave-one-source-group-out fusion reached
223/768 errors (70.96%), with 6 clip wins, 20 ties and 3 losses. The operationally complete route fell
back to production on the missing clip and reached 239/803 errors (70.24%) versus production's 244/803.
Files and inline-audio transports both repeatedly timed out on the missing clip, so the route is
rejected. A later fail-fast retry with `gemini-3.7-flash` completed that exact 21-second clip in
5.44 seconds, but regressed from production's 16/35 word errors to 22/35, with eight insertions.
It is also rejected without a full paid run; the audit is
`work/analysis/owner-gold-gemini37-audio-adjudicator-call06-v1.json`. A separate learned acoustic
selector reached 222/803 errors. Even six-provider unanimous
words measured 84.13% source-group-held-out precision at 49.44% reference coverage, so that selective
score is not advertised as an 85% result. These routes remain diagnostic and cannot auto-promote text.

A current revision-pinned rerun of the May 2026 Tahmaz MMS adapter also failed the representative
four-call gate with 71/79 word errors (10.13% accuracy), while the active acoustic route produced
35/79 (55.70%) on the same audio. A newly identified Apache-2.0 independent family,
`OpenVoiceOS/dolphin-small-onnx`, was then run through its ESPnet AED ONNX export with explicit
`az-AZ`, int8 weights and `CPUExecutionProvider`. It produced 75/79 word errors (5.06% accuracy)
and 13/17 numeric errors, versus the acoustic route's 2/17 numeric errors. Default CoreML execution
returned blank token streams on this host; the pinned CPU runtime produced non-empty reproducible
output. Both candidates were stopped before a full packet run and are not enabled. Audit artifacts
are `work/analysis/representative-v04-tahmaz-wav2vec2-mms-1b-az-screen4-v1.json` and
`work/analysis/representative-v04-dolphin-small-onnx-int8-screen4-v1.json`.

Adding exact-token Soniox probability to support, agreement and selector-margin features did not
produce a stable acceptance gate. At a required 88% training precision, none of the nine
leave-one-source-out folds calibrated and the correct policy abstained on every word. Reducing the
training target to 85% calibrated only five folds; held-out precision fell to 76.10% at 19.80%
reference coverage. Provider confidence is therefore exposed as review evidence only, never as an
accuracy certificate. Until representative Gold supplies a valid threshold, measured ensemble
results mark every timed transcript segment for review instead of reporting zero text-risk regions.

A canonical scored-token residual audit found only one substitution repeated across multiple
original calls (`olun` versus `sağolun`), but no independent provider supported the correction.
It is therefore not applied as a lexical rewrite. Family-balanced token voting, with all Gemini
variants collapsed into one correlated family and numeric deletions forbidden, made no net Gold
improvement over the archived 215/803 aggregate. Candidate-only gap recovery also failed: two-family recovery added
seven errors and three-family recovery added one, while stricter settings made no change. No rule
from these diagnostics is enabled in production.

A Gold-accessible selector oracle was also measured over the six production candidates. Even a
non-deployable selector that reads the reference and chooses the best aligned candidate token
after the fact reaches only 81.57% micro word accuracy (148/803 errors), versus the historical
73.23% selector aggregate. This is a diagnostic ceiling, not a product score. It demonstrates that tuning the current
vote alone cannot honestly reach 85%; a materially independent acoustic candidate or new
domain-adapted training data is required. The reproducible report is
`work/analysis/selector-oracle-six-v1.json`.

The conservative text-only adjudicator was operationally hardened with an explicit certifi trust
store, bounded transient retries and credential-redacted failures. A fail-fast GPT-5.6 Sol Pro
screen over live production, Soniox v5, Scribe v2 and Gemini 3.7 made no changes and tied production
at 10/44 errors on calls 13 and 26, so a paid full run was not justified. Call 26 is separately
flagged for human re-adjudication: Soniox, Scribe and Gemini all support a spoken prefix omitted by
the provisional owner Gold. No deletion rule is learned from that conflict. The reports are
`work/analysis/owner-gold-gpt56-transcript-adjudicator-two-call-v1.json` and
`work/analysis/owner-gold-call26-acoustic-conflict-v1.json`.

A 2026-08-31 live OpenRouter audio-catalog refresh also screened the newly released Apache-2.0
Thinking Machines Inkling family through its paid endpoint. It completed calls 13 and 26 in 9.25
seconds for $0.00378065, but produced 31/44 errors versus production's 10/44; source-group-held-out
fusion worsened to 11/44. The free endpoint was intentionally avoided because it prohibits private
inputs and logs prompts and outputs. The discovery adapter now uses the same explicit certifi trust
store as runtime provider calls after the live refresh exposed its previous CA-chain failure.

A later current-catalog screen rejected `google/gemini-3.5-flash` and
`google/gemini-3.1-pro-preview` before a full run. On calls 13 and 26 their raw totals were 17/44 and
19/44 errors respectively, versus 10/44 for production; source-group-held-out pairwise fusion made
no changes. Both are useful corroborating evidence for the disputed opening of call 26, not safe
whole-transcript voters. `mistralai/voxtral-small-24b-2507` also failed closed on all four selected
clips because its audio-chat output exceeded the absolute transcript-density limit (136--585 words
for 9--21 seconds). Pairwise fusion now short-circuits exact duplicate candidates before ROVER, with
a clock-token regression test, so an explicit fallback cannot lose punctuation and appear worse
than its production anchor.

The next provider gate prioritizes systems with genuinely independent conversational Azerbaijani
acoustics. Allmaz Stentor documents Azerbaijani call-center speech, Azerbaijani/Russian
code-switching, native diarization and private-cloud deployment; Modulate Transcribe documents
Azerbaijani plus conversation/overlap-oriented batch and streaming APIs. Neither has a credential
or demo account in this workspace, and neither publishes a reproducible AzCall-domain WER, so both
remain unmeasured and disabled. When access is supplied, each must first pass the same 30-clip
source-ID audit, source-group-held-out fusion and promotion gate. AzReco's public `az-AZ` example is
not a fallback: it was last pushed in 2021, sends credentials and audio to a plain-HTTP endpoint,
documents no response schema, and fresh HTTP/HTTPS reachability probes both timed out.

Gladia is now also operationally staged, but not accuracy-approved. Its current documentation lists
Azerbaijani as `az`; the adapter pins the broad-language `solaria-1` model because `solaria-3` is
currently limited to English, French, German, Spanish and Italian. It uploads each source-verified
packet clip, requests two-speaker diarization, retains native word timestamps/confidence without
inventing operator/customer roles, validates the exact source/configuration cache, rejects excessive
transcript density and deletes the transient provider job by default. No `GLADIA_API_KEY` is present,
so no accuracy or production claim is made. Once a local key is available, run the fixed packet gate:

```text
azcall-gladia-stt --packet ../work/gold-review-targeted-v05-private \
  --output-dir ../work/provider-candidates/gladia-solaria1-forced-az-v1 \
  --env-file ../.env
```

AssemblyAI is staged under the same diagnostic-only contract. Its current highest-accuracy
Universal-3 Pro model does not support Azerbaijani, so the adapter pins only `universal-2` and
forces `language_code=az`; the returned `speech_model_used` and language must match or the result is
rejected. Native millisecond word timestamps and speaker letters are normalized, but roles and
overlap are never inferred from them. Exact source/config cache checks, density limits, ambiguous
async-create retry prevention and default transcript/audio deletion are covered by unit tests. No
`ASSEMBLYAI_API_KEY` is present, so this is readiness rather than an accuracy claim:

```text
azcall-assemblyai-stt --packet ../work/gold-review-targeted-v05-private \
  --output-dir ../work/provider-candidates/assemblyai-universal2-forced-az-v1 \
  --env-file ../.env
```

Rev AI is staged as another independent diagnostic candidate. The asynchronous API currently
lists Azerbaijani as `az` and returns word timestamps plus speaker-labelled monologues, but its
new Reverb model is English-only and Rev explicitly documents that the `transcriber` selector is
ignored for non-English requests. The adapter therefore forces `az` without claiming a Reverb
model pin, verifies provider-echoed source metadata and language, preserves native timing/speaker
evidence without inventing roles, prevents ambiguous job-create retries, enforces exact caches and
transcript-density limits, and deletes the provider job/media by default. No
`REVAI_ACCESS_TOKEN` is present, so accuracy remains unmeasured and the candidate stays disabled:

```text
azcall-revai-stt --packet ../work/gold-review-targeted-v05-private \
  --output-dir ../work/provider-candidates/revai-nonenglish-forced-az-v1 \
  --env-file ../.env
```

`LocalDoc/azerbaijani_asr` advertises about 328 hours and 345,643 clips, but it is not approved for
production AzCall training. A bounded local research pilot sampled 1,536 clips across 96 evenly
spaced corpus buckets, derived 144 filename source groups, and protected both private Gold packets
with exact audio hashes and source IDs. Three telephone transforms produced 4,191 train and 139
held-out examples. Encoder-only adaptation reduced held-out rendered-audio loss from 2.659933 to
0.589221 and improved the pinned LocalDoc base from 43.18% to 56.82% on owner-Gold calls 13 and 26.
Production scored 77.27% on the same calls; the research candidate repaired none of its ten wrong
aligned slots and harmed eight correct slots. The fail-fast gate therefore rejected a full packet
run, fusion and deployment.

A Gold-only acoustic follow-up kept the text decoder frozen and held out every original audio
source from its fold's training. The first two held-out groups were already decisive: production
made 31/107 errors (71.03% accuracy), while the adapted checkpoint made 68/107 (36.45%). It won no
clip, and cross-validated fusion produced one loss and no win. The run was stopped after five calls;
the partial audit is
`work/analysis/owner-gold-production-vs-localdoc-encoder-telephony-gold-source-cv-partial-v1.json`.
The 30 Gold clips remain evaluation/calibration evidence, not enough data for full encoder tuning.

The same uploaded data was labelled `CC-BY-NC-4.0` at revision
`8ea78cc6794cd7f4c117eac64650da83993430be` and the current card relabels it `CC-BY-4.0` without
documenting the audio sources or the authority for that licence change. It also provides only a
train split, and sampled material is read/instructional speech rather than telephony. Existing
LocalDoc checkpoints remain far below production on the hard call set. The corpus must remain
excluded from production unless its provenance and commercial redistribution rights are independently resolved;
its size alone is not evidence of an 85% production result.

Mozilla currently lists Common Voice Scripted Speech 26.0 Azerbaijani as a 37.48 MB CC0-1.0
archive and it may add speaker diversity to a later experiment. Current Common Voice releases are
available only through Mozilla Data Collective: its API requires a user-created bearer key and the
dataset terms must first be accepted in the web interface. No MDC credential or accepted access
record exists in this workspace, so AzCall has not downloaded or trained on it. Older third-party
mirrors are not substituted because Mozilla centralizes releases to honor contributor revocations.
This is an access-gated future candidate, not an accuracy result or a reason to alter production.

The public-data adaptation path is now executable without touching either private evaluation set.
An input JSONL row supplies `audio_path`, `text`, and a speaker/session-level
`source_group_id`; it may also supply the upstream `train` or `validation` split. The builder
downsamples every recording through an 8 kHz band limit, writes deterministic band-limited,
8-bit mu-law-companded, and 18 dB-SNR variants at Whisper's 16 kHz input rate, and keeps all
variants from one source group in one split. Dataset name, pinned revision, URL, license, input
fingerprint, transform fingerprint, and every rendered WAV hash are recorded. Owner Gold labels
are rejected. At least one protected annotation packet is mandatory, and matching private source
IDs or exact audio hashes stop the build before output is written.

```json
{"example_id":"public-0001","source_group_id":"speaker-or-session-17","audio_path":"audio/0001.wav","text":"Azərbaycan dilində mətn","split":"train","label_origin":"public_reference"}
```

Build a training set while protecting both current evaluation packets:

```text
python -m azcall.public_telephony_training_cli \
  --input-manifest ../work/public-training/input.jsonl \
  --output-dir ../work/public-training/telephony-v1 \
  --dataset-name google/fleurs --dataset-version 70bb2e84b976b7e960aa89f1c648e09c59f894dd \
  --dataset-license CC-BY-4.0 --dataset-url https://huggingface.co/datasets/google/fleurs \
  --protect-packet ../work/gold-review-targeted-v05-private \
  --protect-packet ../work/gold-review-representative-v04-private
```

The trainer validates the entire artifact again before importing a model. `--dry-run` performs no
model download and starts no training. `--device auto` selects CUDA/BF16 when available, stable
full-precision MPS on this Apple Silicon host, otherwise CPU. Model and processor defaults are
pinned to immutable Hugging Face revisions rather than `main`:

```text
python -m azcall.public_telephony_train_cli \
  --training-set ../work/public-training/telephony-v1 --dry-run

python -m azcall.public_telephony_train_cli \
  --training-set ../work/public-training/telephony-v1 \
  --output-dir ../work/training/whisper-small-public-telephony-v1 \
  --device auto --epochs 2 --batch-size 1 --gradient-accumulation 16
```

Training loss is not an accuracy result. The checkpoint remains ineligible for production until it
is frozen and passes the complete independently adjudicated representative WER, SA-WER, numeric,
tail, overlap, and diarization gates.

The pinned FLEURS acquisition/preparation command is also implemented:

```text
python -m azcall.fleurs_training_data_cli \
  --dataset-root ../work/datasets/fleurs-az-70bb2e84
```

It verifies the two TSV and two audio-archive SHA-256 values before safe-path extraction. The real
artifact contains 2,665 official train recordings (9.314 h) and 400 official dev recordings
(1.350 h). Five recordings above Whisper's 30-second input limit are explicitly excluded because
FLEURS provides no word timestamps with which to split their transcripts safely. The final protected
artifact therefore has 2,662 source train recordings rendered into 7,986 variants and 398 official
validation recordings, 8,384 WAVs total. It checked 85 protected source IDs and 60 private audio
hashes with zero overlap. Its fingerprints are
`ff266ac977b7cda59a2010012883c52d52252c8c2aa0c9cc60f8eec01c95ec66` for input and
`c3edfaf614a6e47986e86a554ba175fa4930388a596e8cdd82e72e33971d88c0` for transforms.

A separate public regression packet is restored from the unused official FLEURS test split at the
same pinned revision. Its `test.tsv` SHA-256 is
`af52eda6ba481ea2f33bdd740547d76b017954bc26787ef9d4259ba09c81fe37`; the 591,560,675-byte
audio archive SHA-256 is
`f2ef9ec467420e2accb50238c7747adc9532a3630a857f0edbe0929bf3c1f26d`. The deterministic
short/medium/long selection in `work/fleurs-test-telephony-gold-v1` contains 24 8 kHz clips and
227.28 seconds. Its manifest records the dataset revision, TSV digest and selection strategy. This
packet can detect broad read-speech regressions, but it cannot prove call-center or role accuracy.
The source-independence audit compared it with all 3,060 train/dev source recordings and found zero
exact audio-hash, original-filename or normalized-text overlaps. The content-addressed report is
`work/analysis/fleurs-training-test-overlap-audit-v1.json`.

An MPS full-model smoke train then updated all 240,582,912 parameters over eight train and four
validation examples, saved a checkpoint, and completed in 12.55 seconds with validation loss
1.634066. The full one-epoch run subsequently completed over 7,986 train examples and 398 held-out
dev examples in 11,505 seconds, with training loss 0.520698 and validation loss 0.489507. Its frozen
model fingerprint is `496c5345c8d8d18b2e4d6c8f95dd23de45d0a7cf0b53cb71a1de9178e80aa5a7`.

The checkpoint improved the pinned unseen 8 kHz FLEURS-test control from 198/370 base-model errors
(53.51% WER) to 122/370 errors (32.97% WER). This 20.54-point word-accuracy gain confirms that the
training procedure learned the public read-speech/telephony transform. It did not generalize to
real targeted call-center Gold: prompts off produced 894/803 errors (111.33% WER), and the fixed
public 17-term prompt produced 857/803 (106.72% WER), versus production's 244/803. Both
leave-one-original-source-group-out fusions worsened to 248/803. Prompts off lost 28/30 clips to
production; prompts on lost 27/30. The checkpoint is rejected for production, role and numeric
gates; the result demonstrates that FLEURS read speech is not sufficient call-center supervision.

A second public-only experiment joined FLEURS utterances into controlled two-speaker conversations,
added bounded overlap and telephone transforms, and kept original sources separated between train
and validation. One decoder-only epoch over 6,205 train examples reached validation loss 0.802668.
On the independent 8 kHz FLEURS test it produced 155/370 errors (58.11% word accuracy), better than
the pinned base model but below the earlier public adaptation. More importantly, it produced 47/44
errors on real owner-Gold calls 13 and 26, versus production's 10/44. The conversation checkpoint is
therefore rejected without a full private run.

A small research-only synthetic pilot then rendered twelve authored Azerbaijani call-center
dialogues with four ElevenLabs voices, mixed individual turns and conversations, and created 150
train plus 10 source-separated validation examples. Two decoder-only epochs reduced synthetic
validation loss from 1.841622 to 1.680626, proving that the checkpoint learned the generated data.
It did not learn real telephone acoustics: the same two-call owner-Gold gate produced 168/44 errors
and 182 hypothesis words, while production remained at 10/44. The checkpoint is rejected and cannot
enter production. Its source manifest marks the dataset research-only because the account tier and
commercial training rights could not be verified.

The next data gate is recorded in `experiments/telephony-data-acquisition-v1.json`. The preferred
commercial candidate is DataOcean `King-ASR-901`: 50 advertised hours from 53 speakers, captured as
8 kHz/16-bit telephone audio with advertised 95% transcript word accuracy. The listing is technically
well matched but requires a quote and does not publish sufficient license, consent or derivative-model
terms. AzCall has not contacted the vendor or purchased anything. If the user obtains a contract that
permits commercial ASR training and derivative production checkpoints, the existing
`public_telephony_training_cli` JSONL ingest, source/session split protection and private-Gold deny-list
can prepare it without a new training-data path.

Local checkpoint evaluation uses `scripts/run_transformers_whisper_candidate.py`. The runner now
defaults to CUDA/BF16 or stable MPS/CPU FP32, verifies each packet audio content ID, fingerprints
the actual model and processor files, and includes language/generation settings in one configuration
digest. A cached transcript is reusable only when both its audio source ID and this exact digest
match, preventing a new checkpoint written to the same directory from inheriting stale Gold scores.
Both the public FLEURS evaluator and owner-Gold pairwise evaluator additionally hash the exact
result set into their reports and retain the candidate configuration digests. A metric file is
therefore auditable against one packet manifest and one immutable set of predictions rather than
only a mutable directory name.

After the full checkpoint is frozen, evaluate the unseen public control first:

```text
python scripts/run_transformers_whisper_candidate.py \
  --model ../work/training/whisper-small-public-telephony-v1/best \
  --processor-model ../work/training/whisper-small-public-telephony-v1/best \
  --packet ../work/fleurs-test-telephony-gold-v1 \
  --output-dir ../work/provider-candidates/whisper-small-public-telephony-v1-fleurs-test \
  --device auto --dtype auto --language az \
  --license-status apache-2.0-base+cc-by-4.0-training-data

python scripts/evaluate_fleurs_benchmark.py \
  --packet ../work/fleurs-test-telephony-gold-v1 \
  --predictions ../work/provider-candidates/whisper-small-public-telephony-v1-fleurs-test \
  --label whisper-small-public-telephony-v1 \
  --output ../work/analysis/whisper-small-public-telephony-v1-fleurs-test.json
```

Then decode the complete targeted diagnostic packet into separate prompts-off and prompts-on
directories. The latter uses only the fixed public-domain term file, never Gold text. Its 17 terms,
public Kontakt sources, `gold_used=false` declaration and normalized prompt SHA-256
`7c8f6de8bcd82d786a4c6d4bfe368828895bbaa2c5de1e3d90d1d95ba01b8ef8` are recorded in
`experiments/public-domain-prompt-v1.provenance.json`:

```text
python scripts/run_transformers_whisper_candidate.py \
  --model ../work/training/whisper-small-public-telephony-v1/best \
  --processor-model ../work/training/whisper-small-public-telephony-v1/best \
  --packet ../work/gold-review-targeted-v05-private \
  --output-dir ../work/provider-candidates/whisper-small-public-telephony-v1 \
  --device auto --dtype auto --language az \
  --license-status apache-2.0-base+cc-by-4.0-training-data

python scripts/run_transformers_whisper_candidate.py \
  --model ../work/training/whisper-small-public-telephony-v1/best \
  --processor-model ../work/training/whisper-small-public-telephony-v1/best \
  --packet ../work/gold-review-targeted-v05-private \
  --output-dir ../work/provider-candidates/whisper-small-public-telephony-v1-prompt-v1 \
  --prompt-file experiments/public-domain-prompt-v1.txt \
  --device auto --dtype auto --language az \
  --license-status apache-2.0-base+cc-by-4.0-training-data
```

Each Gold directory is compared with `work/gold-production-api-v051-role-propagation-v1` through
`scripts/evaluate_owner_gold_pairwise.py`. Its leave-one-original-source-group-out fusion is the
diagnostic decision; the in-sample global-best result is never a promotion metric. Targeted Gold
can reject a candidate or justify representative review, but cannot promote it.

The pinned Menhior XLS-R 300M Azerbaijani checkpoint was also expanded from its two-call screen to
all 30 source-verified Gold clips. Its unadapted CTC head produced 677/803 errors (15.69% accuracy).
A leave-one-original-source-out head-only adaptation tied that result at one epoch and worsened to
680-705 errors at stronger fixed settings. This second CTC family confirms that 803 Gold tokens are
insufficient to adapt a weak read-speech encoder into a production telephony model.

The local telephony results are materially below the cloud ensemble: LocalDoc turbo measured
408/803 errors (49.19% micro accuracy), Whisper large-v3 451/803 (43.84%), Whisper turbo 493/803
(38.61%), and samil24 medium 548/803 (31.76%). The cached AlexAnoshka checkpoint has an incomplete
1.58 GB model blob and cannot be evaluated. These facts are recorded in `stt-candidates.json`;
vendor or model-card read-speech numbers do not override them.

The MIT-licensed `AMAImedia/NOESIS-Whisper3-1.6B-Large-Turbo-Darwin-99LANG-BF16` merge was checked
immediately after its 2026-08-28 release because its card lists Azerbaijani. On source-verified calls
13 and 26 it produced 94/44 word errors (213.64% WER), versus production's 10/44. Call 13 collapsed
to two words and call 26 repeated a hallucinated phrase; source-group-held-out fusion worsened to
56/44 errors. It is rejected without a full run and does not participate in production.

Meta Omnilingual ASR was also screened with the official `aze_Latn` language code. Both the v1 and
v2 300M CTC checkpoints measured 13.64% micro word accuracy on calls 13 and 26. The
language-conditioned `omniASR_LLM_300M_v2` improved to 38.64%, but the production route measured
77.27% on those same 44 reference words. The 300M LLM candidate took 52.248 seconds of CPU
inference for 22.06 seconds of audio. `omniASR_LLM_1B_v2` produced the same 27/44 aggregate error
count (38.64% accuracy), while taking 213.707 seconds for the same audio (RTF 9.69) with an 8.49 GiB
checkpoint. Since the 1B model supplied no aggregate gain and already exceeded a practical runtime
and memory envelope on this 16 GiB host, the 3B and 7B variants were not screened. The family is
not enabled.

The previously key-limit-blocked OpenRouter Gemini 3.6 Flash and Nemotron Omni audio routes were
retested after the account limit cleared. Gemini 3.6 measured 54.55% micro word accuracy on calls
13 and 26, while production measured 77.27% on the same 44 words. Nemotron returned only one word
per clip and measured 0.00%. Both are rejected without a full packet run; neither is enabled or
allowed to add correlated voting weight.

A fresh OpenRouter audio-catalog audit also screened newly available independent routes. GPT Audio
measured 52.27% and GPT Audio Mini 36.36% on the same two clips. Inkling and Inkling Small each
measured 35.48% on call 13, while MiMo v2.5 measured -16.13% and then returned no text on call 26.
Voxtral Small 24B hallucinated 585 words for each short clip; the candidate runner now applies a
fail-closed transcript-density gate and marks those rows failed instead of exposing them as usable
text. The same conservative `max(48 words, 6 words/audio-second)` absolute gate now rejects any
production provider result before ensemble selection. The existing 30-call production baseline has
zero violations and peaks at 3.02 words/audio-second, so the safeguard does not change its text.
Muse Spark remains unmeasured because the account requires an explicit 18+ attestation that AzCall
will not set automatically. None of these routes participates in production.

The pinned `ai-sage/GigaAM-Multilingual` 220M CTC model was screened because its acoustic encoder
was pretrained on 2M hours across 70+ languages and its published ASR results are strong on nearby
Kazakh, Kyrgyz and Uzbek. Azerbaijani is not in its decoder language set, and this transferred
poorly: it produced 44/44 errors (0.00% micro accuracy) on calls 13 and 26, versus 77.27% for the
production route. It returned an empty call_13 transcript and Uzbek-like text for call_26. The
pinned commit ran at 0.357 RTF on Apple MPS but is rejected without a full-set run.

The Apache-2.0 `menhior/wav2vec2-large-xls-r-300m-azeri-colab-main` checkpoint was then run at a
pinned revision with source-ID-verified audio and cache keys. Its model card reports 28.93% WER but
does not identify the training or evaluation datasets. On owner-Gold calls 13 and 26 it produced
31/44 errors (29.55% micro word accuracy), versus production's 10/44 errors (77.27%). A two-group
diagnostic fusion worsened the aggregate to 14/44 errors, so the one-word gain on the difficult
call 26 is not a safe correction signal. The model is rejected without a full 30-clip run.

TurkicASR was excluded before a full local screen: its official paper reports 75.9% WER (24.1%
word accuracy) for Azerbaijani Common Voice read speech in the best multilingual setup. That is
already far below the 69.61% production targeted-telephony baseline before accounting for the
read-speech-to-8-kHz-call domain shift.

The cached `tahmaz/qwen3-asr-azerbaijani-0.6b-ft` checkpoint was also re-evaluated after fixing its
text-only result schema. It measured 35.74% micro word accuracy on the 30 targeted clips. A second
offline decode covered all 70 Gold segments marked both intelligible and non-overlap: 179.317
seconds and 415 reference words. Segment-local decoding fell to 28.19% micro word accuracy, versus
70.84% for the production route on the same clear-speech reference stratum. The checkpoint is
therefore rejected both as a full-call voter and as a clear-window repair model.

`OpenMOSS-Team/MOSS-Transcribe-Diarize` was also rejected after its local owner-Gold screen shifted
Azerbaijani toward Turkish orthography and reached -61.54% word accuracy on the hard overlap clip.
It does not provide text or diarization evidence to production.

A bounded retail/banking glossary was tested without using any Gold text as prompt context. On the
same 30 clips, Gemini 3.5 role-aware baseline measured 66.50% micro word accuracy; the glossary run
measured 65.26%. It improved median accuracy from 63.05% to 65.48% and mean numeric accuracy from
81.31% to 85.06%, but reduced mean overlap accuracy from 21.30% to 12.11%. A second no-context pass
measured 65.38%, confirming material run-to-run variation. A three-pass medoid kept 66.50% micro
accuracy and raised median accuracy to 66.67%, but did not repair overlap. Gemini 3.7 glossary A/B
was exactly neutral on the five-clip screen (79 errors over 182 reference tokens in both variants).
Consequently, domain terms remain opt-in research context and are not a production default.

The text-consensus runner now reads role-aware transcript segments before the provider's raw JSON
response, and evaluation falls back to `transcript.text` when a text-only candidate has no segments.
These fixes prevent structured response syntax or an empty segment list from corrupting WER.

### Soniox async v5 benchmark

Soniox `stt-async-v5` is integrated as a production text candidate with strict Azerbaijani language
hints, speaker diarization and automatic remote file/job cleanup. The no-context clip run measured
65.26% micro word accuracy; the bounded domain context run measured 64.38%, so context is disabled
by default. Soniox joins the two Gemini anchor candidates and Scribe text, supplies word timing
and speaker IDs. The historical six-provider selector aggregate reached 73.23% on the targeted
hard set, but its complete prediction artefact is absent; the historical reproducible v0.5.1 route
was the 69.61% production API rerun documented above. Current v0.6.3 evidence is documented in
the production-route section.
The guarded numeric-anchor shadow reuses this same Soniox response without another API call. Its
source-group-held-out result is 70.24% text and 81.73% numeric accuracy, but it is not selectable
until independent Gold confirms the result.
The current account catalog confirms that `stt-async-preview`, v3 and v4 all alias to the same
`stt-async-v5`; they are not independent candidates and are not re-run as duplicate paid screens.
Cached packet results now fail closed unless provider, explicit model, language hints, diarization
setting and the full context fingerprint all match the requested run.
Configure `SONIOX_API_KEY` locally, then run:

```text
azcall-soniox-stt --packet ../work/gold-review-targeted-v05-private \
  --output-dir ../work/soniox/stt-async-v5 --env-file ../.env

azcall-review-eval ../work/gold-review-targeted-v05-private \
  --owner-reviewer reviewer-a --model "Soniox async v5" \
  --prediction-set "Soniox async v5=../work/soniox/stt-async-v5"
```

ElevenLabs fixed-two-speaker mode improved an earlier Scribe run from 56.41% to 58.78%. A fresh
exact source-verified text-only A/B measured 345/803 errors (57.04%) without keyterms. The fixed,
non-Gold 17-term production list reduced that to 342/803 (57.41%) and reduced numeric errors from
43/104 to 37/104. The complete live route already uses those 17 terms. A larger 49-term list built
from Kontakt's public catalog without reading Gold regressed a deterministic nine-source screen
from 99/247 to 102/247 errors, with zero wins, eight ties and one loss, so it is rejected. The
ElevenLabs HTTP client now uses an explicit certifi trust store, bounded transient retries and
credential-redacted errors. Scribe remains a text-only ensemble candidate; its speaker IDs are not
used. The archived selector aggregate reached 73.23%, while the complete historical v0.5.1 API
rerun reached 69.61%; both are superseded by the v0.6.3 route above. Soniox full-call context,
level normalization, pre-emphasis, SepFormer WHAMR and
SepFormer Libri2Mix were also rejected after Gold regression.

### Modulate multilingual candidate

The Modulate `velma-2-stt-batch` adapter is available only as a disabled benchmark candidate. It
uses the documented `az` language hint and native utterance-level speaker diarization. The
multilingual endpoint does not return word timestamps, so AzCall preserves utterance boundaries,
keeps business roles `unknown`, and never fabricates word alignment or overlap evidence. Packet
audio hashes, the endpoint/configuration digest, response text/utterance consistency, transcript
density and cached results all fail closed. Configure `MODULATE_API_KEY` locally, then run the
two-call screen before spending a full packet:

```text
azcall-modulate-stt --packet ../work/gold-review-targeted-v05-private \
  --output-dir ../work/provider-candidates/modulate-velma2-screen-v1 \
  --calls call_13 call_26 --env-file ../.env

python ../scripts/evaluate_owner_gold_pairwise.py \
  --packet ../work/gold-review-targeted-v05-private \
  --first ../work/gold-production-api-v051 \
  --second ../work/provider-candidates/modulate-velma2-screen-v1 \
  --call call_13 --call call_26 \
  --output ../work/analysis/owner-gold-production-modulate-screen-v1.json
```

No Modulate key is currently configured, so no accuracy claim exists and the candidate is not part
of `ProductionEnsembleEnhancer`.

## Local run

Install the package in an environment that has the dependencies listed in `pyproject.toml`, then run:

```text
azcall input.wav --segmentation-model model.onnx --embedding-model speaker.onnx --output result.json
```

The ASR and diarization models are intentionally not bundled. Enterprise deployments must version
and audit the selected models separately from the application source.

Supported ingestion is provided by PyAV and includes common WAV (PCM, A-law, μ-law), MP3,
M4A/AAC, FLAC and OGG files. Inputs are decoded locally to PCM16; arbitrary source sample rates
are resampled only inside the stage that requires a specific rate.

### Windows CUDA pilot

Install the optional CUDA runtime wheels in the same virtual environment and run CTranslate2 in
float16 mode:

```text
pip install .[gpu-windows]
azcall input.wav --segmentation-model model.onnx --embedding-model speaker.onnx \
  --device cuda --compute-type float16 --output result.json
```

The engine registers and preloads pip-installed cuBLAS/cuDNN DLLs without changing the machine-wide
PATH. On the nine supplied 8 kHz calls, turbo float16 used 65.625 seconds of ASR time for 1,517.056
seconds of audio (RTF 0.0433), an 11.81x ASR speedup over the measured CPU int8 run. The measured
`int8_float16` path was slower on the longest call and is not the recommended default.

A two-process smoke test on the same 8 GB GPU preserved 100% token agreement, decisions and quality
scores versus the single-worker results. The two calls took 43.603 seconds wall time versus 66.668
seconds serial (1.53x throughput), with 3,592/8,188 MB observed GPU memory. Start at two turbo
float16 worker processes per 8 GB device; increase only after a representative soak and p95 test.

### Adaptive Azerbaijani model route

The audited v0.4 route uses `LocalDoc/azerbaijani-whisper-turbo` as the primary model and full
`large-v3` only when the best primary attempt still has critical `LOW_WORD_CONFIDENCE`. The primary
model's published FLEURS result is useful candidate evidence, but the included call-center benchmark
is the deployment decision source. A short domain prompt did not repair the remaining weak call;
model fallback did.

The legacy three-call retry/repair audit is retained as negative evidence. Forced retry improved
the final decision in 0/3 calls; only one call selected the retry and its low-confidence ratio rose
from 22.79% to 27.14%. Selective repair selected a repaired pass for 2/3 calls but improved the
final decision in 0/3. The bounded glossary/hotword run cleared local confidence gates in 3/3 and
`large-v3` cleared them in 2/3, but neither result has private human gold, so neither is treated as
an accuracy claim or automatic promotion signal. The gold-calibrated cloud route above supersedes
these local experiments for text selection.

Prepare the Transformers checkpoint for `faster-whisper` with the reproducible converter:

```text
pip install .[gpu-windows,model-conversion]
azcall-prepare-model \
  --source-dir ../work/models/azerbaijani-whisper-turbo-source \
  --output-dir ../work/models/azerbaijani-whisper-turbo-ct2 \
  --quantization float16
```

The converter normalizes the checkpoint's tokenizer metadata and writes the required 128-mel
preprocessor configuration. Configure the worker with:

```text
AZCALL_WHISPER_MODEL=/models/asr/azerbaijani-whisper-turbo-ct2
AZCALL_FALLBACK_WHISPER_MODEL=large-v3
AZCALL_DEVICE=cuda
AZCALL_COMPUTE_TYPE=float16
```

On the nine local mono 8 kHz calls, v0.5 leaves all calls in review. The transcript text is unchanged
from the previous adaptive run, but 207 mono-overlap words and two diarization-gap words are no
longer forced onto one speaker. Overall, 2,336 of 2,545 word objects have unambiguous speaker
support. This 91.8% figure is attribution coverage, not ground-truth WER or role accuracy.

Regenerate the public dashboard from complete v0.5 strict outputs with `--live-only`; this prevents
an older public baseline from being selected as a current model candidate:

```text
python -m scripts.build_public_benchmark \
  --baseline ../public/data/benchmark.json \
  --result-dir ../work/experiments/v05-strict-attribution-all \
  --source live_pipeline_v0.5_strict \
  --live-only \
  --output ../public/data/benchmark.json
```

### Speaker-conditioned mono experiment

`scripts.run_speaker_conditioned` is an opt-in audit tool that reuses an existing diarization result,
decodes each mono speaker's windows separately and drops words whose diarized overlap is tied or
stronger for another speaker. It is deliberately not wired into normal pipeline selection and every
result sets `auto_promotion_allowed=false`.

Two window strategies were tested on the three calls with cross-model role flips or low role
confidence. Short windows degraded all three calls. A longer-context variant retained two accepted
statuses but changed no role mapping, did not improve the low-confidence call, disagreed on numeric
entities in 3/3 calls, increased risk duration on every call and removed 265 ambiguous words after
690.524 seconds of decoded audio. It is therefore rejected as a production default and kept only for
future adjudicated-gold experiments. The PII-free evidence is in
`outputs/AzCall-speaker-conditioned-experiment.json`.

### Consented operator voice enrollment

Mono calls can optionally resolve the operator side from a local, consented, single-speaker
enrollment clip instead of relying only on ASR lexical cues. This path excludes diarized overlap,
requires at least 6 seconds of detected enrollment speech and 6 seconds of clean query speech per
candidate, and fails closed unless cosine similarity is at least 0.65 with at least 0.12 margin over
the other speaker. Enrollment must be mono and cannot exceed 1% clipped samples.

```text
azcall call.wav \
  --operator-name "Expected operator" \
  --operator-enrollment operator-enrollment.wav \
  --segmentation-model segmentation.onnx \
  --embedding-model nemo_en_titanet_small.onnx \
  --output result.json
```

The biometric vector remains in memory and is never serialized into the result. A rejected or
unavailable match adds `OPERATOR_VOICE_MISMATCH`, leaves roles as `speaker_0`/`speaker_1`, and forces
`review_required`; it never silently falls back to promoting a weak role. On the supplied corpus, strict disjoint-time validation tested
12 speaker trials across 6 eligible calls with 12/12 accepted-correct selections and 0/6 cross-call
false accepts. Seven of nine calls, including the low-role-confidence call, have enough clean query
audio for external enrollment matching. This is acoustic consistency evidence, not human-labelled
role accuracy; see `outputs/AzCall-voiceprint-validation.json`.

### Cross-model consensus

`azcall-consensus primary.json secondary.json --output consensus.json` compares two results from
the same source without exporting transcript tokens. It fails closed unless both upstream results
are accepted, normalized token and role-token agreement clear their thresholds, the word-count
delta is bounded, and digit entities match exactly. A source hash mismatch is rejected.

The supplied nine-call turbo/large-v3 experiment produced only 59.9% mean token agreement and exact
digit sequences in 2/9 calls, so a larger model's confidence is not used to promote review results.
The consensus gate is a safety control, not a substitute for adjudicated WER/SA-WER/entity gold.

Regenerate the PII-free dashboard summary from complete domain and large-v3 result sets:

```text
python -m scripts.build_public_consensus \
  --benchmark ../public/data/benchmark.json \
  --domain-result-dir ../work/experiments/az-domain-turbo \
  --domain-result-dir ../work/experiments/az-domain-remaining \
  --large-result-dir ../work/experiments/large-v3-baseline \
  --large-result-dir ../work/experiments/large-v3-remaining \
  --output ../public/data/consensus.json
```

The builder re-evaluates current quality and role rules before aggregation and rejects incomplete
or duplicate call coverage. Its output contains no transcript content or caller identifiers.

For operator/customer attribution, three result files can be combined without exporting transcript
text:

```text
azcall-role-consensus \
  --prediction generic=call-generic.json \
  --prediction az-domain=call-az.json \
  --prediction large-v3=call-large.json \
  --output role-consensus.json
```

The gate selects only a strict majority mapping and requires the agreeing models to have at least
0.75 mean role confidence. A tie, insufficient majority or weak confidence returns
`review_required`. On the supplied nine calls this produced 7 unanimous mappings, 2 majority
mappings and 1 low-confidence review: 8/9 role mappings passed provisionally. This is role
stability, not measured diarization accuracy.

### Azerbaijani domain-model audit

The pinned `LocalDoc/azerbaijani-whisper-turbo` revision
`88bbcb59a5a37b4f73a394e431028691ab436b8a` was converted locally to CTranslate2 float16. The
checkpoint preparation helper normalizes Transformers 5 tokenizer metadata for the pinned 4.x/CT2
converter; no call audio is uploaded by this process.

The original v0.3 run returned 6 provisional accepts and 3 reviews at RTF 0.0519. Re-evaluating the
stored outputs with the current v0.4 role rules produces 7 provisional accepts and 2 reviews. Its
historical mean token agreement with generic turbo was only 58.4%, so it is not promoted on
confidence alone. The exact original audit is in
`outputs/AzCall-azerbaijani-model-benchmark.json`.

## Local private gold-review UI

Create a packet from two or more complete prediction sets. A model name may be repeated when its
results are split across directories:

```text
azcall-annotation-packet \
  --prediction-set generic=results/generic \
  --prediction-set az-domain=results/az-domain \
  --prediction-set large-v3=results/large-a \
  --prediction-set large-v3=results/large-b \
  --output work/gold-review-private

azcall-review work/gold-review-private
```

The same token-protected packet can drive the main dashboard's synchronized comparison panel.
Start the dashboard on port 3000, then open:

```text
http://localhost:3000/#calls
```

The dashboard obtains the loopback session automatically through an origin-restricted bootstrap
endpoint; no token or API address needs to be entered. Open Transcript Studio from a call's **Səs**
control in the benchmark. Audio responses support byte ranges, so transcript rows, risk intervals,
waveform positions and timeline tracks seek directly to their timestamps even on long calls.

For a smaller first-pass gold set, select only the highest-priority cross-model disagreement spans:

```text
azcall-annotation-packet \
  --prediction-set adaptive=results/adaptive \
  --prediction-set large-v3=results/large-v3 \
  --targeted-clips 30 \
  --max-clips-per-call 4 \
  --output work/gold-review-targeted-private
```

Each targeted WAV is a real PCM16 clip with retimed transcript, word, diarization and overlap
timestamps. Its manifest retains private source provenance while assigning a new content hash to
the clipped audio.

The packet pseudonymizes copied audio as `call_XX`, but it remains sensitive because it contains
raw audio, candidate transcripts and private copies of every evaluated prediction. Original local
file paths are replaced with `packet://call_XX`. Keep the packet outside version control and tenant exports. The review
server binds only to loopback, uses a random session token, has no external assets, and writes
schema-v2 draft gold JSON atomically under `gold/drafts/<annotator-id>/`; independent annotators do
not overwrite each other. A saved draft is restored automatically when the reviewer reopens a call,
and `/api/progress` reports per-reviewer and adjudicated completion counts. Empty intelligible segments, invalid roles, invalid time
ranges and incorrect overlap flags are rejected. Two independent reviewers and an adjudicator are
still required before production metrics are eligible.

A reviewer-specific loopback link may include a validated query such as
`&annotator=reviewer-b`. The UI selects that isolated draft namespace before loading the first call,
so reviewer B cannot accidentally edit reviewer A's files. This convenience does not relax the
blindness rule below.

Annotation is blind-first by default: model candidates are hidden until the reviewer explicitly
reveals them. Each draft records `annotation_provenance.workflow=blind_text_and_role_v2` and whether
model candidates were revealed. Revealed drafts remain available as assisted review evidence but
cannot be saved as production adjudicated gold. Only two independent hidden-candidate drafts produce
`double_blind_text_and_role_v2` provenance and a production-eligible evaluation.

After both reviewers finish, open **Adjudication** in the local UI. It reports normalized text,
speaker-attributed text, number and segment disagreement, then presents both drafts beside editable
final rows. It never chooses a human answer automatically. The adjudicator must be a third distinct
ID; accepted results are written atomically to `gold/adjudicated/call_XX.json` with a PII-free
comparison audit.

When all calls are adjudicated, evaluate one or more packet models with the same gold set:

```text
azcall-review-eval work/gold-review-private \
  --model generic --model az_domain --model large_v3
```

The evaluator also accepts the current human-readable production label and writes it under a
filesystem-safe hashed directory:

```text
azcall-review-eval work/gold-review-targeted-v05-private \
  --model "Production targeted / gold-calibrated ensemble v3"
```

The command fails closed and names missing synthetic call IDs until every gold file exists. It then
writes canonical manifests, per-call WER/CER/SA-WER/DER/JER metrics and an explicit promotion gate.
Packets marked `targeted=true` always return `diagnostic_only`, even when every metric threshold
passes, because cross-model disagreement clips are intentionally difficulty-enriched and are not a
representative call sample. Promotion requires a complete-call or separately designed representative
packet with the same blind provenance rules.
The gate requires overall micro WER ≤15% (at least 85% word accuracy), micro SA-WER ≤20%,
micro numeric entity error ≤5%, median WER ≤20%, p90 WER ≤25%, median SA-WER ≤20%, median
non-overlap WER ≤15%, median intelligible non-overlap WER ≤15%, p90 overlap WER ≤20%, p90
overlap SA-WER ≤20%, mean numeric entity error ≤5%, median non-overlap DER ≤10% and mean overlap
recall ≥80%. A missing metric, including a numeric metric when the packet contains no scored numeric
entity, fails the gate. Text-only candidates without timestamp alignment keep their overall WER but
receive no overlap, non-overlap or clear-speech score.

## Durable API and worker

`azcall-api` accepts authenticated multipart uploads, validates the audio, creates a tenant-scoped
durable job and returns `202`. `azcall-worker` claims queued jobs and runs the local models. The API
does not load the ASR model by default, so an API restart does not destroy queued work.
PBX retries can provide `X-Idempotency-Key`; the API stores only its tenant-scoped SHA-256 digest
and returns the existing job instead of processing a call twice.
Each claimed job carries a worker lease that is renewed by a heartbeat. Starting or scaling another
worker leaves active leases untouched; a call is recovered only after its previous worker's lease
expires. `AZCALL_WORKER_LEASE_SEC` defaults to 600 and
`AZCALL_WORKER_HEARTBEAT_SEC` defaults to 30.

Required API environment:

```text
AZCALL_TENANT_KEYS_JSON={"tenant-a":"upload-and-read-key"}
AZCALL_TENANT_PII_KEYS_JSON={"tenant-a":"separate-sensitive-result-key"}
AZCALL_TENANT_DATA_KEYS_JSON={"tenant-a":{"active":"v1","keys":{"v1":"base64-encoded-32-byte-key"}}}
AZCALL_STORAGE_DIR=/data
```

Required worker environment:

```text
AZCALL_SEGMENTATION_MODEL=/models/diarization/segmentation.onnx
AZCALL_EMBEDDING_MODEL=/models/diarization/speaker-embedding.onnx
AZCALL_SORTFORMER_ENABLED=true
AZCALL_SORTFORMER_MODEL=/models/diarization/sortformer-v2.1.nemo
AZCALL_SORTFORMER_ONSET=0.45
AZCALL_SORTFORMER_OFFSET=0.45
AZCALL_SORTFORMER_CONSERVATIVE_ONSET=0.55
AZCALL_SORTFORMER_CONSERVATIVE_OFFSET=0.45
AZCALL_SORTFORMER_RECOVERY_ONSET=0.35
AZCALL_SORTFORMER_RECOVERY_OFFSET=0.25
AZCALL_SORTFORMER_MIN_SPEECH_COVERAGE=0.5
AZCALL_SORTFORMER_MIN_SECOND_SPEAKER_SHARE=0.15
AZCALL_WHISPER_MODEL=/models/asr/azerbaijani-whisper-turbo-ct2
AZCALL_FALLBACK_WHISPER_MODEL=large-v3
AZCALL_DEVICE=cuda
AZCALL_COMPUTE_TYPE=float16
AZCALL_REQUIRE_VERIFIED_ROLES=true
AZCALL_REQUIRE_MEASURED_ROUTE=true
AZCALL_WORKER_LEASE_SEC=600
AZCALL_WORKER_HEARTBEAT_SEC=30
```

The overlap-aware Sortformer pass changes only speaker timing. Transcript words, timestamps and
verified operator/customer roles remain fixed. A single inference is postprocessed three ways: the
overlap-sensitive `0.45/0.45` result is accepted only when it does not add a turn or change the
active speaker set relative to the conservative `0.55/0.45` result. The `0.35/0.25` recovery can
extend diarization-only activity only when it preserves that speaker set and the exact turn count.
It never rewrites transcript words, word-level speaker attribution or roles. Source-ID-verified
development and disjoint-holdout evaluation produced nine improvements, nine ties and no per-call
regressions across text, speaker-attributed text, DER, non-overlap DER and overlap recall. The
established result remains final when that recovery guard fails or the optional model is unavailable.

With the measured-route requirement enabled, the normal route requires Gemini 3.7, Gemini 3.5,
Soniox async v5 and text-only Scribe v2, Soniox timing and measured ROVER. One explicit provider
safety abstention may use the separately validated guarded Scribe + Soniox route and is recorded as
`ready_with_guarded_provider_fallback`; any other incomplete route fails closed. The production
batch cache/exporter enforces the same distinction.

For true two-leg stereo PBX audio, submit the authoritative operator leg as multipart field
`operator_channel=0` or `operator_channel=1`. The pipeline verifies that the recording really has
separate stereo channels and fails the input contract if it does not.

For mono calls, enroll a consented operator once into the tenant-encrypted local registry:

```text
azcall-voiceprint enroll \
  --storage-dir /data \
  --tenant-id tenant-a \
  --operator-id agent-01 \
  --audio operator-enrollment.wav \
  --embedding-model /models/diarization/speaker-embedding.onnx \
  --consent-reference consent-ticket-123
```

Then submit calls with multipart field `operator_id=agent-01`. The API checks that the tenant owns
the voiceprint before accepting the upload; the worker decrypts the normalized vector only in
memory and rejects it if its embedding-model hash differs from the active model. `operator_id` and
`operator_channel` are mutually exclusive.

`GET /v1/jobs/{id}/result` is redacted by default and removes word tokens that could reconstruct a
multi-token phone/card number. It retains coarse, redacted `dialogue_turns` with
verified `operator`/`customer`, generic `speaker_N`, and `system` roles so the ordinary business
response remains speaker-aware without asserting an unproven identity. Raw
word timestamps require `include_pii=true` plus the tenant's separate `X-PII-API-Key`. Raw audio is
deleted after processing unless retention is explicitly enabled.

Worker result files use tenant-scoped AES-256-GCM envelopes. Tenant ID, job ID and key ID are bound
as authenticated additional data, so copying ciphertext across tenants or jobs fails closed. Key
rotation adds a new key ID and switches `active`; historical keys must remain in the keyring until
their result retention expires or the files are re-encrypted. Plaintext fallback is disabled in
environment-based startup. `AZCALL_ALLOW_LEGACY_PLAINTEXT_RESULTS=true` is a temporary read-only
migration switch and never enables new plaintext writes. Production should source the JSON from a
secret manager/KMS integration, not commit it or place it in an image.

The included root `compose.yaml` is a single-host pilot topology. Multi-host production should replace
SQLite with PostgreSQL or a managed queue and use object storage rather than a shared local volume.

## Gold evaluation

`azcall-eval prediction.json gold.json` reports WER, CER, speaker-attributed WER, Gold-time
overlap/non-overlap/clear-speech WER, numeric entity error rate, role-attributed DER/JER components,
missed speech, false alarm, speaker confusion and overlap recall. Clear speech means a Gold segment
marked both non-overlap and intelligible. The default 20 ms diarization grid excludes a 250 ms
collar around gold boundaries.

`azcall-eval-batch manifest.json --output metrics.json` produces call-count, mean, median and
nearest-rank p90 summaries without copying transcript text into the aggregate. Schema-v2 gold must
record two distinct annotators and an adjudicator before the output is marked
`production_eligible`. Draft or legacy annotations remain `provisional`; a production aggregate
rejects them unless `--allow-provisional` is explicitly supplied.

Use `gold-schema.example.json` and `gold-manifest.example.json` as the canonical templates. A gold
`source_id` must be the pipeline's lowercase hexadecimal content hash, which prevents filenames or
caller identifiers from leaking into evaluation exports and blocks prediction/gold mismatches.
