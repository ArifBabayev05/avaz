# King-ASR-901 procurement and evaluation request

Subject: Commercial ASR training license and evaluation sample request — King-ASR-901

Hello DataOcean AI team,

We are evaluating `King-ASR-901 — Azerbaijani Conversational Speech Recognition Corpus
(Telephone)` for a commercial Azerbaijani call-center speech-to-text system. Before purchase,
please provide a written quote and confirm the following points in the contract or license.

## Required rights

1. Commercial use for training and fine-tuning automatic speech-recognition models.
2. The right to create, retain, deploy and commercially use derivative model checkpoints.
3. The right to run those derivative checkpoints in cloud and on-premise production systems.
4. Whether attribution, usage reporting, seat limits, geography limits, expiry or royalties apply.
5. Whether internal contractors may process the corpus under our confidentiality controls.
6. The restrictions, if any, on retaining model checkpoints after the dataset license ends.

We do not need the right to redistribute the source audio or transcripts. Please distinguish source
data redistribution restrictions from derivative-model deployment rights.

## Data rights and privacy

Please provide documentation that the vendor has the necessary speaker consent and data rights for
commercial machine-learning training. Confirm whether the corpus contains personal data or other
sensitive metadata, what anonymization was applied, and whether any jurisdiction or data-residency
restriction applies.

## Technical inventory

Please confirm and document:

- total usable speech hours excluding leading/trailing silence;
- recording and conversation count;
- 53-speaker identity/session metadata and whether a speaker appears in multiple conversations;
- WAV encoding, sample rate, channel count and bit depth;
- transcript file format, text normalization rules and Azerbaijani alphabet/encoding;
- speaker-turn, channel, timestamp, overlap, noise and scenario annotations, if available;
- train/dev/test split provenance and whether speakers or sessions overlap across splits;
- transcript quality-control method behind the advertised 95% word accuracy;
- exact checksums and a complete file manifest supplied with delivery.

## Evaluation sample

Before purchase, please provide a contractually permitted evaluation sample containing at least 30
minutes across no fewer than 10 speakers and multiple conversations. The sample should include its
reference transcripts and the same metadata schema as the full corpus. We will use it only for an
internal source-isolated ASR benchmark and will not redistribute it.

Please confirm whether we may publish only aggregate, transcript-free benchmark metrics such as WER,
speaker-attributed WER and real-time factor. No source audio, transcript text or speaker identity will
be published.

## Commercial quote and delivery

Please include:

- license price and payment terms;
- permitted legal entities, users and deployment environments;
- delivery method and expected delivery date;
- support/contact route for corrupted or missing files;
- update/correction policy for transcript defects;
- a copy of the proposed data license, DPA and any acceptable-use terms before payment.

Our purchase decision requires explicit written permission for commercial ASR training and
commercial deployment of derivative model checkpoints. A generic “research use” or “internal use”
license will not be sufficient.

Thank you.

---

## Internal acceptance note — do not send

Do not upload any private AzCall audio with the initial request. Do not accept a sample through an
unapproved public link. Before download, archive the signed terms, verify the vendor identity, create
a dedicated encrypted storage location and record all supplied file hashes. The received sample must
pass `telephony-data-acquisition-v1.json` acceptance requirements before any model training begins.
