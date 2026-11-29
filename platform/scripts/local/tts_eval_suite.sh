#!/bin/zsh
# One-command TTS evaluation suite (see scripts/local/tts_eval_suite.py --help). Every model load (one synth_local.py
# call) takes the Apple-GPU lock itself, so do NOT wrap this script in with_mps_lock.sh (that would hold the GPU for the
# whole run, CPU scoring included; it is detected and does not deadlock). Scoring is CPU-only.
# Results: work/tts-eval/suite/<name>/report.md + leaderboard.md, and the run published to the owner's blind A/B.
#   scripts/local/tts_eval_suite.sh --name chatterbox-v4-ex05 --ckpt work/tts-eval/ckpt-az-t3-v4-best
#   scripts/local/tts_eval_suite.sh --name chatterbox-v4-product --ckpt work/tts-eval/ckpt-az-t3-v4-best --profile product
#   scripts/local/tts_eval_suite.sh --name voxcpm2-full --wavs work/tts-eval/voxcpm2-az-v1
#   scripts/local/tts_eval_suite.sh --self-test
set -e
cd "$(dirname "$0")/../.."
exec work/venvs/local-ai/bin/python -W ignore scripts/local/tts_eval_suite.py "$@"
