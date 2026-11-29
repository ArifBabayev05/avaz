#!/bin/zsh
# start the Mac round-2 YouTube downloader once post_label_sohb.sh has its tars (scoring started) - the uplink/downlink
# is needed for the critical path first
until pgrep -f "score_clips.py" >/dev/null || ! pgrep -f post_label_sohb.sh >/dev/null; do sleep 60; done
exec /Users/arif/Desktop/Projects/AzCall/work/venvs/local-ai/bin/python ~/AzCallLocal/sohbetgah/mac_round2.py
