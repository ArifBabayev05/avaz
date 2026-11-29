#!/bin/zsh
# Move transcoded episodes (audio16/*.ogg) to Drive raw/sohbetgah/audio until every download is transcoded and uploaded.
cd ~/AzCallLocal/sohbetgah
while true; do
  rclone move audio16 gdrive:AzCall-backup/raw/sohbetgah/audio --include "*.ogg" --exclude "*.tmp.ogg" --min-age 1m --transfers 3 --drive-chunk-size 32M --stats 0 2>&1 | grep -v NOTICE
  if [ -z "$(ls audio)" ] && [ -z "$(ls audio16 | grep -v tmp)" ]; then echo "all uploaded $(date)"; break; fi
  sleep 60
done
