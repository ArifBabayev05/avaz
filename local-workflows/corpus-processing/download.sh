#!/bin/zsh
cd ~/AzCallLocal/sohbetgah
/Users/arif/Desktop/Projects/AzCall/work/yt/venv/bin/yt-dlp -a round1.txt -f "bestaudio[ext=webm]/bestaudio" \
  --download-archive archive.txt -o "audio/%(id)s.%(ext)s" --no-playlist --sleep-interval 3 --max-sleep-interval 8 \
  --retries 10 --fragment-retries 10 --no-progress --print-to-file "%(id)s|%(duration)s|%(title)s" downloaded.txt
echo "DONE $(date)"
