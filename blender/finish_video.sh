#!/bin/bash
# Waits for every clip and the hero shot, then builds the video and the README's clips. Runs on its own, one program at a time.
cd "$(dirname "$0")/.."
for k in $(seq 1 2400); do
  ok=1; for i in $(seq 0 23); do [ "$(ls renders/clips/$i 2>/dev/null | wc -l)" -ge 150 ] || ok=0; done
  [ "$(ls renders/wall 2>/dev/null | wc -l)" -ge 241 ] || ok=0
  [ $ok = 1 ] && break; sleep 15
done
[ $ok = 1 ] || { echo "renders incomplete"; exit 1; }
sleep 5; mkdir -p video; V=video/so101-changing-factors.mp4
nice .venv/bin/python -m ladder.video renders/story.json renders/full.mp4 && nice ffmpeg -v error -y -i renders/full.mp4 -c:v libx264 -crf 24 -preset slow -pix_fmt yuv420p -movflags +faststart $V && ./blender/gifs.sh && echo done     # kept under 10 MB so GitHub can play it
