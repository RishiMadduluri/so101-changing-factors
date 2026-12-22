#!/bin/bash
# Waits for every clip and the hero shot, then builds site/demo.mp4 and its poster. Runs on its own, one program at a time.
cd "$(dirname "$0")/.."
for k in $(seq 1 2400); do
  ok=1; for i in $(seq 0 23); do [ "$(ls renders/clips/$i 2>/dev/null | wc -l)" -ge 150 ] || ok=0; done
  [ "$(ls renders/wall 2>/dev/null | wc -l)" -ge 241 ] || ok=0
  [ $ok = 1 ] && break; sleep 15
done
[ $ok = 1 ] || { echo "renders incomplete"; exit 1; }
sleep 5; nice .venv/bin/python -m ladder.video renders/story.json site/demo.mp4 && nice ffmpeg -v error -y -ss 12 -i site/demo.mp4 -frames:v 1 -q:v 2 site/poster.jpg && echo done
