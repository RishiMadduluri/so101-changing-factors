#!/bin/bash
# Renders every clip in renders/story.json with a few Blender processes at once; finished frames are skipped.   blender/render_clips.sh [processes]
cd "$(dirname "$0")/.."
python3 - <<'P' | xargs -P "${1:-1}" -L 1 blender/when_free.sh nice /Applications/Blender.app/Contents/MacOS/Blender -b -P blender/studio.py -- renders/clips.npz > renders/blender.log 2>&1
import json
R = dict(light=(1, .85, .7, .6, .5, .35, .2), colour=(6500, 5000, 4000, 3200, 2600, 2100, 1700))
for s in json.load(open("renders/story.json"))["scenes"]:
    for p in s.get("panels", []):
        x = R.get(s["axis"], [0] * 7)[p["rung"]]; print(p["frames"], f"run={p['run']}", "shot=three frames=0:450:3 size=580x520 samples=32", *([f"light={x}"] if s["axis"] == "light" else [f"kelvin={x}"] if s["axis"] == "colour" else []))   # no trailing space: xargs would join the next line
P
