#!/bin/bash
# Cuts the README's looping clips out of the full video: the opening one, and one per shift.
cd "$(dirname "$0")/.."; V=video/so101-changing-factors.mp4; mkdir -p video/clips
gif() { nice ffmpeg -v error -y -ss "$1" -t "$2" -i $V -vf "fps=10,scale=$3:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=128:stats_mode=diff[p];[b][p]paletteuse=dither=bayer:bayer_scale=4:diff_mode=rectangle" -loop 0 "$4"; }
gif 2.5 16.3 760 video/intro.gif     # the wall of 56 attempts, then the first shift
t=391; for a in position camera rotation light colour payload calibration start; do gif "$(echo "scale=3; $t/30" | bc)" 5.8 720 video/clips/$a.gif; t=$((t + 174)); done
