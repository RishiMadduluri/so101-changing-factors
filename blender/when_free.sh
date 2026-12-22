#!/bin/bash
# Runs a Blender command once the Mac has room: at least 30% memory free, load under 40, and no other Blender from this project. Low priority. Checks every 10 s.
L=/tmp/so101-shift-ladder.render.lock
until [ "$(memory_pressure | awk '/free percentage/ {print $5+0}')" -ge 30 ] && [ "$(sysctl -n vm.loadavg | awk '{print int($2)}')" -lt 40 ] && { mkdir $L 2>/dev/null || { ! kill -0 "$(cat $L/pid 2>/dev/null)" 2>/dev/null && rm -rf $L && mkdir $L 2>/dev/null; }; }; do sleep 10; done
echo $$ > $L/pid; trap 'rm -rf $L' EXIT; "$@"
