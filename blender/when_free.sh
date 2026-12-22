#!/bin/bash
# Runs a command only once the Mac has room: at least 25% memory free, load under 14 and no other Blender running. Checks once a minute.
until [ "$(memory_pressure | awk '/free percentage/ {print $5+0}')" -ge 25 ] && [ "$(sysctl -n vm.loadavg | awk '{print int($2)}')" -lt 14 ] && ! pgrep -f "MacOS/Blender" >/dev/null; do sleep 60; done
exec "$@"
