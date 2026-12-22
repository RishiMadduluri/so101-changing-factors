#!/bin/bash
# Runs a command only once the Mac has room: at least 35% memory free and load under 11. Checks every 20 s.
until [ "$(memory_pressure | awk '/free percentage/ {print $5+0}')" -ge 35 ] && [ "$(sysctl -n vm.loadavg | awk '{print int($2)}')" -lt 11 ]; do sleep 20; done
exec "$@"
