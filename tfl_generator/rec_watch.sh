#!/bin/sh
# Second line of defence for the GPU: freeze the trainer if the hot spot passes 95 C, thaw it below 70 C.
pid=$1; s=$(echo /sys/class/drm/card*/device/hwmon/hwmon*/temp2_input | cut -d' ' -f1); frozen=0
while kill -0 "$pid" 2>/dev/null; do
  t=$(($(cat "$s")/1000))
  if [ $frozen = 0 ] && [ $t -ge 95 ]; then kill -STOP "$pid"; frozen=1; echo "watchdog: froze trainer at ${t} C"; fi
  if [ $frozen = 1 ] && [ $t -le 70 ]; then kill -CONT "$pid"; frozen=0; fi
  sleep 0.5
done
