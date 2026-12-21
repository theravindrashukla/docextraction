#!/bin/bash
# Parse the remaining test pages with local MinerU, keeping the GPU cool.
cd "/home/ravindra/Desktop/New folder" || exit 1
export MINERU_TELEMETRY_DISABLED=1
M=./venv_mineru/bin/mineru
s=$(echo /sys/class/drm/card1/device/hwmon/hwmon*/temp2_input)
temp() { echo $(($(cat $s)/1000)); }
$M server start 2>&1 | tail -2
(   frozen=0
    while :; do
      t=$(temp)
      if [ $frozen = 0 ] && [ $t -ge 95 ]; then pkill -STOP -f "venv_mineru/bin"; frozen=1; echo "watchdog: froze at $t C"; fi
      if [ $frozen = 1 ] && [ $t -le 70 ]; then pkill -CONT -f "venv_mineru/bin"; frozen=0; fi
      sleep 0.5
    done ) &
watch=$!
n=0; start=$(date +%s)
for f in real_test/mineru/*.pdf; do
  b=$(basename "$f" .pdf); o="real_test/mineru/out/$b.md"; [ -s "$o" ] && continue
  while [ $(temp) -gt 75 ]; do sleep 5; done
  timeout 700 $M parse "$PWD/$f" --tier standard --wait 600 -o "$PWD/$o" >/dev/null 2>&1 || echo "failed $b"
  n=$((n+1)); [ $((n%20)) = 0 ] && echo "$n done $(( $(date +%s)-start ))s"
done
echo "total $n in $(( $(date +%s)-start ))s"
kill $watch
pkill -CONT -f "venv_mineru/bin"
$M server stop 2>&1 | tail -1
cd tfl_generator && PYTHONWARNINGS=ignore ../venv_rocm64/bin/python mineru_eval.py score ../real_test/mineru 2>&1 | grep -v amdgpu | tee ../real_test/mineru_eval.txt
