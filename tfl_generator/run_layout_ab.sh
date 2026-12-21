#!/bin/bash
cd "/home/ravindra/Desktop/New folder/tfl_generator"
export NO_LAYOUT_FIX=1
for n in sas10014 213172 cdisc; do
  ../venv_rocm64/bin/python -c "
import layout_eval as e
e.evaluate('$n','_nofix')" 2>&1 | grep -v "Load\|UNEXP\|^Key\|^---\|^$\|Notes\|LOAD" | cut -c1-250
done > ../real_test/plan_runs/eval_nofix.txt
echo fin >> ../real_test/plan_runs/eval_nofix.txt
