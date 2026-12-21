#!/bin/bash
cd "/home/ravindra/Desktop/New folder/tfl_generator"
for n in 205021 201097 cdisc sas10014 sam40008 213172; do
  ../venv_rocm64/bin/python -c "
import layout_eval as e
e.evaluate('$n','_fix')" 2>&1 | grep -v "Load\|UNEXP\|^Key\|^---\|^$\|Notes\|LOAD" | cut -c1-250
done > ../real_test/plan_runs/eval_fix.txt
echo fin >> ../real_test/plan_runs/eval_fix.txt
