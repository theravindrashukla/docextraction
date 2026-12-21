cd "/home/ravindra/Desktop/New folder/tfl_generator"
export PYTHONWARNINGS=ignore OMP_WAIT_POLICY=PASSIVE
P=../venv_rocm64/bin/python
TFL_READER=../models/tfl-rec/best.pt OMP_NUM_THREADS=2 $P -u gap_ocr_data.py --num 1500 --test 200 --workers 6 > ../models/gap_ocr_data.log 2>&1 || exit 1
cat ../tfl_gap_ocr/quality.json; echo
$P drop_overlaps.py ../tfl_gap_ocr
$P review_data.py ../tfl_gap_ocr 2>&1 | grep -v amdgpu | tee ../models/review_gap_ocr.txt
grep -q "checks failed" ../models/review_gap_ocr.txt && { echo STOPPED: review failed; exit 1; }
for v in "--ocr --no-vision" "--ocr --pubtables --no-vision"; do
  echo "== train $v" | tee -a ../models/train_gap.log
  $P -u gap_model.py train $v --device cpu 2>&1 | grep -v amdgpu | tee -a ../models/train_gap.log | tail -8
done
export OMP_NUM_THREADS=6
echo "== real pages, degraded scans"
$P -u eval_gap.py --skip-text --reader ../models/tfl-rec/best.pt 2>&1 | grep -v amdgpu | tee ../real_test/eval_gap_scan.txt
for s in rules gap_model_ocr_novision.pkl gap_model_pt_ocr_novision.pkl; do
  echo "== MinerU's pages, our pipeline, $s"
  $P -u mineru_eval.py ours ../real_test/mineru $s 2>&1 | grep -v amdgpu | tee ../real_test/ours_vs_mineru_$s.txt
done
