import sys, torch, pymupdf
sys.path.insert(0, "."); import tatr_extract as t
from transformers import AutoImageProcessor, TableTransformerForObjectDetection
proc = AutoImageProcessor.from_pretrained("../models/tatr-detection")
m = TableTransformerForObjectDetection.from_pretrained("../models/tatr-detection").eval()
pdf, pages = sys.argv[1], [int(x) for x in sys.argv[2].split(",")]
doc = pymupdf.open(pdf)
for n in pages:
    cap, img, words = t.page_words(doc[n-1], 150, False)
    with torch.no_grad(): out = m(**proc(images=img, return_tensors="pt"))
    r = proc.post_process_object_detection(out, threshold=0.7, target_sizes=[img.size[::-1]])[0]
    print(n, img.size, [(m.config.id2label[int(l)], [round(float(x)) for x in b], round(float(s), 2)) for s, l, b in zip(r["scores"], r["labels"], r["boxes"])])
