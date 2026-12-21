"""Copy the working modules from the development folder (tfl_generator/) into the package and make them package-safe:
  - flat imports ('import running') become relative imports ('from . import running'), so module names never clash with your project
  - model / data paths go through docextract/_core/_paths.py (env DOCEXTRACT_MODELS, DOCEXTRACT_DATA)
usage: python scripts/sync_from_dev.py /path/to/tfl_generator"""
import os, re, shutil, sys
SRC = os.path.abspath(sys.argv[1] if len(sys.argv) > 1 else "../tfl_generator")
DST = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "docextract", "_core")
MODS = ["columns", "convert_input", "despace", "digital_path", "doc_extract", "figure_text", "figure_vector", "gap_model", "gap_ocr_data",
        "junk", "layout_check", "leftovers", "numlabel", "office_post", "pdf_words", "pipeline", "rec_common", "rec_infer", "running", "scan_layer",
        "table_post", "tatr_extract", "text_fmt", "train_structure"]
DATA = ["digital_model.pkl", "gap_model.pkl", "gap_model_novision.pkl", "gap_model_ocr_novision.pkl", "gap_model_pt.pkl",
        "gap_model_pt_novision.pkl", "gap_model_pt_ocr_novision.pkl"]
os.makedirs(DST, exist_ok=True)
for m in MODS:
    s = open(os.path.join(SRC, m + ".py")).read()
    def imp(mo):
        ind, name, alias = mo.group(1), mo.group(2), mo.group(3)
        return f"{ind}from . import {name}" + (f" as {alias}" if alias else "")
    s = re.sub(r"^(\s*)import (%s)(?: as (\w+))?\s*$" % "|".join(MODS), imp, s, flags=re.M)
    s = re.sub(r"^(\s*)from (%s) import " % "|".join(MODS), lambda mo: f"{mo.group(1)}from .{mo.group(2)} import ", s, flags=re.M)
    s = s.replace('import scan_layer, tempfile', 'from . import scan_layer\n        import tempfile')
    s = s.replace('t.Extractor("../models/tatr-tfl-v2", "cpu")', 't.Extractor(_paths.model("tatr-tfl-v2"), "cpu")')
    s = s.replace('open("digital_model.pkl", "rb")', 'open(_paths.data("digital_model.pkl"), "rb")')
    s = s.replace('"../models/tatr-detection"', '_paths.model("tatr-detection")')
    s = s.replace('os.path.join(HERE, "../models/tatr-tfl-v2")', '_paths.model("tatr-tfl-v2")')
    s = s.replace('os.path.join(os.path.dirname(os.path.abspath(__file__)), "../models/tfl-rec/best.pt")', '_paths.model("tfl-rec/best.pt")')
    s = s.replace('"../models/tatr-structure"', '_paths.model("tatr-structure")')
    if "_paths." in s:
        s = re.sub(r"^((?:import|from) .*\n)", r"\1", s, count=1)
        s = s.replace("\nimport ", "\nfrom . import _paths\nimport ", 1) if "\nimport " in s else "from . import _paths\n" + s
    open(os.path.join(DST, m + ".py"), "w").write(s)
for d in DATA:
    shutil.copy(os.path.join(SRC, d), os.path.join(DST, d))
print("synced", len(MODS), "modules,", len(DATA), "data files")
