# Models

| model | where | job | note |
|---|---|---|---|
| Table Transformer fine-tuned (`tatr-tfl-v2`) | `models_dir` | table structure (rows/columns) | layout only, CPU |
| Table Transformer detection (`tatr-detection`) | `models_dir` | find table boxes | CPU |
| `digital_model.pkl` | package | classifier used when finding the table area on digital pages | scikit-learn |
| `gap_model*.pkl` | package | learned column splitters; **not used by default** (hand-written column rules were better) | kept for experiments |
| RapidOCR (onnx) | pip `rapidocr-onnxruntime` | text of scanned pages | CPU |
| `tfl-rec/best.pt` | `models_dir` | our text recogniser (CRNN) for **scanned** pages; with RapidOCR's box detector | needed for the scan route; not needed for digital PDFs |

No LLM. Granite-docling / MinerU / LoRA scan models in the development `models/` folder are experiments and are **not** used by the package.
Model files are not copied into the package (about 660 MB for the two Table Transformer folders).
