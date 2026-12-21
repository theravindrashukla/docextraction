"""Upload the two Table Transformer folders to a Hugging Face model repo (private by default).
usage:  hf auth login      (once, with a write token)
        python scripts/upload_models_to_hf.py YOUR_HF_NAME/docextract-models /path/to/models [--public]
Uploads tatr-tfl-v2 (without state.pt = training state) tatr-detection (without the duplicate pytorch_model.bin) and tfl-rec (scan text reader).
Download on another machine:  hf download YOUR_HF_NAME/docextract-models --local-dir /path/to/models ; export DOCEXTRACT_MODELS=/path/to/models"""
import sys
from huggingface_hub import HfApi

repo, models = sys.argv[1], sys.argv[2]
api = HfApi()
api.create_repo(repo, repo_type="model", private="--public" not in sys.argv, exist_ok=True)
for name, skip in (("tatr-tfl-v2", ["state.pt", "*.log"]), ("tatr-detection", ["pytorch_model.bin", ".cache/*"]), ("tfl-rec", ["*.log", "early.pt", "last.pt"])):
    api.upload_folder(folder_path=f"{models}/{name}", path_in_repo=name, repo_id=repo, repo_type="model", ignore_patterns=skip)
    print("uploaded", name)
