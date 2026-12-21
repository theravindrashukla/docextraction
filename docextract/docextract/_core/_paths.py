"""Where models and small data files live. Nothing is read from the current folder.
Models (big, not shipped in the package):  env DOCEXTRACT_MODELS  or  docextract.configure(models_dir=...)
  needs  <models>/tatr-tfl-v2  (table structure), <models>/tatr-detection  (table finder), <models>/tfl-rec/best.pt  (scan text reader, scan route only)
Data files (small .pkl rule models) are shipped inside the package folder."""
import os

HERE = os.path.dirname(os.path.abspath(__file__))
_models = [None]


def set_models(path):
    _models[0] = os.path.abspath(path) if path else None


def models_dir():
    p = _models[0] or os.environ.get("DOCEXTRACT_MODELS")
    if not p:
        raise RuntimeError("Model folder not set. Set env DOCEXTRACT_MODELS=/path/to/models or call docextract.configure(models_dir=...).")
    return p


def model(name):
    return os.path.join(models_dir(), name)


def data(name):
    return os.path.join(os.environ.get("DOCEXTRACT_DATA", HERE), name)
