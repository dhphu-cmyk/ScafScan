"""Shared helpers: working directory (SCAFSCAN_WORKDIR), fixed mixture sets, label vocabulary, label matrices and
per-superclass AUPRC (average precision)."""
import inputs
inputs.install()
import gzip, json, os, pickle
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score

ROOT = Path(os.environ.get("SCAFSCAN_ROOT", os.environ.get("SCAFSCAN_WORKDIR", "workdir")))


def load_set(name):
    with gzip.open(ROOT / f"sets/{name}.pkl.gz", "rb") as f:
        return pickle.load(f)


def vocabulary():
    """Label vocabulary {"sc": superclasses, "pw": pathways, "cl": classes}: vocabulary.json of the working directory (written by
    build_fixed_sets.py) or, when it is absent, the vocabulary stored with the released weights (models/scafscan_locked.json)."""
    p = ROOT / "vocabulary.json"
    if not p.exists():
        lock = Path(os.environ.get("SCAFSCAN_MODELS", Path(__file__).resolve().parents[1] / "models")) / "scafscan_locked.json"
        if lock.exists():
            v = json.loads(lock.read_text(encoding="utf-8"))["vocabulary"]
            return {"sc": v["superclasses"], "pw": v["pathways"], "cl": v["classes"]}
    return json.loads(p.read_text(encoding="utf-8"))


def label_matrix(ds, class_list, key="sc"):
    idx = {s: i for i, s in enumerate(class_list)}
    Y = np.zeros((len(ds), len(class_list)), dtype=np.int8)
    for r, h in enumerate(ds):
        for s in h[key]:
            if s in idx:
                Y[r, idx[s]] = 1
    return Y


def auprc(Y, S, class_list, min_positive=20, only_classes=None):
    out = {}
    for j, s in enumerate(class_list):
        if only_classes is not None and s not in only_classes:
            continue
        y = Y[:, j]; sc = S[:, j]
        if y.sum() < min_positive or y.sum() == len(y) or np.all(np.isnan(sc)):
            continue
        ok = ~np.isnan(sc)
        out[s] = float(average_precision_score(y[ok], sc[ok]))
    return out


def summarize(d, name=""):
    v = list(d.values())
    return {"name": name, "n_classes": len(v), "auprc_macro": float(np.mean(v)) if v else None}
