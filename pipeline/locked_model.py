"""Locked ScafScan model for the evaluation scripts.

data()        -> superclasses, temperature T, networks [(name, net, uses_library_scores)], library baseline
predict4()    -> superclass logits and intensity shares of one network
net(rows)     -> peak array from (dH, dC, I) rows
read_peaks()  -> (dH, dC, I) rows of a CSV peak list
filter_hsqc() -> impurity filter (mode "high"/"crude" for extracts, "pure" for isolated compounds)
run()         -> calibrated probabilities P and intensity shares of the ensemble for a list of peak arrays
check()       -> True when the weight files match the MD5 sums of models/scafscan_locked.json
The library baseline of the article combined the training store (predicted and literature-derived peak lists) with the measured
peak lists of the reference compounds; build it with simulator.ComponentStore and simulator_deviation.MeasuredStore. The released
component library (predicted peak lists only) can be used instead with SCAFSCAN_LIBRARY=<path to the .jsonl.gz file>.
"""
import inputs
inputs.install()
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from scafscan.encoding import peak_array, read_peak_csv  # noqa: E402
from scafscan.impurity_filter import filter_hsqc as _filter  # noqa: E402
from scafscan.library import LibraryBaseline as ReleasedLibrary  # noqa: E402

from evaluation_utils import ROOT, vocabulary  # noqa: E402
from train_stage1 import ScafScanNet, collate  # noqa: E402

MODELS = Path(os.environ.get("SCAFSCAN_MODELS", REPO / "models"))
NAMES = {"main_seed0": "m-s0", "main_seed1": "m-s1", "main_seed2": "m-s2", "library_input": "lib_input"}


def _md5(p):
    return hashlib.md5(Path(p).read_bytes()).hexdigest()


def lock():
    return json.load(open(MODELS / "scafscan_locked.json", encoding="utf-8"))


def check():
    k = lock()
    return all(_md5(MODELS / v["file"]) == v["md5"] for v in k["networks"].values())


def load_networks(dev=torch.device("cpu")):
    nets = []
    for role, v in lock()["networks"].items():
        ck = torch.load(MODELS / v["file"], map_location=dev, weights_only=True)
        voc = ck["vocabulary"]
        m = ScafScanNet(len(voc["sc"]), len(voc["pw"]), len(voc["cl"]), ck["cfg"]["n_lib"]).to(dev)
        m.load_state_dict(ck["model"]); m.eval()
        nets.append((NAMES[role], m, ck["cfg"]["n_lib"]))
    return nets


def data():
    sc = vocabulary()["sc"]
    lib_path = os.environ.get("SCAFSCAN_LIBRARY")
    if lib_path:
        library = ReleasedLibrary.from_file(lib_path, sc)
    else:
        from simulator import ComponentStore
        from simulator_deviation import MeasuredStore, library_scafscan
        library = library_scafscan(ComponentStore.from_store("train"),
                                   MeasuredStore.from_reference(ROOT / "results_reference/reference_labeled.jsonl"), sc)
    return sc, float(lock()["temperature"]), load_networks(), library


@torch.no_grad()
def predict4(model, xs, lib, bs=64):
    out = [[], []]
    for i in range(0, len(xs), bs):
        batch = [(x, b) + (np.zeros(1, np.float32),) * 4 for x, b in zip(xs[i:i + bs], lib[i:i + bs])]
        X, M, L = collate(batch)[:3]
        s, _, _, d = model(X, M, L if L.numel() else None)
        out[0].append(s.float().numpy()); out[1].append(torch.softmax(d.float(), -1).numpy())
    return [np.concatenate(o) for o in out]


def net(rows):
    return peak_array(rows)


def read_peaks(p):
    return read_peak_csv(p)


def filter_hsqc(rows, solvent, mode="crude"):
    return _filter(rows, solvent, {"high": "crude", "crude": "crude", "pure": "pure"}[mode])


def run(nets, library, ds_peaks, solvents, T):
    """Calibrated probabilities P and intensity shares of the ensemble for a list of peak arrays (one solvent per array)."""
    from train_stage1 import encode_peaks
    xs = [encode_peaks(d, s, False) for d, s in zip(ds_peaks, solvents)]
    lib = np.array([library.score(d, s) for d, s in zip(ds_peaks, solvents)], dtype=np.float32)
    r = {t: predict4(m, xs, list(lib) if nb else [np.zeros(0, np.float32)] * len(xs)) for t, m, nb in nets}
    zbar = (np.mean([r[f"m-s{i}"][0] for i in range(3)], 0) + r["lib_input"][0]) / 2
    share = (np.mean([r[f"m-s{i}"][1] for i in range(3)], 0) + r["lib_input"][1]) / 2
    return 1.0 / (1.0 + np.exp(-zbar / T)), share
