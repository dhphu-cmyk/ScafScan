"""Locked ScafScan ensemble: three main networks and the network with library-score input, temperature-scaled.

z̄ = (mean of the three main networks + library-input network) / 2;  P = sigmoid(z̄ / T)
The intensity-share output is averaged in the same way after a softmax over 38 entries (36 superclasses, background, other).
Pipeline counterpart: pipeline/locked_model.py.
"""
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from .encoding import N_FEATURES, encode_peaks
from .library import LibraryBaseline
from .network import ScafScanNet

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODELS = ROOT / "models"
DEFAULT_LIBRARY = ROOT / "library" / "scafscan_component_library_predicted.jsonl.gz"


def md5(p):
    h = hashlib.md5()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def collate(xs, libs):
    n = max(len(x) for x in xs)
    X = np.zeros((len(xs), n, N_FEATURES), np.float32); M = np.ones((len(xs), n), bool)
    for i, x in enumerate(xs):
        X[i, :len(x)] = x; M[i, :len(x)] = False
    return torch.from_numpy(X), torch.from_numpy(M), torch.from_numpy(np.stack(libs))


class Ensemble:
    def __init__(self, models_dir=None, library_path=None, check_md5=True):
        d = Path(models_dir or DEFAULT_MODELS)
        lock_path = d / "scafscan_locked.json"
        if not lock_path.exists():
            raise FileNotFoundError(f"{lock_path} not found; run python download_weights.py first")
        self.lock = json.load(open(lock_path, encoding="utf-8"))
        self.superclasses = self.lock["vocabulary"]["superclasses"]
        self.T = float(self.lock["temperature"]); self.tiers = self.lock["intensity_share_tiers"]
        self.nets = []
        for role, info in self.lock["networks"].items():
            p = d / info["file"]
            if check_md5 and md5(p) != info["md5"]:
                raise ValueError(f"{p.name}: MD5 differs from the locked value {info['md5']}")
            ck = torch.load(p, map_location="cpu", weights_only=True)
            voc = ck["vocabulary"]
            net = ScafScanNet(len(voc["sc"]), len(voc["pw"]), len(voc["cl"]), ck["cfg"]["n_lib"])
            net.load_state_dict(ck["model"]); net.eval()
            assert voc["sc"] == self.superclasses
            self.nets.append((role, net, ck["cfg"]["n_lib"] > 0))
        lib = Path(library_path or DEFAULT_LIBRARY)
        if not lib.exists():
            raise FileNotFoundError(f"{lib} not found; run python download_weights.py first")
        self.library_path = lib
        self.library = LibraryBaseline.from_file(lib, self.superclasses)

    @torch.no_grad()
    def _forward(self, net, xs, libs, bs):
        out_sc, out_dg = [], []
        for i in range(0, len(xs), bs):
            X, M, L = collate(xs[i:i + bs], libs[i:i + bs])
            s, _, _, d = net(X, M, L if L.numel() else None)
            out_sc.append(s.float().numpy()); out_dg.append(torch.softmax(d.float(), -1).numpy())
        return np.concatenate(out_sc), np.concatenate(out_dg)

    def logits(self, peak_arrays, solvents, bs=64):
        """→ z̄ [n, 36], intensity share [n, 38], library scores [n, 36]."""
        xs = [encode_peaks(d, sv) for d, sv in zip(peak_arrays, solvents)]
        L = np.array([self.library.score(d, sv) for d, sv in zip(peak_arrays, solvents)], dtype=np.float32)
        zero = [np.zeros(0, np.float32)] * len(xs)
        main_z, main_d, lib_z, lib_d = [], [], None, None
        for role, net, uses_lib in self.nets:
            z, dg = self._forward(net, xs, list(L) if uses_lib else zero, bs)
            if uses_lib:
                lib_z, lib_d = z, dg
            else:
                main_z.append(z); main_d.append(dg)
        zbar = (np.mean(main_z, 0) + lib_z) / 2
        share = (np.mean(main_d, 0) + lib_d) / 2
        return zbar, share, L

    def predict(self, peak_arrays, solvents, bs=64):
        """→ P [n, 36] (calibrated superclass probabilities), intensity share [n, 38], library scores [n, 36]."""
        zbar, share, L = self.logits(peak_arrays, solvents, bs)
        return sigmoid(zbar / self.T), share, L
