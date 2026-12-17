"""Predicted HSQC peak lists from the MANGROVE 1.1 dC and dH graph neural network predictors (inference only).
Requires the MANGROVE 1.1 code and models (https://doi.org/10.5281/zenodo.24691120) in SCAFSCAN_WORKDIR/assets/gnn
(or in the folder given by SCAFSCAN_GNN)."""
import inputs
inputs.install()
import os, sys
from pathlib import Path

os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")
GNN = inputs.require(Path(os.environ.get("SCAFSCAN_GNN", Path(os.environ.get("SCAFSCAN_WORKDIR", "workdir")) / "assets" / "gnn")),
                     "MANGROVE 1.1 code and models not found")
sys.path.insert(0, str(GNN))
import numpy as np
import torch
import dc_gnn as G
import dh_gnn as H


class HsqcGnn:
    def __init__(self, dev=None, count=None):
        if count:
            torch.set_num_threads(count)
        self.dev = torch.device(dev or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.nc = G.load_nets(f"{GNN}/dc_m0_best.pt,{GNN}/dc_m1_best.pt", self.dev)
        self.nh = H.load_nets(f"{GNN}/dh_h0_best.pt,{GNN}/dh_initial_best.pt", self.dev)

    @torch.no_grad()
    def predict(self, smiles, solvent="", batch=256):
        sid = G.solv_id(solvent)
        fs = []
        for s in smiles:
            try:
                fs.append(G.featurize(s))
            except Exception:
                fs.append(None)
        ok = [(f, sid) for f in fs if f is not None]
        dc = G.predict_classes(self.nc, ok, self.dev, bs=batch) if ok else []
        dh = H.predict_h(self.nh, ok, self.dev, bs=batch) if ok else []
        out, k = [], 0
        for f in fs:
            if f is None:
                out.append(None)
                continue
            c = [x for x, (a, t) in zip(dc[k], G.classes(f)) if x[1] > 0]
            ncar = [len(a) for a, t in G.classes(f) if t > 0]
            h = dh[k]
            k += 1
            if len(c) != len(h):
                out.append(None)
                continue
            out.append([(round(cc[0], 2), round(mix[0], 3), int(cc[1]), int(n)) for cc, mix, n in zip(c, h, ncar)])
        return out


if __name__ == "__main__":
    import time
    g = HsqcGnn()
    t = time.time()
    print(g.predict(["O=C(O)/C=C/c1ccc(O)c(O)c1"], "DMSO-d6"))
    print(f"{time.time() - t:.2f}s")
