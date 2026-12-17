"""Library-coverage baseline (library baseline) and the library-score input of the fourth network.

For each library entry (a peak list of one component, at least four peaks), the coverage is the fraction of its peaks that have a
query peak within 1.5 ppm (δC) and 0.08 ppm (δH). The score of a superclass is the mean coverage of its three best-covered entries.
Pipeline counterpart: pipeline/library_baseline.py and pipeline/simulator_deviation.py (library_scafscan).

Library file (JSON lines, gzip): one component per line,
  {"id": first InChIKey block or source id, "superclass": ..., "pathway": ..., "class": ...,
   "hsqc_pred": {"DMSO-d6": [[dC, dH, nH, nC], ...], "CD3OD": [...], "CDCl3": [...]},   # predicted peak lists
   "hsqc_lit": [[dC, dH, nH], ...],        # optional: literature-derived peak list (not in the released library)
   "hsqc_measured": [[dC, dH, I], ...]}    # optional: measured peak list, used for every solvent (not released)
Each of hsqc_pred[solvent], hsqc_lit and hsqc_measured is a separate library entry when it has at least four peaks.
"""
import gzip
import json

import numpy as np
from scipy.spatial import cKDTree

from .encoding import SOLVENTS

MIN_PEAKS = 4


def read_library(path):
    op = gzip.open if str(path).endswith(".gz") else open
    with op(path, "rt", encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


class LibraryBaseline:
    def __init__(self, records, superclasses, tol_c=1.5, tol_h=0.08):
        self.tol = np.array([tol_c, tol_h]); self.superclasses = list(superclasses)
        j_of = {s: j for j, s in enumerate(self.superclasses)}
        self.tree, self.n, self.cls = {}, {}, {}
        self.n_records = len(records)
        for sv in SOLVENTS:
            P, C, N, L = [], [], [], []
            k = 0
            for r in records:
                lists = [r.get("hsqc_pred", {}).get(sv), r.get("hsqc_lit"), r.get("hsqc_measured")]
                for a in lists:
                    if a is None or len(a) < MIN_PEAKS:
                        continue
                    a = np.asarray(a, dtype=np.float32)
                    P.append(a[:, :2]); C.append(np.full(len(a), k)); N.append(len(a)); L.append(j_of.get(r["superclass"], -1))
                    k += 1
            self.tree[sv] = (cKDTree(np.concatenate(P) / self.tol), np.concatenate(C))
            self.n[sv] = np.array(N); self.cls[sv] = np.array(L)

    @classmethod
    def from_file(cls, path, superclasses):
        return cls(read_library(path), superclasses)

    def score(self, peaks, solvent):
        """peaks: [n, >=2] array with δC, δH in the first two columns → [n_superclasses] scores."""
        if solvent not in self.tree:
            raise ValueError(f"library has no entries for solvent {solvent}")
        tree, owner = self.tree[solvent]
        hit = np.zeros(len(tree.data), dtype=bool)
        for x in tree.query_ball_point(peaks[:, :2] / self.tol, r=1.0, p=np.inf):
            hit[x] = True
        cov = np.bincount(owner, weights=hit, minlength=len(self.n[solvent])) / self.n[solvent]
        out = np.zeros(len(self.superclasses), dtype=np.float32)
        lab = self.cls[solvent]
        o = np.lexsort((cov, lab))
        lab_s, cov_s = lab[o], cov[o]
        cut = np.flatnonzero(np.diff(lab_s)) + 1
        for seg_l, seg_c in zip(np.split(lab_s, cut), np.split(cov_s, cut)):
            if len(seg_l) and seg_l[0] >= 0:
                out[seg_l[0]] = seg_c[-3:].mean()
        return out
