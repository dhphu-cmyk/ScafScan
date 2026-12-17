"""Library-coverage baseline (library baseline) and library-score input of the fourth network: coverage of each library
peak list (at least four peaks) by the query peaks within 1.5 ppm (dC) and 0.08 ppm (dH); superclass score = mean coverage of
its three best-covered entries."""
import inputs
inputs.install()
import numpy as np
from scipy.spatial import cKDTree

from simulator import SOLVENTS


class LibraryBaseline:
    def __init__(self, store, class_list, tol_c=1.5, tol_h=0.08):
        self.tol = np.array([tol_c, tol_h]); self.class_list = list(class_list)
        j_class = {s: j for j, s in enumerate(self.class_list)}
        self.tree, self.n, self.cls_name = {}, {}, {}
        for solv in SOLVENTS:
            P, C, N, L = [], [], [], []
            k = 0
            for t in store.ds:
                for a in ([t.gnn.get(solv)] + ([t.lit] if t.lit is not None else [])):
                    if a is None or len(a) < 4:
                        continue
                    P.append(a[:, :2]); C.append(np.full(len(a), k)); N.append(len(a)); L.append(j_class.get(t.sc, -1))
                    k += 1
            self.tree[solv] = (cKDTree(np.concatenate(P) / self.tol), np.concatenate(C))
            self.n[solv] = np.array(N); self.cls_name[solv] = np.array(L)

    def score(self, d, solv):
        tree, owner = self.tree[solv]
        matched = np.zeros(len(tree.data), dtype=bool)
        for x in tree.query_ball_point(d[:, :2] / self.tol, r=1.0, p=np.inf):
            matched[x] = True
        coverage = np.bincount(owner, weights=matched, minlength=len(self.n[solv])) / self.n[solv]
        out = np.zeros(len(self.class_list), dtype=np.float32)
        cls_name = self.cls_name[solv]
        o = np.lexsort((coverage, cls_name))
        cls_sorted, cov_sorted = cls_name[o], coverage[o]
        cuts = np.flatnonzero(np.diff(cls_sorted)) + 1
        for seg_l, seg_p in zip(np.split(cls_sorted, cuts), np.split(cov_sorted, cuts)):
            if len(seg_l) and seg_l[0] >= 0:
                out[seg_l[0]] = seg_p[-3:].mean()
        return out
