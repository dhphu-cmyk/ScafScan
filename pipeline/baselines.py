"""Stage 1 baselines on the simulated validation and development sets: superclass frequency, diagnostic HSQC regions of an
in-house extract-fingerprinting workflow (region tables in SCAFSCAN_REGION_TABLES), library baseline and a multilayer perceptron
on binned HSQC images."""
import inputs
inputs.install()
import os
import csv, json, time
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from evaluation_utils import ROOT, auprc, label_matrix, load_set, summarize, vocabulary
from simulator import SOLVENTS, ComponentStore, Background, simulate_mixture

OUT = ROOT / "baselines"
REGION_TABLES = Path(os.environ.get("SCAFSCAN_REGION_TABLES", "region_tables"))
MAP_REGION = {
    "triterpene_steroid": ["Triterpenoids", "Steroids"], "flavonoid": ["Flavonoids"], "coumarin": ["Coumarins"],
    "iridoid": ["Monoterpenoids"], "alkaloid": ["Tyrosine alkaloids", "Tryptophan alkaloids", "Nicotinic acid alkaloids",
                                                "Anthranilic acid alkaloids", "Ornithine alkaloids", "Lysine alkaloids",
                                                "Pseudoalkaloids (transamidation)", "Histidine alkaloids"],
    "hydroxycinnamic": ["Phenylpropanoids (C6-C3)"], "hydroxybenzoic": ["Phenolic acids (C6-C1)"],
    "phenylethanoid": ["Phenylethanoids (C6-C2)"], "sesquiterpene_lactone": ["Sesquiterpenoids"],
    "curcuminoid": ["Diarylheptanoids"], "fatty_acyl": ["Fatty acyls", "Fatty Acids and Conjugates", "Fatty esters"],
    "anthocyanin": ["Flavonoids"], "glycoside_sugar": ["Saccharides"],
}
MAP_OWN_BOX = {"isoflavone_SCAFSCAN": ["Isoflavonoids"]}
W_SPECIFIC = {"high": 1.0, "medium": 0.6, "low": 0.3}


def load_o():
    o = []
    for r in csv.DictReader(open(REGION_TABLES / "hsqc_boxes.csv", encoding="utf-8-sig")):
        cls_name = MAP_OWN_BOX.get(r["box_id"]) or MAP_REGION.get(r["class_id"])
        if not cls_name:
            continue
        o.append((float(r["h_lo"]), float(r["h_hi"]), float(r["c_lo"]), float(r["c_hi"]), r["mult"].strip(),
                  W_SPECIFIC.get(r["specificity"].strip(), 0.5), cls_name))
    return o


def region(ds, sc, o):
    idx = {s: i for i, s in enumerate(sc)}
    class_map = sorted({l for x in o for l in x[6] if l in idx})
    S = np.full((len(ds), len(sc)), np.nan)
    S[:, [idx[l] for l in class_map]] = 0
    for r, h in enumerate(ds):
        d = h["peaks"]
        for hl, mix, cl, variant, mult, w, cls_name in o:
            m = (d[:, 1] >= hl) & (d[:, 1] <= mix) & (d[:, 0] >= cl) & (d[:, 0] <= variant)
            if mult == "CH2":
                m &= (d[:, 4] == 0) | (d[:, 3] < 0)
            elif mult in ("CH", "CH3"):
                m &= (d[:, 4] == 0) | (d[:, 3] > 0)
            n = m.sum()
            if n:
                for l in cls_name:
                    if l in idx:
                        S[r, idx[l]] += w * np.log1p(n)
    return S


class LibraryBaseline:
    def __init__(self, store, tol_c=1.5, tol_h=0.08):
        self.tol = np.array([tol_c, tol_h])
        self.sc = [t.sc for t in store.ds]
        self.tree, self.owner, self.n = {}, {}, {}
        for solv in SOLVENTS:
            P, C, N = [], [], []
            k = 0
            for t in store.ds:
                for a in ([t.gnn.get(solv)] + ([t.lit] if t.lit is not None else [])):
                    if a is None or len(a) < 4:
                        continue
                    P.append(a[:, :2]); C.append(np.full(len(a), k)); N.append(len(a))
                    k_sc = t.sc
                    self.owner.setdefault(solv + "_sc", []).append(k_sc)
                    k += 1
            P = np.concatenate(P); self.tree[solv] = (cKDTree(P / self.tol), np.concatenate(C)); self.n[solv] = np.array(N)

    def score(self, d, solv, class_list):
        tree, owner = self.tree[solv]
        lst = tree.query_ball_point(d[:, :2] / self.tol, r=1.0, p=np.inf)
        matched = np.zeros(len(tree.data), dtype=bool)
        for x in lst:
            matched[x] = True
        coverage = np.bincount(owner, weights=matched, minlength=len(self.n[solv])) / self.n[solv]
        sc = np.array(self.owner[solv + "_sc"])
        out = np.full(len(class_list), 0.0)
        for j, s in enumerate(class_list):
            v = coverage[sc == s]
            if len(v):
                out[j] = np.sort(v)[-3:].mean()
        return out


def lib(ds, sc, voc):
    return np.array([voc.score(h["peaks"], h["solvent"], sc) for h in ds])


HB = np.arange(0, 11.25, 0.25); CB = np.arange(0, 205, 5)


def img(h):
    d = h["peaks"]; w = 10 ** d[:, 2]
    neg = (d[:, 4] == 1) & (d[:, 3] < 0)
    a1, _, _ = np.histogram2d(d[~neg, 1], d[~neg, 0], bins=[HB, CB], weights=w[~neg])
    a2, _, _ = np.histogram2d(d[neg, 1], d[neg, 0], bins=[HB, CB], weights=w[neg])
    return np.sqrt(np.concatenate([a1.ravel(), a2.ravel()])).astype(np.float32)


def main():
    OUT.mkdir(exist_ok=True)
    voc_ = vocabulary(); sc = voc_["sc"]
    t0 = time.time()
    store_train = ComponentStore.from_store("train"); background = Background()
    print("training store", len(store_train.ds), f"{time.time() - t0:.0f}s", flush=True)
    rng = np.random.default_rng(260412)
    train = [simulate_mixture(rng, store_train, background) for _ in range(30000)]
    Yh = label_matrix(train, sc)
    print("training mixtures 30000", f"{time.time() - t0:.0f}s", flush=True)
    from sklearn.neural_network import MLPClassifier
    Xh = np.stack([img(h) for h in train])
    mlp = MLPClassifier(hidden_layer_sizes=(512,), max_iter=60, early_stopping=True, random_state=0, batch_size=256)
    mlp.fit(Xh, Yh)
    print("perceptron baseline trained", f"{time.time() - t0:.0f}s", flush=True)
    o = load_o(); library = LibraryBaseline(store_train)
    print("library library baseline", {k: len(v) for k, v in library.n.items()}, flush=True)
    res = {}
    for name in ["sim_val", "dev"]:
        T = load_set(name); ds = T["ds"]; Y = label_matrix(ds, sc)
        S = {"frequency_baseline": np.tile(Yh.mean(0), (len(ds), 1)), "region_baseline": region(ds, sc, o), "library_baseline": lib(ds, sc, library),
             "mlp_baseline": mlp.predict_proba(np.stack([img(h) for h in ds]))}
        md = 20 if name == "sim_val" else 10
        res[name] = {}
        for m, s in S.items():
            a = auprc(Y, s, sc, min_positive=md)
            res[name][m] = {"summarize": summarize(a, m), "by_class": a}
        class_region = set(res[name]["region_baseline"]["by_class"])
        res[name]["on_cls_REGION"] = {m: float(np.mean([v for k, v in res[name][m]["by_class"].items() if k in class_region]))
                                  for m in S if class_region}
        res[name]["n_positive"] = {s: int(Y[:, j].sum()) for j, s in enumerate(sc)}
        print(name, {m: round(res[name][m]["summarize"]["auprc_macro"] or 0, 3) for m in S}, "| on classes region baseline:",
              {m: round(v, 3) for m, v in res[name]["on_cls_REGION"].items()}, f"{time.time() - t0:.0f}s", flush=True)
    (OUT / "results_baseline.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    L = ["| Superclass | positives (simulated validation) | frequency | region | library | perceptron |", "|---|---|---|---|---|---|"]
    for s in sc:
        if s in res["sim_val"]["frequency_baseline"]["by_class"]:
            r = [res["sim_val"][m]["by_class"].get(s) for m in ["frequency_baseline", "region_baseline", "library_baseline", "mlp_baseline"]]
            L.append(f"| {s} | {res['sim_val']['n_positive'][s]} | " + " | ".join("—" if v is None else f"{v:.3f}" for v in r) + " |")
    (OUT / "table_baseline.md").write_text("\n".join(L) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
