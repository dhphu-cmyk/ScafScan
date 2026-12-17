"""Stage 1 late fusion: rank fusion of the main ensemble, the library-input network and the library-baseline score;
the weight w is chosen on the simulated validation set."""
import inputs
inputs.install()
import json

import numpy as np
from scipy.stats import rankdata

from evaluation_utils import ROOT, auprc, label_matrix, load_set, vocabulary
from simulator import ComponentStore

RES = ROOT / "results_stage1"


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def rank_columns(S):
    return np.column_stack([rankdata(S[:, j]) / len(S) for j in range(S.shape[1])])


def main():
    voc = vocabulary(); sc = voc["sc"]
    ds = {t: load_set(t)["ds"] for t in ["sim_val", "dev"]}
    Y = {t: label_matrix(ds[t], sc) for t in ds}
    p = RES / "lib_score.npz"
    if p.exists():
        LIB = dict(np.load(p))
    else:
        from library_baseline import LibraryBaseline
        library = LibraryBaseline(ComponentStore.from_store("train"), sc)
        LIB = {t: np.array([library.score(h["peaks"], h["solvent"]) for h in ds[t]]) for t in ds}
        np.savez_compressed(p, **LIB)
    L = lambda name, t: np.load(next((RES / f"scafscan-stage1-{name}").rglob("logit_best.npz")))[f"{t}_sc"]
    P = {}
    for t in ds:
        m = np.mean([sigmoid(L(f"m-s{i}", t)) for i in range(3)], 0)
        P[("main_ensemble", t)] = m
        P[("mean(main ensemble, library-input network)", t)] = (m + sigmoid(L("lib_input", t))) / 2
        P[("library_baseline", t)] = LIB[t]
    md = {"sim_val": 20, "dev": 10}
    mac = lambda S, t: float(np.mean(list(auprc(Y[t], S, sc, min_positive=md[t]).values())))
    res = []
    for base in ["main_ensemble", "mean(main ensemble, library-input network)"]:
        for w in np.round(np.arange(0, 1.01, 0.1), 2):
            r = {"candidates": base, "w_lib": float(w)}
            for t in ds:
                S = P[(base, t)] if w == 0 else rank_columns(P[(base, t)]) + w * rank_columns(P[("library_baseline", t)])
                r[t] = round(mac(S, t), 4)
            res.append(r)
    res.append({"candidates": "library_baseline", "w_lib": None, **{t: round(mac(P[("library_baseline", t)], t), 4) for t in ds}})
    select = max([r for r in res if r["candidates"] != "library_baseline"], key=lambda r: r["sim_val"])
    out = {"table": res, "selected_by_sim_val": select}
    (RES / "fusion.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    for r in res:
        if r["w_lib"] in (0.0, 0.2, 0.4, 0.6, 1.0, None):
            print(r)
    print("SELECTED (by simulated validation):", select)


if __name__ == "__main__":
    main()
