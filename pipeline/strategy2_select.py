"""Retraining strategy 2: selection of the ensemble candidate and of the library rank weight w on the development set.
"""
import inputs
inputs.install()
import argparse, hashlib, json, time
from pathlib import Path

import numpy as np

from analyse_stage1 import fit_temperature, sigmoid
from late_fusion import rank_columns
from evaluation_utils import auprc, label_matrix, load_set, vocabulary
from simulator import ComponentStore
from simulator_deviation import MeasuredStore, library_scafscan

NAMES = ["m-s0", "m-s1", "m-s2", "lib_input"]
DEV = ["dev", "dev_strategy2"]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--res", required=True); ap.add_argument("--r", required=True); ap.add_argument("--out_dir", required=True)
    a = ap.parse_args(); K = Path(a.res); voc = vocabulary(); sc = voc["sc"]
    ds = {t: load_set(t)["ds"] for t in DEV}; Y = {t: label_matrix(ds[t], sc) for t in ds}
    library = library_scafscan(ComponentStore.from_store("train"), MeasuredStore.from_reference(a.r), sc)
    LIB = {t: np.array([library.score(h["peaks"], h["solvent"]) for h in ds[t]], dtype=np.float32) for t in ds}
    find = lambda name, f: next((K / f"scafscan-strategy2-{name}").rglob(f))
    L = lambda name, t: np.load(find(name, "logit_best.npz"))[f"{t}_sc"]
    z = {t: (np.mean([L(f"m-s{i}", t) for i in range(3)], 0) + L("lib_input", t)) / 2 for t in DEV}
    T = fit_temperature(np.concatenate([z[t] for t in DEV]), np.concatenate([Y[t] for t in DEV]))
    mac = lambda S, t: float(np.mean(list(auprc(Y[t], S, sc, min_positive=10).values())))
    table = []
    for w in np.round(np.arange(0, 1.01, 0.1), 2):
        r = {"base": "mean(main ensemble, library-input network), strategy 2", "w_lib": float(w), "T": round(float(T), 4)}
        for t in DEV:
            P = sigmoid(z[t] / T)
            r[t] = round(mac(P if w == 0 else rank_columns(P) + w * rank_columns(LIB[t]), t), 4)
        r["criteria"] = round(float(np.mean([r[t] for t in DEV])), 4)
        table.append(r)
    c = sorted(table, key=lambda r: (-r["criteria"], r["w_lib"]))[0]
    md5 = {t: hashlib.md5(find(t, "best.pt").read_bytes()).hexdigest() for t in NAMES}
    out = {"rule": "analysis plan of strategy 2, appendix A (as strategy 1; development = development set + strategy-2 development set)", "lib_extended": {t: round(mac(LIB[t], t), 4) for t in DEV},
           "table": table, "select": c, "md5_best_pt": md5, "timestamp": time.strftime("%Y-%m-%d %H:%M:%S")}
    Path(a.out_dir).write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    for r in table:
        print(r)
    print("SELECTED (locked)", c, md5)


if __name__ == "__main__":
    main()
