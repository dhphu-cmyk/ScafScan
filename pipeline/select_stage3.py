"""Stage 3 selection: two candidates x w in {0, 0.1, ..., 1.0} on the development set (macro AUPRC over superclasses with
at least 10 positive mixtures), temperature fitted on the development set, MD5 sums of the weights recorded (model lock)."""
import inputs
inputs.install()
import argparse, hashlib, json
from pathlib import Path

import numpy as np

from analyse_stage1 import fit_temperature, sigmoid
from late_fusion import rank_columns
from evaluation_utils import auprc, label_matrix, load_set, vocabulary
from simulator import ComponentStore
from simulator_deviation import MeasuredStore, library_scafscan


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--res", required=True); ap.add_argument("--r", required=True)
    ap.add_argument("--out_dir", required=True); a = ap.parse_args()
    K = Path(a.res); voc = vocabulary(); sc = voc["sc"]
    ds = {t: load_set(t)["ds"] for t in ["sim_val", "sim_val_deviation", "dev"]}
    Y = {t: label_matrix(ds[t], sc) for t in ds}
    library = library_scafscan(ComponentStore.from_store("train"), MeasuredStore.from_reference(a.r), sc)
    LIB = {t: np.array([library.score(h["peaks"], h["solvent"]) for h in ds[t]], dtype=np.float32) for t in ds}
    L = lambda cand, name, t: np.load(next((K / f"scafscan-stage3-{cand}-{name}").rglob("logit_best.npz")))[f"{t}_sc"]
    md = {"sim_val": 20, "sim_val_deviation": 20, "dev": 10}
    mac = lambda S, t: float(np.mean(list(auprc(Y[t], S, sc, min_positive=md[t]).values())))
    table = []
    for cand in "ab":
        z = {t: (np.mean([L(cand, f"m-s{i}", t) for i in range(3)], 0) + L(cand, "lib_input", t)) / 2 for t in ds}
        T = fit_temperature(z["dev"], Y["dev"])
        for w in np.round(np.arange(0, 1.01, 0.1), 2):
            r = {"base": f"mean(main ensemble, library-input network) stage 3{cand}", "candidates": cand, "w_lib": float(w), "T": round(float(T), 4)}
            for t in ds:
                P = sigmoid(z[t] / T)
                r[t] = round(mac(P if w == 0 else rank_columns(P) + w * rank_columns(LIB[t]), t), 4)
            table.append(r)
    lib = {t: round(mac(LIB[t], t), 4) for t in ds}
    select = sorted(table, key=lambda r: (-r["dev"], r["w_lib"], r["candidates"]))[0]
    md5 = {p.relative_to(K).parts[0]: hashlib.md5(p.read_bytes()).hexdigest() for p in sorted(K.rglob("best.pt"))
           if p.relative_to(K).parts[0].startswith("scafscan-stage3-")}
    out = {"rule": "analysis plan of stage 3, section 6 (same rule as stage 2), extended library baseline", "lib_extended": lib, "table": table, "select": select, "md5_best_pt": md5}
    Path(a.out_dir).write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    for r in table:
        print(r)
    print("extended library baseline", lib); print("SELECT", select)


if __name__ == "__main__":
    main()
