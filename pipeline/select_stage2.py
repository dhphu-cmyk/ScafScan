"""Stage 2 selection: 22 fixed candidates on the development set, locks the selected candidate and its temperature."""
import inputs
inputs.install()
import hashlib, json

import numpy as np

from analyse_stage1 import fit_temperature, sigmoid
from late_fusion import rank_columns
from evaluation_utils import ROOT, auprc, label_matrix, load_set, vocabulary

RES_STAGE2 = ROOT / "results_stage2"


def main():
    voc = vocabulary(); sc = voc["sc"]
    ds = {t: load_set(t)["ds"] for t in ["sim_val", "dev"]}
    Y = {t: label_matrix(ds[t], sc) for t in ds}
    LIB = dict(np.load(ROOT / "results_stage1/lib_score.npz"))
    L = lambda name, t: np.load(next((RES_STAGE2 / f"scafscan-stage2-{name}").rglob("logit_best.npz")))[f"{t}_sc"]
    base = {}
    for t in ds:
        zm = np.mean([L(f"m-s{i}", t) for i in range(3)], 0)
        base[("main_ensemble_stage2", t)] = zm
        base[("mean(main ensemble stage 2, library-input network stage 2)", t)] = (zm + L("lib_input", t)) / 2
    md = {"sim_val": 20, "dev": 10}
    mac = lambda S, t: float(np.mean(list(auprc(Y[t], S, sc, min_positive=md[t]).values())))
    table = []
    for g in ["main_ensemble_stage2", "mean(main ensemble stage 2, library-input network stage 2)"]:
        T = fit_temperature(base[(g, "dev")], Y["dev"])
        for w in np.round(np.arange(0, 1.01, 0.1), 2):
            r = {"base": g, "w_lib": float(w), "T": round(T, 4)}
            for t in ds:
                P = sigmoid(base[(g, t)] / T)
                r[t] = round(mac(P if w == 0 else rank_columns(P) + w * rank_columns(LIB[t]), t), 4)
            table.append(r)
    lib = {t: round(mac(LIB[t], t), 4) for t in ds}
    select = sorted(table, key=lambda r: (-r["dev"], r["w_lib"], r["base"] != "main_ensemble_stage2"))[0]
    md5 = {p.parent.parent.name: hashlib.md5(p.read_bytes()).hexdigest() for p in sorted(RES_STAGE2.rglob("best.pt"))}
    out = {"rule": "selection rule of the analysis plan (approved 2026-12-04)", "library_baseline": lib, "table": table, "select": select, "md5_best_pt": md5}
    (RES_STAGE2 / "select_sd7.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    for r in table:
        print(r)
    print("library_baseline", lib); print("SELECT", select)


if __name__ == "__main__":
    main()
