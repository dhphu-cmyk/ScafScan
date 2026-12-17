"""Stage 1 analysis: macro AUPRC of the eight stage-1 networks on the simulated validation and development sets, ensemble
of the three main seeds, temperature scaling and ECE, comparison with the baselines."""
import inputs
inputs.install()
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar

from evaluation_utils import ROOT, auprc, label_matrix, load_set, vocabulary

RES = ROOT / "results_stage1"
NAMES = ["m-s0", "m-s1", "m-s2", "lit_only", "no_background", "no_sign", "superclass_only", "lib_input"]


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def ece(p, y, n=15):
    p, y = p.ravel(), y.ravel(); b = np.minimum((p * n).astype(int), n - 1); e = 0.0
    for k in range(n):
        m = b == k
        if m.any():
            e += m.mean() * abs(p[m].mean() - y[m].mean())
    return float(e)


def fit_temperature(z, y):
    f = lambda t: float(np.mean(-(y * np.log(sigmoid(z / t) + 1e-9) + (1 - y) * np.log(1 - sigmoid(z / t) + 1e-9))))
    return float(minimize_scalar(f, bounds=(0.2, 10), method="bounded").x)


def main():
    voc = vocabulary(); sc = voc["sc"]
    Y = {t: label_matrix(load_set(t)["ds"], sc) for t in ["sim_val", "dev"]}
    baselines = json.loads((ROOT / "baselines/results_baseline.json").read_text(encoding="utf-8"))
    res, L = {}, {}
    for t in NAMES:
        f = sorted((RES / f"scafscan-stage1-{t}").rglob("logit_best.npz"))
        if not f:
            continue
        z = np.load(f[0]); L[t] = {k: z[k] for k in z.files}
        nk = [json.loads(l) for l in open(next((RES / f"scafscan-stage1-{t}").rglob("log.jsonl")), encoding="utf-8")]
        L[t]["_nk"] = nk
    if all(f"m-s{i}" in L for i in range(3)):
        L["main_ensemble"] = {k: np.mean([L[f"m-s{i}"][k] for i in range(3)], 0) for k in ["sim_val_sc", "dev_sc"]}
    for t, z in L.items():
        r = {}
        for set_, md in (("sim_val", 20), ("dev", 10)):
            a = auprc(Y[set_], z[f"{set_}_sc"], sc, min_positive=md)
            r[set_] = round(float(np.mean(list(a.values()))), 4); r[set_ + "_cls"] = a
        T = fit_temperature(z["dev_sc"], Y["dev"])
        r["T"] = round(T, 3); r["ece_dev_before"] = round(ece(sigmoid(z["dev_sc"]), Y["dev"]), 4)
        r["ece_dev_after"] = round(ece(sigmoid(z["dev_sc"] / T), Y["dev"]), 4)
        if "_nk" in z:
            x = [e for e in z["_nk"] if e.get("event") == "done"]
            r["step"] = x[0]["step"] if x else None; r["best_step"] = x[0].get("best_step") if x else None
        res[t] = r
    lib = {"sim_val": baselines["sim_val"]["library_baseline"]["summarize"]["auprc_macro"], "dev": baselines["dev"]["library_baseline"]["summarize"]["auprc_macro"]}
    mlp = {"sim_val": baselines["sim_val"]["mlp_baseline"]["summarize"]["auprc_macro"], "dev": baselines["dev"]["mlp_baseline"]["summarize"]["auprc_macro"]}
    correct = all(r["dev"] < lib["dev"] - 0.05 for r in res.values()) if res else None
    out = {"library_baseline": lib, "mlp_baseline": mlp, "config": {k: {kk: v for kk, v in r.items() if not kk.endswith("_cls")} for k, r in res.items()},
           "negative_stop_condition": correct, "details_by_class": {k: {"dev": r["dev_by_class"]} for k, r in res.items()}}
    (RES / "results_c3.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    rows = ["| Configuration | simulated validation | development | development − library baseline | steps (best/total) | T | ECE development before → after |",
            "|---|---|---|---|---|---|---|",
            f"| library baseline | {lib['sim_val']:.3f} | {lib['dev']:.3f} | 0 | — | — | — |",
            f"| perceptron baseline | {mlp['sim_val']:.3f} | {mlp['dev']:.3f} | {mlp['dev'] - lib['dev']:+.3f} | — | — | — |"]
    for k, r in res.items():
        rows.append(f"| {k} | {r['sim_val']:.3f} | {r['dev']:.3f} | {r['dev'] - lib['dev']:+.3f} | {r.get('best_step')}/{r.get('step')} | "
                    f"{r['T']} | {r['ece_dev_before']} → {r['ece_dev_after']} |")
    rows.append(f"\nNegative stopping condition (every configuration < library baseline - 0.05 on the development set): **{correct}**")
    (RES / "table_c3.md").write_text("\n".join(rows) + "\n", encoding="utf-8")
    print("\n".join(rows))


if __name__ == "__main__":
    main()
