"""Post hoc, descriptive (addendum 2 of the analysis plan): superclass-balanced recall at 3 by scaffold novelty in the mixtures of
co-isolated compounds (primary novelty definition), for ScafScan and the library baseline.

python -B novelty_co_isolated_post_hoc.py --novelty scaffold_novelty_compounds.csv --co-mixtures co_isolated_mixtures.json
       --co-predictions DIR --out DIR
"""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from ab_inputs import need

FATTY = {"Fatty Acids and Conjugates", "Fatty acyls", "Fatty amides", "Fatty esters"}
N_BOOT = 2000
SEED = 20261216
MIN_PAIRS = 3


def main():
    ap = argparse.ArgumentParser()
    for k in ("--novelty", "--co-mixtures", "--co-predictions", "--out"):
        ap.add_argument(k, required=True)
    a = ap.parse_args()
    need(a.novelty, "novelty"); need(a.co_mixtures, "co_mixtures"); need(a.co_predictions, "co_predictions")
    nov = {r["inchikey_first_block"]: r["stratum_primary"] for r in csv.DictReader(open(a.novelty, encoding="utf-8")) if r["evaluation"] == "co_isolated"}
    d = json.load(open(a.co_mixtures, encoding="utf-8"))["mixtures"]
    pdir = Path(a.co_predictions); P = {}
    for solv in ("CD3OD", "CDCl3", "DMSO-d6"):
        for r in csv.DictReader(open(pdir / f"scafscan_{solv}.csv", encoding="utf-8")):
            P[r["sample"]] = {k[2:]: float(v) for k, v in r.items() if k.startswith("P|")}
    B = {r["mixture"]: {k: float(v) for k, v in r.items() if k != "mixture"} for r in csv.DictReader(open(pdir / "library_baseline.csv", encoding="utf-8"))}
    kb = [s for s in next(iter(P.values())) if s not in FATTY]
    pairs = []  # (mixture, superclass, stratum, hit_model, hit_library)
    for m in d:
        i = "CI" + m["id"][1:]
        for l in {c["superclass"] for c in m["compounds"]} & set(kb):
            s = {nov[c["inchikey_first_block"]] for c in m["compounds"] if c["superclass"] == l} - {"acyclic"}
            st = "acyclic" if not s else ("novel" if s == {"novel"} else ("seen" if s == {"seen"} else "mixed"))
            hm = 1 + sum(P[i][q] > P[i][l] for q in kb) <= 3
            hl = 1 + sum(B[i][q] > B[i][l] for q in kb) <= 3
            pairs.append((i, l, st, hm, hl))
    cnt = defaultdict(int)
    for _, l, st, _, _ in pairs:
        cnt[(l, st)] += 1
    ks = sorted({l for _, l, _, _, _ in pairs if cnt[(l, "novel")] >= MIN_PAIRS and cnt[(l, "seen")] >= MIN_PAIRS})
    by_mix = defaultdict(list)
    for p in pairs:
        by_mix[p[0]].append(p)
    ids = sorted(by_mix)

    def metrics(sample):
        v = {}
        pp = [p for i in sample for p in by_mix[i]]
        for X in ("novel", "seen"):
            for j, meth in ((3, "model"), (4, "library")):
                per = []
                for l in ks:
                    h = [p[j] for p in pp if p[1] == l and p[2] == X]
                    per.append(np.mean(h) if h else np.nan)
                    v[f"{l}|{meth}|{X}"] = per[-1]
                v[f"balanced_{meth}_{X}"] = float(np.nanmean(per)) if not np.all(np.isnan(per)) else np.nan
        for meth in ("model", "library"):
            v[f"balanced_diff_novel_minus_seen_{meth}"] = v[f"balanced_{meth}_novel"] - v[f"balanced_{meth}_seen"]
        for X in ("novel", "seen"):
            v[f"balanced_diff_model_minus_library_{X}"] = v[f"balanced_model_{X}"] - v[f"balanced_library_{X}"]
        return v

    est = metrics(ids)
    rng = np.random.default_rng(SEED); bt = defaultdict(list)
    for _ in range(N_BOOT):
        for k, x in metrics(list(rng.choice(ids, len(ids), replace=True))).items():
            bt[k].append(x)
    out = {"addendum": "ANALYSIS_PLAN_A_B.txt, addendum 2 (post hoc, descriptive)", "superclasses": ks,
           "n_pairs": {l: {"novel": cnt[(l, "novel")], "seen": cnt[(l, "seen")]} for l in ks}, "metrics": {}}
    for k, x in est.items():
        out["metrics"][k] = {"estimate": None if np.isnan(x) else round(float(x), 4),
                             "ci95": [round(float(q), 4) for q in np.nanpercentile(bt[k], [2.5, 97.5])]}
    Path(a.out).mkdir(parents=True, exist_ok=True)
    (Path(a.out) / "novelty_co_isolated_post_hoc.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
