"""Post hoc, descriptive (addendum 1 of the analysis plan): spike-in detection at s = 0.3 by scaffold novelty within compound
source (HSQC-Atlas only) and within halves of the number of peaks of the added compound, to describe the composition differences
between the novel and the seen strata.

python -B novelty_spike_in_post_hoc.py --novelty scaffold_novelty_compounds.csv --spike-runs spike_in_runs.csv.gz
       --spike-compounds spike_in_compounds.csv --out DIR
"""
import argparse
import csv
import gzip
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from ab_inputs import need

LEVEL = 0.3
N_BOOT = 2000
SEED = 20261215


def main():
    ap = argparse.ArgumentParser()
    for k in ("--novelty", "--spike-runs", "--spike-compounds", "--out"):
        ap.add_argument(k, required=True)
    a = ap.parse_args()
    need(a.novelty, "novelty"); need(a.spike_runs, "spike_runs"); need(a.spike_compounds, "spike_compounds")
    nov = {r["inchikey_first_block"]: r["stratum_primary"] for r in csv.DictReader(open(a.novelty, encoding="utf-8")) if r["evaluation"] == "spike_in"}
    comp = {r["inchikey_first_block"]: r for r in csv.DictReader(open(a.spike_compounds, encoding="utf-8"))}
    with gzip.open(a.spike_runs, "rt", encoding="utf-8") as f:
        runs = [r for r in csv.DictReader(f) if float(r["level_s"]) == LEVEL]
    stat = defaultdict(lambda: np.zeros(2))
    for r in runs:
        for m, tb, ta in (("model", "rank_P_before", "rank_P_after"), ("library", "rank_library_baseline_before", "rank_library_baseline_after")):
            if int(r[tb]) > 5:
                stat[(r["inchikey_first_block"], m)] += [1, int(r[ta]) <= 5]
    med = float(np.median([int(c["n_peaks"]) for c in comp.values()]))
    subsets = {"source_HSQC-Atlas": lambda c: c["source"] == "HSQC-Atlas", "source_NP-MRD": lambda c: c["source"].startswith("NP-MRD"),
               f"n_peaks_le_{med:g}": lambda c: int(c["n_peaks"]) <= med, f"n_peaks_gt_{med:g}": lambda c: int(c["n_peaks"]) > med}
    out = {"addendum": "ANALYSIS_PLAN_A_B.txt, addendum 1 (post hoc, descriptive)", "level_s": LEVEL, "median_n_peaks": med, "subsets": {}}
    for name, f in subsets.items():
        cells = defaultdict(list)
        for ik, c in comp.items():
            if f(c):
                cells[(c["superclass"], nov[ik])].append(ik)

        def pooled(sample):
            v = {}
            for X in ("novel", "seen"):
                for m in ("model", "library"):
                    t = sum((stat[(ik, m)] for (k, x), iks in sample.items() if x == X for ik in iks), np.zeros(2))
                    v[f"{m}_{X}"] = t[1] / t[0] if t[0] else np.nan
                    v[f"n_eligible_{m}_{X}"] = int(t[0])
            for m in ("model", "library"):
                v[f"diff_novel_minus_seen_{m}"] = v[f"{m}_novel"] - v[f"{m}_seen"]
            for X in ("novel", "seen"):
                v[f"diff_model_minus_library_{X}"] = v[f"model_{X}"] - v[f"library_{X}"]
            return v

        est = pooled(cells)
        rng = np.random.default_rng(SEED); bt = defaultdict(list)
        for _ in range(N_BOOT):
            s = {c: list(rng.choice(v, len(v), replace=True)) for c, v in cells.items()}
            for k, x in pooled(s).items():
                bt[k].append(x)
        res = {"n_compounds": {X: sum(len(v) for (k, x), v in cells.items() if x == X) for X in ("novel", "seen")}}
        for k, x in est.items():
            res[k] = x if k.startswith("n_") else {"estimate": round(float(x), 4),
                                                   "ci95": [round(float(q), 4) for q in np.nanpercentile(bt[k], [2.5, 97.5])]}
        out["subsets"][name] = res
    Path(a.out).mkdir(parents=True, exist_ok=True)
    (Path(a.out) / "novelty_spike_in_post_hoc.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
