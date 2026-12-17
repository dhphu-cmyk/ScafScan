"""Chooses the simulator settings among 32 configurations by comparison with the marginal statistics of the 20 crude
extracts (no composition information is used)."""
import inputs
inputs.install()
import itertools, json

import numpy as np
from extract_statistics import EXTRACTS_DIR, stats
from evaluation_utils import ROOT
from simulator import ComponentStore, Background, simulate_mixture
import csv

KEYS = ["n_peaks", "C50-100", "C100-160", "H3-5.5", "H>=5.5", "logI_p10", "fraction_negative", "C<50", "H<3"]


def main():
    measured = []
    for p in sorted(EXTRACTS_DIR.glob("E*/hsqc_peaks.csv")):
        r = list(csv.DictReader(open(p, encoding="utf-8")))
        c = np.array([float(x["c"]) for x in r]); h = np.array([float(x["h"]) for x in r]); i = np.array([float(x["i"]) for x in r])
        measured.append(stats(c, h, np.log10(np.abs(i) / np.abs(i).max()), i < 0))
    ref = {k: (np.median([d[k] for d in measured]), np.percentile([d[k] for d in measured], 90) - np.percentile([d[k] for d in measured], 10))
           for k in KEYS}
    store = ComponentStore.from_store("val"); background = Background()
    grid = {"k_median": [9, 14], "threshold": [(30, 300), (60, 800)], "p_positive": [0.5, 0.9], "p_split_ch2": [0.35, 0.1],
            "background_conc_sd": [0.8, 1.3]}
    res = []
    for v in itertools.product(*grid.values()):
        k, threshold_range, pd, pt, ns = v
        cf = {"k_median": k, "threshold_min": threshold_range[0], "threshold_max": threshold_range[1], "p_split_ch2": pt, "background_conc_sd": ns, "solvent": "DMSO-d6",
              "p_background_group": {"lipid": 0.6, "sugar": pd, "choline": 0.4, "amino_acid": 0.4, "organic_acid": 0.3}}
        rng = np.random.default_rng(7)
        st = []
        for _ in range(400):
            h = simulate_mixture(rng, store, background, config=cf)
            d = h["peaks"]
            st.append(stats(d[:, 0], d[:, 1], d[:, 2], (d[:, 3] < 0) if h["edited"] else None))
        med = {kk: float(np.median([s[kk] for s in st if s[kk] is not None])) for kk in KEYS}
        dist = sum(abs(med[kk] - ref[kk][0]) / max(ref[kk][1], 1e-6) for kk in KEYS)
        res.append({"config": {"k_median": k, "threshold": threshold_range, "p_positive": pd, "p_split_ch2": pt, "background_conc_sd": ns},
                   "distance": round(dist, 3), "median": {kk: round(x, 3) for kk, x in med.items()}})
        print(round(dist, 3), res[-1]["config"], flush=True)
    res.sort(key=lambda x: x["distance"])
    out = {"reference_crude_extracts": {k: [round(a, 3), round(b, 3)] for k, (a, b) in ref.items()}, "ranking": res}
    (ROOT / "baselines/tuning.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print("BEST", json.dumps(res[0], ensure_ascii=False)); print("crude_extracts", out["reference_crude_extracts"])


if __name__ == "__main__":
    main()
