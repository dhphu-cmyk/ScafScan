"""Marginal statistics of the crude-extract peak lists compared with simulated and measured-peak mixtures (number of
peaks, regional distributions, dynamic range, fraction of negative peaks)."""
import inputs
inputs.install()
import os
import csv, json
from pathlib import Path

import numpy as np
from evaluation_utils import ROOT, load_set

EXTRACTS_DIR = Path(os.environ.get("SCAFSCAN_EXTRACTS", "crude_extract_peak_lists"))


def stats(c, h, logI, neg):
    n = len(c)
    return {"n_peaks": n,
            "C<50": float((c < 50).mean()), "C50-100": float(((c >= 50) & (c < 100)).mean()),
            "C100-160": float(((c >= 100) & (c < 160)).mean()), "C>=160": float((c >= 160).mean()),
            "H<3": float((h < 3).mean()), "H3-5.5": float(((h >= 3) & (h < 5.5)).mean()), "H>=5.5": float((h >= 5.5).mean()),
            "dynamic_range_log10": float(logI.max() - logI.min()), "logI_p10": float(np.percentile(logI, 10)),
            "fraction_negative": float(neg.mean()) if neg is not None else None}


def merged(ds):
    ks = [k for k in ds[0] if any(d[k] is not None for d in ds)]
    return {k: [float(np.percentile([d[k] for d in ds if d[k] is not None], q)) for q in (10, 50, 90)] for k in ks}


def main():
    measured = []
    for p in sorted(EXTRACTS_DIR.glob("E*/hsqc_peaks.csv")):
        r = list(csv.DictReader(open(p, encoding="utf-8")))
        c = np.array([float(x["c"]) for x in r]); h = np.array([float(x["h"]) for x in r]); i = np.array([float(x["i"]) for x in r])
        logI = np.log10(np.abs(i) / np.abs(i).max())
        measured.append(stats(c, h, logI, i < 0))
    mp = {}
    for name in ["sim_val", "dev"]:
        ds = [h for h in load_set(name)["ds"] if h["solvent"] == "DMSO-d6"]
        mp[name] = [stats(h["peaks"][:, 0], h["peaks"][:, 1], h["peaks"][:, 2],
                      (h["peaks"][:, 3] < 0) if h["edited"] else None) for h in ds]
    res = {"crude_extracts": merged(measured), "n_crude_extracts": len(measured)}
    for k, v in mp.items():
        res[k] = merged(v); res["n_" + k] = len(v)
    (ROOT / "baselines/n_crude_extracts.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    L = ["| Statistic (p10 / median / p90) | crude extracts | simulated validation | development (measured peaks, simulated mixtures) |", "|---|---|---|---|"]
    for k in res["crude_extracts"]:
        f = lambda x: " / ".join(f"{v:.2f}" if abs(v) < 10 else f"{v:.0f}" for v in x) if x else "—"
        L.append(f"| {k} | {f(res['crude_extracts'][k])} | {f(res['sim_val'].get(k))} | {f(res['dev'].get(k))} |")
    (ROOT / "baselines/n_crude_extracts.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
