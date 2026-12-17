"""Retraining strategy 1: predicted HSQC peak lists (MANGROVE 1.1 GNN predictors) of the HSQC-Atlas compounds, used to infer the
number of attached protons of each measured pair and to check the structure assigned to each spectrum.
"""
import inputs
inputs.install()
import argparse, collections, json, os, sys, time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_reference_set import matching

V = Path(os.path.join(os.environ.get("SCAFSCAN_WORKDIR", "workdir"), "hsqc_atlas", "strategy1"))
CT = {"CH3": 3, "OCH3": 3, "methyl": 3, "q": 3, "CH2": 2, "methylene": 2, "t": 2, "CH": 1, "d": 1, "methine": 1}


def nh_pair(pairs, G):
    T = np.array([[c[0], c[1]] for c in pairs], dtype=float)
    p = matching(T, G[:, :2])
    nh = np.zeros(len(pairs), int); matched = {}
    for i, j, dc, dh in p:
        matched[i] = (j, dc, dh)
    for i, c in enumerate(pairs):
        if c[2] in CT:
            nh[i] = CT[c[2]]
        elif i in matched:
            nh[i] = int(G[matched[i][0], 2])
    ch2 = [T[i, 0] for i in matched if G[matched[i][0], 2] == 2]
    for i in range(len(pairs)):
        if nh[i] == 0:
            nh[i] = 2 if any(abs(T[i, 0] - x) <= 0.3 for x in ch2) else 1
    if p:
        mc = float(np.median([abs(x[2]) for x in p])); nets = float(np.median([abs(x[3]) for x in p]))
    else:
        mc, nets = 99.0, 9.0
    fr = len(p) / len(pairs)
    return nh.tolist(), [round(mc, 3), round(nets, 4), round(fr, 3)], bool(mc <= 3 and nets <= 0.3 and fr >= 0.5)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--limit", type=int, default=0); a = ap.parse_args()
    ds = [json.loads(l) for l in open(V / "atlas_u.jsonl", encoding="utf-8")]
    if a.limit:
        ds = ds[:a.limit]
    from gnn_hsqc import HsqcGnn
    g = HsqcGnn(dev="cpu", count=os.cpu_count()); t0 = time.time()
    jobs = collections.defaultdict(set)
    for d in ds:
        for p in d["spectra"]:
            jobs[p["solv_gnn"]].add(d["smiles"])
    residual = {}
    for solv, ss in jobs.items():
        ss = sorted(ss)
        for k in range(0, len(ss), 2000):
            part = ss[k:k + 2000]
            for s, o in zip(part, g.predict(part, solv)):
                residual[(s, solv)] = np.array(o, dtype=float) if o else None
        print(solv or "(unknown)", len(ss), f"{time.time() - t0:.0f}s", flush=True)
    stats = collections.Counter()
    with open(V / ("atlas_gnn.jsonl" if not a.limit else "atlas_gnn_try.jsonl"), "w", encoding="utf-8") as f:
        for d in ds:
            ms = [len(residual[(d["smiles"], p["solv_gnn"])]) for p in d["spectra"] if residual.get((d["smiles"], p["solv_gnn"])) is not None]
            r = {"inchikey_first_block": d["inchikey_first_block"], "m": int(max(ms)) if ms else None, "spectra": []}
            for p in d["spectra"]:
                G = residual.get((d["smiles"], p["solv_gnn"]))
                if G is None:
                    r["spectra"].append({"spectrum_id": p["spectrum_id"], "passed": False, "reason": "gnn_no_prediction"}); stats["spectra_gnn_error"] += 1
                    continue
                nh, check, passed = nh_pair(p["pairs"], G)
                r["spectra"].append({"spectrum_id": p["spectrum_id"], "nh": nh, "check": check, "passed": passed})
                stats["spectra_passed" if passed else "spectra_failed"] += 1
            stats["compound_has_spectrum_passed"] += any(x["passed"] for x in r["spectra"])
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    stats["seconds"] = round(time.time() - t0)
    (V / "atlas_gnn_summary.json").write_text(json.dumps(dict(stats), ensure_ascii=False, indent=1), encoding="utf-8")
    print(dict(stats))


if __name__ == "__main__":
    main()
