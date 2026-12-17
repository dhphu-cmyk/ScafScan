"""Reference set: NP-MRD compounds with measured HSQC peak lists outside the external test compounds, matched to the
predicted HSQC of their own structure (Hungarian assignment), axis referencing and quality filters, scaffold split into an
estimation part and a check part. Output: results_reference/reference_labeled.jsonl."""
import inputs
inputs.install()
import argparse, collections, hashlib, json, os, sys, time
from pathlib import Path

import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem.Scaffolds import MurckoScaffold
from scipy.optimize import linear_sum_assignment

RDLogger.DisableLog("rdApp.*")
sys.path.insert(0, str(Path(__file__).resolve().parent))

GNN_SOLVENTS = {"MEOD": "CD3OD", "CD3OD": "CD3OD", "CDCL3": "CDCl3", "DMSO": "DMSO-d6", "PYR": "C5D5N", "ACETONE": "acetone-d6",
          "CD3CN": "CD3CN", "C6D6": "C6D6"}
SALTS = bytes.fromhex("6578736361662d68322d722d7631").decode()


def solvent_group(s):
    s = (s or "").upper().replace("-", "").replace("_", "")
    if "D2O" in s or "H2O" in s:
        return "water", "D2O"
    for k, v in GNN_SOLVENTS.items():
        if k in s:
            return ({"CD3OD": "CD3OD", "CDCl3": "CDCl3", "DMSO-d6": "DMSO-d6"}.get(v, "other")), v
    if "METHANOL" in s:
        return "CD3OD", "CD3OD"
    return "other", ""


def scaffold(smi, ik):
    m = Chem.MolFromSmiles(smi)
    s = ""
    if m is not None:
        try:
            s = MurckoScaffold.MurckoScaffoldSmiles(mol=m, includeChirality=False)
        except Exception:
            s = ""
    return s or "acyc:" + ik


def matching(T, G, oc=0.0, oh=0.0, matrix=1.5):
    if len(T) == 0 or len(G) == 0:
        return []
    dc = (T[:, None, 0] - oc) - G[None, :, 0]; dh = (T[:, None, 1] - oh) - G[None, :, 1]
    C = np.abs(dc) / 3 + np.abs(dh) / 0.3
    r, c = linear_sum_assignment(C)
    return [(int(i), int(j), float(dc[i, j]), float(dh[i, j])) for i, j in zip(r, c) if C[i, j] <= matrix]


def deviation(T, G):
    best = None
    for oc in np.arange(-5, 5.0001, 0.25):
        for oh in np.arange(-0.4, 0.4001, 0.05):
            n = len(matching(T, G, oc, oh, 1.0))
            key = (n, -(abs(oc) / 3 + abs(oh) / 0.3))
            if best is None or key > best[0]:
                best = (key, oc, oh)
    _, oc, oh = best
    p = matching(T, G, oc, oh, 1.5)
    if p:
        oc += float(np.median([x[2] for x in p])); oh += float(np.median([x[3] for x in p]))
    return round(oc, 3), round(oh, 4)


def main():
    a = argparse.ArgumentParser(); a.add_argument("--input_path", required=True); a.add_argument("--out_dir", required=True)
    a.add_argument("--limit", type=int, default=0)
    a.add_argument("--sample", type=int, default=0, help="test run only: draw N random candidates (seed 0)"); a = a.parse_args()
    V, R = Path(a.input_path), Path(a.out_dir); R.mkdir(parents=True, exist_ok=True)
    excluded = json.load(open(V / "excluded.json", encoding="utf-8"))
    excluded_npid, excluded_ik = set(excluded["npmrd659_npid"]), set(excluded["npmrd659_inchikey_first_block"]); locked_scaffolds = set(excluded["scaffold_locked"])
    benchmark_npids, benchmark_iks = set(excluded["benchmark_npid"]), set(excluded["benchmark_inchikey_first_block"]); inhouse = set(excluded["inhouse_db_inchikey_first_block"])
    ds = [json.loads(l) for l in open(V / "r_source.jsonl", encoding="utf-8")]
    if a.limit:
        ds = ds[:a.limit]
    if a.sample:
        ds = [ds[i] for i in sorted(np.random.default_rng(0).choice(len(ds), a.sample, replace=False))]
    t0 = time.time()
    for d in ds:
        d["solvent_group"], d["solv_gnn"] = solvent_group(d["solvent"])
        d["scaffold"] = scaffold(d["smiles"], d["inchikey_first_block"])
        d["in_inhouse_db"] = d["inchikey_first_block"] in inhouse
        h = np.array(d["hsqc"], dtype=float).reshape(-1, 3) if d["hsqc"] else np.zeros((0, 3))
        h = h[(h[:, 0] > -5) & (h[:, 0] < 230) & (h[:, 1] > -1) & (h[:, 1] < 14)]
        d["T"] = h
        d["excluded"] = ("npmrd659" if d["npid"] in excluded_npid or d["inchikey_first_block"] in excluded_ik else
                     "benchmark" if d["npid"] in benchmark_npids or d["inchikey_first_block"] in benchmark_iks else
                     "scaffold_locked" if d["scaffold"] in locked_scaffolds else
                     "water" if d["solvent_group"] == "water" else
                     "few_peaks" if len(h) < 3 else "")
    from gnn_hsqc import HsqcGnn
    g = HsqcGnn(dev="cpu", count=os.cpu_count())
    by_solvent = collections.defaultdict(list)
    for i, d in enumerate(ds):
        if not d["excluded"]:
            by_solvent[d["solv_gnn"]].append(i)
    for solv, idx in by_solvent.items():
        out = g.predict([ds[i]["smiles"] for i in idx], solv)
        for i, o in zip(idx, out):
            ds[i]["G"] = np.array(o, dtype=float) if o else None
            if not o:
                ds[i]["excluded"] = "gnn_no_prediction"
    print(f"GNN done {time.time() - t0:.0f}s", flush=True)
    for d in ds:
        if d["excluded"]:
            continue
        T, G = d["T"], d["G"]
        ratio = len(T) / max(len(G), 1)
        matched = (d.get("qc_hsqc") or {}).get("hsqc_match_13c") or 0.0
        d["fraction"] = round(ratio, 3); d["match_13c"] = matched
        d["tier"] = "C" if ratio < 0.5 or ratio > 2 else ("A" if matched >= 0.5 else "B")
        oc, oh = deviation(T, G); d["offset"] = [oc, oh]
        if d["tier"] == "C":
            d["excluded"] = "tier_C"; continue
        if d["tier"] == "B":
            if abs(oc) > 3 or abs(oh) > 0.3:
                d["excluded"] = "offset_large"; continue
            T = T.copy(); T[:, 0] -= oc; T[:, 1] -= oh; d["T"] = T
        p = matching(T, G)
        d["pairs"] = [[i, j, round(x, 3), round(y, 4)] for i, j, x, y in p]
        mc = float(np.median([abs(x[2]) for x in p])) if p else 99; nets = float(np.median([abs(x[3]) for x in p])) if p else 9
        fr = len(p) / len(G)
        d["check"] = [round(mc, 3), round(nets, 4), round(fr, 3)]
        if mc > 3 or nets > 0.3 or fr < 0.5:
            d["excluded"] = "check_structure"
    label_vectors = [d for d in ds if not d["excluded"]]
    has = collections.Counter(d["scaffold"] for d in label_vectors)
    for d in ds:
        if d["excluded"]:
            d["part"] = None; continue
        kk = d["scaffold"] if has[d["scaffold"]] <= 15 else d["scaffold"] + "|" + d["inchikey_first_block"]
        d["part"] = "val" if int(hashlib.md5((SALTS + kk).encode()).hexdigest()[:8], 16) % 100 < 20 else "train"
    with open(R / "r_spurious.jsonl", "w", encoding="utf-8") as f:
        for d in ds:
            x = {k: v for k, v in d.items() if k not in ("T", "G", "hsqc")}
            x["peaks_measured"] = np.round(d["T"], 4).tolist()
            x["peaks_gnn"] = d["G"].tolist() if isinstance(d.get("G"), np.ndarray) else None
            f.write(json.dumps(x, ensure_ascii=False) + "\n")
    brief = {"candidates": len(ds), "excluded": dict(collections.Counter(d["excluded"] or "label_vectors" for d in ds)),
           "labels_by_tier": dict(collections.Counter(d["tier"] for d in label_vectors)),
           "labels_by_part": dict(collections.Counter(d["part"] for d in label_vectors)),
           "labels_by_solvent": dict(collections.Counter(d["solvent_group"] for d in label_vectors)),
           "label_in_inhouse_db": sum(d["in_inhouse_db"] for d in label_vectors),
           "label_inchikey_first_block": len({d["inchikey_first_block"] for d in label_vectors}), "time_s": round(time.time() - t0)}
    json.dump(brief, open(R / "r_summary.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(json.dumps(brief, ensure_ascii=False, indent=1), flush=True)


if __name__ == "__main__":
    main()
