"""Diagnosis of false Monoterpenoids calls in multi-scaffold mixtures with measured primary metabolites (descriptive; the model is
not changed). Every peak is removed in turn and the drop of the Monoterpenoids score is recorded; evidence peaks are matched to the
measured peak lists of the primary metabolites.
"""
import inputs
inputs.install()
import csv, json
from collections import Counter, defaultdict

import numpy as np

from evaluation_utils import ROOT

OUT = ROOT / "results_diagnosis_monoterpenoids"; OUT.mkdir(exist_ok=True)


def main():
    from locked_model import data
    from evaluate_evidence_peaks import evidence, occlude
    from locked_model import read_peaks, net
    from analyse_stage1 import sigmoid
    sc, T, nets, library = data(); jm = sc.index("Monoterpenoids")
    ref = defaultdict(list)
    for r in list(csv.reader(open(ROOT / "measured_primary_metabolites/peaklists_compounds.csv", encoding="utf-8-sig"), delimiter="\t"))[1:]:
        ref[r[0].strip()].append((float(r[1]), float(r[2])))
    def source(h, c):
        k = [t for t, ds in ref.items() if any(abs(h - a) <= 0.03 and abs(c - b) <= 0.5 for a, b in ds)]
        return k or ["(no match to a measured primary metabolite)"]
    multi_scaffold = json.load(open(ROOT / "results_evaluations/multi_scaffold/multi_scaffold_mixture.json", encoding="utf-8"))["mixture"]
    P = {}
    for p in (ROOT / "results_evaluations/multi_scaffold").glob("run_*_has/scafscan_batch.json"):
        P |= {m["sample"]: m["P_36"] for m in json.load(open(p, encoding="utf-8"))["samples"]}
    fatty = {"Fatty Acids and Conjugates", "Fatty acyls", "Fatty amides", "Fatty esters", "Small peptides"}
    kb = [s for s in sc if s not in fatty]
    wrong = [x for x in multi_scaffold if x["b_background"] > 0 and "Monoterpenoids" not in x["cls_name"] and x["id"] in P
           and sum(P[x["id"]][s] > P[x["id"]]["Monoterpenoids"] for s in kb) < 3]
    sample = [(f"Q_{x['id']}", ROOT / "results_evaluations/multi_scaffold/peaks" / x["id"] / "hsqc_peaks.csv", x["solv"]) for x in wrong[:20]]
    out = {"n_mixture_stage2_false_call_top3": len(wrong), "sample": {}}; counts = Counter(); count_peaks = 0
    for name, p, solv in sample:
        d = net(read_peaks(p)); idx, z, D = occlude(nets, library, d, solv)
        Pm = float(sigmoid(z / T)[jm]); bc = evidence(D[:, jm], k=5)
        ds = []
        for k in bc:
            h, c = float(d[idx[k], 1]), float(d[idx[k], 0]); source_info = source(h, c)
            ds.append({"dH": round(h, 3), "dC": round(c, 1), "delta": round(float(D[k, jm]), 3), "source": source_info})
            for t in source_info:
                counts[t] += 1
            count_peaks += 1
        out["sample"][name] = {"P_mono": round(Pm, 3), "peaks_evidence": ds}
        print(name, round(Pm, 2), [(x["dH"], x["dC"], x["source"][0][:18]) for x in ds], flush=True)
    out["count_source_peaks_evidence"] = dict(counts.most_common()); out["total_peaks_evidence"] = count_peaks
    (OUT / "diagnosis.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({"total": count_peaks, "source": counts.most_common(15)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
