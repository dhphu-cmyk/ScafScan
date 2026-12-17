"""Retraining strategy 1: fixes the list of evaluated superclasses and the weak groups of the new locked set before training (label
counts only).
"""
import inputs
inputs.install()
import collections, gzip, json, pickle

from evaluation_utils import ROOT, vocabulary

GROUPS = {"G1_phenolic": ["Phenolic acids (C6-C1)"], "G2_acid_fatty": ["Fatty Acids and Conjugates", "Fatty acyls"],
        "G3_mono": ["Monoterpenoids"], "G4_sesqui": ["Sesquiterpenoids"]}


def main():
    sc = vocabulary()["sc"]
    strategy1 = [json.loads(l) for l in open(ROOT / "strategy1/strategy1_locked.jsonl", encoding="utf-8")]
    background = json.load(open(ROOT / "hsqc_atlas/strategy1/background_nafm.json", encoding="utf-8"))
    compounds = collections.Counter(x["sc"] for x in strategy1)
    ds = pickle.load(gzip.open(ROOT / "sets/strategy1_locked.pkl.gz", "rb"))["ds"]
    pos = collections.Counter(s for h in ds for s in h["sc"]); positive_old = collections.Counter(s for h in ds for s in h["sc_old"])
    cls_name = sorted(s for s in sc if compounds[s] >= 5)
    group = {}
    for g, ls in GROUPS.items():
        n_compounds = sum(compounds[s] for s in ls) + sum(1 for v in background.values() if v["sc"] in ls)
        n_positive = sum(1 for h in ds if set(h["sc"]) & set(ls))
        n_positive_old = sum(1 for h in ds if set(h["sc_old"]) & set(ls))
        group[g] = {"cls_name": ls, "n_compound_strategy1": sum(compounds[s] for s in ls), "n_compound_background": n_compounds - sum(compounds[s] for s in ls),
                   "positive_new": n_positive, "positive_old": n_positive_old, "compute": bool(n_compounds >= 5 and n_positive >= 20)}
    out = {"cls_strategy1": cls_name, "group_weak": group, "group_compute": [g for g, v in group.items() if v["compute"]],
           "cls_name": {s: {"n_compound": compounds[s], "positive_new": pos[s], "positive_old": positive_old[s]} for s in sc if compounds[s] or pos[s]},
           "n_mixture": len(ds), "n_compound": len(strategy1)}
    (ROOT / "strategy1/strategy1_criteria.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in out.items() if k != "cls_name"}, ensure_ascii=False, indent=1))
    for s, v in out["cls_name"].items():
        print(f"{s:<36} compounds {v['n_compound']:>4} positives new {v['positive_new']:>5} old {v['positive_old']:>5}")


if __name__ == "__main__":
    main()
