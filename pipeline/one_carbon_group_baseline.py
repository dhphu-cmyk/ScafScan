"""Upper-bound baseline based on one-carbon structural groups: abundance-weighted group composition of the true
structures, multilayer perceptron trained on simulated mixtures, compared with ScafScan on the co-isolated and multi-scaffold
mixtures."""
import inputs
inputs.install()
import gzip, json, pickle, sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from rdkit import Chem, RDLogger

from compare_deepsat import ROOT, EVAL_DIR, FATTY_CLASSES, _index, seed_of, md5

RDLogger.DisableLog("rdApp.*")
OUT = EVAL_DIR / "group_one_carbon"; OUT.mkdir(parents=True, exist_ok=True)
GROUPS = [("CH3", "[CX4;D1;!$(C[!#6])]"), ("CHx", "[CX4;D2,D3,D4;!$(C[!#6]);!R]"), ("CHx_cy", "[CX4;!$(C[!#6]);R]"),
        ("CHxOH", "[CX4;!$(C[OX2H0][CX3H1,CX3](=O))][OX2H]"),
        ("CHxO", "[CX4;$(C[OD2]);!$(C[OX2H0][CX3H1,CX3](=O));!$(C[OX2H])]"),
        ("CHx=", "[CX3;!$(C~[!#6])]"), ("CHx_ar", "[cX3;!$(c~[!#6])]"), ("RO-CHx_ar", "[cX3;!$(c=O);$(c~[#8X2])]"),
        ("COOR", "[CX3H1,#6X3](=O)[#8X2H0]"), ("ROOCHx", "[CX4;$(C[OX2H0;$(O(C(=O)))])]"), ("COOH", "[CX3](=O)[OX2H1]"),
        ("CHO", "[CX3H1;!$(C[!#6])](=O)"), ("KETONE", "[#6X3H0;!$([#6][!#6])](=O)")]
PATTERNS = [Chem.MolFromSmarts(s) for _, s in GROUPS]
assert all(p is not None for p in PATTERNS), [n for (n, _), p in zip(GROUPS, PATTERNS) if p is None]
ND = len(GROUPS) * 4 + 1
SC = json.load(open(ROOT / "vocabulary.json", encoding="utf-8"))["sc"]


def features(smi):
    m = Chem.MolFromSmiles(smi)
    if m is None:
        return None
    assigned = {}
    for g, p in enumerate(PATTERNS):
        for t in m.GetSubstructMatches(p):
            assigned.setdefault(t[0], g)
    v = np.zeros(ND)
    for a in m.GetAtoms():
        if a.GetAtomicNum() != 6:
            continue
        g = assigned.get(a.GetIdx())
        v[ND - 1 if g is None else g * 4 + min(a.GetTotalNumHs(), 3)] += 1
    return v


def mixed(ds):
    v = sum(w * c for c, w in ds)
    return v / v.sum()


def correct():
    split = json.load(open(ROOT / "store/split.json", encoding="utf-8"))
    by_superclass = defaultdict(list); train = set()
    with gzip.open(ROOT / "store/components.jsonl.gz", "rt", encoding="utf-8") as f:
        for l in f:
            d = json.loads(l); n = d.get("nafm") or {}
            if split.get(d["inchikey_first_block"]) != "train" or n.get("confidence") != "high" or n.get("super_class") not in SC:
                continue
            v = features(d["smiles"])
            if v is not None and v.sum() > 0:
                by_superclass[n["super_class"]].append(v); train.add(d["inchikey_first_block"])
    print("training components:", sum(len(v) for v in by_superclass.values()), "| superclasses with compounds:", len(by_superclass))
    rng = np.random.default_rng(727974180)
    cls_name = [s for s in SC if by_superclass.get(s)]; tw = np.sqrt([len(by_superclass[s]) for s in cls_name]); tw /= tw.sum()
    X, Y = [], []
    for _ in range(60000):
        S = rng.choice([1, 2, 3, 4], p=[0.4, 0.3, 0.2, 0.1])
        select = rng.choice(len(cls_name), S, replace=False, p=tw)
        ds, wsc = [], defaultdict(float)
        for j in select:
            for _k in range(rng.integers(1, 9)):
                c = by_superclass[cls_name[j]][rng.integers(len(by_superclass[cls_name[j]]))]; w = float(rng.lognormal(0, 1))
                ds.append((c, w)); wsc[cls_name[j]] += w
        total = sum(wsc.values())
        X.append(mixed(ds)); Y.append([1 if wsc.get(s, 0) / total >= 0.05 else 0 for s in SC])
    X, Y = np.array(X), np.array(Y)
    from sklearn.neural_network import MLPClassifier
    opened = MLPClassifier(hidden_layer_sizes=(256, 256), early_stopping=True, random_state=0, max_iter=200).fit(X, Y)
    print("MLP iterations", opened.n_iter_, "| best validation score", round(opened.best_validation_score_, 4))
    pickle.dump(opened, open(OUT / "mlp.pkl", "wb"))
    smi = {}
    for p in [ROOT / "hsqc_atlas/strategy1/atlas_components.jsonl"] + [ROOT / "strategy1" / f for f in ("strategy1_locked.jsonl", "strategy1_dev.jsonl", "strategy1_direct.jsonl")]:
        for l in open(p, encoding="utf-8"):
            d = json.loads(l); smi.setdefault(d["inchikey_first_block"], d["smiles"])
    d3 = json.load(open(EVAL_DIR / "co_isolated/co_isolated_mixture.json", encoding="utf-8"))["mixture"]
    missing = sorted({c["inchikey_first_block"] for x in d3 for c in x["compounds"] if c["inchikey_first_block"] not in smi})
    dup = sorted({c["inchikey_first_block"] for x in d3 for c in x["compounds"]} & train)
    assert not missing and not dup, (len(missing), len(dup))
    vec = {c["inchikey_first_block"]: features(smi[c["inchikey_first_block"]]) for x in d3 for c in x["compounds"]}
    co_isolated = {x["id"]: mixed([(vec[c["inchikey_first_block"]], c["w"]) for c in x["compounds"]]) for x in d3}
    total_w = {x["id"]: sum(c["w"] for c in x["compounds"]) for x in d3}
    compounds3 = {x["id"]: x["compounds"] for x in d3}
    multi_scaffold = {}
    for q in json.load(open(EVAL_DIR / "multi_scaffold/multi_scaffold_mixture.json", encoding="utf-8"))["mixture"]:
        article = q["article"] if isinstance(q["article"], list) else json.loads(q["article"].replace("'", '"'))
        comp = q["fractions_article"] if isinstance(q["fractions_article"], list) else json.loads(q["fractions_article"])
        multi_scaffold[q["id"]] = mixed([(vec[c["inchikey_first_block"]], t * c["w"] / total_w[b]) for b, t in zip(article, comp) for c in compounds3[b]])
    residual = {}
    for name, D in (("co_isolated", co_isolated), ("multi_scaffold", multi_scaffold)):
        ids = sorted(D); P = opened.predict_proba(np.array([D[i] for i in ids]))
        residual[name] = {i: {s: round(float(P[k, j]), 6) for j, s in enumerate(SC)} for k, i in enumerate(ids)}
    (OUT / "predict.json").write_text(json.dumps(residual), encoding="utf-8")
    print("predictions co-isolated mixtures", len(residual["co_isolated"]), "multi_scaffold", len(residual["multi_scaffold"]), "| md5", md5(OUT / "predict.json"))


def score_set():
    residual = json.load(open(OUT / "predict.json", encoding="utf-8"))
    q = lambda v: [round(float(np.nanpercentile(v, 2.5)), 3), round(float(np.nanpercentile(v, 97.5)), 3)]
    r3 = lambda c: {k: (round(v, 3) if isinstance(v, float) else {a: round(b, 3) for a, b in v.items()}) for k, v in c.items()}
    PAIRS = [("ScafScan", "Oracle"), ("Oracle", "library_baseline"), ("ScafScan", "library_baseline")]
    CS = ("AUPRC_macro", "recall@3", "recall@5", "recall@3_main_classes")
    RES = {"md5_predict": md5(OUT / "predict.json")}
    CO_ISOLATED = EVAL_DIR / "co_isolated"; d = json.load(open(CO_ISOLATED / "co_isolated_mixture.json", encoding="utf-8"))["mixture"]
    M = {"ScafScan": {}, "library_baseline": json.load(open(CO_ISOLATED / "co_isolated_lib.json", encoding="utf-8")), "Oracle": residual["co_isolated"]}
    for solv in ("DMSO-d6", "CD3OD", "CDCl3"):
        M["ScafScan"] |= {m["sample"]: m["P_36"] for m in json.load(open(CO_ISOLATED / f"run_{solv}" / "scafscan_batch.json", encoding="utf-8"))["samples"]}
    kb = [s for s in SC if s not in FATTY_CLASSES]
    ids = [x["id"] for x in d]; pos = {x["id"]: set(x["cls_name"]) & set(kb) for x in d}; main = {x["id"]: set(x["main_classes"]) & set(kb) for x in d}
    article = {x["id"]: x["article"] for x in d}
    is_ = [k for k in kb if 10 <= sum(k in pos[i] for i in ids) <= len(ids) - 10]
    base = {t: _index(V, ids, kb, pos, main, is_) for t, V in M.items()}
    group = defaultdict(list)
    for i in ids:
        group[article[i]].append(i)
    db = sorted(group); rng = np.random.default_rng(754905008); bt = defaultdict(list)
    for _ in range(2000):
        sub = [i for b in rng.choice(db, len(db), replace=True) for i in group[b]]
        c = {t: _index(V, sub, kb, pos, main, is_) for t, V in M.items()}
        for k in CS:
            for t in M:
                bt[f"{k}|{t}"].append(c[t][k])
            for a, b in PAIRS:
                bt[f"{k}|{a}-{b}"].append(c[a][k] - c[b][k])
    RES["co_isolated"] = {"main": {t: r3(v) for t, v in base.items()}, "CI": {k: q(v) for k, v in bt.items()}}
    MULTI_SCAFFOLD = EVAL_DIR / "multi_scaffold"; rec = {x["id"]: x for x in json.load(open(MULTI_SCAFFOLD / "multi_scaffold_mixture.json", encoding="utf-8"))["mixture"]}
    M = {"ScafScan": {}, "library_baseline": json.load(open(MULTI_SCAFFOLD / "multi_scaffold_lib.json", encoding="utf-8")), "Oracle": residual["multi_scaffold"]}
    for p in MULTI_SCAFFOLD.glob("run_*/scafscan_batch.json"):
        M["ScafScan"] |= {m["sample"]: m["P_36"] for m in json.load(open(p, encoding="utf-8"))["samples"]}
    kb = [s for s in SC if s not in FATTY_CLASSES + ["Small peptides"]]
    pos = {i: set(x["cls_name"]) & set(kb) for i, x in rec.items()}; main = {i: set(x["main_classes"]) & set(kb) for i, x in rec.items()}

    def cs_lib(sub):
        is_ = [k for k in kb if 10 <= sum(k in pos[i] for i in sub) <= len(sub) - 10]
        return {t: _index(V, sub, kb, pos, main, is_) for t, V in M.items()}
    ids = list(rec); base = cs_lib(ids); rng = np.random.default_rng(1411852347); bt = defaultdict(list)
    for _ in range(2000):
        sub = list(rng.choice(ids, len(ids), replace=True)); c = cs_lib(sub)
        for k in CS:
            for t in M:
                bt[f"{k}|{t}"].append(c[t][k])
            for a, b in PAIRS:
                bt[f"{k}|{a}-{b}"].append(c[a][k] - c[b][k])
    RES["multi_scaffold"] = {"main": {t: r3(v) for t, v in base.items()}, "CI": {k: q(v) for k, v in bt.items()}}
    read = lambda batch, hi: "above" if batch > 0 else ("weak" if hi < 0 else "not distinguished")
    RES["Q1_co_isolated"] = read(*RES["co_isolated"]["CI"]["AUPRC_macro|ScafScan-Oracle"]); RES["Q2_multi_scaffold"] = read(*RES["multi_scaffold"]["CI"]["AUPRC_macro|ScafScan-Oracle"])
    (OUT / "compare.json").write_text(json.dumps(RES, ensure_ascii=False, indent=1), encoding="utf-8")
    brief = {b: {t: {k: RES[b]["main"][t][k] for k in CS} for t in RES[b]["main"]} for b in ("co_isolated", "multi_scaffold")}
    print(json.dumps({"brief": brief, "CI": {b: {k: v for k, v in RES[b]["CI"].items() if "-" in k} for b in ("co_isolated", "multi_scaffold")},
                      "Q1": RES["Q1_co_isolated"], "Q2": RES["Q2_multi_scaffold"], "class_auprc_co_isolated_oracle": RES["co_isolated"]["main"]["Oracle"]["AUPRC_cls"]},
                     ensure_ascii=False, indent=1))


if __name__ == "__main__":
    {"correct": correct, "score_set": score_set}[sys.argv[1]]()
