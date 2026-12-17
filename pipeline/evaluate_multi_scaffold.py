"""Multi-scaffold mixtures: two to four co-isolated mixtures combined with Dirichlet(1) weights, with and without measured
primary metabolites; ScafScan and library baseline with a mixture-level bootstrap."""
import inputs
inputs.install()
import os
import csv, hashlib, json, subprocess, sys
from collections import defaultdict

import numpy as np
from sklearn.metrics import average_precision_score

from evaluation_utils import ROOT

CO_ISOLATED = ROOT / "results_evaluations/co_isolated"; MULTI_SCAFFOLD = ROOT / "results_evaluations/multi_scaffold"; MULTI_SCAFFOLD.mkdir(parents=True, exist_ok=True)
FATTY_CLASSES = ["Fatty Acids and Conjugates", "Fatty acyls", "Fatty amides", "Fatty esters"]
BACKGROUND = ["D-Glucose", "D-Mannose", "D-Xylose", "L-Rhamnose", "Raffinose", "L-Cysteine", "L-Glutamic acid", "L-Glutamine", "L-Isoleucine",
       "L-Leucine", "L-Methionine", "L-Phenylalanine", "L-Proline", "L-Tryptophane", "L-Tyrosine", "Citric acid", "Malonic acid",
       "Succinic acid", "L-Tartaric acid", "Pimelic acid"]
N_MIXTURES = {"CDCl3": 120, "CD3OD": 120, "DMSO-d6": 40}
TOL_H, TOL_C, THRESHOLD_ROW = 0.02, 0.3, 0.02


def seed_of(s):
    return int(hashlib.md5(s.encode()).hexdigest()[:8], 16)


def compound_store():
    ds = [json.loads(l) for l in open(ROOT / "hsqc_atlas/strategy1/atlas_components.jsonl", encoding="utf-8")]
    for f in ("strategy1_locked.jsonl", "strategy1_dev.jsonl", "strategy1_direct.jsonl"):
        ds += [json.loads(l) for l in open(ROOT / "strategy1" / f, encoding="utf-8")]
    u = {}
    for d in ds:
        u.setdefault(d["inchikey_first_block"], d)
    return u


def compound_peaks(d, w):
    lit = np.array(d["lit"], dtype=float); nh = lit[:, 2]
    cr = np.round(lit[:, 0], 1); _, inv, cnt = np.unique(cr, return_inverse=True, return_counts=True)
    n1 = np.where((nh == 2) & (cnt[inv] >= 2), 1.0, np.maximum(nh, 1.0))
    return [[h, c, w * q] for (c, h, _), q in zip(lit, n1)]


def merge_filter(peaks):
    peaks = sorted(peaks, key=lambda x: -x[2]); g = []
    for h, c, I in peaks:
        k = next((x for x in g if abs(x[0] - h) <= TOL_H and abs(x[1] - c) <= TOL_C), None)
        if k:
            k[2] += I
        else:
            g.append([h, c, I])
    M = max(x[2] for x in g)
    return [x for x in g if x[2] >= THRESHOLD_ROW * M]


def write_log(th, peaks):
    th.mkdir(parents=True, exist_ok=True)
    with open(th / "hsqc_peaks.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f); w.writerow(["h", "c", "i"]); w.writerows([[round(a, 4), round(b, 3), round(c * 1e4, 2)] for a, b, c in peaks])


def correct():
    co_isolated = json.load(open(CO_ISOLATED / "co_isolated_mixture.json", encoding="utf-8"))["mixture"]; u = compound_store()
    ref = defaultdict(list)
    for r in list(csv.reader(open(ROOT / "measured_primary_metabolites/peaklists_compounds.csv", encoding="utf-8-sig"), delimiter="\t"))[1:]:
        ref[r[0].strip()].append((float(r[1]), float(r[2]), float(r[3])))
    assert all(n in ref for n in BACKGROUND), [n for n in BACKGROUND if n not in ref]
    for x in co_isolated:
        lw = defaultdict(float)
        for c in x["compounds"]:
            lw[c["sc"]] += c["w"]
        x["dominant"] = max(lw, key=lw.get)
    rng = np.random.default_rng(2547405529); mix = []
    for solv, n in N_MIXTURES.items():
        article = [x for x in co_isolated if x["solv"] == solv]
        for _ in range(n):
            k = int(rng.integers(2, 5)); select, dominant = [], set()
            for j in rng.permutation(len(article)):
                if article[j]["dominant"] not in dominant:
                    select.append(article[j]); dominant.add(article[j]["dominant"])
                if len(select) == k:
                    break
            b = float(rng.uniform(0.2, 0.6)) if solv != "CDCl3" else 0.0
            W = rng.dirichlet(np.ones(len(select))) * (1 - b)
            peaks, lw = [], defaultdict(float)
            for x, Wj in zip(select, W):
                for c in x["compounds"]:
                    peaks += compound_peaks(u[c["inchikey_first_block"]], Wj * c["w"]); lw[c["sc"]] += Wj * c["w"] / (1 - b)
            code = f"Q{len(mix):03d}"; rec = {"id": code, "solv": solv, "k": len(select), "article": [x["id"] for x in select], "fractions_article": [round(float(v), 4) for v in W],
                                           "cls_name": sorted(lw), "main_classes": sorted(l for l, v in lw.items() if v >= 0.2), "b_background": round(b, 3), "background": []}
            if b > 0:
                nn = int(rng.integers(3, 9)); select_background = [BACKGROUND[i] for i in rng.choice(len(BACKGROUND), nn, replace=False)]
                wn = rng.dirichlet(np.ones(nn)) * b; dn = []
                for t, wi in zip(select_background, wn):
                    mx = max(r[2] for r in ref[t])
                    dn += [[h, c, wi * 2.0 * I / mx] for h, c, I in ref[t]]
                rec["background"] = [[t, round(float(v), 4)] for t, v in zip(select_background, wn)]
                write_log(MULTI_SCAFFOLD / "peaks" / code, merge_filter(peaks + dn)); write_log(MULTI_SCAFFOLD / "peaks" / (code + "_no_background"), merge_filter(peaks))
            else:
                write_log(MULTI_SCAFFOLD / "peaks" / code, merge_filter(peaks))
            mix.append(rec)
    out = {"protocol": "analysis plan of the additional evaluations, section 3b (multi-scaffold mixtures)", "n_mixture": len(mix), "mixture": mix}
    p = MULTI_SCAFFOLD / "multi_scaffold_mixture.json"; p.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    from collections import Counter
    fatty = set(FATTY_CLASSES)
    print(json.dumps({"n_mixture": len(mix), "k": dict(Counter(x["k"] for x in mix)), "n_positive_classes_mean": round(float(np.mean([len(set(x["cls_name"]) - fatty) for x in mix])), 2),
                      "md5": hashlib.md5(p.read_bytes()).hexdigest()}, ensure_ascii=False, indent=1))


def run():
    d = json.load(open(MULTI_SCAFFOLD / "multi_scaffold_mixture.json", encoding="utf-8"))["mixture"]
    group = defaultdict(list)
    for x in d:
        group[(x["solv"], "has")].append(x["id"])
        if x["b_background"] > 0:
            group[(x["solv"], "no")].append(x["id"] + "_no_background")
    for (solv, kind), ids in group.items():
        out_dir = MULTI_SCAFFOLD / f"run_{solv}_{kind}"
        if not (out_dir / "scafscan_batch.json").exists():
            subprocess.run([sys.executable, "-B", "-m", "scafscan", "--peaks", *[str(MULTI_SCAFFOLD / "peaks" / i / "hsqc_peaks.csv") for i in ids],
                            "--solvent", solv, "--mode", "crude", "--no-evidence", "--out", str(out_dir)], check=True, cwd=os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from locked_model import data
    from locked_model import filter_hsqc
    from locked_model import read_peaks, net
    sc, _, _, library = data(); lib = {}
    for (solv, kind), ids in group.items():
        for i in ids:
            rows = read_peaks(MULTI_SCAFFOLD / "peaks" / i / "hsqc_peaks.csv"); keep, _, _ = filter_hsqc(rows, solv, "high")
            lib[i] = dict(zip(sc, [round(float(v), 5) for v in library.score(net([rows[j] for j in keep]), solv)]))
    (MULTI_SCAFFOLD / "multi_scaffold_lib.json").write_text(json.dumps(lib, ensure_ascii=False), encoding="utf-8")
    print("done", len(lib))


def score_set():
    d = json.load(open(MULTI_SCAFFOLD / "multi_scaffold_mixture.json", encoding="utf-8"))["mixture"]
    P = {}
    for p in MULTI_SCAFFOLD.glob("run_*/scafscan_batch.json"):
        P |= {m["sample"]: m["P_36"] for m in json.load(open(p, encoding="utf-8"))["samples"]}
    B = json.load(open(MULTI_SCAFFOLD / "multi_scaffold_lib.json", encoding="utf-8"))
    sc = json.load(open(ROOT / "vocabulary.json", encoding="utf-8"))["sc"]; kb = [s for s in sc if s not in FATTY_CLASSES + ["Small peptides"]]
    rec = {x["id"]: x for x in d}
    pos = {i: set(x["cls_name"]) & set(kb) for i, x in rec.items()}; main = {i: set(x["main_classes"]) & set(kb) for i, x in rec.items()}

    def rank_columns(V, l):
        return int(sum(V[s] > V[l] for s in kb) + 1)

    def indices(sub, suffix=""):
        class_ap = [k for k in kb if 10 <= sum(k in pos[i] for i in sub) <= len(sub) - 10]
        out = {}
        for name, V in (("model", P), ("library_baseline", B)):
            ap = {}
            for k in class_ap:
                y = np.array([k in pos[i] for i in sub]); s = np.array([V[i + suffix][k] for i in sub])
                if 0 < y.sum() < len(y):
                    ap[k] = float(average_precision_score(y, s))
            hs = [rank_columns(V[i + suffix], l) for i in sub for l in pos[i]]; hc = [rank_columns(V[i + suffix], l) for i in sub for l in main[i]]
            mono = [rank_columns(V[i + suffix], "Monoterpenoids") <= 3 for i in sub if "Monoterpenoids" not in pos[i]]
            out[name] = {"AUPRC_macro": float(np.mean(list(ap.values()))) if ap else float("nan"), "AUPRC_cls": ap,
                        "recall@3": float(np.mean(np.array(hs) <= 3)), "recall@5": float(np.mean(np.array(hs) <= 5)),
                        "recall@3_main_classes": float(np.mean(np.array(hc) <= 3)) if hc else float("nan"),
                        "mono_wrong_top3": float(np.mean(mono)) if mono else float("nan")}
        return out

    ids = list(rec); base = indices(ids)
    rng = np.random.default_rng(1411852347); bt = defaultdict(list)
    for _ in range(2000):
        sub = list(rng.choice(ids, len(ids), replace=True)); c = indices(sub)
        for k in ("AUPRC_macro", "recall@3", "recall@5", "recall@3_main_classes"):
            bt[k + "_model"].append(c["model"][k]); bt[k + "_LIB"].append(c["library_baseline"][k]); bt[k + "_diff"].append(c["model"][k] - c["library_baseline"][k])
    q = lambda v: [round(float(np.nanpercentile(v, 2.5)), 3), round(float(np.nanpercentile(v, 97.5)), 3)]
    r3 = lambda c: {t: {k: (round(v, 3) if isinstance(v, float) else {a: round(b, 3) for a, b in v.items()}) for k, v in c[t].items()} for t in c}
    summary = {"n_mixture": len(ids), "n_positive_pairs": sum(len(pos[i]) for i in ids), "main": r3(base), "CI": {k: q(v) for k, v in bt.items()},
           "criterion1_auprc_above_library": bool(np.nanpercentile(bt["AUPRC_macro_diff"], 2.5) > 0), "criterion2_recall5_above_library": bool(np.nanpercentile(bt["recall@5_diff"], 2.5) > 0)}
    summary["by_solvent"] = {solv: r3(indices([i for i in ids if rec[i]["solv"] == solv])) for solv in N_MIXTURES}
    summary["by_k"] = {k: r3(indices([i for i in ids if rec[i]["k"] == k])) for k in (2, 3, 4)}
    with_background = [i for i in ids if rec[i]["b_background"] > 0]
    summary["with_background"] = r3(indices(with_background)); summary["no_background"] = r3(indices(with_background, "_no_background"))
    summary["p_small_peptides_mean"] = {"with_background": round(float(np.mean([P[i]["Small peptides"] for i in with_background])), 3),
                                  "no_background": round(float(np.mean([P[i + "_no_background"]["Small peptides"] for i in with_background])), 3)}
    (MULTI_SCAFFOLD / "multi_scaffold_results.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    drop = lambda c: {t: {k: v for k, v in c[t].items() if k != "AUPRC_cls"} for t in c}
    print(json.dumps({"main": drop(summary["main"]), "CI": summary["CI"], "criterion_1": summary["criterion1_auprc_above_library"], "criterion_2": summary["criterion2_recall5_above_library"],
                      "AUPRC_cls": {t: summary["main"][t]["AUPRC_cls"] for t in summary["main"]},
                      "by_solvent": {solv: drop(c) for solv, c in summary["by_solvent"].items()}, "by_k": {k: drop(c) for k, c in summary["by_k"].items()},
                      "with_background": drop(summary["with_background"]), "no_background": drop(summary["no_background"]), "p_small_peptides_mean": summary["p_small_peptides_mean"]}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    {"correct": correct, "run": run, "score_set": score_set}[sys.argv[1]]()
