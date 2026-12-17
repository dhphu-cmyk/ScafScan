"""Mixtures of co-isolated compounds from HSQC-Atlas articles: construction (abundances from LogNormal(0, 1)), ScafScan
and library baseline, macro AUPRC and recall at 3 and 5 with an article-level bootstrap."""
import inputs
inputs.install()
import os
import csv, hashlib, json, subprocess, sys
from collections import defaultdict

import numpy as np
from sklearn.metrics import average_precision_score

from evaluation_utils import ROOT

CO_ISOLATED = ROOT / "results_evaluations/co_isolated"; CO_ISOLATED.mkdir(parents=True, exist_ok=True)
SOLV = {"DMSO-d6": "DMSO-d6", "DMSO": "DMSO-d6", "CD3OD": "CD3OD", "MeOD": "CD3OD", "MeOH-d4": "CD3OD", "methanol-d4": "CD3OD",
      "Methanol-d4": "CD3OD", "CDCl3": "CDCl3", "CDCL3": "CDCl3"}
FATTY_CLASSES = ["Fatty Acids and Conjugates", "Fatty acyls", "Fatty amides", "Fatty esters"]
TOL_H, TOL_C, THRESHOLD_ROW = 0.02, 0.3, 0.02


LEGACY_SALT_CO_ISOLATED = bytes.fromhex("736361667363616e2d70332d76317c").decode()

def seed_of(s):
    return int(hashlib.md5(s.encode()).hexdigest()[:8], 16)


def correct():
    from simulator import ComponentStore
    train = {comp.id for comp in ComponentStore.from_store("train").ds}
    for l in open(ROOT / "results_reference/reference_labeled.jsonl", encoding="utf-8"):
        d = json.loads(l)
        if d.get("part") == "train" and d.get("inchikey_first_block"):
            train.add(d["inchikey_first_block"])
    t2dev = {json.loads(l)["inchikey_first_block"] for l in open(ROOT / "external/dev.jsonl", encoding="utf-8")}
    sp = {r["spectrum_id"]: r["paper_id"] for r in csv.DictReader(open(ROOT / "hsqc_atlas/spectra.csv", encoding="utf-8"))}
    ds = [json.loads(l) for l in open(ROOT / "hsqc_atlas/strategy1/atlas_components.jsonl", encoding="utf-8")]
    for f in ("strategy1_locked.jsonl", "strategy1_dev.jsonl", "strategy1_direct.jsonl"):
        ds += [json.loads(l) for l in open(ROOT / "strategy1" / f, encoding="utf-8")]
    uniq = {}
    for d in ds:
        uniq.setdefault(d["inchikey_first_block"], d)
    drop = {"in_store_train": 0, "in_development": 0}
    group = defaultdict(list)
    for d in uniq.values():
        if d["inchikey_first_block"] in train:
            drop["in_store_train"] += 1; continue
        if d["inchikey_first_block"] in t2dev:
            drop["in_development"] += 1; continue
        solv = SOLV.get(d.get("source_solvent", ""))
        if solv and d.get("spectrum_id") in sp and len(d["lit"]) >= 3:
            group[(sp[d["spectrum_id"]], solv)].append(d)
    mix = []
    for (article, solv), v in sorted(group.items()):
        if len(v) < 3:
            continue
        rng = np.random.default_rng(seed_of(LEGACY_SALT_CO_ISOLATED + article + "|" + solv))
        v = sorted(v, key=lambda d: d["inchikey_first_block"])
        if len(v) > 20:
            v = [v[i] for i in sorted(rng.choice(len(v), 20, replace=False))]
        w = rng.lognormal(0.0, 1.0, len(v)); w = w / w.sum()
        peaks = []
        for d, wi in zip(v, w):
            lit = np.array(d["lit"], dtype=float); nh = lit[:, 2]
            cr = np.round(lit[:, 0], 1); _, inv, cnt = np.unique(cr, return_inverse=True, return_counts=True)
            n1 = np.where((nh == 2) & (cnt[inv] >= 2), 1.0, np.maximum(nh, 1.0))
            for (c, h, _), q, n in zip(lit, n1, nh):
                peaks.append([h, c, wi * q * (-1.0 if n == 2 else 1.0)])
        peaks.sort(key=lambda x: -abs(x[2])); merged = []
        for h, c, I in peaks:
            k = next((g for g in merged if abs(g[0] - h) <= TOL_H and abs(g[1] - c) <= TOL_C and np.sign(g[2]) == np.sign(I)), None)
            if k:
                k[2] += I
            else:
                merged.append([h, c, I])
        M = max(abs(g[2]) for g in merged); merged = [g for g in merged if abs(g[2]) >= THRESHOLD_ROW * M]
        code = f"P{len(mix):03d}"; th = CO_ISOLATED / "peaks" / code; th.mkdir(parents=True, exist_ok=True)
        with open(th / "hsqc_peaks.csv", "w", encoding="utf-8", newline="") as f:
            wr = csv.writer(f); wr.writerow(["h", "c", "i"]); wr.writerows([[round(a, 4), round(b, 3), round(c * 1e4, 2)] for a, b, c in merged])
        lw = defaultdict(float)
        for d, wi in zip(v, w):
            lw[d["sc"]] += float(wi)
        mix.append({"id": code, "article": article, "solv": solv, "n_compound": len(v), "n_peaks": len(merged),
                   "compounds": [{"inchikey_first_block": d["inchikey_first_block"], "sc": d["sc"], "w": round(float(wi), 4)} for d, wi in zip(v, w)],
                   "cls_name": sorted(lw), "main_classes": sorted(k for k, x in lw.items() if x >= 0.2)})
    out = {"protocol": "analysis plan of the additional evaluations, section 3a (co-isolated mixtures)", "drop": drop, "n_mixture": len(mix), "mixture": mix}
    p = CO_ISOLATED / "co_isolated_mixture.json"; p.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    from collections import Counter
    print(json.dumps({"n_mixture": len(mix), "drop": drop, "solv": dict(Counter(x["solv"] for x in mix)), "n_compound": sum(x["n_compound"] for x in mix),
                      "n_articles": len({x["article"] for x in mix}), "md5": hashlib.md5(p.read_bytes()).hexdigest()}, ensure_ascii=False, indent=1))


def run():
    d = json.load(open(CO_ISOLATED / "co_isolated_mixture.json", encoding="utf-8"))["mixture"]
    for solv in ("DMSO-d6", "CD3OD", "CDCl3"):
        path_ = [str(CO_ISOLATED / "peaks" / x["id"] / "hsqc_peaks.csv") for x in d if x["solv"] == solv]
        out_dir = CO_ISOLATED / f"run_{solv}"
        if path_ and not (out_dir / "scafscan_batch.json").exists():
            subprocess.run([sys.executable, "-B", "-m", "scafscan", "--peaks", *path_, "--solvent", solv, "--mode", "crude",
                            "--no-evidence", "--out", str(out_dir)], check=True, cwd=os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from locked_model import data
    from locked_model import read_peaks, net
    from locked_model import filter_hsqc
    sc, _, _, library = data(); lib = {}
    for x in d:
        rows = read_peaks(CO_ISOLATED / "peaks" / x["id"] / "hsqc_peaks.csv"); keep, _, _ = filter_hsqc(rows, x["solv"], "high")
        lib[x["id"]] = dict(zip(sc, [round(float(v), 5) for v in library.score(net([rows[i] for i in keep]), x["solv"])]))
    (CO_ISOLATED / "co_isolated_lib.json").write_text(json.dumps(lib, ensure_ascii=False), encoding="utf-8")
    print("done", len(lib))


def score_set():
    d = json.load(open(CO_ISOLATED / "co_isolated_mixture.json", encoding="utf-8"))["mixture"]
    P = {}
    for solv in ("DMSO-d6", "CD3OD", "CDCl3"):
        p = CO_ISOLATED / f"run_{solv}" / "scafscan_batch.json"
        if p.exists():
            P |= {m["sample"]: m["P_36"] for m in json.load(open(p, encoding="utf-8"))["samples"]}
    B = json.load(open(CO_ISOLATED / "co_isolated_lib.json", encoding="utf-8"))
    sc = json.load(open(ROOT / "vocabulary.json", encoding="utf-8"))["sc"]; kb = [s for s in sc if s not in FATTY_CLASSES]
    ids = [x["id"] for x in d]; pos = {x["id"]: set(x["cls_name"]) & set(kb) for x in d}; main = {x["id"]: set(x["main_classes"]) & set(kb) for x in d}
    article = {x["id"]: x["article"] for x in d}; solv_m = {x["id"]: x["solv"] for x in d}
    class_ap = [k for k in kb if 10 <= sum(k in pos[i] for i in ids) <= len(ids) - 10]

    def rank_columns(V, l):
        return int(sum(V[s] > V[l] for s in kb) + 1)

    def indices(sub):
        out = {}
        for name, V in (("model", P), ("library_baseline", B)):
            ap = {}
            for k in class_ap:
                y = np.array([k in pos[i] for i in sub]); s = np.array([V[i][k] for i in sub])
                if 0 < y.sum() < len(y):
                    ap[k] = float(average_precision_score(y, s))
            hs = [rank_columns(V[i], l) for i in sub for l in pos[i]]; hc = [rank_columns(V[i], l) for i in sub for l in main[i]]
            wrong = [len([s for s in sorted(kb, key=lambda s: -V[i][s])[:5] if s not in pos[i]]) for i in sub]
            out[name] = {"AUPRC_macro": float(np.mean(list(ap.values()))) if ap else float("nan"), "AUPRC_cls": ap,
                        "recall@3": float(np.mean(np.array(hs) <= 3)), "recall@5": float(np.mean(np.array(hs) <= 5)),
                        "recall@3_main_classes": float(np.mean(np.array(hc) <= 3)) if hc else float("nan"), "wrong_classes_top5_mean": float(np.mean(wrong))}
        return out

    base = indices(ids)
    article_groups = defaultdict(list)
    for i in ids:
        article_groups[article[i]].append(i)
    article_list = sorted(article_groups); rng = np.random.default_rng(754905008); bt = defaultdict(list)
    for _ in range(2000):
        sub = [i for b in rng.choice(article_list, len(article_list), replace=True) for i in article_groups[b]]
        c = indices(sub)
        for k in ("AUPRC_macro", "recall@3", "recall@5", "recall@3_main_classes"):
            bt[k + "_model"].append(c["model"][k]); bt[k + "_LIB"].append(c["library_baseline"][k]); bt[k + "_diff"].append(c["model"][k] - c["library_baseline"][k])
    q = lambda v: [round(float(np.nanpercentile(v, 2.5)), 3), round(float(np.nanpercentile(v, 97.5)), 3)]
    summary = {"n_mixture": len(ids), "n_articles": len(article_list), "n_positive_pairs": sum(len(pos[i]) for i in ids), "cls_AUPRC": class_ap,
           "fraction_positive_cls": {k: round(float(np.mean([k in pos[i] for i in ids])), 3) for k in class_ap},
           "main": {t: {k: (round(v, 3) if isinstance(v, float) else {a: round(b, 3) for a, b in v.items()}) for k, v in base[t].items()} for t in base},
           "CI": {k: q(v) for k, v in bt.items()}}
    summary["criterion1_auprc_above_library"] = bool(np.nanpercentile(bt["AUPRC_macro_diff"], 2.5) > 0)
    summary["criterion2_recall5_above_library"] = bool(np.nanpercentile(bt["recall@5_diff"], 2.5) > 0)
    summary["by_solvent"] = {solv: {t: {k: round(v, 3) for k, v in c.items() if k != "AUPRC_cls"} for t, c in indices([i for i in ids if solv_m[i] == solv]).items()}
                            for solv in ("DMSO-d6", "CD3OD", "CDCl3") if any(solv_m[i] == solv for i in ids)}
    (CO_ISOLATED / "co_isolated_results.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k not in ("main",)}, ensure_ascii=False, indent=1))
    print(json.dumps({t: {k: v for k, v in summary["main"][t].items() if k != "AUPRC_cls"} for t in summary["main"]}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    {"correct": correct, "run": run, "score_set": score_set}[sys.argv[1]]()
