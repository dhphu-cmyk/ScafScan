"""Spike-in evaluation: compounds unseen by ScafScan added to the peak lists of 20 crude extracts at four levels;
detection rate of their superclass in the top five, compared with the library baseline.
  python -B evaluate_spike_in.py select | run | score_set"""
import inputs
inputs.install()
import os
import csv, gzip, hashlib, io, json, sys, time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from evaluation_utils import ROOT

RES = ROOT / "results_evaluations"; RES.mkdir(exist_ok=True)
EXTRACTS_DIR = Path(os.environ.get("SCAFSCAN_EXTRACTS", "crude_extract_peak_lists"))
FATTY_CLASSES = ["Fatty Acids and Conjugates", "Fatty acyls", "Fatty amides", "Fatty esters"]
LEVELS = [0.03, 0.1, 0.3, 1.0]
SOLVENT_MAP = {"DMSO-d6": "DMSO-d6", "DMSO": "DMSO-d6", "CD3OD": "CD3OD", "MeOD": "CD3OD", "MeOH-d4": "CD3OD", "methanol-d4": "CD3OD",
          "Methanol-d4": "CD3OD"}
TOL_H, TOL_C = 0.02, 0.3
MAX_PER_CLASS, MIN_PER_CLASS = 15, 10


def seed_of(s):
    return int(hashlib.md5(s.encode()).hexdigest()[:8], 16)


def select():
    from simulator import ComponentStore
    voc = json.loads((ROOT / "vocabulary.json").read_text(encoding="utf-8")); vocab = set(voc["sc"])
    train = {comp.id for comp in ComponentStore.from_store("train").ds}
    for l in open(ROOT / "results_reference/reference_labeled.jsonl", encoding="utf-8"):
        d = json.loads(l)
        if d.get("part") == "train" and d.get("inchikey_first_block"):
            train.add(d["inchikey_first_block"])
    cand = {}
    for l in open(ROOT / "external/locked.jsonl", encoding="utf-8"):
        d = json.loads(l); n = d.get("nafm") or {}
        solv = SOLVENT_MAP.get(d["solvent"])
        if n.get("confidence") != "high" or not solv or not d["hsqc"] or len(d["hsqc"]) < 3 or d["inchikey_first_block"] in train:
            continue
        sc = n["super_class"]
        if sc not in vocab or sc in FATTY_CLASSES:
            continue
        a = np.array([[x[0], x[1], abs(x[2]), x[3] if x[3] in (1, -1) else 1] for x in d["hsqc"]], dtype=float)
        cand[d["inchikey_first_block"]] = {"id": d["npid"], "inchikey_first_block": d["inchikey_first_block"], "source": "npmrd_locked_test", "sc": sc, "solv": solv, "peaks": a}
    for l in open(ROOT / "hsqc_atlas/strategy1/atlas_components.jsonl", encoding="utf-8"):
        d = json.loads(l); solv = SOLVENT_MAP.get(d["source_solvent"])
        if d["part"] != "train" or not solv or len(d["lit"]) < 3 or d["inchikey_first_block"] in train or d["inchikey_first_block"] in cand:
            continue
        if d["sc"] not in vocab or d["sc"] in FATTY_CLASSES:
            continue
        lit = np.array(d["lit"], dtype=float); nh = lit[:, 2]
        cr = np.round(lit[:, 0], 1); _, inv, cnt = np.unique(cr, return_inverse=True, return_counts=True)
        w = np.where((nh == 2) & (cnt[inv] >= 2), 1.0, np.maximum(nh, 1.0))
        a = np.stack([lit[:, 0], lit[:, 1], w, np.where(nh == 2, -1.0, 1.0)], 1)
        cand[d["inchikey_first_block"]] = {"id": d["id"], "inchikey_first_block": d["inchikey_first_block"], "source": "hsqc_atlas_" + d["route"], "sc": d["sc"], "solv": solv, "peaks": a}
    by_ = {}
    for k, v in cand.items():
        by_.setdefault(v["sc"], []).append(k)
    rng = np.random.default_rng(928996320); selected_ = []
    for sc in sorted(by_):
        ds = sorted(by_[sc])
        if len(ds) < MIN_PER_CLASS:
            continue
        for k in rng.permutation(ds)[:MAX_PER_CLASS]:
            v = dict(cand[k]); a = v["peaks"]; a[:, 2] = a[:, 2] / a[:, 2].max()
            v["peaks"] = [[round(float(x), 4) for x in r] for r in a]; selected_.append(v)
    out = {"protocol": "analysis plan of the additional evaluations, section 1 (spike-in)", "seed_of": "scafscan-spike_in-initial", "n_candidates_by_class": {s: len(v) for s, v in by_.items()},
           "cls_name": sorted({v["sc"] for v in selected_}), "compounds": selected_}
    p = RES / "spike_in_compound.json"; p.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    from collections import Counter
    print(json.dumps({"n_compound": len(selected_), "cls_name": dict(Counter(v["sc"] for v in selected_)), "source": dict(Counter(v["source"][:1] for v in selected_)),
                      "solv": dict(Counter(v["solv"] for v in selected_)), "md5": hashlib.md5(p.read_bytes()).hexdigest()}, ensure_ascii=False, indent=1))


def add(rows, peaks, s):
    M = max(abs(r[2]) for r in rows); out = [list(r) for r in rows]
    H = np.array([r[0] for r in rows]); C = np.array([r[1] for r in rows]); S = np.sign([r[2] for r in rows])
    for c, h, w, sign in peaks:
        I = s * M * w * sign
        k = np.where((np.abs(H - h) <= TOL_H) & (np.abs(C - c) <= TOL_C) & (S == np.sign(sign)))[0]
        if len(k):
            j = int(k[np.argmin(np.abs(H[k] - h) + np.abs(C[k] - c) / 15)]); out[j][2] += I
        else:
            out.append([h, c, I])
    return [tuple(r) for r in out]


_W = {}


def _init_worker():
    import torch
    torch.set_num_threads(2)
    from locked_model import data
    sc, T, nets, library = data(); _W.update(sc=sc, T=T, nets=nets, library=library)


def _run_background(args):
    name, rows, compounds = args
    from analyse_stage1 import sigmoid
    from locked_model import predict4
    from train_stage1 import encode_peaks
    from locked_model import net
    sc, T, nets, library = _W["sc"], _W["T"], _W["nets"], _W["library"]
    kb = [j for j, s in enumerate(sc) if s not in FATTY_CLASSES]
    sample = [("", -1.0, rows)] + [(c["inchikey_first_block"], s, add(rows, c["peaks"], s)) for c in compounds for s in LEVELS]
    ds = [net(r) for _, _, r in sample]
    xs = [encode_peaks(d, "DMSO-d6", False) for d in ds]
    LIB = np.array([library.score(d, "DMSO-d6") for d in ds], dtype=np.float32)
    r = {t: predict4(m, xs, list(LIB) if nb else [np.zeros(0, np.float32)] * len(xs)) for t, m, nb in nets}
    z = (np.mean([r[f"m-s{i}"][0] for i in range(3)], 0) + r["lib_input"][0]) / 2
    P = sigmoid(z / T)[:, :len(sc)]; B = LIB[:, :len(sc)]

    def rank_columns(V, i, j):
        return int(sum(V[i, q] > V[i, j] for q in kb) + 1)

    def top5(V, i):
        return set(sorted(kb, key=lambda q: -V[i, q])[:5])

    cls_name = {c["inchikey_first_block"]: sc.index(c["sc"]) for c in compounds}
    t0P, t0B = top5(P, 0), top5(B, 0); contrib = []
    for i in range(1, len(sample)):
        ik, s, _ = sample[i]; j = cls_name[ik]
        tP, tB = top5(P, i), top5(B, i)
        contrib.append([name, ik, s, rank_columns(P, 0, j), rank_columns(P, i, j), round(float(P[0, j]), 4), round(float(P[i, j]), 4),
                     rank_columns(B, 0, j), rank_columns(B, i, j), len((tP - t0P) - {j}), len((tB - t0B) - {j})])
    return contrib


def run():
    from locked_model import filter_hsqc
    from locked_model import read_peaks
    import locked_model as K
    assert K.check(), "model, pipeline or analysis plan changed since locking"
    d = json.load(open(RES / "spike_in_compound.json", encoding="utf-8")); compounds = d["compounds"]
    background = []
    for p in sorted(EXTRACTS_DIR.glob("E*/hsqc_peaks.csv")):
        rows = read_peaks(p); keep, _, _ = filter_hsqc(rows, "DMSO-d6", "high"); background.append((p.parent.name, [rows[i] for i in keep], compounds))
    t0 = time.time(); res = []
    with Pool(6, initializer=_init_worker) as pool:
        for contrib in pool.imap_unordered(_run_background, background):
            res += contrib; print(contrib[0][0], len(res), f"{time.time() - t0:.0f}s", flush=True)
    columns = ["background", "inchikey_first_block", "level", "rank_P_before", "rank_P_after", "P_before", "P_after", "rank_library_baseline_before", "rank_library_baseline_after", "other_classes_new_top5_p", "other_classes_new_top5_lib"]
    buf = io.StringIO(); w = csv.writer(buf); w.writerow(columns); w.writerows(sorted(res, key=lambda x: (x[0], x[1], x[2])))
    with gzip.open(RES / "spike_in_run.csv.gz", "wt", encoding="utf-8", newline="") as f:
        f.write(buf.getvalue())
    print("done", len(res), "runs", f"{time.time() - t0:.0f}s")


def score_set():
    d = json.load(open(RES / "spike_in_compound.json", encoding="utf-8")); class_of = {c["inchikey_first_block"]: c["sc"] for c in d["compounds"]}
    source = {c["inchikey_first_block"]: c["source"][0] for c in d["compounds"]}; solv_c = {c["inchikey_first_block"]: c["solv"] for c in d["compounds"]}
    with gzip.open(RES / "spike_in_run.csv.gz", "rt", encoding="utf-8") as f:
        R = list(csv.DictReader(f))
    for r in R:
        for k in ("level", "P_before", "P_after"):
            r[k] = float(r[k])
        for k in ("rank_P_before", "rank_P_after", "rank_library_baseline_before", "rank_library_baseline_after", "other_classes_new_top5_p", "other_classes_new_top5_lib"):
            r[k] = int(r[k])
        r["sc"] = class_of[r["inchikey_first_block"]]
    cls_name = sorted({r["sc"] for r in R})

    def dr(rows, columns):
        tr, sa = f"rank_{columns}_before", f"rank_{columns}_after"
        x = [r[sa] <= 5 for r in rows if r[tr] > 5]
        return (float(np.mean(x)) if x else float("nan")), len(x)

    def table(rows_all):
        out = {}
        for s in LEVELS:
            out[str(s)] = {}
            for k in cls_name:
                rr = [r for r in rows_all if r["level"] == s and r["sc"] == k]
                (a, n), (b, _) = dr(rr, "P"), dr(rr, "library_baseline")
                out[str(s)][k] = {"DR_MODEL": a, "DR_LIB": b, "n_pairs_not_top5": n}
        return out

    score = table(R)
    rng = np.random.default_rng(1608898946); B = 2000
    by_compound = {}
    for r in R:
        by_compound.setdefault((r["sc"], r["inchikey_first_block"]), []).append(r)
    class_compounds = {k: sorted({ik for (s, ik) in by_compound if s == k}) for k in cls_name}
    boot = {str(s): {k: [] for k in cls_name} | {"_macro_P": [], "_macro_LIB": [], "_macro_diff": []} for s in LEVELS}
    for _ in range(B):
        sample = {k: rng.choice(class_compounds[k], len(class_compounds[k]), replace=True) for k in cls_name}
        for s in LEVELS:
            vP, vB = [], []
            for k in cls_name:
                rr = [r for ik in sample[k] for r in by_compound[(k, ik)] if r["level"] == s]
                a, _ = dr(rr, "P"); b, _ = dr(rr, "library_baseline")
                boot[str(s)][k].append((a, b)); vP.append(a); vB.append(b)
            boot[str(s)]["_macro_P"].append(np.nanmean(vP)); boot[str(s)]["_macro_LIB"].append(np.nanmean(vB))
            boot[str(s)]["_macro_diff"].append(np.nanmean(vP) - np.nanmean(vB))
    q = lambda v: [round(float(np.nanpercentile(v, 2.5)), 3), round(float(np.nanpercentile(v, 97.5)), 3)]
    summary = {"n_run": len(R), "cls_name": cls_name, "n_compound_new_cls": {k: len(class_compounds[k]) for k in cls_name}, "by_level": {}}
    for s in LEVELS:
        S = str(s); m = {}
        for k in cls_name:
            a = np.array(boot[S][k], dtype=float)
            m[k] = {"DR_MODEL": round(score[S][k]["DR_MODEL"], 3), "CI_MODEL": q(a[:, 0]), "DR_LIB": round(score[S][k]["DR_LIB"], 3),
                    "CI_LIB": q(a[:, 1]), "n_pairs_not_top5": score[S][k]["n_pairs_not_top5"],
                    "criterion1_detectable": bool(np.nanpercentile(a[:, 0], 2.5) >= 0.5)}
        rr = [r for r in R if r["level"] == s]
        macro_p = float(np.nanmean([score[S][k]["DR_MODEL"] for k in cls_name])); macro_lib = float(np.nanmean([score[S][k]["DR_LIB"] for k in cls_name]))
        summary["by_level"][S] = {"cls_name": m, "DR_MACRO_MODEL": round(macro_p, 3), "CI_MACRO_MODEL": q(boot[S]["_macro_P"]),
                              "DR_macro_LIB": round(macro_lib, 3), "CI_macro_LIB": q(boot[S]["_macro_LIB"]),
                              "diff_macro": round(macro_p - macro_lib, 3), "CI_DIFF_MACRO": q(boot[S]["_macro_diff"]),
                              "criterion2_better_than_library": bool(np.nanpercentile(boot[S]["_macro_diff"], 2.5) > 0),
                              "other_classes_new_top5_mean_model": round(float(np.mean([r["other_classes_new_top5_p"] for r in rr])), 2),
                              "other_classes_new_top5_mean_lib": round(float(np.mean([r["other_classes_new_top5_lib"] for r in rr])), 2),
                              "fraction_already_top5_before": round(float(np.mean([r["rank_P_before"] <= 5 for r in rr])), 3),
                              "dP_median": round(float(np.median([r["P_after"] - r["P_before"] for r in rr])), 3)}
        coverage = {}
        for name, f in (("source_hsqc_atlas", lambda r: source[r["inchikey_first_block"]] == "h"), ("source_npmrd", lambda r: source[r["inchikey_first_block"]] == "n"),
                       ("solv_DMSO", lambda r: solv_c[r["inchikey_first_block"]] == "DMSO-d6"), ("solv_CD3OD", lambda r: solv_c[r["inchikey_first_block"]] == "CD3OD"),
                       ("rank_before_gt10", lambda r: r["rank_P_before"] > 10)):
            sub = [r for r in rr if f(r)]
            a = [np.nan if not [x for x in sub if x["sc"] == k and x["rank_P_before"] > 5] else dr([x for x in sub if x["sc"] == k], "P")[0] for k in cls_name]
            b = [np.nan if not [x for x in sub if x["sc"] == k and x["rank_library_baseline_before"] > 5] else dr([x for x in sub if x["sc"] == k], "library_baseline")[0] for k in cls_name]
            coverage[name] = {"n_run": len(sub), "DR_MACRO_MODEL": round(float(np.nanmean(a)), 3), "DR_macro_LIB": round(float(np.nanmean(b)), 3)}
        summary["by_level"][S]["coverage"] = coverage
        summary["by_level"][S]["criterion3_other_classes_le_1"] = summary["by_level"][S]["other_classes_new_top5_mean_model"] <= 1 if s == 0.3 else None
    summary["detection_limit"] = {k: next((s for s in LEVELS if summary["by_level"][str(s)]["cls_name"][k]["criterion1_detectable"]), None) for k in cls_name}
    p = RES / "spike_in_results.json"; p.write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({S: {k: v for k, v in summary["by_level"][S].items() if k not in ("cls_name", "coverage")} for S in summary["by_level"]}, ensure_ascii=False, indent=1))
    print("detection limit:", summary["detection_limit"])


if __name__ == "__main__":
    {"select": select, "run": run, "score_set": score_set}[sys.argv[1]]()
