"""Strategy 3: warning flag "Monoterpenoids may be caused by free sugars" for ScafScan. The model and P are not changed; the flag
matches reference peak lists of free sugars (both anomers where relevant) after a solvent offset search and is scored with the
predefined criteria C1-C3.
"""
import inputs
inputs.install()
import gzip, hashlib, json, math, pickle, sys
from collections import Counter, defaultdict

import numpy as np

from evaluation_utils import ROOT
from strategy2_simulator import SOLVENT_TRANSFER

OUT = ROOT / "results_strategy3"; OUT.mkdir(exist_ok=True)
EVAL_DIR = ROOT / "results_evaluations"
POSITIVE = ["D-glucose", "D-fructose", "D-galactose", "D-mannose", "D-xylose", "L-arabinose", "raffinose", "sucrose", "myo-inositol"]
TWO_ANOMERS = {"D-glucose", "D-galactose", "D-mannose"}
TOL_H, TOL_C = 0.05, 1.0
OH = np.round(np.arange(-0.12, 0.12001, 0.02), 3)
OC = np.round(np.arange(-3.0, 3.0001, 0.1), 2)
FRACTION, MIN_PEAKS, MIN_PEAKS_FORM = 0.6, 4, 3
FATTY_CLASSES = ["Fatty Acids and Conjugates", "Fatty acyls", "Fatty amides", "Fatty esters"]
MONO = "Monoterpenoids"
ZEN = {"D-Glucose": "D-glucose", "D-Mannose": "D-mannose", "D-Xylose": "D-xylose", "Raffinose": "raffinose", "L-Rhamnose": None}


def reference(solv):
    out = {}
    for l in open(ROOT / "store/primary_background_strategy2.jsonl", encoding="utf-8"):
        x = json.loads(l)
        if x["name"] not in POSITIVE:
            continue
        forms = []
        for share in x["form"]:
            hs = share["hsqc"].get(solv)
            if not hs:
                continue
            src = share.get("transferred_from", {}).get(solv) or [None] * len(hs)
            R = []
            for (c, h, *_), s in zip(hs, src):
                nets, _, mc, _ = SOLVENT_TRANSFER[(s, solv)] if s and (s, solv) in SOLVENT_TRANSFER else (0.0, 0, 0.0, 0)
                R.append((h + nets, c + mc))
            forms.append((share["form_name"], np.array(R, dtype=float)))
        if forms:
            out[x["name"]] = forms
    return out


def detect_positive(X, ref):
    has = {}
    if len(X) == 0:
        return has
    for name, forms in ref.items():
        R = np.concatenate([r for _, r in forms]); lab = np.concatenate([[i] * len(r) for i, (_, r) in enumerate(forms)])
        dH = X[None, :, 0] - R[:, None, 0]; dC = X[None, :, 1] - R[:, None, 1]
        best = None
        for oh in OH:
            nets = np.abs(dH - oh) <= TOL_H
            if not nets.any():
                continue
            hit = ((np.abs(dC[None] - OC[:, None, None]) <= TOL_C) & nets[None]).any(2)
            cnt = hit.sum(1)
            for k in np.flatnonzero(cnt == cnt.max()):
                key = (int(cnt[k]), -abs(float(OC[k])), -abs(float(oh)))
                if best is None or key > best[0]:
                    best = (key, float(oh), float(OC[k]), hit[k])
        if best is None:
            continue
        _, oh, oc, h = best
        if name in TWO_ANOMERS:
            ok = all(h[lab == i].sum() >= max(MIN_PEAKS_FORM, math.ceil(FRACTION * (lab == i).sum())) for i in range(len(forms)))
            ok = ok and len(forms) >= 2
        else:
            ok = h.sum() >= max(MIN_PEAKS, math.ceil(FRACTION * len(R)))
        if ok:
            m = (np.abs(dH - oh) <= TOL_H) & (np.abs(dC - oc) <= TOL_C)
            has[name] = {"o_H": round(oh, 3), "o_C": round(oc, 2), "n_match": int(h.sum()), "n_peaks": int(len(R)),
                       "delete": sorted(int(j) for j in np.flatnonzero(m.any(0)))}
    return has


def dev():
    with gzip.open(ROOT / "sets/dev_strategy2.pkl.gz", "rb") as f:
        ds = pickle.load(f)["ds"]
    ref = {solv: reference(solv) for solv in ("DMSO-d6", "CD3OD")}
    sensitivity_counts = defaultdict(lambda: [0, 0]); false_flags = defaultdict(lambda: [0, 0]); sample_false_flags = [0, 0]; sample_false_flags_no_positive = [0, 0]
    for x in ds:
        solv = str(x["solvent"])
        if solv not in ref:
            continue
        measured = set(x.get("name_background") or []) & set(POSITIVE)
        has = detect_positive(x["peaks"][:, [1, 0]].astype(float), ref[solv])
        for t in POSITIVE:
            if t in measured:
                sensitivity_counts[t][0] += t in has; sensitivity_counts[t][1] += 1
            else:
                false_flags[t][0] += t in has; false_flags[t][1] += 1
        wrong = bool(set(has) - measured); sample_false_flags[0] += wrong; sample_false_flags[1] += 1
        if not measured:
            sample_false_flags_no_positive[0] += bool(has); sample_false_flags_no_positive[1] += 1
    total_sensitivity = [sum(v[0] for v in sensitivity_counts.values()), sum(v[1] for v in sensitivity_counts.values())]
    out = {"params": params(), "sensitivity_by_positive": {t: f"{a}/{b} = {a / b:.3f}" for t, (a, b) in sensitivity_counts.items() if b},
           "sensitivity_total": round(total_sensitivity[0] / total_sensitivity[1], 3),
           "false_flag_by_positive": {t: f"{a}/{b} = {a / b:.3f}" for t, (a, b) in false_flags.items() if b},
           "fraction_sample_sugar_flag_false": round(sample_false_flags[0] / sample_false_flags[1], 3), "n_sample": sample_false_flags[1],
           "fraction_positive_detected_in_samples_without_sugar_flag": f"{sample_false_flags_no_positive[0]}/{sample_false_flags_no_positive[1]}"}
    (OUT / "sugar_flag_dev.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=1))


def params():
    return {"TOL_H": TOL_H, "TOL_C": TOL_C, "o_H": [float(OH[0]), float(OH[-1]), 0.02], "o_C": [float(OC[0]), float(OC[-1]), 0.1],
            "FRACTION": FRACTION, "MIN_PEAKS": MIN_PEAKS, "MIN_PEAKS_FORM": MIN_PEAKS_FORM, "TWO_ANOMERS": sorted(TWO_ANOMERS),
            "md5_code": hashlib.md5(open(__file__, "rb").read()).hexdigest()}


def rank_columns(V, l, kb):
    return int(sum(V[s] > V[l] for s in kb) + 1)


def wilson(k, n):
    if n == 0:
        return [None, None]
    z = 1.96; p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d; e = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(c - e, 3), round(c + e, 3)]


def score_set():
    import torch
    from locked_model import run as run_nets
    from locked_model import data
    from locked_model import filter_hsqc
    from strategy2_score import sample_all
    from locked_model import read_peaks, net
    torch.set_num_threads(8)
    sc, T, nets, library = data()
    PH = json.load(open(ROOT / "results_strategy2/score_set/P_SCAFSCAN.json", encoding="utf-8"))
    kb3 = [s for s in sc if s not in FATTY_CLASSES]; kb3b = [s for s in kb3 if s != "Small peptides"]
    ref = {solv: reference(solv) for solv in ("DMSO-d6", "CD3OD")}
    co_isolated = {x["id"]: x for x in json.load(open(EVAL_DIR / "co_isolated/co_isolated_mixture.json", encoding="utf-8"))["mixture"]}
    multi_scaffold = {x["id"]: x for x in json.load(open(EVAL_DIR / "multi_scaffold/multi_scaffold_mixture.json", encoding="utf-8"))["mixture"]}

    def superclass_info(code):
        set_, i = code.split(":")
        if set_ == "co_isolated":
            return set(co_isolated[i]["cls_name"]), kb3
        return set(multi_scaffold[i.replace("_no_background", "")]["cls_name"]), kb3b

    res = {}; check = []; can_run = []
    for code, path_, solv, _ in sample_all():
        rows = read_peaks(path_); keep, _, _ = filter_hsqc(rows, solv, "high"); r2 = [rows[i] for i in keep]
        X = np.array([[h, c] for h, c, _ in r2], dtype=float).reshape(-1, 2)
        has = detect_positive(X, ref[solv]) if solv in ref else {}
        cls_name, kb = superclass_info(code); h0 = rank_columns(PH[code], MONO, kb)
        res[code] = {"solv": solv, "mono_measured": MONO in cls_name, "rank_mono": h0, "sugar": {t: {k: v for k, v in x.items() if k != "delete"} for t, x in has.items()},
                  "n_peaks_delete": 0, "rank_mono_after": None, "has": False}
        if has:
            delete = set(j for x in has.values() for j in x["delete"]); res[code]["n_peaks_delete"] = len(delete)
            kept = [r for j, r in enumerate(r2) if j not in delete]
            if kept:
                can_run.append((code, solv, net(kept), kb))
        if len(check) < 6 and has:
            check.append((code, solv, net(r2)))
    offset = []
    for solv in set(d for _, d, _ in check):
        ds = [x for x in check if x[1] == solv]
        P, _ = run_nets(nets, library, [x[2] for x in ds], [solv] * len(ds), T)
        for (code, _, _), p in zip(ds, P):
            offset.append(max(abs(float(p[j]) - PH[code][s]) for j, s in enumerate(sc)))
    assert not offset or max(offset) < 2e-3, offset
    for solv in set(x[1] for x in can_run):
        ds = [x for x in can_run if x[1] == solv]
        P, _ = run_nets(nets, library, [x[2] for x in ds], [solv] * len(ds), T)
        for (code, _, _, kb), p in zip(ds, P):
            V = {s: float(p[j]) for j, s in enumerate(sc)}; res[code]["rank_mono_after"] = rank_columns(V, MONO, kb)
            res[code]["has"] = bool(res[code]["rank_mono"] <= 3 and res[code]["rank_mono_after"] > 3)

    with_background = [i for i, x in multi_scaffold.items() if x["b_background"] > 0]
    c1 = [f"multi_scaffold:{i}" for i in with_background if not res[f"multi_scaffold:{i}"]["mono_measured"] and res[f"multi_scaffold:{i}"]["rank_mono"] <= 3]
    c1_due_to_background = [m for m in c1 if res[m + "_no_background"]["rank_mono"] > 3]
    c2 = [m for m, x in res.items() if (m.startswith("co_isolated:") or (m.startswith("multi_scaffold:") and not m.endswith("_no_background")))
          and x["mono_measured"] and x["rank_mono"] <= 3]
    c3 = [m for m in res if m.startswith("co_isolated:") or m.endswith("_no_background")]
    c3_no_cdcl3 = [m for m in c3 if res[m]["solv"] != "CDCl3"]
    counts = lambda ds, f: (sum(f(res[m]) for m in ds), len(ds))
    k1 = counts(c1, lambda x: x["has"]); k1n = counts(c1_due_to_background, lambda x: x["has"]); k2 = counts(c2, lambda x: x["has"])
    k3 = counts(c3, lambda x: bool(x["sugar"])); k3b = counts(c3_no_cdcl3, lambda x: bool(x["sugar"]))
    ratio = lambda a: round(a[0] / a[1], 3) if a[1] else None
    C = {"criterion_1": {"flagged": k1[0], "n": k1[1], "fraction": ratio(k1), "CI_WILSON": wilson(*k1), "threshold": ">= 0.50", "passed": bool(k1[1] and ratio(k1) >= 0.5)},
         "criterion_2": {"false_flag": k2[0], "n": k2[1], "fraction": ratio(k2), "CI_WILSON": wilson(*k2), "threshold": "<= 0.10", "passed": bool(k2[1] and ratio(k2) <= 0.10)},
         "criterion_3": {"sugar_flag": k3[0], "n": k3[1], "fraction": ratio(k3), "CI_WILSON": wilson(*k3), "threshold": "<= 0.10", "passed": bool(k3[1] and ratio(k3) <= 0.10),
                "own_no_CDCl3": {"sugar_flag": k3b[0], "n": k3b[1], "fraction": ratio(k3b)}}}
    C["passed_criteria_1_3"] = bool(C["criterion_1"]["passed"] and C["criterion_2"]["passed"] and C["criterion_3"]["passed"])
    sensitivity_counts = defaultdict(lambda: [0, 0]); oc = []
    for i in with_background:
        x = res[f"multi_scaffold:{i}"]
        for label, _ in multi_scaffold[i]["background"]:
            t = ZEN.get(label, "other")
            if t is None or t == "other":
                continue
            sensitivity_counts[t][0] += t in x["sugar"]; sensitivity_counts[t][1] += 1
        oc += [v["o_C"] for v in x["sugar"].values()]
    descriptive = {"C1_own_false_call_due_to_background": {"flagged": k1n[0], "n": k1n[1], "fraction": ratio(k1n)},
             "sensitivity_by_positive_zenodo_multi_scaffold": {t: f"{a}/{b}" for t, (a, b) in sensitivity_counts.items()},
             "o_C_estimate_multi_scaffold": {"median": round(float(np.median(oc)), 2) if oc else None,
                               "IQR": [round(float(np.percentile(oc, 25)), 2), round(float(np.percentile(oc, 75)), 2)] if oc else None, "n": len(oc)},
             "criterion2_samples_falsely_flagged": [m for m in c2 if res[m]["has"]]}
    out = {"design": "analysis plan of strategy 3, section 2", "params": params(), "mismatch_P_reproduce": max(offset) if offset else None,
           "criteria": C, "descriptive": descriptive, "sample": res}
    p = OUT / "sugar_flag_results.json"; p.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({"criteria": C, "descriptive": descriptive}, ensure_ascii=False, indent=1))
    print("md5", hashlib.md5(p.read_bytes()).hexdigest())


if __name__ == "__main__":
    {"dev": dev, "score_set": score_set}[sys.argv[1]]()
