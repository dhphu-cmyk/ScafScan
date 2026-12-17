"""Retraining strategy 2: scores the predefined criteria 1–3 by pairing the strategy-2 model with ScafScan on the same mixtures
(co-isolated and multi-scaffold mixtures), with bootstrap confidence intervals.
"""
import inputs
inputs.install()
import argparse, csv, hashlib, json, sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import average_precision_score

from evaluation_utils import ROOT

EVAL_DIR = ROOT / "results_evaluations"; CO_ISOLATED, MULTI_SCAFFOLD = EVAL_DIR / "co_isolated", EVAL_DIR / "multi_scaffold"
FATTY_CLASSES = ["Fatty Acids and Conjugates", "Fatty acyls", "Fatty amides", "Fatty esters"]
NAMES = ["m-s0", "m-s1", "m-s2", "lib_input"]
MONO = "Monoterpenoids"
N_BOOT = 2000


def seed_of(s):
    return int(hashlib.md5(s.encode()).hexdigest()[:8], 16)


def load_strategy2(base, select, prefix, dev):
    from train_stage1 import ScafScanNet
    nets = []
    for t in NAMES:
        p = sorted(Path(base).rglob(f"{prefix}{t}/**/best.pt"))
        assert len(p) == 1, (t, p)
        m5 = hashlib.md5(p[0].read_bytes()).hexdigest()
        locked = select["md5_best_pt"].get(f"{prefix}{t}", select["md5_best_pt"].get(t))
        assert locked == m5, ("checkpoint MD5 mismatch", t)
        ck = torch.load(p[0], map_location=dev, weights_only=False); voc = ck["vocabulary"]
        m = ScafScanNet(len(voc["sc"]), len(voc["pw"]), len(voc["cl"]), ck["cfg"]["n_lib"]).to(dev)
        m.load_state_dict(ck["model"]); m.eval(); nets.append((t, m, ck["cfg"]["n_lib"]))
    return nets


def sample_all():
    out = []
    co_isolated = json.load(open(CO_ISOLATED / "co_isolated_mixture.json", encoding="utf-8"))["mixture"]
    saved_P_co_isolated = {}
    for p in CO_ISOLATED.glob("run_*/scafscan_batch.json"):
        saved_P_co_isolated |= {m["sample"]: m["P_36"] for m in json.load(open(p, encoding="utf-8"))["samples"]}
    out += [(f"co_isolated:{x['id']}", CO_ISOLATED / "peaks" / x["id"] / "hsqc_peaks.csv", x["solv"], saved_P_co_isolated.get(x["id"])) for x in co_isolated]
    multi_scaffold = json.load(open(MULTI_SCAFFOLD / "multi_scaffold_mixture.json", encoding="utf-8"))["mixture"]
    saved_P_multi_scaffold = {}
    for p in MULTI_SCAFFOLD.glob("run_*/scafscan_batch.json"):
        saved_P_multi_scaffold |= {m["sample"]: m["P_36"] for m in json.load(open(p, encoding="utf-8"))["samples"]}
    for x in multi_scaffold:
        out.append((f"multi_scaffold:{x['id']}", MULTI_SCAFFOLD / "peaks" / x["id"] / "hsqc_peaks.csv", x["solv"], saved_P_multi_scaffold.get(x["id"])))
        if x["b_background"] > 0:
            i = x["id"] + "_no_background"; out.append((f"multi_scaffold:{i}", MULTI_SCAFFOLD / "peaks" / i / "hsqc_peaks.csv", x["solv"], saved_P_multi_scaffold.get(i)))
    return out


def run(a):
    from analyse_stage1 import sigmoid
    from locked_model import run as run_nets
    from locked_model import data
    from locked_model import filter_hsqc
    from locked_model import read_peaks, net
    torch.set_num_threads(8); dev = torch.device("cpu")
    sc, T_scafscan, nets_scafscan, library = data()
    select = json.load(open(a.select, encoding="utf-8")); T_v = select["select"]["T"]
    nets_v = load_strategy2(a.strategy2, select, a.prefix, dev)
    out_dir = Path(a.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    sample = sample_all(); group = defaultdict(list)
    for code, path_, solv, saved in sample:
        rows = read_peaks(path_); keep, _, _ = filter_hsqc(rows, solv, "high")
        group[solv].append((code, net([rows[i] for i in keep]), saved))
    out = {"SCAFSCAN": {}, "strategy2": {}}; offset = []
    for solv, ds in group.items():
        for name, nets, T in (("SCAFSCAN", nets_scafscan, T_scafscan), ("strategy2", nets_v, T_v)):
            P, _ = run_nets(nets, library, [d for _, d, _ in ds], [solv] * len(ds), T)
            for (code, _, saved), p in zip(ds, P):
                out[name][code] = {s: float(p[j]) for j, s in enumerate(sc)}
                if name == "SCAFSCAN" and saved is not None:
                    offset.append(max(abs(out[name][code][s] - saved[s]) for s in sc))
        print(solv, len(ds), "sample", flush=True)
    check = {"n_sample": len(sample), "n_compared_with_saved_P36": len(offset), "max_mismatch_SCAFSCAN_recomputed": float(max(offset)) if offset else None}
    assert check["max_mismatch_SCAFSCAN_recomputed"] is not None and check["max_mismatch_SCAFSCAN_recomputed"] < 2e-3, check
    for name in out:
        p = out_dir / f"P_{name}.json"; p.write_text(json.dumps(out[name]), encoding="utf-8")
        check[f"md5_P_{name}"] = hashlib.md5(p.read_bytes()).hexdigest()
    check.update(T_SCAFSCAN=T_scafscan, T_strategy2=T_v, select_strategy2=a.select, md5_select_strategy2=hashlib.md5(Path(a.select).read_bytes()).hexdigest())
    (out_dir / "check_run.json").write_text(json.dumps(check, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(check, ensure_ascii=False, indent=1))


def rank_columns(V, l, kb):
    return int(sum(V[s] > V[l] for s in kb) + 1)


def ap_cls(sub, pos, V, cls_name, name_sample=lambda i: i):
    out = {}
    for k in cls_name:
        y = np.array([k in pos[i] for i in sub]); s = np.array([V[name_sample(i)][k] for i in sub])
        if 0 < y.sum() < len(y):
            out[k] = float(average_precision_score(y, s))
    return out


def q(v):
    return [round(float(np.nanpercentile(v, 2.5)), 4), round(float(np.nanpercentile(v, 97.5)), 4)]


def score_set(a):
    out_dir = Path(a.out_dir)
    PH = json.load(open(out_dir / "P_SCAFSCAN.json", encoding="utf-8")); PV = json.load(open(out_dir / "P_strategy2.json", encoding="utf-8"))
    sc = json.load(open(ROOT / "vocabulary.json", encoding="utf-8"))["sc"]
    MODELS = {"SCAFSCAN": PH, "strategy2": PV}; summary = {}
    d3 = json.load(open(CO_ISOLATED / "co_isolated_mixture.json", encoding="utf-8"))["mixture"]
    kb3 = [s for s in sc if s not in FATTY_CLASSES]
    ids3 = [x["id"] for x in d3]; pos3 = {x["id"]: set(x["cls_name"]) & set(kb3) for x in d3}; article = {x["id"]: x["article"] for x in d3}
    superclasses3 = [k for k in kb3 if 10 <= sum(k in pos3[i] for i in ids3) <= len(ids3) - 10]

    def cs3(sub):
        r = {}
        for t, V in MODELS.items():
            ap = ap_cls(sub, pos3, V, superclasses3, lambda i: "co_isolated:" + i)
            hs = [rank_columns(V["co_isolated:" + i], l, kb3) for i in sub for l in pos3[i]]
            r[t] = {"AUPRC_macro": float(np.mean(list(ap.values()))), "AUPRC_mono": ap.get(MONO, float("nan")), "AUPRC_cls": ap,
                    "recall@3": float(np.mean(np.array(hs) <= 3)), "recall@5": float(np.mean(np.array(hs) <= 5))}
        return r
    g3 = cs3(ids3); nb = defaultdict(list)
    for i in ids3:
        nb[article[i]].append(i)
    bootstrap_blocks = sorted(nb); rng = np.random.default_rng(3475791144); bt = defaultdict(list)
    for _ in range(N_BOOT):
        c = cs3([i for b in rng.choice(bootstrap_blocks, len(bootstrap_blocks), replace=True) for i in nb[b]])
        for k in ("AUPRC_macro", "AUPRC_mono", "recall@3", "recall@5"):
            bt[k].append(c["strategy2"][k] - c["SCAFSCAN"][k])
    summary["co_isolated"] = {"n_mixture": len(ids3), "n_articles": len(bootstrap_blocks), "cls_AUPRC": superclasses3,
                 "score": {t: {k: (round(v, 4) if isinstance(v, float) else {a: round(b, 4) for a, b in v.items()}) for k, v in g3[t].items()} for t in g3},
                 "diff_strategy2_minus_SCAFSCAN": {k: round(g3["strategy2"][k] - g3["SCAFSCAN"][k], 4) for k in ("AUPRC_macro", "AUPRC_mono", "recall@3", "recall@5")},
                 "CI_diff": {k: q(v) for k, v in bt.items()}}
    d_stage2 = json.load(open(MULTI_SCAFFOLD / "multi_scaffold_mixture.json", encoding="utf-8"))["mixture"]; rec = {x["id"]: x for x in d_stage2}
    kb = [s for s in sc if s not in FATTY_CLASSES + ["Small peptides"]]
    pos = {i: set(x["cls_name"]) & set(kb) for i, x in rec.items()}

    def score_multi_scaffold(sub, suffix=""):
        cls_name = [k for k in kb if 10 <= sum(k in pos[i] for i in sub) <= len(sub) - 10]; r = {}
        for t, V in MODELS.items():
            ap = ap_cls(sub, pos, V, cls_name, lambda i: "multi_scaffold:" + i + suffix)
            hs = [rank_columns(V["multi_scaffold:" + i + suffix], l, kb) for i in sub for l in pos[i]]
            mono = [rank_columns(V["multi_scaffold:" + i + suffix], MONO, kb) <= 3 for i in sub if MONO not in pos[i]]
            r[t] = {"AUPRC_macro": float(np.mean(list(ap.values()))) if ap else float("nan"), "AUPRC_mono": ap.get(MONO, float("nan")),
                    "AUPRC_cls": ap, "recall@3": float(np.mean(np.array(hs) <= 3)), "recall@5": float(np.mean(np.array(hs) <= 5)),
                    "mono_wrong_top3": float(np.mean(mono)) if mono else float("nan"), "n_sample_no_mono": len(mono)}
        return r
    ids = list(rec); has = [i for i in ids if rec[i]["b_background"] > 0]
    g_multi_scaffold = score_multi_scaffold(ids); g_with_background = score_multi_scaffold(has); g_no_background = score_multi_scaffold(has, "_no_background")
    rng = np.random.default_rng(3308834232); bt = defaultdict(list)
    for _ in range(N_BOOT):
        c = score_multi_scaffold(list(rng.choice(ids, len(ids), replace=True)))
        for k in ("AUPRC_macro", "AUPRC_mono", "recall@3", "recall@5", "mono_wrong_top3"):
            bt[k].append(c["strategy2"][k] - c["SCAFSCAN"][k])
    rng = np.random.default_rng(487379072); bk = []; bkr = []
    for _ in range(N_BOOT):
        c = score_multi_scaffold(list(rng.choice(has, len(has), replace=True)))
        h, v = c["SCAFSCAN"]["mono_wrong_top3"], c["strategy2"]["mono_wrong_top3"]; bk.append(h - v); bkr.append((h - v) / h if h > 0 else np.nan)
    r4 = lambda g: {t: {k: (round(v, 4) if isinstance(v, float) else v if isinstance(v, int) else {a: round(b, 4) for a, b in v.items()})
                        for k, v in g[t].items()} for t in g}
    summary["multi_scaffold"] = {"n_mixture": len(ids), "score": r4(g_multi_scaffold),
                  "diff_strategy2_minus_SCAFSCAN": {k: round(g_multi_scaffold["strategy2"][k] - g_multi_scaffold["SCAFSCAN"][k], 4) for k in ("AUPRC_macro", "AUPRC_mono", "recall@3", "recall@5", "mono_wrong_top3")},
                  "CI_diff": {k: q(v) for k, v in bt.items()}, "with_background": r4(g_with_background), "no_background": r4(g_no_background)}
    h, v = g_with_background["SCAFSCAN"]["mono_wrong_top3"], g_with_background["strategy2"]["mono_wrong_top3"]
    summary["criterion_1"] = {"sets": "160 multi-scaffold mixtures with background", "n_mixture": len(has), "n_sample_no_mono": g_with_background["SCAFSCAN"]["n_sample_no_mono"],
                 "SCAFSCAN": round(h, 4), "strategy2": round(v, 4), "absolute_reduction": round(h - v, 4), "relative_reduction": round((h - v) / h, 4) if h else None,
                 "CI_absolute_reduction": q(bk), "CI_relative_reduction": q(bkr)}
    summary["criterion_1"]["passed"] = bool(summary["criterion_1"]["relative_reduction"] is not None and summary["criterion_1"]["relative_reduction"] >= 0.5 and summary["criterion_1"]["CI_absolute_reduction"][0] > 0)
    summary["criterion_2"] = {p: {"diff_score": summary[p]["diff_strategy2_minus_SCAFSCAN"]["AUPRC_macro"], "CI": summary[p]["CI_diff"]["AUPRC_macro"],
                     "passed": bool(summary[p]["CI_diff"]["AUPRC_macro"][0] > -0.02)} for p in ("co_isolated", "multi_scaffold")}
    summary["criterion_2"]["passed"] = bool(summary["criterion_2"]["co_isolated"]["passed"] and summary["criterion_2"]["multi_scaffold"]["passed"])
    summary["criterion_3"] = {p: {"SCAFSCAN": summary[p]["score"]["SCAFSCAN"]["AUPRC_mono"], "strategy2": summary[p]["score"]["strategy2"]["AUPRC_mono"],
                     "diff_score": summary[p]["diff_strategy2_minus_SCAFSCAN"]["AUPRC_mono"], "CI": summary[p]["CI_diff"]["AUPRC_mono"],
                     "passed": bool(summary[p]["diff_strategy2_minus_SCAFSCAN"]["AUPRC_mono"] >= -0.03)} for p in ("co_isolated", "multi_scaffold")}
    summary["criterion_3"]["passed"] = bool(summary["criterion_3"]["co_isolated"]["passed"] and summary["criterion_3"]["multi_scaffold"]["passed"])
    summary["strategy2_replace_SCAFSCAN"] = bool(summary["criterion_1"]["passed"] and summary["criterion_2"]["passed"] and summary["criterion_3"]["passed"])
    p = out_dir / "results_strategy2.json"; p.write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({k: summary[k] for k in ("criterion_1", "criterion_2", "criterion_3", "strategy2_replace_SCAFSCAN")}, ensure_ascii=False, indent=1))
    print("md5", hashlib.md5(p.read_bytes()).hexdigest())


def main():
    cmd = sys.argv[1]; ap = argparse.ArgumentParser()
    for k in ("strategy2", "select", "out_dir"):
        ap.add_argument("--" + k)
    ap.add_argument("--prefix", default="scafscan-strategy2-")
    a = ap.parse_args(sys.argv[2:])
    {"run": run, "score_set": score_set}[cmd](a)


if __name__ == "__main__":
    main()
