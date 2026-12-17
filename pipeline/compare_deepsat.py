"""External comparison with the released DeepSAT model (commit e50336b, weights 020321) on the co-isolated and
multi-scaffold mixtures: HSQC images, Kaggle kernels (deepsat_kernel.py), positive control and descriptive comparison."""
import inputs
inputs.install()
import base64, gzip, hashlib, json, sys
from pathlib import Path
from collections import defaultdict

import numpy as np
from sklearn.metrics import average_precision_score

from evaluation_utils import ROOT

EVAL_DIR = ROOT / "results_evaluations"
DS = EVAL_DIR / "deepsat"; DS.mkdir(parents=True, exist_ok=True)
FATTY_CLASSES = ["Fatty Acids and Conjugates", "Fatty acyls", "Fatty amides", "Fatty esters"]


def seed_of(s):
    return int(hashlib.md5(s.encode()).hexdigest()[:8], 16)


def md5(p):
    return hashlib.md5(p.read_bytes()).hexdigest()


def correct():
    from locked_model import filter_hsqc
    from locked_model import read_peaks
    out, statistics = {"co_isolated": {}, "multi_scaffold": {}}, {}
    d3 = json.load(open(EVAL_DIR / "co_isolated/co_isolated_mixture.json", encoding="utf-8"))["mixture"]
    for x in d3:
        rows = read_peaks(EVAL_DIR / "co_isolated/peaks" / x["id"] / "hsqc_peaks.csv"); keep, _, _ = filter_hsqc(rows, x["solv"], "high")
        out["co_isolated"][x["id"]] = [list(rows[j]) for j in keep]
        statistics.setdefault("co_isolated", [0, 0]); statistics["co_isolated"][0] += len(rows); statistics["co_isolated"][1] += len(keep)
    d_stage2 = {x["id"]: x for x in json.load(open(EVAL_DIR / "multi_scaffold/multi_scaffold_mixture.json", encoding="utf-8"))["mixture"]}
    for p in sorted((EVAL_DIR / "multi_scaffold/peaks").iterdir()):
        i = p.name; solv = d_stage2[i.replace("_no_background", "")]["solv"]
        rows = read_peaks(p / "hsqc_peaks.csv"); keep, _, _ = filter_hsqc(rows, solv, "high")
        out["multi_scaffold"][i] = [list(rows[j]) for j in keep]
        statistics.setdefault("multi_scaffold", [0, 0]); statistics["multi_scaffold"][0] += len(rows); statistics["multi_scaffold"][1] += len(keep)
    p = DS / "inputs.json"; p.write_text(json.dumps(out), encoding="utf-8")
    print(json.dumps({"n_sample": {k: len(v) for k, v in out.items()}, "peaks_before_after_filter": statistics, "md5": md5(p),
                      "md5_co_isolated": md5(EVAL_DIR / "co_isolated/co_isolated_mixture.json"), "md5_multi_scaffold": md5(EVAL_DIR / "multi_scaffold/multi_scaffold_mixture.json")}, indent=1))


def kaggle(user, sample="deepsat_kernel.py", folder="kaggle", slug="scafscan-deepsat", replace=None):
    kernel_dir = DS / folder; kernel_dir.mkdir(exist_ok=True)
    b64 = base64.b64encode(gzip.compress((DS / "inputs.json").read_bytes(), 9)).decode()
    src = (Path(__file__).resolve().parent / sample).read_text(encoding="utf-8").replace("__INPUTS_B64__", b64)
    for a, b in (replace or {}).items():
        src = src.replace(a, b)
    (kernel_dir / "deepsat_run.py").write_text(src, encoding="utf-8")
    meta = {"id": f"{user}/{slug}", "title": slug, "code_file": "deepsat_run.py", "language": "python",
            "kernel_type": "script", "is_private": True, "enable_gpu": False, "enable_tpu": False, "enable_internet": True,
            "dataset_sources": [], "competition_sources": [], "kernel_sources": []}
    (kernel_dir / "kernel-metadata.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    print("kernel", meta["id"], "script bytes", len(src), "md5 template", md5(Path(__file__).resolve().parent / sample))


def _index(V, sub, kb, pos, main, class_ap, suffix=""):
    def rank_columns(W, l):
        return int(sum(W[s] > W[l] for s in kb) + 1)
    ap = {}
    for k in class_ap:
        y = np.array([k in pos[i] for i in sub]); s = np.array([V[i + suffix][k] for i in sub])
        if 0 < y.sum() < len(y):
            ap[k] = float(average_precision_score(y, s))
    hs = [rank_columns(V[i + suffix], l) for i in sub for l in pos[i]]; hc = [rank_columns(V[i + suffix], l) for i in sub for l in main[i]]
    mono = [rank_columns(V[i + suffix], "Monoterpenoids") <= 3 for i in sub if "Monoterpenoids" not in pos[i]]
    return {"AUPRC_macro": float(np.mean(list(ap.values()))) if ap else float("nan"), "AUPRC_cls": ap,
            "recall@3": float(np.mean(np.array(hs) <= 3)), "recall@5": float(np.mean(np.array(hs) <= 5)),
            "recall@3_main_classes": float(np.mean(np.array(hc) <= 3)) if hc else float("nan"),
            "mono_wrong_top3": float(np.mean(mono)) if mono else float("nan")}


def _read_res_lib(exception=None):
    R = {}
    for drop in ("020321", "052621"):
        for k in ("1ch", "2ch"):
            p = DS / f"deepsat_res_lib_{drop}_{k}.json"
            if p.exists():
                R[(drop, k)] = (p, json.load(open(p, encoding="utf-8")))
    acc = {f"{b}_{k}": v[1]["control"]["acc"] for (b, k), v in R.items()}
    passed = [b for b in ("020321", "052621") if all(acc.get(f"{b}_{k}", 0) >= 0.85 for k in ("1ch", "2ch"))]
    if exception:
        drop = exception
        print("EXCEPTION (amendment 3): scored with weight set", drop, "control", {k: v for k, v in acc.items() if k.startswith(drop)})
    elif not passed:
        print("CONTROL NOT PASSED", acc); sys.exit(1)
    else:
        drop = max(passed, key=lambda b: acc[f"{b}_2ch"])
    a1, a2 = R[(drop, "1ch")][1], R[(drop, "2ch")][1]
    res = {"class_names": a2["class_names"], "predict": {b: {"1ch": a1["predict"][b], "2ch": a2["predict"][b]} for b in ("co_isolated", "multi_scaffold")},
          "md5_weights": {k: R[(drop, k)][1]["md5_weights"] for k in ("1ch", "2ch")}, "tensorflow": a2.get("tensorflow"),
          "load_method": f"tf_keras {a2.get('tf_keras')}", "weight_set": drop, "control_all": acc,
          "md5_file": {k: md5(R[(drop, k)][0]) for k in ("1ch", "2ch")},
          "exception": (f"Amendment 3: scored with weight set {drop} although the positive control missed the 0.85 threshold; descriptive comparison" if exception else None)}
    return res, {"1ch": acc[f"{drop}_1ch"], "2ch": acc[f"{drop}_2ch"]}


def score_set(exception=None):
    res, dc = _read_res_lib(exception)
    name = res["class_names"]
    sc = json.load(open(ROOT / "vocabulary.json", encoding="utf-8"))["sc"]
    idx = {t: name.index(t) for t in sc}

    def score_list(drop, k):
        return {i: {t: v["cls_name"][idx[t]] for t in sc} for i, v in res["predict"][drop][k].items()}

    q = lambda v: [round(float(np.nanpercentile(v, 2.5)), 3), round(float(np.nanpercentile(v, 97.5)), 3)]
    r3 = lambda c: {k: (round(v, 3) if isinstance(v, float) else {a: round(b, 3) for a, b in v.items()}) for k, v in c.items()}
    RES = {"control": dc, "md5_weights": res.get("md5_weights"), "tensorflow": res.get("tensorflow"), "load_method": res.get("load_method"),
          "md5_file": res["md5_file"], "weight_set": res["weight_set"],
          "control_all": res["control_all"], "exception": res["exception"]}
    PAIRS = [("ScafScan", "DeepSAT_2ch"), ("DeepSAT_2ch", "library_baseline"), ("ScafScan", "DeepSAT_1ch"), ("ScafScan", "library_baseline")]
    CS = ("AUPRC_macro", "recall@3", "recall@5", "recall@3_main_classes")

    CO_ISOLATED = EVAL_DIR / "co_isolated"; d = json.load(open(CO_ISOLATED / "co_isolated_mixture.json", encoding="utf-8"))["mixture"]
    M = {"ScafScan": {}, "library_baseline": json.load(open(CO_ISOLATED / "co_isolated_lib.json", encoding="utf-8")),
         "DeepSAT_2ch": score_list("co_isolated", "2ch"), "DeepSAT_1ch": score_list("co_isolated", "1ch")}
    for solv in ("DMSO-d6", "CD3OD", "CDCl3"):
        p = CO_ISOLATED / f"run_{solv}" / "scafscan_batch.json"
        M["ScafScan"] |= {m["sample"]: m["P_36"] for m in json.load(open(p, encoding="utf-8"))["samples"]}
    kb = [s for s in sc if s not in FATTY_CLASSES]
    ids = [x["id"] for x in d]; pos = {x["id"]: set(x["cls_name"]) & set(kb) for x in d}; main = {x["id"]: set(x["main_classes"]) & set(kb) for x in d}
    article = {x["id"]: x["article"] for x in d}; solv_m = {x["id"]: x["solv"] for x in d}
    class_ap = [k for k in kb if 10 <= sum(k in pos[i] for i in ids) <= len(ids) - 10]
    base = {t: _index(V, ids, kb, pos, main, class_ap) for t, V in M.items()}
    article_groups = defaultdict(list)
    for i in ids:
        article_groups[article[i]].append(i)
    article_list = sorted(article_groups); rng = np.random.default_rng(754905008); bt = defaultdict(list)
    for _ in range(2000):
        sub = [i for b in rng.choice(article_list, len(article_list), replace=True) for i in article_groups[b]]
        c = {t: _index(V, sub, kb, pos, main, class_ap) for t, V in M.items()}
        for k in CS:
            for t in M:
                bt[f"{k}|{t}"].append(c[t][k])
            for a, b in PAIRS:
                bt[f"{k}|{a}-{b}"].append(c[a][k] - c[b][k])
    RES["co_isolated"] = {"n_mixture": len(ids), "cls_AUPRC": class_ap, "main": {t: r3(v) for t, v in base.items()}, "CI": {k: q(v) for k, v in bt.items()},
                "by_solvent": {solv: {t: r3({a: b for a, b in _index(V, [i for i in ids if solv_m[i] == solv], kb, pos, main, class_ap).items() if a != "AUPRC_cls"})
                                       for t, V in M.items()} for solv in ("DMSO-d6", "CD3OD", "CDCl3")}}

    MULTI_SCAFFOLD = EVAL_DIR / "multi_scaffold"; rec = {x["id"]: x for x in json.load(open(MULTI_SCAFFOLD / "multi_scaffold_mixture.json", encoding="utf-8"))["mixture"]}
    M = {"ScafScan": {}, "library_baseline": json.load(open(MULTI_SCAFFOLD / "multi_scaffold_lib.json", encoding="utf-8")),
         "DeepSAT_2ch": score_list("multi_scaffold", "2ch"), "DeepSAT_1ch": score_list("multi_scaffold", "1ch")}
    for p in MULTI_SCAFFOLD.glob("run_*/scafscan_batch.json"):
        M["ScafScan"] |= {m["sample"]: m["P_36"] for m in json.load(open(p, encoding="utf-8"))["samples"]}
    kb = [s for s in sc if s not in FATTY_CLASSES + ["Small peptides"]]
    pos = {i: set(x["cls_name"]) & set(kb) for i, x in rec.items()}; main = {i: set(x["main_classes"]) & set(kb) for i, x in rec.items()}

    def cs_lib(sub, suffix=""):
        is_ = [k for k in kb if 10 <= sum(k in pos[i] for i in sub) <= len(sub) - 10]
        return {t: _index(V, sub, kb, pos, main, is_, suffix) for t, V in M.items()}

    ids = list(rec); base = cs_lib(ids)
    rng = np.random.default_rng(1411852347); bt = defaultdict(list)
    for _ in range(2000):
        sub = list(rng.choice(ids, len(ids), replace=True)); c = cs_lib(sub)
        for k in CS:
            for t in M:
                bt[f"{k}|{t}"].append(c[t][k])
            for a, b in PAIRS:
                bt[f"{k}|{a}-{b}"].append(c[a][k] - c[b][k])
    drop = lambda c: {t: r3({a: b for a, b in v.items() if a != "AUPRC_cls"}) for t, v in c.items()}
    with_background = [i for i in ids if rec[i]["b_background"] > 0]
    RES["multi_scaffold"] = {"n_mixture": len(ids), "main": {t: r3(v) for t, v in base.items()}, "CI": {k: q(v) for k, v in bt.items()},
                 "by_k": {k: drop(cs_lib([i for i in ids if rec[i]["k"] == k])) for k in (2, 3, 4)},
                 "with_background": drop(cs_lib(with_background)), "no_background": drop(cs_lib(with_background, "_no_background"))}

    def read(batch, hi):
        return "above" if batch > 0 else ("weak" if hi < 0 else "not distinguished")
    RES["Q1_co_isolated"] = read(*RES["co_isolated"]["CI"]["AUPRC_macro|ScafScan-DeepSAT_2ch"])
    RES["Q2_multi_scaffold"] = read(*RES["multi_scaffold"]["CI"]["AUPRC_macro|ScafScan-DeepSAT_2ch"])
    (DS / "deepsat_compare.json").write_text(json.dumps(RES, ensure_ascii=False, indent=1), encoding="utf-8")
    brief = {b: {t: {k: RES[b]["main"][t][k] for k in CS} for t in RES[b]["main"]} for b in ("co_isolated", "multi_scaffold")}
    print(json.dumps({"control": dc, "brief": brief, "CI_AUPRC": {b: {k: v for k, v in RES[b]["CI"].items() if k.startswith("AUPRC")} for b in ("co_isolated", "multi_scaffold")},
                      "Q1": RES["Q1_co_isolated"], "Q2": RES["Q2_multi_scaffold"]}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    if sys.argv[1] == "kaggle_lib":
        _b, _k = sys.argv[3], sys.argv[4]
        kaggle(sys.argv[2], "deepsat_kernel.py", f"kaggle_lib_{_b}_{_k}", f"scafscan-deepsat-{_b}-{_k}", {"__DROP__": _b, "__CHANNEL__": _k})
    elif sys.argv[1] == "kaggle_region":
        kaggle(sys.argv[2], "deepsat_kernel.py", "kaggle_region")
    elif sys.argv[1] == "score_set":
        score_set(sys.argv[2] if len(sys.argv) > 2 else None)
    else:
        {"correct": correct}.get(sys.argv[1], lambda: kaggle(sys.argv[2]))()
