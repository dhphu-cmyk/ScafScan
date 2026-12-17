"""Retraining strategy 1: selects and locks the strategy-1 model on the development sets, then scores the new locked set once with
bootstrap confidence intervals and the predefined criteria.
"""
import inputs
inputs.install()
import argparse, collections, hashlib, json, sys, time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import average_precision_score

from analyse_stage1 import ece, fit_temperature
from late_fusion import rank_columns, sigmoid
seed_of = {"dev": 7355500000, "strategy1_locked": 1607464200000, "strategy1_direct": 1310568800000, "strategy1_dev": 259788700000, "sim_val_strategy1": 1322015900000, "sim_val_strategy2": 418170700000, "dev_strategy2": 389216400000}.__getitem__
from train_stage1 import ScafScanNet, predict, encode_peaks
from evaluation_utils import ROOT, auprc, label_matrix, load_set, vocabulary
from simulator import ComponentStore
from simulator_deviation import MeasuredStore, library_scafscan
from strategy1_simulator import BackgroundStrategy1, store_measured_strategy1, store_lit, store_strategy1, simulate_mixture_initial, library_strategy1

NAMES = ["m-s0", "m-s1", "m-s2", "lib_input"]
DEV = ["dev_strategy1", "strategy1_dev"]
MD5_STRATEGY1 = "928fb3d81c3d9a295eae50433f59cb4c"
N_MIX = int(__import__("os").environ.get("STRATEGY1_N_MIX", 3000))


def find(base, sample):
    p = sorted(Path(base).rglob(sample))
    assert p, (base, sample)
    return p[0]


def load_drop(base, prefix, dev):
    out = []
    for t in NAMES:
        p = find(base, f"{prefix}{t}.pt")
        ck = torch.load(p, map_location=dev, weights_only=False); voc = ck["vocabulary"]
        m = ScafScanNet(len(voc["sc"]), len(voc["pw"]), len(voc["cl"]), ck["cfg"]["n_lib"]).to(dev)
        m.load_state_dict(ck["model"]); m.eval()
        out.append((t, m, ck["cfg"]["n_lib"], hashlib.md5(p.read_bytes()).hexdigest()))
    return out


def residual_drop(drop, xs, lib, dev):
    z = {t: predict(m, xs, list(lib) if nb else [np.zeros(0, np.float32)] * len(xs), dev, bs=512) for t, m, nb, _ in drop}
    zbar = (np.mean([z[f"m-s{i}"][0] for i in range(3)], 0) + z["lib_input"][0]) / 2
    pw = (np.mean([sigmoid(z[f"m-s{i}"][1]) for i in range(3)], 0) + sigmoid(z["lib_input"][1])) / 2
    return zbar, pw


def score_fusion(P, LIB, w):
    return P if w == 0 else rank_columns(P) + w * rank_columns(LIB)


class Score:
    def __init__(self, a, dev=None):
        self.dev = dev or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.voc = vocabulary(); self.sc = self.voc["sc"]
        self.c3 = json.load(open(a.select, encoding="utf-8"))["select"]
        ch2 = json.load(open(a.selection_scafscan, encoding="utf-8"))
        self.c2 = ch2["select"]; assert self.c2["candidates"] == "b" and self.c2["w_lib"] == 0.3
        self.strategy1 = load_drop(a.strategy1, "strategy1_", self.dev); self.scafscan = load_drop(a.scafscan, "h2b_", self.dev)
        for t, _, _, m in self.scafscan:
            assert ch2["md5_best_pt"][f"scafscan-scafscan-b-{t}"] == m, ("md5 scafscan", t)
        md3 = json.load(open(a.select, encoding="utf-8"))["md5_best_pt"]
        for t, _, _, m in self.strategy1:
            assert md3[t] == m, ("md5 strategy1", t)
        train = ComponentStore.from_store("train")
        self.voc_scafscan = library_scafscan(train, MeasuredStore.from_reference(a.r), self.sc)
        self.voc_strategy1 = library_strategy1(store_strategy1("train"), store_measured_strategy1(a.r), self.sc)
        counts = collections.defaultdict(collections.Counter)
        for t in train.ds:
            counts[t.sc][t.pw] += 1
        self.sc_pw = {s: counts[s].most_common(1)[0][0] for s in self.sc if counts[s]}
        ct = json.load(open(ROOT / "strategy1/strategy1_criteria.json", encoding="utf-8"))
        self.cls_name = ct["cls_strategy1"]; self.group = {g: ct["group_weak"][g]["cls_name"] for g in ct["group_compute"]}

    def score_from_assets(self, xs, b2h, b2v):
        b2h = np.asarray(b2h, np.float32); b2v = np.asarray(b2v, np.float32)
        zh, pwh = residual_drop(self.scafscan, xs, b2h, self.dev); zv, pwv = residual_drop(self.strategy1, xs, b2v, self.dev)
        Ph, Pv = sigmoid(zh / self.c2["T"]), sigmoid(zv / self.c3["T"])
        return {"strategy1": score_fusion(Pv, b2v, self.c3["w_lib"]), "SCAFSCAN": score_fusion(Ph, b2h, self.c2["w_lib"]), "library_baseline_strategy1": b2v, "library_baseline_scafscan": b2h,
                "P_strategy1": Pv, "P_SCAFSCAN": Ph, "pw_strategy1": pwv, "pw_SCAFSCAN": pwh}

    def score_ds(self, ds):
        xs = [encode_peaks(h["peaks"], h["solvent"], False) for h in ds]
        return self.score_from_assets(xs, [self.voc_scafscan.score(h["peaks"], h["solvent"]) for h in ds],
                                [self.voc_strategy1.score(h["peaks"], h["solvent"]) for h in ds])

    def criteria(self, ds, d, locked="sc", complete=True, cls_name=None):
        Y = label_matrix(ds, self.sc, locked=locked); cls_name = cls_name or self.cls_name
        drop = ["strategy1", "SCAFSCAN", "library_baseline_strategy1", "library_baseline_scafscan"]
        a = {b: auprc(Y, d[b], self.sc, min_positive=1, only_classes=cls_name) for b in drop}
        common = sorted(set.intersection(*[set(v) for v in a.values()]))
        r = {"n_classes": len(common), "macro": {b: float(np.mean([a[b][s] for s in common])) for b in drop}}
        weak = {}
        for g, ls in self.group.items():
            j = [self.sc.index(s) for s in ls]; y = Y[:, j].max(1)
            if 0 < y.sum() < len(y):
                weak[g] = {b: float(average_precision_score(y, np.asarray(d[b])[:, j].max(1))) for b in drop}
                weak[g]["sugar"] = int(y.sum())
        r["group_weak"] = weak
        r["macro_weak"] = {b: float(np.mean([v[b] for v in weak.values()])) for b in drop} if weak else None
        r["diff_macro"] = r["macro"]["strategy1"] - r["macro"]["SCAFSCAN"]
        r["diff_weak"] = (r["macro_weak"]["strategy1"] - r["macro_weak"]["SCAFSCAN"]) if weak else None
        r["diff_group"] = {g: v["strategy1"] - v["SCAFSCAN"] for g, v in weak.items()}
        if not complete:
            return r
        r["by_class"] = {s: {b: round(a[b][s], 4) for b in drop} | {"sugar": int(Y[:, self.sc.index(s)].sum())} for s in common}
        r["ece"] = {"strategy1": ece(d["P_strategy1"], Y), "SCAFSCAN": ece(d["P_SCAFSCAN"], Y)}
        Ypw = label_matrix(ds, self.voc["pw"], locked="pw" if locked == "sc" else "pw_old")
        pw = {}
        for k, p in enumerate(self.voc["pw"]):
            columns = [j for j, s in enumerate(self.sc) if self.sc_pw.get(s) == p]; y = Ypw[:, k]
            if columns and 10 <= y.sum() < len(y):
                pw[p] = {b: round(float(average_precision_score(y, np.asarray(d[b])[:, columns].max(1))), 4) for b in drop} | {"sugar": int(y.sum())}
        r["pathway"] = pw
        return r


def select(a):
    voc = vocabulary(); sc = voc["sc"]
    ds = {t: load_set(t)["ds"] for t in DEV + ["sim_val_strategy1"]}
    Y = {t: label_matrix(ds[t], sc) for t in ds}
    library = library_strategy1(store_strategy1("train"), store_measured_strategy1(a.r), sc)
    LIB = {t: np.array([library.score(h["peaks"], h["solvent"]) for h in ds[t]], dtype=np.float32) for t in ds}
    L = lambda name, t: np.load(find(a.strategy1, f"strategy1_{name}_logit_best.npz"))[f"{t}_sc"]
    z = {t: (np.mean([L(f"m-s{i}", t) for i in range(3)], 0) + L("lib_input", t)) / 2 for t in ds}
    T = fit_temperature(np.concatenate([z[t] for t in DEV]), np.concatenate([Y[t] for t in DEV]))
    md = {"dev_strategy1": 10, "strategy1_dev": 10, "sim_val_strategy1": 20}
    mac = lambda S, t: float(np.mean(list(auprc(Y[t], S, sc, min_positive=md[t]).values())))
    table = []
    for w in np.round(np.arange(0, 1.01, 0.1), 2):
        r = {"base": "strategy 1", "w_lib": float(w), "T": round(float(T), 4)}
        for t in ds:
            r[t] = round(mac(score_fusion(sigmoid(z[t] / T), LIB[t], w), t), 4)
        r["criteria"] = round((r["dev_strategy1"] + r["strategy1_dev"]) / 2, 4)
        table.append(r)
    c = sorted(table, key=lambda r: (-r["criteria"], r["w_lib"]))[0]
    md5 = {t: hashlib.md5(find(a.strategy1, f"strategy1_{t}.pt").read_bytes()).hexdigest() for t in NAMES}
    out = {"rule": "analysis plan of strategy 1, section 6", "LIB_strategy1": {t: round(mac(LIB[t], t), 4) for t in ds}, "table": table, "select": c, "md5_best_pt": md5,
           "timestamp": time.strftime("%Y-%m-%d %H:%M:%S")}
    Path(a.out_dir).write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    for r in table:
        print(r)
    print("SELECTED (locked)", c, md5, flush=True)


def score(a):
    import gzip
    b = (ROOT / "sets/strategy1_locked.pkl.gz").read_bytes()
    assert hashlib.md5(gzip.decompress(b)).hexdigest() == MD5_STRATEGY1, "MD5 mismatch of the new locked set"
    c = Score(a); t0 = time.time(); out = {"select_strategy1": c.c3, "selection_scafscan": c.c2, "cls_strategy1": c.cls_name, "group": c.group, "sets": {}}
    out_dir = Path(a.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    for name in (a.set_.split(",") if a.set_ else ["strategy1_locked", "strategy1_locked_no_background", "strategy1_direct", "dev_strategy1", "strategy1_dev"]):
        ds = load_set(name)["ds"]; d = c.score_ds(ds)
        np.savez_compressed(out_dir / f"{name}_score_strategy1.npz", **{k: np.asarray(v) for k, v in d.items()})
        r = {"new": c.criteria(ds, d)}
        if name.startswith("strategy1"):
            r["old"] = c.criteria([{"sc": h["sc_old"], "pw": h["pw_old"]} for h in ds], d)
        else:
            md = 10
            Y = label_matrix(ds, c.sc)
            superclasses_ge10 = sorted(s for j, s in enumerate(c.sc) if md <= Y[:, j].sum() < len(Y))
            r["new_cls_ge10"] = c.criteria(ds, d, cls_name=superclasses_ge10)
        out["sets"][name] = r
        print(name, {k: (v["macro"], v["macro_weak"], v["diff_macro"], v["diff_weak"]) for k, v in r.items()}, flush=True)
    if "strategy1_locked" not in out["sets"]:
        (out_dir / "try_score_strategy1.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8"); return
    m = out["sets"]["strategy1_locked"]["new"]
    n_weak = len(m["diff_group"]); can = 3 if n_weak >= 4 else n_weak
    out["criterion1_score"] = {"diff_weak": m["diff_weak"], "passed_threshold_010": m["diff_weak"] >= 0.10,
                       "n_group_positive": sum(v > 0 for v in m["diff_group"].values()), "can": can,
                       "passed_n_group": sum(v > 0 for v in m["diff_group"].values()) >= can}
    out["criterion2_score"] = {"diff_macro": m["diff_macro"], "passed": m["diff_macro"] >= -0.01}
    out["seconds"] = round(time.time() - t0)
    (out_dir / "strategy1_locked_score_strategy1.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({k: out[k] for k in ("criterion1_score", "criterion2_score")}, ensure_ascii=False, indent=1))


def rng_boot(r):
    return np.random.default_rng(2464575107 * 10000 + r)


_W = {}


def _chunk_w(r_path, store_p, seed_name):
    sc = vocabulary()["sc"]
    _W["store"] = store_lit(store_p); _W["background"] = BackgroundStrategy1(); _W["seed_of"] = seed_name
    _W["scafscan_library"] = library_scafscan(ComponentStore.from_store("train"), MeasuredStore.from_reference(r_path), sc)
    _W["strategy1_library"] = library_strategy1(store_strategy1("train"), store_measured_strategy1(r_path), sc)


def _work_w(arg):
    r, i0, i1 = arg; store = _W["store"]
    if r >= 0:
        idx = rng_boot(r).integers(0, len(store.ds), len(store.ds)); store = ComponentStore([store.ds[i] for i in idx])
    h0 = seed_of(_W["seed_of"]); out = []
    for i in range(i0, i1):
        h = simulate_mixture_initial(np.random.default_rng(h0 + i), store, _W["background"], {"p_lit": 1.0})
        out.append(({"sc": h["sc"]}, encode_peaks(h["peaks"], h["solvent"], False), _W["scafscan_library"].score(h["peaks"], h["solvent"]),
                    _W["strategy1_library"].score(h["peaks"], h["solvent"])))
    return out


def boot(a):
    import multiprocessing as mp
    c = Score(a); out_dir = Path(a.out_dir); t0 = time.time()
    done = {json.loads(l)["r"] for l in open(out_dir, encoding="utf-8")} if out_dir.exists() else set()
    with mp.get_context("spawn").Pool(a.cpu, initializer=_chunk_w,
                                         initargs=(a.r, a.store_boot or str(ROOT / "strategy1/strategy1_locked.jsonl"), a.seed_boot or "strategy1_locked")) as pool:
        for r in [-1] + list(range(a.start, a.to)):
            if r in done or (r == -1 and done) or time.time() - t0 > a.hours * 3600:
                continue
            t = time.time()
            res = [x for p in pool.map(_work_w, [(r, i, min(i + 100, N_MIX)) for i in range(0, N_MIX, 100)]) for x in p]
            sim = time.time()
            d = c.score_from_assets([x[1] for x in res], [x[2] for x in res], [x[3] for x in res])
            k = c.criteria([x[0] for x in res], d, complete=False)
            k.update({"r": r, "seconds_generate": round(sim - t), "seconds_score": round(time.time() - sim)})
            with open(out_dir, "a", encoding="utf-8") as f:
                f.write(json.dumps(k) + "\n")
            print(r, round(k["diff_weak"], 4), round(k["diff_macro"], 4), k["seconds_generate"], k["seconds_score"], flush=True)


def merged(a, files):
    rows = {}
    for p in files:
        for l in open(p, encoding="utf-8"):
            x = json.loads(l); rows[x["r"]] = x
    check = rows.pop(-1, None); rs = sorted(rows)
    d = json.load(open(a.score, encoding="utf-8")); m = d["sets"]["strategy1_locked"]["new"]
    q = lambda v: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
    hy = np.array([rows[r]["diff_weak"] for r in rs]); hm = np.array([rows[r]["diff_macro"] for r in rs])
    out = {"n_times": len(rs), "diff_weak_score": m["diff_weak"], "diff_weak_ci95": q(hy), "diff_macro_score": m["diff_macro"],
           "diff_macro_ci95": q(hm), "fraction_diff_weak_le_0": float((hy <= 0).mean()),
           "check_store_root": check and {"diff_weak": check["diff_weak"], "diff_macro": check["diff_macro"]},
           "group": {g: {"score": m["diff_group"][g], "ci95": q([rows[r]["diff_group"][g] for r in rs if g in rows[r]["diff_group"]])}
                    for g in m["diff_group"]},
           "strategy1_minus_library_baseline_strategy1_weak": q([rows[r]["macro_weak"]["strategy1"] - rows[r]["macro_weak"]["library_baseline_strategy1"] for r in rs]),
           "strategy1_minus_library_baseline_strategy1_macro": q([rows[r]["macro"]["strategy1"] - rows[r]["macro"]["library_baseline_strategy1"] for r in rs])}
    crit1 = d["criterion1_score"]
    out["c1_passed"] = bool(crit1["passed_threshold_010"] and out["diff_weak_ci95"][0] > 0 and crit1["passed_n_group"])
    out["c2_passed"] = bool(d["criterion2_score"]["passed"])
    out["strategy1_accepted"] = out["c1_passed"] and out["c2_passed"]
    Path(a.out_dir).write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=1))


def main():
    cmd = sys.argv[1]
    ap = argparse.ArgumentParser()
    for k in ("select", "selection_scafscan", "strategy1", "scafscan", "r", "out_dir", "score", "sets", "store_boot", "seed_boot"):
        ap.add_argument("--" + k)
    ap.add_argument("--start", type=int); ap.add_argument("--to", type=int); ap.add_argument("--cpu", type=int, default=4)
    ap.add_argument("--hours", type=float, default=1e9)
    a, rest = ap.parse_known_args(sys.argv[2:])
    {"select": lambda: select(a), "score": lambda: score(a), "boot": lambda: boot(a), "merged": lambda: merged(a, rest)}[cmd]()


if __name__ == "__main__":
    main()
