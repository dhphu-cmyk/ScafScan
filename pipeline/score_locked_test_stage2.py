"""Scores the locked test set once for the stage-2 (initial) ensemble against the prespecified acceptance criteria, with a
compound-level bootstrap (2,000 replicates; mixtures rebuilt with the same seeds)."""
import inputs
inputs.install()
import argparse, collections, hashlib, json, os, sys, time
from pathlib import Path

import numpy as np
import torch

from build_fixed_sets import seed_of
from train_stage1 import ScafScanNet, predict, encode_peaks
from analyse_stage1 import ece, sigmoid
from late_fusion import rank_columns
from evaluation_utils import ROOT, auprc, label_matrix, load_set, vocabulary
from simulator import ComponentStore, Background, simulate_mixture

RES_STAGE2 = ROOT / "results_stage2"
DROP_PW = {"Carbohydrates", "Amino acids and Peptides"}
N_MIX = int(os.environ.get("CC17_N", 3000))


def load_models(dev):
    ds = []
    for name in ["m-s0", "m-s1", "m-s2", "lib_input"]:
        p = next((RES_STAGE2 / f"scafscan-stage2-{name}").rglob("best.pt"))
        ck = torch.load(p, map_location=dev, weights_only=False); voc = ck["vocabulary"]
        m = ScafScanNet(len(voc["sc"]), len(voc["pw"]), len(voc["cl"]), ck["cfg"]["n_lib"]).to(dev)
        m.load_state_dict(ck["model"]); m.eval()
        ds.append((name, m, ck["cfg"]["n_lib"]))
    return ds


class Scorer:
    def __init__(self, dev=None):
        self.dev = dev or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.voc = vocabulary(); self.sc = self.voc["sc"]
        self.select = json.loads((RES_STAGE2 / "select_sd7.json").read_text(encoding="utf-8"))["select"]
        assert self.select["base"] == "mean(main ensemble stage 2, library-input network stage 2)"
        self.T, self.w = self.select["T"], self.select["w_lib"]
        self.nets = load_models(self.dev)
        from library_baseline import LibraryBaseline
        train = ComponentStore.from_store("train")
        self.library = LibraryBaseline(train, self.sc)
        counts = collections.defaultdict(collections.Counter)
        for t in train.ds:
            counts[t.sc][t.pw] += 1
        self.sc_pw = {s: counts[s].most_common(1)[0][0] for s in self.sc if counts[s]}
        self.store = ComponentStore.from_external("locked")
        n_compounds = collections.defaultdict(set)
        for t in self.store.ds:
            n_compounds[t.sc].add(t.id)
        self.classes17 = sorted(s for s in self.sc if len(n_compounds.get(s, ())) >= 5)
        self.background = Background()

    def score_ds(self, ds):
        xs = [encode_peaks(h["peaks"], h["solvent"], False) for h in ds]
        lib = np.array([self.library.score(h["peaks"], h["solvent"]) for h in ds], dtype=np.float32)
        z = {}
        for name, m, nb in self.nets:
            bb = list(lib) if nb else [np.zeros(0, np.float32)] * len(xs)
            z[name] = predict(m, xs, bb, self.dev, bs=512)
        zm = np.mean([z[f"m-s{i}"][0] for i in range(3)], 0)
        zbar = (zm + z["lib_input"][0]) / 2
        pw_head = (np.mean([sigmoid(z[f"m-s{i}"][1]) for i in range(3)], 0) + sigmoid(z["lib_input"][1])) / 2
        P = sigmoid(zbar / self.T)
        S = rank_columns(P) + self.w * rank_columns(lib)
        return {"zbar": zbar, "P": P, "S": S, "library_baseline": lib, "pw_head": pw_head}

    def criteria(self, ds, d, complete=True):
        Y = label_matrix(ds, self.sc)
        a_m = auprc(Y, d["S"], self.sc, min_positive=1, only_classes=self.classes17)
        a_b = auprc(Y, d["library_baseline"], self.sc, min_positive=1, only_classes=self.classes17)
        common = sorted(set(a_m) & set(a_b))
        r = {"n_classes": len(common), "auprc_model": float(np.mean([a_m[s] for s in common])),
             "auprc_lib": float(np.mean([a_b[s] for s in common]))}
        r["diff"] = r["auprc_model"] - r["auprc_lib"]
        if not complete:
            return r
        r["by_class"] = {s: {"nets": round(a_m[s], 4), "lib": round(a_b[s], 4), "sugar": int(Y[:, self.sc.index(s)].sum())} for s in common}
        tvpw = self.voc["pw"]; Ypw = label_matrix(ds, tvpw, key="pw")
        pw_table = {}
        for k, p in enumerate(tvpw):
            columns = [j for j, s in enumerate(self.sc) if self.sc_pw.get(s) == p]
            y = Ypw[:, k]
            if not columns or y.sum() < 10 or y.sum() == len(y):
                continue
            from sklearn.metrics import average_precision_score as ap
            pw_table[p] = {"nets_max": round(ap(y, d["S"][:, columns].max(1)), 4), "lib_max": round(ap(y, d["library_baseline"][:, columns].max(1)), 4),
                          "model_pw_head": round(ap(y, d["pw_head"][:, k]), 4), "sugar": int(y.sum()), "n_sc": len(columns),
                          "compute_criteria": p not in DROP_PW}
        r["pathway"] = pw_table
        r["c2_passed"] = all(v["nets_max"] >= v["lib_max"] - 0.05 for v in pw_table.values() if v["compute_criteria"])
        j17 = [self.sc.index(s) for s in self.classes17]
        r["ece_per_column"] = ece(d["P"], Y); r["ece_17_classes"] = ece(d["P"][:, j17], Y[:, j17])
        r["ece_sim_val"] = ece(sigmoid(d["zbar"]), Y)
        r["c3_passed"] = r["ece_per_column"] <= 0.05
        a20m = auprc(Y, d["S"], self.sc, min_positive=20); a20b = auprc(Y, d["library_baseline"], self.sc, min_positive=20)
        r["coverage_classes_ge20"] = {"n_classes": len(a20m), "nets": float(np.mean(list(a20m.values()))), "lib": float(np.mean(list(a20b.values())))}
        return r

    def stop(self, store):
        h0 = seed_of("locked"); ds = []
        for i in range(N_MIX):
            h = simulate_mixture(np.random.default_rng(h0 + i), store, self.background)
            ds.append({k: h[k] for k in ["peaks", "solvent", "sc", "pw", "cl"]})
        return ds


def rng_boot(r):
    return np.random.default_rng(1537311636 * 10000 + r)


_W = {}


def _chunk_w():
    from library_baseline import LibraryBaseline
    voc = vocabulary()
    _W["store"] = ComponentStore.from_external("locked"); _W["background"] = Background(); _W["library"] = LibraryBaseline(ComponentStore.from_store("train"), voc["sc"])


def _work_w(arg):
    r, i0, i1 = arg; store = _W["store"]
    if r >= 0:
        idx = rng_boot(r).integers(0, len(store.ds), len(store.ds)); store = ComponentStore([store.ds[i] for i in idx])
    h0 = seed_of("locked"); out = []
    for i in range(i0, i1):
        h = simulate_mixture(np.random.default_rng(h0 + i), store, _W["background"])
        out.append(({k: h[k] for k in ["sc", "pw", "cl"]}, encode_peaks(h["peaks"], h["solvent"], False),
                    _W["library"].score(h["peaks"], h["solvent"])))
    return out


def score_from_assets(c, xs, lib):
    lib = np.array(lib, dtype=np.float32); z = {}
    for name, m, nb in c.nets:
        z[name] = predict(m, xs, list(lib) if nb else [np.zeros(0, np.float32)] * len(xs), c.dev, bs=512)
    zbar = (np.mean([z[f"m-s{i}"][0] for i in range(3)], 0) + z["lib_input"][0]) / 2
    pw_head = (np.mean([sigmoid(z[f"m-s{i}"][1]) for i in range(3)], 0) + sigmoid(z["lib_input"][1])) / 2
    P = sigmoid(zbar / c.T)
    return {"zbar": zbar, "P": P, "S": rank_columns(P) + c.w * rank_columns(lib), "library_baseline": lib, "pw_head": pw_head}


def main():
    cmd = sys.argv[1]
    if cmd == "score":
        c = Scorer(); t = time.time()
        set_ = load_set("locked"); ds = set_["ds"]
        d = c.score_ds(ds); r = c.criteria(ds, d)
        r.update({"classes17": c.classes17, "candidates": c.select, "md5_locked": hashlib.md5((ROOT / "sets/locked.pkl.gz").read_bytes()).hexdigest(),
                  "n_mixture": len(ds), "n_store_compounds": len(c.store.ds), "seconds": round(time.time() - t)})
        (RES_STAGE2 / "locked_score.json").write_text(json.dumps(r, ensure_ascii=False, indent=1), encoding="utf-8")
        np.savez_compressed(RES_STAGE2 / "locked_score.npz", **{k: v for k, v in d.items()})
        print(json.dumps({k: v for k, v in r.items() if k not in ("by_class", "pathway")}, ensure_ascii=False, indent=1))
    elif cmd == "check_reproduce":
        c = Scorer(torch.device("cpu")); base = load_set("locked")["ds"]; h0 = seed_of("locked"); wrong = 0
        for i in range(20):
            h = simulate_mixture(np.random.default_rng(h0 + i), c.store, c.background)
            wrong += not (np.allclose(h["peaks"], base[i]["peaks"]) and h["sc"] == base[i]["sc"])
        print("offset", wrong, "/ 20")
    elif cmd == "boot":
        ap = argparse.ArgumentParser(); ap.add_argument("--start", type=int); ap.add_argument("--to", type=int)
        ap.add_argument("--out_dir", default=None); ap.add_argument("--cpu", type=int, default=4)
        ap.add_argument("--hours", type=float, default=1e9); a = ap.parse_args(sys.argv[2:])
        import multiprocessing as mp
        c = Scorer(); out_dir = Path(a.out_dir or RES_STAGE2 / f"boot_{a.start:04d}_{a.to:04d}.jsonl"); t0 = time.time()
        done = {json.loads(l)["r"] for l in open(out_dir, encoding="utf-8")} if out_dir.exists() else set()
        chunk = list(range(0, N_MIX, 100))
        with mp.get_context("spawn").Pool(a.cpu, initializer=_chunk_w) as pool:
            for r in [-1] + list(range(a.start, a.to)):
                if r in done or (r == -1 and done):
                    continue
                if time.time() - t0 > a.hours * 3600:
                    break
                t = time.time()
                res_w = [x for part in pool.map(_work_w, [(r, i, min(i + 100, N_MIX)) for i in chunk]) for x in part]
                ds = [x[0] for x in res_w]; sim = time.time()
                d = score_from_assets(c, [x[1] for x in res_w], [x[2] for x in res_w]); res = c.criteria(ds, d, complete=False)
                res.update({"r": r, "seconds_generate": round(sim - t), "seconds_score": round(time.time() - sim)})
                with open(out_dir, "a", encoding="utf-8") as f:
                    f.write(json.dumps(res) + "\n")
                print(res, flush=True)
    elif cmd == "merged":
        rows = {}
        for p in sys.argv[2:]:
            for l in open(p, encoding="utf-8"):
                x = json.loads(l); rows[x["r"]] = x
        check = rows.pop(-1, None)
        h = np.array([rows[r]["diff"] for r in sorted(rows)])
        score = json.loads((RES_STAGE2 / "locked_score.json").read_text(encoding="utf-8"))
        out = {"n_times": len(h), "diff_score": score["diff"], "ci95": [float(np.percentile(h, 2.5)), float(np.percentile(h, 97.5))],
               "mean_boot": float(h.mean()), "sd_boot": float(h.std(ddof=1)), "fraction_diff_le_0": float((h <= 0).mean()),
               "fraction_diff_lt_005": float((h < 0.05).mean()), "n_cls_min": int(min(rows[r]["n_classes"] for r in rows)),
               "check_source_store_on_kaggle": check and check["diff"]}
        out["c1_passed"] = score["diff"] >= 0.05 and out["ci95"][0] > 0
        out["initial_accepted"] = out["c1_passed"] and score["c2_passed"] and score["c3_passed"]
        (RES_STAGE2 / "locked_boot.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
        print(out)


if __name__ == "__main__":
    main()
