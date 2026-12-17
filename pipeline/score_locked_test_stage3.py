"""Scores the locked test set once for ScafScan (selected stage-3 candidate) against the prespecified acceptance criteria
(macro AUPRC margin over the extended library baseline with bootstrap CI, pathway condition, ECE), with a compound-level bootstrap."""
import inputs
inputs.install()
import argparse, collections, hashlib, json, sys, time
from pathlib import Path

import numpy as np
import torch

import score_locked_test_stage2 as C
from build_fixed_sets import seed_of
from train_stage1 import ScafScanNet, encode_peaks
from evaluation_utils import ROOT, load_set, vocabulary
from simulator import ComponentStore, Background, simulate_mixture
from simulator_deviation import MeasuredStore, library_scafscan


class ScorerScafScan(C.Scorer):
    def __init__(self, select, model, r, dev=None):
        self.dev = dev or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.voc = vocabulary(); self.sc = self.voc["sc"]
        self.select = json.load(open(select, encoding="utf-8"))["select"]
        self.T, self.w, cand = self.select["T"], self.select["w_lib"], self.select["candidates"]
        self.nets = []
        for name in ["m-s0", "m-s1", "m-s2", "lib_input"]:
            p = next(Path(model).rglob(f"scafscan-stage3-{cand}-{name}/**/best.pt"))
            ck = torch.load(p, map_location=self.dev, weights_only=False); voc = ck["vocabulary"]
            m = ScafScanNet(len(voc["sc"]), len(voc["pw"]), len(voc["cl"]), ck["cfg"]["n_lib"]).to(self.dev)
            m.load_state_dict(ck["model"]); m.eval(); self.nets.append((name, m, ck["cfg"]["n_lib"]))
        train = ComponentStore.from_store("train")
        self.library = library_scafscan(train, MeasuredStore.from_reference(r), self.sc)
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


_W = {}


def _chunk_w(r):
    voc = vocabulary()
    _W["store"] = ComponentStore.from_external("locked"); _W["background"] = Background()
    _W["library"] = library_scafscan(ComponentStore.from_store("train"), MeasuredStore.from_reference(r), voc["sc"])


def _work_w(arg):
    r, i0, i1 = arg; store = _W["store"]
    if r >= 0:
        idx = C.rng_boot(r).integers(0, len(store.ds), len(store.ds)); store = ComponentStore([store.ds[i] for i in idx])
    h0 = seed_of("locked"); out = []
    for i in range(i0, i1):
        h = simulate_mixture(np.random.default_rng(h0 + i), store, _W["background"])
        out.append(({k: h[k] for k in ["sc", "pw", "cl"]}, encode_peaks(h["peaks"], h["solvent"], False),
                    _W["library"].score(h["peaks"], h["solvent"])))
    return out


def main():
    cmd = sys.argv[1]
    ap = argparse.ArgumentParser(); ap.add_argument("--select"); ap.add_argument("--model"); ap.add_argument("--r")
    ap.add_argument("--out_dir"); ap.add_argument("--start", type=int); ap.add_argument("--to", type=int); ap.add_argument("--cpu", type=int, default=4)
    ap.add_argument("--hours", type=float, default=1e9); ap.add_argument("--score"); ap.add_argument("--c4")
    a, rest = ap.parse_known_args(sys.argv[2:])
    if cmd == "score":
        c = ScorerScafScan(a.select, a.model, a.r); t = time.time()
        import gzip
        p = ROOT / "sets/locked.pkl.gz"; bb = p.read_bytes()
        m5, m5n = hashlib.md5(bb).hexdigest(), hashlib.md5(gzip.decompress(bb)).hexdigest()
        assert m5.startswith("c795611e") or m5n == "cf9ead7a5aeae11bba887a22bb6a5a11", (m5, m5n)
        ds = load_set("locked")["ds"]
        d = c.score_ds(ds); r = c.criteria(ds, d)
        r.update({"classes17": c.classes17, "candidates": c.select, "md5_locked": m5, "md5_locked_content": m5n, "n_mixture": len(ds), "n_store_compounds": len(c.store.ds),
                  "seconds": round(time.time() - t)})
        out_dir = Path(a.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "locked_score_scafscan.json").write_text(json.dumps(r, ensure_ascii=False, indent=1), encoding="utf-8")
        np.savez_compressed(out_dir / "locked_score_scafscan.npz", **{k: v for k, v in d.items()})
        print(json.dumps({k: v for k, v in r.items() if k not in ("by_class", "pathway")}, ensure_ascii=False, indent=1))
    elif cmd == "boot":
        import multiprocessing as mp
        c = ScorerScafScan(a.select, a.model, a.r); out_dir = Path(a.out_dir); t0 = time.time()
        done = {json.loads(l)["r"] for l in open(out_dir, encoding="utf-8")} if out_dir.exists() else set()
        chunk = list(range(0, C.N_MIX, 100))
        with mp.get_context("spawn").Pool(a.cpu, initializer=_chunk_w, initargs=(a.r,)) as pool:
            for r in [-1] + list(range(a.start, a.to)):
                if r in done or (r == -1 and done):
                    continue
                if time.time() - t0 > a.hours * 3600:
                    break
                t = time.time()
                res_w = [x for part in pool.map(_work_w, [(r, i, min(i + 100, C.N_MIX)) for i in chunk]) for x in part]
                ds = [x[0] for x in res_w]; sim = time.time()
                d = C.score_from_assets(c, [x[1] for x in res_w], [x[2] for x in res_w]); res = c.criteria(ds, d, complete=False)
                res.update({"r": r, "seconds_generate": round(sim - t), "seconds_score": round(time.time() - sim)})
                with open(out_dir, "a", encoding="utf-8") as f:
                    f.write(json.dumps(res) + "\n")
                print(res, flush=True)
    elif cmd == "merged":
        rows = {}
        for p in rest:
            for l in open(p, encoding="utf-8"):
                x = json.loads(l); rows[x["r"]] = x
        check = rows.pop(-1, None)
        c4 = {}
        for p in sorted(Path(a.c4).glob("boot_*.jsonl")):
            for l in open(p, encoding="utf-8"):
                x = json.loads(l); c4[x["r"]] = x
        rs = sorted(rows)
        h = np.array([rows[r]["diff"] for r in rs])
        score = json.load(open(a.score, encoding="utf-8"))
        q = lambda v: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
        out = {"n_times": len(h), "diff_score": score["diff"], "ci95": q(h), "mean_boot": float(h.mean()), "sd_boot": float(h.std(ddof=1)),
               "fraction_diff_le_0": float((h <= 0).mean()), "fraction_diff_lt_005": float((h < 0.05).mean()),
               "n_cls_min": int(min(rows[r]["n_classes"] for r in rs)), "check_source_store_on_kaggle": check and check["diff"]}
        common = [r for r in rs if r in c4 and c4[r]["n_classes"] == rows[r]["n_classes"]]
        if common:
            scafscan_initial = np.array([rows[r]["auprc_model"] - c4[r]["auprc_model"] for r in common])
            scafscan_lib_initial = np.array([rows[r]["auprc_model"] - c4[r]["auprc_lib"] for r in common])
            out["report"] = {"n_c4_pair_matches": len(common),
                              "scafscan_minus_initial": {"mean": float(scafscan_initial.mean()), "ci95": q(scafscan_initial)},
                              "scafscan_minus_lib_initial": {"mean": float(scafscan_lib_initial.mean()), "ci95": q(scafscan_lib_initial)}}
        out["c1_passed"] = score["diff"] >= 0.05 and out["ci95"][0] > 0
        out["scafscan_accepted"] = out["c1_passed"] and score["c2_passed"] and score["c3_passed"]
        Path(a.out_dir).write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
        print(out)


if __name__ == "__main__":
    main()
