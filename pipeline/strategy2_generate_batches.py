"""Retraining strategy 2: generates training batches and fixed evaluation sets with the strategy-2 simulator.
"""
import inputs
inputs.install()
import argparse, gzip, hashlib, pickle, time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from generate_batches_stage2 import MAX_PEAKS, _label, merged
from evaluation_utils import vocabulary
from simulator import SOLVENTS, ComponentStore
from simulator_deviation import MeasuredStore, DeviationModel, library_scafscan
from strategy2_simulator import BackgroundStrategy2, simulate_mixture_strategy2

_G = {}
LOCKED_SET = ["peaks", "solvent", "edited", "sc", "pw", "cl", "share_sc", "components", "n_background", "f_sugar", "name_background"]


def _chunk(nets, r):
    voc = vocabulary(); store = ComponentStore.from_store("train"); R = MeasuredStore.from_reference(r)
    _G.update(voc=voc, store=store, background=BackgroundStrategy2(), MH=DeviationModel.read(nets), R=R, library=library_scafscan(store, R, voc["sc"]))


def _work(args):
    base, shard, chunk, n = args
    rng = np.random.default_rng([base, shard, chunk]); voc = _G["voc"]
    D, off, solv, lib, ys, yp, yc, shares = [], [0], [], [], [], [], [], []
    counts = np.zeros(4)
    for _ in range(n):
        cf = {"p_lit": rng.uniform(0.3, 0.9), "k_median": rng.uniform(8, 18), "threshold_min": rng.uniform(30, 100),
              "threshold_max": rng.uniform(300, 1200), "p_background": rng.uniform(0.6, 0.95), "background_conc_sd": rng.uniform(0.8, 1.6),
              "offset_c": rng.uniform(0.1, 0.5), "offset_h": rng.uniform(0.01, 0.05), "drop_max": 0.0}
        h = simulate_mixture_strategy2(rng, _G["store"], _G["background"], _G["MH"], config=cf, store_measured=_G["R"])
        counts += [h["n_measured"], h["f_sugar"] > 0, h["f_sugar"], h["n_background"] > 0]
        d = h["peaks"]
        lib.append(_G["library"].score(d, h["solvent"]).astype(np.float16))
        if len(d) > MAX_PEAKS:
            d = d[np.argsort(-d[:, 2])[:MAX_PEAKS]]
        D.append(d); off.append(off[-1] + len(d)); solv.append(SOLVENTS.index(h["solvent"]))
        y, share = _label(h, voc)
        ys.append(y["sc"]); yp.append(y["pw"]); yc.append(y["cl"]); shares.append(share.astype(np.float16))
    D = np.concatenate(D)
    return {"c": np.clip(np.round(D[:, 0] * 50), -32000, 32000).astype(np.int16),
            "h": np.clip(np.round(D[:, 1] * 1000), -32000, 32000).astype(np.int16),
            "li": np.clip(np.round(D[:, 2] * 1000), -6000, 0).astype(np.int16), "s": D[:, 3].astype(np.int8),
            "hs": D[:, 4].astype(np.int8), "off": np.array(off, np.int64), "solv": np.array(solv, np.int8), "lib": np.stack(lib),
            "ysc": np.packbits(np.stack(ys), 1), "ypw": np.packbits(np.stack(yp), 1), "ycl": np.packbits(np.stack(yc), 1),
            "share": np.stack(shares), "counts": counts}


def set_(a):
    seed_of = {"dev": 7355500000, "strategy1_locked": 1607464200000, "strategy1_direct": 1310568800000, "strategy1_dev": 259788700000, "sim_val_strategy1": 1322015900000, "sim_val_strategy2": 418170700000, "dev_strategy2": 389216400000}.__getitem__
    MH = DeviationModel.read(a.nets); background = BackgroundStrategy2(); out = Path(a.out)
    for name, store, n in (("sim_val_strategy2", ComponentStore.from_store("val"), 3000), ("dev_strategy2", ComponentStore.from_external("dev"), 1000)):
        t0 = time.time(); h0 = seed_of(name); ds = []
        for i in range(n):
            h = simulate_mixture_strategy2(np.random.default_rng(h0 + i), store, background, MH)
            ds.append({k: h[k] for k in LOCKED_SET})
        p = out / f"{name}.pkl.gz"
        with gzip.open(p, "wb") as f:
            pickle.dump({"name": name, "source": "store" if name.startswith("sim") else "external", "part": "val" if name.startswith("sim") else "dev",
                         "base_seed": h0, "n_store_components": len(store.ds), "drop_simulation": "strategy2", "ds": ds}, f)
        fd = np.array([h["f_sugar"] for h in ds])
        print(name, len(ds), "md5", hashlib.md5(p.read_bytes()).hexdigest(), "| with sugar", round(float((fd > 0).mean()), 3),
              "median f_sugar", round(float(np.median(fd[fd > 0])), 3) if (fd > 0).any() else None, f"{time.time() - t0:.0f}s", flush=True)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["batch", "sets"]); ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--n", type=int, default=200000); ap.add_argument("--nets", required=True); ap.add_argument("--r", required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--proc", type=int, default=4); ap.add_argument("--chunk", type=int, default=2500)
    a = ap.parse_args(); t0 = time.time(); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    if a.cmd == "sets":
        return set_(a)
    base = 3420034028
    jobs = [(base, a.shard, i, min(a.chunk, a.n - i * a.chunk)) for i in range((a.n + a.chunk - 1) // a.chunk)]
    with Pool(a.proc, initializer=_chunk, initargs=(a.nets, a.r)) as pool:
        parts = []
        for i, p in enumerate(pool.imap(_work, jobs)):
            parts.append(p)
            print(f"chunk {i + 1}/{len(jobs)} {time.time() - t0:.0f}s", flush=True)
    counts = sum(p.pop("counts") for p in parts)
    voc = vocabulary(); r = merged(parts)
    r.update(n_sc=len(voc["sc"]), n_pw=len(voc["pw"]), n_cl=len(voc["cl"]))
    np.savez_compressed(out / f"shard_strategy2_{a.shard:02d}.npz", **r)
    n = len(r["solv"])
    print("done", a.shard, n, "mixtures", len(r["c"]), "peaks; measured", int(counts[0]), "| fraction with sugar", round(counts[1] / n, 3),
          "| mean f_sugar when present", round(counts[2] / max(counts[1], 1), 3), "| fraction with background", round(counts[3] / n, 3), f"{time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
