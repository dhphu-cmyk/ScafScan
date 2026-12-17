"""Stage 3: generates training mixtures with the deviation-aware simulator (candidate a: simulated components only;
candidate b: plus measured reference components) and the regenerated simulated validation set."""
import inputs
inputs.install()
import argparse, gzip, hashlib, pickle, sys, time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from generate_batches_stage2 import MAX_PEAKS, _label, merged
from evaluation_utils import vocabulary
from simulator import SOLVENTS, ComponentStore, Background
from simulator_deviation import MeasuredStore, DeviationModel, simulate_mixture_deviation, library_scafscan

_G = {}


def _chunk(nets, r, candidates):
    voc = vocabulary(); store = ComponentStore.from_store("train"); R = MeasuredStore.from_reference(r)
    _G.update(voc=voc, store=store, background=Background(), MH=DeviationModel.read(nets), R=R if candidates == "b" else None,
              library=library_scafscan(store, R, voc["sc"]))


def _work(args):
    base, shard, chunk, n = args
    rng = np.random.default_rng([base, shard, chunk]); voc = _G["voc"]
    D, off, solv, lib, ys, yp, yc, shares = [], [0], [], [], [], [], [], []
    n_measured = 0
    for _ in range(n):
        cf = {"p_lit": rng.uniform(0.3, 0.9), "k_median": rng.uniform(8, 18), "threshold_min": rng.uniform(30, 100),
              "threshold_max": rng.uniform(300, 1200), "p_background": rng.uniform(0.5, 0.9), "background_conc_sd": rng.uniform(0.8, 1.6),
              "offset_c": rng.uniform(0.1, 0.5), "offset_h": rng.uniform(0.01, 0.05), "drop_max": 0.0}
        h = simulate_mixture_deviation(rng, _G["store"], _G["background"], _G["MH"], config=cf, store_measured=_G["R"])
        n_measured += h["n_measured"]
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
            "share": np.stack(shares), "n_measured": np.array([n_measured], np.int64)}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["batch", "sim_val_deviation"])
    ap.add_argument("--candidates", choices=["a", "b"], default="a"); ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--n", type=int, default=200000); ap.add_argument("--nets", required=True); ap.add_argument("--r", required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--proc", type=int, default=4); ap.add_argument("--chunk", type=int, default=2500)
    a = ap.parse_args(); t0 = time.time(); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    if a.cmd == "sim_val_deviation":
        from build_fixed_sets import seed_of
        MH = DeviationModel.read(a.nets); store = ComponentStore.from_store("val"); background = Background(); h0 = seed_of("sim_val_deviation"); ds = []
        for i in range(3000):
            h = simulate_mixture_deviation(np.random.default_rng(h0 + i), store, background, MH)
            ds.append({k: h[k] for k in ["peaks", "solvent", "edited", "sc", "pw", "cl", "share_sc", "components", "n_background"]})
        p = out / "sim_val_deviation.pkl.gz"
        with gzip.open(p, "wb") as f:
            pickle.dump({"name": "sim_val_deviation", "source": "store", "part": "val", "base_seed": h0, "n_store_components": len(store.ds), "ds": ds}, f)
        print("sim_val_deviation:", len(ds), "md5", hashlib.md5(p.read_bytes()).hexdigest(), f"{time.time() - t0:.0f}s", flush=True)
        return
    base = {'a': 1173451093, 'b': 3055891697}[a.candidates]
    jobs = [(base, a.shard, i, min(a.chunk, a.n - i * a.chunk)) for i in range((a.n + a.chunk - 1) // a.chunk)]
    with Pool(a.proc, initializer=_chunk, initargs=(a.nets, a.r, a.candidates)) as pool:
        parts = []
        for i, p in enumerate(pool.imap(_work, jobs)):
            parts.append(p)
            print(f"chunk {i + 1}/{len(jobs)} {time.time() - t0:.0f}s", flush=True)
    n_measured = int(sum(p.pop("n_measured")[0] for p in parts))
    voc = vocabulary(); r = merged(parts)
    r.update(n_sc=len(voc["sc"]), n_pw=len(voc["pw"]), n_cl=len(voc["cl"]))
    np.savez_compressed(out / f"shard_{a.candidates}_{a.shard:02d}.npz", **r)
    print("done", a.candidates, a.shard, len(r["solv"]), "mixtures", len(r["c"]), "peaks; measured components:", n_measured,
          f"{time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
