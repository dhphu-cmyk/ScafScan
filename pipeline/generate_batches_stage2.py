"""Stage 2: generates training mixtures and their library-baseline scores on CPU with the initial simulator (shards of
mixtures for train_stage2.py)."""
import inputs
inputs.install()
import argparse, time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from evaluation_utils import vocabulary
from simulator import SOLVENTS, ComponentStore, Background, simulate_mixture

MAX_PEAKS = 512
_G = {}


def _chunk(seed):
    from library_baseline import LibraryBaseline
    voc = vocabulary(); store = ComponentStore.from_store("train")
    _G.update(voc=voc, store=store, background=Background(), library=LibraryBaseline(store, voc["sc"]))


def _label(h, voc):
    ix = {k: {s: i for i, s in enumerate(voc[k])} for k in ("sc", "pw", "cl")}
    y = {k: np.zeros(len(voc[k]), np.uint8) for k in ix}
    for k in ix:
        for s in h[k]:
            if s in ix[k]:
                y[k][ix[k][s]] = 1
    share = np.zeros(len(voc["sc"]) + 2, np.float32)
    for k, v in h["share_sc"].items():
        share[ix["sc"][k] if k in ix["sc"] else (len(voc["sc"]) if k == "background" else len(voc["sc"]) + 1)] += v
    return y, share / max(share.sum(), 1e-6)


def _work(args):
    seed, n = args
    rng = np.random.default_rng(seed); voc = _G["voc"]
    D, off, solv, lib, ys, yp, yc, shares = [], [0], [], [], [], [], [], []
    for _ in range(n):
        cf = {"p_lit": rng.uniform(0.3, 0.9), "gnn_sd_c": 0.8 * rng.uniform(0.5, 1.5), "gnn_sd_h": 0.12 * rng.uniform(0.5, 1.5),
              "k_median": rng.uniform(8, 18), "threshold_min": rng.uniform(30, 100), "threshold_max": rng.uniform(300, 1200),
              "p_background": rng.uniform(0.5, 0.9), "background_conc_sd": rng.uniform(0.8, 1.6), "p_split_ch2": rng.uniform(0.05, 0.3),
              "offset_c": rng.uniform(0.1, 0.5), "offset_h": rng.uniform(0.01, 0.05)}
        h = simulate_mixture(rng, _G["store"], _G["background"], config=cf)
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
            "share": np.stack(shares)}


def merged(parts):
    out = {k: np.concatenate([p[k] for p in parts]) for k in parts[0] if k != "off"}
    offs, base = [np.zeros(1, np.int64)], 0
    for p in parts:
        offs.append(p["off"][1:] + base); base += p["off"][-1]
    out["off"] = np.concatenate(offs)
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--shard", type=int, required=True)
    ap.add_argument("--n", type=int, default=200000)  # mixtures per shard; the article used 8 shards (0-7) of 200,000
    ap.add_argument("--out", required=True); ap.add_argument("--proc", type=int, default=4); ap.add_argument("--chunk", type=int, default=2500)
    a = ap.parse_args(); t0 = time.time()
    jobs = [(a.shard * 10 ** 6 + i, min(a.chunk, a.n - i * a.chunk)) for i in range((a.n + a.chunk - 1) // a.chunk)]
    with Pool(a.proc, initializer=_chunk, initargs=(0,)) as pool:
        parts = []
        for i, p in enumerate(pool.imap(_work, jobs)):
            parts.append(p)
            print(f"chunk {i + 1}/{len(jobs)} {time.time() - t0:.0f}s", flush=True)
    voc = vocabulary(); r = merged(parts)
    r.update(n_sc=len(voc["sc"]), n_pw=len(voc["pw"]), n_cl=len(voc["cl"]))
    Path(a.out).mkdir(parents=True, exist_ok=True)
    np.savez_compressed(Path(a.out) / f"shard_{a.shard:02d}.npz", **r)
    print("done", a.shard, len(r["solv"]), "mixtures", len(r["c"]), "peaks", f"{time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
