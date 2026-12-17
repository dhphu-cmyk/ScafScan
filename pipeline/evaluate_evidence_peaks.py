"""Evidence peaks of the locked model, evaluated on mixtures of known composition.

For each of the five highest-ranked superclasses, every peak is removed in turn (occlusion) and the drop of the superclass score is
recorded; the peaks with the largest drops are the evidence peaks. The fraction of evidence peaks that belong to compounds of the
called superclass is compared with that of randomly drawn peaks (development-set mixtures).
"""
import inputs
inputs.install()
import os
import collections, csv, gzip, hashlib, inspect, json, pickle, sys, time

import numpy as np
import torch

from pathlib import Path


class C:
    """Output folder and crude-extract peak lists (environment variables SCAFSCAN_WORKDIR and SCAFSCAN_EXTRACTS)."""
    OUT = Path(os.environ.get("SCAFSCAN_WORKDIR", "workdir")) / "results_evaluations"

    @staticmethod
    def load_sample():
        from locked_model import net, read_peaks
        root = Path(os.environ.get("SCAFSCAN_EXTRACTS", "crude_extract_peak_lists"))
        names = sorted(p.name for p in root.iterdir() if (p / "hsqc_peaks.csv").exists())
        return names, [net(read_peaks(root / n / "hsqc_peaks.csv")) for n in names]
import simulator
from analyse_stage1 import sigmoid
from locked_model import predict4
from locked_model import data
seed_of = {"dev": 7355500000, "strategy1_locked": 1607464200000, "strategy1_direct": 1310568800000, "strategy1_dev": 259788700000, "sim_val_strategy1": 1322015900000, "sim_val_strategy2": 418170700000, "dev_strategy2": 389216400000}.__getitem__
from train_stage1 import encode_peaks
from evaluation_utils import load_set
from simulator import ComponentStore, Background

MAX = 512
SUPERCLASSES6 = ["Phenolic acids (C6-C1)", "Fatty Acids and Conjugates", "Phenylpropanoids (C6-C3)", "Flavonoids", "Triterpenoids", "Steroids"]


def generate_has_owner():
    src = inspect.getsource(simulator.simulate_mixture)
    old = '"components": comp_info, "n_background": n_background}'
    assert src.count(old) == 1
    src = src.replace(old, '"components": comp_info, "n_background": n_background, "_contrib": contrib, "_select": select, "_nD": len(D)}')
    ns = dict(simulator.__dict__); exec(src, ns)
    return ns["simulate_mixture"]


def zbar_ds(nets, library, ds_peaks, solv, bs=128):
    xs = [encode_peaks(d, solv, False) for d in ds_peaks]
    lib = [np.asarray(library.score(d, solv), dtype=np.float32) for d in ds_peaks]
    r = {t: predict4(m, xs, lib if nb else [np.zeros(0, np.float32)] * len(xs), bs)[0] for t, m, nb in nets}
    return (np.mean([r[f"m-s{i}"] for i in range(3)], 0) + r["lib_input"]) / 2


def occlude(nets, library, d, solv):
    idx = np.argsort(-d[:, 2])[:MAX] if len(d) > MAX else np.arange(len(d))
    d = d[idx]
    bt = [d]
    for i in range(len(d)):
        e = np.delete(d, i, 0).copy(); e[:, 2] -= e[:, 2].max(); bt.append(e)
    z = zbar_ds(nets, library, bt, solv)
    return idx, z[0], z[0][None, :] - z[1:]


def evidence(delta_j, k=5):
    o = np.argsort(-delta_j)[:k]
    return o[delta_j[o] > 0]


def owner_cls(h, store):
    out = []
    for i in range(len(h["peaks"])):
        if i >= h["_nD"]:
            out.append(set()); continue
        x = h["_contrib"][i]; total = sum(x.values()); s = set()
        for k, v in x.items():
            if v >= 0.3 * total:
                s.add(store.ds[h["_select"][k]].sc if k >= 0 else "background")
        out.append(s)
    return out


def external(N):
    sc, T, nets, library = data()
    set_ = load_set("dev"); ds = set_["ds"]; h0 = seed_of("dev"); assert h0 == set_["base_seed"]
    store = ComponentStore.from_external("dev"); background = Background(); assert len(store.ds) == set_["n_store_components"]
    f = generate_has_owner()
    out_dir = C.OUT / "occlude_peaks_dev.pkl.gz"
    res = []
    t0 = time.time()
    for i in range(N):
        h = f(np.random.default_rng(h0 + i), store, background)
        g = ds[i]["peaks"]
        if h["peaks"].shape != g.shape or not np.allclose(h["peaks"], g, atol=1e-5) or h["sc"] != ds[i]["sc"]:
            raise SystemExit(f"STOP: reconstructed mixture {i} differs from the stored development set (stopping rule of the analysis plan, section 3)")
        owner = owner_cls(h, store)
        idx, z, D = occlude(nets, library, g, ds[i]["solvent"])
        res.append({"i": i, "idx": idx, "z": z.astype(np.float32), "D": D.astype(np.float16), "owner": [owner[k] for k in idx],
                   "logI": g[idx, 2], "sc": ds[i]["sc"]})
        if i < 3 or (i + 1) % 25 == 0:
            print(f"{i + 1}/{N} peaks {len(idx)} {time.time() - t0:.0f}s", flush=True)
    with gzip.open(out_dir, "wb") as fo:
        pickle.dump({"N": N, "sc": sc, "T": T, "results_stage1": res}, fo)
    score_external()


def score_external():
    with gzip.open(C.OUT / "occlude_peaks_dev.pkl.gz", "rb") as fi:
        g = pickle.load(fi)
    sc, T, res = g["sc"], g["T"], g["results_stage1"]
    z_npz = np.load(C.OUT / "dev_P_share.npz")["P"]
    pairs = []
    misattributed = collections.defaultdict(collections.Counter)
    mismatch_P = []
    for r in res:
        P = sigmoid(r["z"] / T); mismatch_P.append(float(np.max(np.abs(P[:len(sc)] - z_npz[r["i"], :len(sc)]))))
        owner = r["owner"]; n = len(owner); shard = np.argsort(-r["logI"])[:5]
        for j, l in enumerate(sc):
            if P[j] < 0.5:
                continue
            bc = evidence(r["D"][:, j].astype(np.float32))
            if l in r["sc"]:
                belongs = np.array([l in c for c in owner])
                pairs.append((r["i"], l, float(belongs[bc].mean()) if len(bc) else 0.0, float(belongs.mean()),
                            float(belongs[shard].mean()), len(bc)))
            else:
                for k in bc:
                    misattributed[l][", ".join(sorted(owner[k])) or "solvent/artifact"] += 1
    A = np.array([c[2:5] for c in pairs]); mix = np.array([c[0] for c in pairs])
    mean = A.mean(0)
    rng = np.random.default_rng(20486699)
    u = np.unique(mix); group = {m: np.where(mix == m)[0] for m in u}
    drop = []
    for _ in range(2000):
        s = np.concatenate([group[m] for m in rng.choice(u, len(u))])
        drop.append([A[s, 0].mean() - A[s, 1].mean(), A[s, 0].mean() - A[s, 2].mean(), A[s, 0].mean()])
    drop = np.array(drop); ci = np.percentile(drop, [2.5, 97.5], 0)
    crit1 = bool(mean[0] >= 2 * mean[1]); crit2 = bool(ci[0, 0] > 0 and ci[0, 1] > 0); crit3 = bool(mean[0] >= 0.5)
    by_class = {}
    for l in SUPERCLASSES6 + ["_other"]:
        m = np.array([(c[1] == l) if l != "_other" else (c[1] not in SUPERCLASSES6) for c in pairs])
        if m.sum():
            by_class[l] = {"primary": int(m.sum()), "occlude": round(float(A[m, 0].mean()), 3), "random": round(float(A[m, 1].mean()), 3),
                           "intensity": round(float(A[m, 2].mean()), 3)}
    out = {"n_mixture": len(res), "primary": len(pairs), "n_mixture_has_pair": int(len(u)),
           "max_P_mismatch_vs_npz": round(max(mismatch_P), 6),
           "precision_mean": {"occlude_peaks": round(float(mean[0]), 3), "random": round(float(mean[1]), 3), "intensity": round(float(mean[2]), 3)},
           "CI95": {"occlude-random": [round(float(x), 3) for x in ci[:, 0]], "occlude-intensity": [round(float(x), 3) for x in ci[:, 1]],
                     "occlude": [round(float(x), 3) for x in ci[:, 2]]},
           "pair_no_has_delta_positive": int(sum(c[5] == 0 for c in pairs)), "n_peaks_evidence_mean": round(float(np.mean([c[5] for c in pairs])), 2),
           "criteria": {"1_gap_vs_random": crit1, "2_CI_positive": crit2, "3_on_0.5": crit3},
           "decision": "display" if crit1 and crit2 and crit3 else ("display_weak_warning" if crit1 and crit2 else "no_display"),
           "by_class": by_class,
           "false_calls_owner_superclass_of_evidence_peaks": {l: dict(c.most_common(5)) for l, c in sorted(misattributed.items(), key=lambda x: -sum(x[1].values()))[:12]}}
    json.dump(out, open(C.OUT / "peaks_evidence_external.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(json.dumps(out, ensure_ascii=False, indent=1))


def crude_extracts():
    sc, T, nets, library = data()
    sample, peaks = C.load_sample()
    res = []; t0 = time.time()
    with open(C.OUT / "crude_extracts_peaks_evidence.csv", "w", encoding="utf-8", newline="") as fo:
        w = csv.writer(fo); w.writerow(["sample", "rank", "superclass", "P", "evidence_order", "dC", "dH", "logI", "sign", "delta_logit"])
        for m, d in zip(sample, peaks):
            idx, z, D = occlude(nets, library, d, "DMSO-d6")
            P = sigmoid(z / T)[:len(sc)]
            top = np.argsort(-P)[:5]
            for r_, j in enumerate(top, 1):
                bc = evidence(D[:, j])
                for t_, k in enumerate(bc, 1):
                    x = d[idx[k]]
                    w.writerow([m, r_, sc[j], round(float(P[j]), 3), t_, round(float(x[0]), 2), round(float(x[1]), 3),
                                round(float(x[2]), 2), int(x[3]), round(float(D[k, j]), 3)])
            res.append({"sample": m, "idx": idx, "z": z.astype(np.float32), "D": D.astype(np.float16)})
            print(m, len(idx), f"{time.time() - t0:.0f}s", [(sc[j][:14], round(float(P[j]), 2)) for j in top], flush=True)
    with gzip.open(C.OUT / "occlude_peaks_crude_extracts.pkl.gz", "wb") as fo:
        pickle.dump({"sc": sc, "T": T, "results_stage1": res}, fo)


if __name__ == "__main__":
    torch.set_num_threads(8)
    if sys.argv[1] == "external":
        external(int(sys.argv[2]) if len(sys.argv) > 2 else 300)
    elif sys.argv[1] == "score_set":
        score_external()
    else:
        crude_extracts()
