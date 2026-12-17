"""Estimates the measured-deviation model on the estimation part of the reference set (paired shift deviations, peak loss,
spurious peaks, split CH2 signals, intensity dispersion) and runs the check on the check part (Kolmogorov-Smirnov distances of
four statistics, initial versus deviation-aware simulator)."""
import inputs
inputs.install()
import argparse, collections, hashlib, json, sys
from pathlib import Path

import numpy as np
from scipy.stats import ks_2samp

sys.path.insert(0, str(Path(__file__).resolve().parent))
import simulator as M
from build_reference_set import matching
from simulator_deviation import DeviationModel, CARBON_TYPE_NAMES, intensity_tertile, carbon_type, simulate_mixture_deviation

SOLVENT_REGIONS = {"CD3OD": [(49.0, 3.31)], "DMSO-d6": [(39.52, 2.50)], "CDCl3": [(77.16, 7.26)], "acetone-d6": [(29.84, 2.05)],
           "C5D5N": [(123.87, 7.22), (135.91, 7.58), (150.35, 8.74)], "CD3CN": [(1.32, 1.94)], "C6D6": [(128.06, 7.16)]}


def region_solv(c, h, solv):
    return any(abs(c - c0) <= 1.5 and abs(h - h0) <= 0.15 for c0, h0 in SOLVENT_REGIONS.get(solv, []))


def estimate(train):
    res = collections.defaultdict(list); lf = collections.defaultdict(list)
    total = collections.Counter(); losses = collections.Counter()
    ch2 = collections.Counter(); split_mask = collections.Counter(); d_split = []
    k_spurious = collections.defaultdict(list); spurious_peaks = collections.defaultdict(list); r_spurious = collections.defaultdict(list)
    for d in train:
        T = np.array(d["peaks_measured"]); G = np.array(d["peaks_gnn"])
        pairs = d["pairs"]; t = carbon_type(G[:, 0], G[:, 2]); e = G[:, 2] * G[:, 3]; q = intensity_tertile(e)
        match_j = {j: (i, dc, dh) for i, j, dc, dh in pairs}
        correct_i = {i for i, j, _, _ in pairs}
        for j in range(len(G)):
            total[(int(t[j]), int(q[j]))] += 1
            if j not in match_j:
                losses[(int(t[j]), int(q[j]))] += 1
        if not d["in_inhouse_db"]:
            for i, j, dc, dh in pairs:
                res[int(t[j])].append([dc, dh])
        v = {j: T[i, 2] / e[j] for i, j, _, _ in pairs if T[i, 2] > 0}
        if v:
            med = np.median(list(v.values()))
            for j, x in v.items():
                lf[int(t[j])].append(float(np.log(x / med)))
        for i, j, _, _ in pairs:
            if G[j, 2] != 2:
                continue
            ch2[int(t[j])] += 1
            cand = [k for k in range(len(T)) if k not in correct_i and abs(T[k, 0] - T[i, 0]) <= 0.3 and 0.05 <= abs(T[k, 1] - T[i, 1]) <= 1.0]
            if cand:
                k = min(cand, key=lambda k: abs(T[k, 1] - T[i, 1]))
                split_mask[int(t[j])] += 1; d_split.append(float(abs(T[k, 1] - T[i, 1]))); correct_i.add(k)
        imax = T[:, 2].max() if len(T) and T[:, 2].max() > 0 else 1.0
        set_ = [k for k in range(len(T)) if k not in correct_i and not region_solv(T[k, 0], T[k, 1], d["solv_gnn"])]
        for group in (d["solvent_group"] if d["solvent_group"] in ("CD3OD", "DMSO-d6", "CDCl3") else None, "all_"):
            if group is None:
                continue
            k_spurious[group].append(len(set_)); r_spurious[group].append(len(set_) / len(G))
            for k in set_:
                spurious_peaks[group].append([float(T[k, 0]), float(T[k, 1]), float(np.log10(max(T[k, 2], 1e-6) / imax))])
    p_loss = {str(t): {str(q): (losses[(t, q)] / total[(t, q)] if total[(t, q)] >= 10 else
                               sum(losses[(t, x)] for x in range(3)) / max(1, sum(total[(t, x)] for x in range(3))))
                      for q in range(3)} for t in range(5)}
    return {"deviation": {str(t): res[t] for t in range(5)}, "log_f": {str(t): lf[t] for t in range(5)}, "p_loss": p_loss,
            "p_split": {str(t): (split_mask[t] / ch2[t] if ch2[t] else 0.0) for t in (1, 2)}, "d_split": d_split,
            "k_spurious": dict(k_spurious), "spurious_peaks": dict(spurious_peaks), "r_spurious": dict(r_spurious),
            "counts": {"train_compounds": len(train), "compounds_outside_inhouse_db": sum(not d["in_inhouse_db"] for d in train),
                    "peaks_gnn": sum(total.values()), "ch2_merged": dict(ch2), "ch2_split": dict(split_mask)}}


def statistics(P, G):
    p = matching(P, G)
    return (len(P) / len(G), 1 - len(p) / len(G), [abs(x[2]) for x in p], [abs(x[3]) for x in p], list(P[:, 2]))


def main():
    a = argparse.ArgumentParser(); a.add_argument("--r", required=True); a.add_argument("--out_dir", required=True)
    a.add_argument("--n_repeat", type=int, default=20)
    a.add_argument("--estimate_only", action="store_true", help="estimate the deviation model only, without the check on the check part")
    a.add_argument("--spurious_fraction", action="store_true", help="spurious peaks proportional to the number of CH-bearing carbons; otherwise absolute counts (first check)")
    a = a.parse_args()
    R = Path(a.out_dir); R.mkdir(parents=True, exist_ok=True)
    ds = [json.loads(l) for l in open(a.r, encoding="utf-8")]
    train = [d for d in ds if not d["excluded"] and d["part"] == "train"]; val = [d for d in ds if not d["excluded"] and d["part"] == "val"]
    nets = estimate(train)
    if not a.spurious_fraction:
        nets.pop("r_spurious")
    json.dump(nets, open(R / "deviation_model.json", "w", encoding="utf-8"))
    print("deviation model:", len(train), "training compounds;", "spurious fraction" if a.spurious_fraction else "absolute spurious count", flush=True)
    if a.estimate_only:
        return
    MH = DeviationModel(nets)
    base = 2526534738
    S = {k: {"measured": [[], [], [], [], []], "initial": [[], [], [], [], []], "deviation": [[], [], [], [], []]} for k in ["_"]}["_"]
    for n, d in enumerate(val):
        G = np.array(d["peaks_gnn"]); T = np.array(d["peaks_measured"])
        imax = T[:, 2].max() if T[:, 2].max() > 0 else 1.0
        T_log = np.stack([T[:, 0], T[:, 1], np.log10(np.maximum(T[:, 2], 1e-6) / imax)], 1)
        for k, x in enumerate(statistics(T_log, G)):
            (S["measured"][k].extend if isinstance(x, list) else S["measured"][k].append)(x)
        comp = M.Component(id=d["npid"], sc="x", pw="x", cl="x", lit=None, gnn={d["solv_gnn"]: G.astype(np.float32)},
                         source_solvent=d["solv_gnn"], measured=False)
        store = M.ComponentStore([comp])
        cf = {"p_background": 0.0, "p_lit": 0.0, "solvent": d["solv_gnn"], "k_min": 1, "k_max": 1}
        for n_repeat in range(a.n_repeat):
            for name, function in (("initial", lambda r: M.simulate_mixture(r, store, None, None, cf)),
                             ("deviation", lambda r: simulate_mixture_deviation(r, store, None, MH, None, cf))):
                rng = np.random.default_rng([base, n, n_repeat, 1 if name == "initial" else 2])
                mix = function(rng)
                for k, x in enumerate(statistics(mix["peaks"][:, :3].astype(np.float64), G)):
                    (S[name][k].extend if isinstance(x, list) else S[name][k].append)(x)
    stat_names = ["n_peaks_per_carbon_type", "fraction_unmatched", "abs_dC", "abs_dh", "logI"]
    ks = {v: {stat_names[k]: float(ks_2samp(S["measured"][k], S[v][k]).statistic) for k in range(5)} for v in ("initial", "deviation")}
    stat_groups = {"(1) n peaks": ("n_peaks_per_carbon_type",), "(2) unmatched": ("fraction_unmatched",), "(3) |dδ|": ("abs_dC", "abs_dh"),
           "(4) intensity": ("logI",)}
    improved = {k: float(np.mean([ks["deviation"][x] for x in v])) < float(np.mean([ks["initial"][x] for x in v])) for k, v in stat_groups.items()}
    summary_model = {"p_loss": nets["p_loss"], "p_split": nets["p_split"], "d_split_median": float(np.median(nets["d_split"])) if nets["d_split"] else None,
              "k_spurious_mean": {g: float(np.mean(v)) for g, v in nets["k_spurious"].items()},
              "k_spurious_median": {g: float(np.median(v)) for g, v in nets["k_spurious"].items()},
              "r_spurious_median": {g: float(np.median(v)) for g, v in nets.get("r_spurious", {}).items()},
              "deviation": {CARBON_TYPE_NAMES[t]: {"n": len(nets["deviation"][str(t)]),
                                         "median_abs_dC": float(np.median(np.abs(np.array(nets["deviation"][str(t)])[:, 0]))) if nets["deviation"][str(t)] else None,
                                         "p90_abs_dC": float(np.percentile(np.abs(np.array(nets["deviation"][str(t)])[:, 0]), 90)) if nets["deviation"][str(t)] else None,
                                         "median_abs_dh": float(np.median(np.abs(np.array(nets["deviation"][str(t)])[:, 1]))) if nets["deviation"][str(t)] else None}
                           for t in range(5)},
              "sd_log_f": {CARBON_TYPE_NAMES[t]: float(np.std(nets["log_f"][str(t)])) if nets["log_f"][str(t)] else None for t in range(5)},
              "counts": nets["counts"]}
    out = {"compound_val": len(val), "n_repeat": a.n_repeat, "ks": ks, "improved": improved, "n_improved": sum(improved.values()),
           "passed_check": sum(improved.values()) >= 3,
           "median": {v: {stat_names[k]: float(np.median(S[v][k])) for k in range(5)} for v in ("measured", "initial", "deviation")},
           "model_summary": summary_model}
    json.dump(out, open(R / "check.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(json.dumps({k: out[k] for k in ("compound_val", "ks", "improved", "n_improved", "passed_check", "median")}, ensure_ascii=False, indent=1))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(2, 3, figsize=(12, 7))
    label_vectors = ["Peaks per CH-bearing carbon type", "Fraction of predicted peaks unmatched", "|ΔδC| of matched pairs (ppm)", "|ΔδH| of matched pairs (ppm)",
            "log₁₀(I/Imax)"]
    for k, A in enumerate(ax.flat[:5]):
        for v, sample, name in (("measured", "#010101", "Measured"), ("initial", "#0534FF", "initial"), ("deviation", "#FF2701", "deviation")):
            x = np.sort(np.asarray(S[v][k], dtype=float))
            if len(x):
                A.plot(x, np.arange(1, len(x) + 1) / len(x), color=sample, lw=1.6, label=name)
        A.set_xlabel(label_vectors[k]); A.set_ylabel("Cumulative fraction")
        if k >= 2:
            A.set_title(f"KS initial {ks['initial'][stat_names[k]]:.3f} | deviation-aware {ks['deviation'][stat_names[k]]:.3f}", fontsize=9)
        else:
            A.set_title(f"KS initial {ks['initial'][stat_names[k]]:.3f} | deviation-aware {ks['deviation'][stat_names[k]]:.3f}", fontsize=9)
        for s in ("top", "right"):
            A.spines[s].set_visible(False)
    ax.flat[0].legend(frameon=False)
    ax.flat[5].axis("off")
    ax.flat[5].text(0, 0.5, f"check part: {len(val)} compounds, {a.n_repeat} simulations per compound\nImproved: {sum(improved.values())}/4 → "
                    f"{'PASSED' if out['passed_check'] else 'NOT PASSED'} check", fontsize=11)
    fig.tight_layout(); fig.savefig(R / "check_ecdf.png", dpi=150)


if __name__ == "__main__":
    main()
