"""Spike-in detection and co-isolated recognition stratified by scaffold novelty (released predictions; no new model run).

python -B novelty_stratified_results.py --novelty scaffold_novelty_compounds.csv --spike-runs spike_in_runs.csv.gz
       --spike-compounds spike_in_compounds.csv --co-mixtures co_isolated_mixtures.json --co-predictions DIR --out DIR

--co-predictions: folder predictions/co_isolated_mixtures of the Zenodo record (scafscan_<solvent>.csv, library_baseline.csv,
results.json). Definitions: analysis plan ANALYSIS_PLAN_A_B.txt (in the ESI ZIP of the article as analysis_plans/analysis_plan_evidence_peaks_spike_in_and_scaffold_novelty.txt), sections B1-B4.
All inputs are public (Zenodo record); scaffold_novelty_compounds.csv is in ScafScan_additional_analyses.zip.

Outputs: novelty_co_isolated.json and novelty_spike_in.json, as released (in novelty_spike_in.json the macro of each method is
taken over the superclasses with eligible pairs for that method), and novelty_spike_in_table_s7.json with the values of
Table S7 of the ESI: for each definition, the library-baseline macro rates and the differences ScafScan - library baseline over
the superclasses with eligible pairs for both methods in each stratum (paired macro differences, as for the spike-in
evaluation), computed in the same bootstrap loop and therefore on the same replicates (seed 20261213). The pooled rates are
not recomputed in that file: as defined in plan B2 they use all eligible pairs of all superclasses and are the pooled_* values
of novelty_spike_in.json. Values in novelty_spike_in_table_s7.json are not rounded.
"""
import argparse
import csv
import gzip
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score

from ab_inputs import need

LEVELS = [0.03, 0.1, 0.3, 1.0]
FATTY = {"Fatty Acids and Conjugates", "Fatty acyls", "Fatty amides", "Fatty esters"}
DEFINITIONS = {"primary": "stratum_primary", "S1_generic": "stratum_S1_generic", "S2_used_components": "stratum_S2_used"}
N_BOOT = 2000
SEED_SPIKE = 20261213
SEED_CO = 20261214
MIN_COMPOUNDS_CELL = 3
MIN_POS_AUPRC, MIN_NEG_AUPRC = 5, 10
TOL_CHECK = 0.005


def ci(v):
    v = np.asarray(v, dtype=float)
    if np.all(np.isnan(v)):
        return [None, None]
    lo, hi = np.nanpercentile(v, [2.5, 97.5])
    return [round(float(lo), 4), round(float(hi), 4)]


def r4(x):
    return None if x is None or (isinstance(x, float) and np.isnan(x)) else round(float(x), 4)


# ------------------------------------------------------------------------------------------------------------------------------
def spike_in(a, novelty):
    with gzip.open(a.spike_runs, "rt", encoding="utf-8") as f:
        runs = list(csv.DictReader(f))
    sc_of = {r["inchikey_first_block"]: r["superclass"] for r in csv.DictReader(open(a.spike_compounds, encoding="utf-8"))}
    # per compound, level and method: (eligible pairs, hits)
    stat = defaultdict(lambda: np.zeros(2))
    for r in runs:
        ik, s = r["inchikey_first_block"], float(r["level_s"])
        for m, tb, ta in (("model", "rank_P_before", "rank_P_after"), ("library", "rank_library_baseline_before", "rank_library_baseline_after")):
            if int(r[tb]) > 5:
                stat[(ik, s, m)] += [1, int(r[ta]) <= 5]
    compounds = sorted(sc_of)
    out = {"n_runs": len(runs), "n_compounds": len(compounds), "definitions": {}}
    paired_out = {"note": "Table S7 of the ESI: library-baseline macro rates and differences ScafScan - library baseline over "
                          "the superclasses with eligible pairs for both methods in each stratum (paired macro differences), on "
                          "the bootstrap replicates of novelty_spike_in.json. Pooled rates (plan B2: all eligible pairs of all "
                          "superclasses) are the pooled_* values of novelty_spike_in.json. Values are not rounded.",
                  "n_bootstrap": N_BOOT, "seed": SEED_SPIKE, "definitions": {}}
    for dname, col in DEFINITIONS.items():
        stratum = {ik: novelty[("spike_in", ik)][col] for ik in compounds}
        cells = defaultdict(list)
        for ik in compounds:
            cells[(sc_of[ik], stratum[ik])].append(ik)
        superclasses = sorted({k for k, _ in cells})
        kstar = [k for k in superclasses if len(cells.get((k, "novel"), [])) >= MIN_COMPOUNDS_CELL and len(cells.get((k, "seen"), [])) >= MIN_COMPOUNDS_CELL]

        def cell_total(sample, k, X, s, m):
            t = np.zeros(2)
            for ik in sample.get((k, X), []):
                t += stat[(ik, s, m)]
            return t

        # superclasses of kstar with eligible pairs for both methods, per stratum, fixed from all compounds (eligibility depends
        # on the ranks before addition only, so the set is the same at every level)
        common = {X: [k for k in kstar if cell_total(cells, k, X, 0.3, "model")[0] > 0
                      and cell_total(cells, k, X, 0.3, "library")[0] > 0] for X in ("novel", "seen")}
        for s in LEVELS:
            for X in ("novel", "seen"):
                assert common[X] == [k for k in kstar if cell_total(cells, k, X, s, "model")[0] > 0
                                     and cell_total(cells, k, X, s, "library")[0] > 0], (dname, s, X)

        def paired(sample):
            """Macro rates of both methods over the common superclasses and their paired difference, per level."""
            res = {}
            for s in LEVELS:
                v = {}
                for X in ("novel", "seen"):
                    dm, dl = [], []
                    for k in common[X]:
                        tm, tl = cell_total(sample, k, X, s, "model"), cell_total(sample, k, X, s, "library")
                        dm.append(tm[1] / tm[0] if tm[0] else np.nan)
                        dl.append(tl[1] / tl[0] if tl[0] else np.nan)
                    dm, dl = np.array(dm), np.array(dl)
                    v[f"macro_model_common_{X}"] = float(np.mean(dm))
                    v[f"macro_library_common_{X}"] = float(np.mean(dl))
                    v[f"paired_diff_model_minus_library_{X}"] = float(np.mean(dm - dl))
                v["macro_library_common_diff_novel_minus_seen"] = (v["macro_library_common_novel"]
                                                                   - v["macro_library_common_seen"])
                res[s] = v
            return res

        def metrics(sample):
            """sample: {(superclass, stratum): [compounds]} -> metrics per level."""
            res = {}
            for s in LEVELS:
                v = {}
                for m in ("model", "library"):
                    for X in ("novel", "seen"):
                        drs, pooled = [], np.zeros(2)
                        for k in superclasses:
                            t = np.zeros(2)
                            for ik in sample.get((k, X), []):
                                t += stat[(ik, s, m)]
                            pooled += t
                            if k in kstar:
                                drs.append(t[1] / t[0] if t[0] else np.nan)
                        v[f"macro_{m}_{X}"] = float(np.nanmean(drs)) if drs and not np.all(np.isnan(drs)) else np.nan
                        v[f"pooled_{m}_{X}"] = pooled[1] / pooled[0] if pooled[0] else np.nan
                        v[f"n_eligible_pairs_{m}_{X}"] = int(pooled[0])
                for agg in ("macro", "pooled"):
                    for X in ("novel", "seen"):
                        v[f"{agg}_diff_model_minus_library_{X}"] = v[f"{agg}_model_{X}"] - v[f"{agg}_library_{X}"]
                    for m in ("model", "library"):
                        v[f"{agg}_diff_novel_minus_seen_{m}"] = v[f"{agg}_{m}_novel"] - v[f"{agg}_{m}_seen"]
                res[s] = v
            return res

        est = metrics(cells)
        est_p = paired(cells)
        rng = np.random.default_rng(SEED_SPIKE); boot = defaultdict(list); boot_p = defaultdict(list)
        for _ in range(N_BOOT):
            sample = {c: list(rng.choice(v, len(v), replace=True)) for c, v in cells.items()}
            for s, v in metrics(sample).items():
                for k, x in v.items():
                    if not k.startswith("n_"):
                        boot[(s, k)].append(x)
            for s, v in paired(sample).items():  # same replicate, no further random draw
                for k, x in v.items():
                    boot_p[(s, k)].append(x)

        def ci_full(v):
            v = np.asarray(v, dtype=float)
            if np.all(np.isnan(v)):
                return [None, None]
            return [float(x) for x in np.nanpercentile(v, [2.5, 97.5])]

        pairs_common = {f"{m}_{X}": int(sum(cell_total(cells, k, X, 0.3, m)[0] for k in common[X]))
                        for m in ("model", "library") for X in ("novel", "seen")}
        library_only = {X: {k: [int(t[0]), int(t[1])] for k in superclasses
                            for t in [cell_total(cells, k, X, 0.3, "library")]
                            if t[0] > 0 and cell_total(cells, k, X, 0.3, "model")[0] == 0} for X in ("novel", "seen")}
        paired_out["definitions"][dname] = {
            "superclasses_both_methods": common, "n_superclasses_both_methods": {X: len(v) for X, v in common.items()},
            "n_eligible_pairs_in_these_superclasses": pairs_common,
            "library_only_pairs_s0.3": library_only,
            "by_level": {str(s): {k: {"estimate": x, "ci95": ci_full(boot_p[(s, k)])} for k, x in est_p[s].items()}
                         for s in LEVELS}}
        by_level = {}
        for s in LEVELS:
            by_level[str(s)] = {k: ({"estimate": r4(x), "ci95": ci(boot[(s, k)])} if not k.startswith("n_") else x) for k, x in est[s].items()}
        per_superclass = {k: {X: len(cells.get((k, X), [])) for X in ("novel", "seen", "acyclic")} for k in superclasses}
        dr_cells = {}
        for s in (0.3,):
            for k in superclasses:
                for X in ("novel", "seen"):
                    for m in ("model", "library"):
                        t = sum((stat[(ik, s, m)] for ik in cells.get((k, X), [])), np.zeros(2))
                        dr_cells[f"{k}|{X}|{m}"] = {"DR": r4(t[1] / t[0]) if t[0] else None, "n_eligible_pairs": int(t[0])}
        out["definitions"][dname] = {"n_compounds_by_stratum": {X: sum(1 for ik in compounds if stratum[ik] == X) for X in ("novel", "seen", "acyclic", "unparsable")},
                                    "superclasses_primary_macro": kstar, "n_superclasses_primary_macro": len(kstar),
                                    "compounds_per_superclass": per_superclass, "by_level": by_level, "cells_s0.3_descriptive": dr_cells}
    return out, paired_out


# ------------------------------------------------------------------------------------------------------------------------------
def co_isolated(a, novelty):
    d = json.load(open(a.co_mixtures, encoding="utf-8"))["mixtures"]
    pdir = Path(a.co_predictions)
    P, solv_file = {}, {}
    for solv in ("CD3OD", "CDCl3", "DMSO-d6"):
        for r in csv.DictReader(open(pdir / f"scafscan_{solv}.csv", encoding="utf-8")):
            P[r["sample"]] = {k[2:]: float(v) for k, v in r.items() if k.startswith("P|")}; solv_file[r["sample"]] = solv
    B = {r["mixture"]: {k: float(v) for k, v in r.items() if k != "mixture"} for r in csv.DictReader(open(pdir / "library_baseline.csv", encoding="utf-8"))}
    released = json.load(open(pdir / "results.json", encoding="utf-8"))
    sc = list(next(iter(P.values())).keys()); kb = [s for s in sc if s not in FATTY]
    ids, pos, art, comp = [], {}, {}, {}
    mismatch_pos, mismatch_solv = 0, 0
    for m in d:
        i = "CI" + m["id"][1:]
        ids.append(i); art[i] = m["article"]; comp[i] = m["compounds"]
        pos[i] = {c["superclass"] for c in m["compounds"]} & set(kb)
        mismatch_pos += pos[i] != set(m["positive_superclasses"]) & set(kb)
        mismatch_solv += solv_file[i] != m["solvent"]

    def rank(V, l):
        return 1 + sum(V[s] > V[l] for s in kb)

    ranks = {(i, l, meth): rank(V[i], l) for i in ids for l in pos[i] for meth, V in (("model", P), ("library", B))}
    class_ap = [k for k in kb if 10 <= sum(k in pos[i] for i in ids) <= len(ids) - 10]

    def overall(V):
        ap = [average_precision_score([k in pos[i] for i in ids], [V[i][k] for i in ids]) for k in class_ap]
        hs = [rank(V[i], l) for i in ids for l in pos[i]]
        return float(np.mean(ap)), float(np.mean(np.array(hs) <= 3)), float(np.mean(np.array(hs) <= 5))

    chk = {}
    for meth, V, key in (("model", P, "model"), ("library", B, "library_baseline")):
        auprc, r3, r5 = overall(V); rel = released["main_analysis"][key]
        chk[meth] = {"AUPRC_macro": [round(auprc, 4), rel["AUPRC_macro"]], "recall@3": [round(r3, 4), rel["recall@3"]], "recall@5": [round(r5, 4), rel["recall@5"]]}
    passed = all(abs(x[0] - x[1]) <= TOL_CHECK for v in chk.values() for x in v.values()) and mismatch_solv == 0
    out = {"n_mixtures": len(ids), "n_articles": len(set(art.values())), "n_positive_pairs": len(ranks) // 2,
           "consistency_check": {"recomputed_vs_released": chk, "positive_set_mismatches": mismatch_pos, "solvent_mismatches": mismatch_solv,
                                 "passed": passed}, "definitions": {}}
    if not passed:
        out["stopped"] = "released co-isolated results not reproduced within 0.005; stratification not performed (plan B3)"
        return out

    for dname, col in DEFINITIONS.items():
        st_c = {c["inchikey_first_block"]: novelty[("co_isolated", c["inchikey_first_block"])][col] for i in ids for c in comp[i]}
        pair_stratum = {}
        for i in ids:
            for l in pos[i]:
                s = {st_c[c["inchikey_first_block"]] for c in comp[i] if c["superclass"] == l} - {"acyclic"}
                pair_stratum[(i, l)] = "acyclic" if not s else ("novel" if s == {"novel"} else ("seen" if s == {"seen"} else "mixed"))
        strata = ["novel", "seen", "mixed", "acyclic"]
        # superclasses for the AUPRC by stratum
        npos = {(k, X): sum(1 for i in ids if k in pos[i] and pair_stratum[(i, k)] == X) for k in kb for X in strata}
        nneg = {k: sum(1 for i in ids if k not in pos[i]) for k in kb}
        k_ap = [k for k in kb if npos[(k, "novel")] >= MIN_POS_AUPRC and npos[(k, "seen")] >= MIN_POS_AUPRC and nneg[k] >= MIN_NEG_AUPRC]

        def metrics(sample):
            v = {}
            for X in strata:
                for meth in ("model", "library"):
                    hs = np.array([ranks[(i, l, meth)] for i in sample for l in pos[i] if pair_stratum[(i, l)] == X])
                    v[f"recall@3_{meth}_{X}"] = float(np.mean(hs <= 3)) if len(hs) else np.nan
                    v[f"recall@5_{meth}_{X}"] = float(np.mean(hs <= 5)) if len(hs) else np.nan
                    v[f"n_pairs_{X}"] = int(len(hs))
                for r in ("recall@3", "recall@5"):
                    v[f"{r}_diff_model_minus_library_{X}"] = v[f"{r}_model_{X}"] - v[f"{r}_library_{X}"]
            for r in ("recall@3", "recall@5"):
                for meth in ("model", "library"):
                    v[f"{r}_diff_novel_minus_seen_{meth}"] = v[f"{r}_{meth}_novel"] - v[f"{r}_{meth}_seen"]
            if len(k_ap) >= 3:
                for X in ("novel", "seen"):
                    for meth, V in (("model", P), ("library", B)):
                        aps, prev = [], []
                        for k in k_ap:
                            sel = [i for i in sample if k not in pos[i] or pair_stratum[(i, k)] == X]
                            y = np.array([k in pos[i] for i in sel])
                            if 0 < y.sum() < len(y):
                                aps.append(average_precision_score(y, [V[i][k] for i in sel])); prev.append(y.mean())
                        v[f"AUPRC_macro_{meth}_{X}"] = float(np.mean(aps)) if aps else np.nan
                        v[f"prevalence_mean_{X}"] = float(np.mean(prev)) if prev else np.nan
                    v[f"AUPRC_diff_model_minus_library_{X}"] = v[f"AUPRC_macro_model_{X}"] - v[f"AUPRC_macro_library_{X}"]
                for meth in ("model", "library"):
                    v[f"AUPRC_diff_novel_minus_seen_{meth}"] = v[f"AUPRC_macro_{meth}_novel"] - v[f"AUPRC_macro_{meth}_seen"]
            return v

        est = metrics(ids)
        rng = np.random.default_rng(SEED_CO); boot = defaultdict(list)
        for _ in range(N_BOOT):
            sample = list(rng.choice(ids, len(ids), replace=True))
            for k, x in metrics(sample).items():
                if not k.startswith("n_"):
                    boot[k].append(x)
        res = {k: ({"estimate": r4(x), "ci95": ci(boot[k])} if not k.startswith("n_") else x) for k, x in est.items()}
        out["definitions"][dname] = {
            "n_compounds_by_stratum": {X: sum(1 for v in st_c.values() if v == X) for X in ("novel", "seen", "acyclic", "unparsable")},
            "n_mixtures_with_pair_in_stratum": {X: len({i for (i, l), s in pair_stratum.items() if s == X}) for X in strata},
            "superclasses_AUPRC_by_stratum": k_ap,
            "AUPRC_by_stratum_meaningful": len(k_ap) >= 3,
            "n_positive_mixtures_AUPRC": {k: {X: npos[(k, X)] for X in ("novel", "seen")} | {"negatives": nneg[k]} for k in k_ap},
            "pairs_by_superclass": {k: {X: npos[(k, X)] for X in strata} for k in kb if any(npos[(k, X)] for X in strata)},
            "metrics": res}
    return out


def main():
    ap = argparse.ArgumentParser()
    for k in ("--novelty", "--spike-runs", "--spike-compounds", "--co-mixtures", "--co-predictions", "--out"):
        ap.add_argument(k, required=True)
    a = ap.parse_args()
    need(a.novelty, "novelty"); need(a.spike_runs, "spike_runs"); need(a.spike_compounds, "spike_compounds")
    need(a.co_mixtures, "co_mixtures"); need(a.co_predictions, "co_predictions")
    novelty = {(r["evaluation"], r["inchikey_first_block"]): r for r in csv.DictReader(open(a.novelty, encoding="utf-8"))}
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    co = co_isolated(a, novelty)
    (out / "novelty_co_isolated.json").write_text(json.dumps(co, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in co.items() if k != "definitions"}, indent=1), flush=True)
    sp, sp_paired = spike_in(a, novelty)
    (out / "novelty_spike_in.json").write_text(json.dumps(sp, indent=1), encoding="utf-8")
    (out / "novelty_spike_in_table_s7.json").write_text(json.dumps(sp_paired, indent=1), encoding="utf-8")
    print("written", out / "novelty_spike_in.json", out / "novelty_co_isolated.json", out / "novelty_spike_in_table_s7.json")


if __name__ == "__main__":
    main()
