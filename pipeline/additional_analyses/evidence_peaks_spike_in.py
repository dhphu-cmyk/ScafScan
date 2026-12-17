"""Evidence peaks of the locked ScafScan model on spike-in runs (crude-extract peak list + one added compound).

Each run is rebuilt as in pipeline/evaluate_spike_in.py (impurity filter on the extract, add() at level s, solvent DMSO-d6) and
the evidence peaks of the added superclass are computed by occlusion as in pipeline/evaluate_evidence_peaks.py. A peak belongs to
the added compound when the added intensity is at least 30% of its total absolute intensity.

Subcommands (run in this order):
  select-example   choose the example run from the released run file (rule of the analysis plan, section A2)
  run-example      evidence peaks and plotting data of the example run
  run-set          evidence peaks of the generalization set (section A3); resumable; --workers N --threads T
  score            verification against the released P values, aggregate metrics with compound-level bootstrap CIs

The rebuilt runs need the peak lists of the added compounds and the library of the article (working directory of the
pipeline), which include data that are not distributed (NP-MRD peak lists, in-house literature peak lists), so the
evidence peaks cannot be recomputed from public data. The public outputs (aggregates, per-run metrics without peak
coordinates, plotting data of the example) are released in ScafScan_additional_analyses.zip of the Zenodo record.

Common arguments:
  --repo REPO              ScafScan repository (pipeline/ and models/); default: this repository
  --workdir WORKDIR        working directory of the pipeline (component store, reference set, spike-in compound peak lists)
  --extracts DIR           crude-extract peak lists (E1 ... E20, hsqc_peaks.csv; Zenodo)
  --runs FILE              released spike-in runs (predictions/spike_in/spike_in_runs.csv.gz; Zenodo)
  --compounds FILE         released spike-in compound list (test_identifiers/spike_in_compounds.csv; Zenodo)
  --novelty FILE           scaffold_novelty_compounds.csv written by scaffold_novelty.py
  --out DIR                public outputs (aggregates, example plotting data)
  --out-internal DIR       internal outputs (per-run peak-level results; contain peak lists that are not redistributed)
"""
import argparse
import csv
import gzip
import json
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from ab_inputs import REPOSITORY, need

LEVEL = 0.3
P_CALL = 0.5
MIN_PEAKS_EXAMPLE = 5
N_MAX = 600
SEED_SUBSAMPLE = 20261211
SEED_BOOTSTRAP = 20261212
N_BOOT = 2000
OWNER_SHARE = 0.3
TOL_P = 0.005
MAX_FRACTION_MISMATCH = 0.05


def setup(repo, workdir, extracts):
    os.environ["SCAFSCAN_WORKDIR"] = str(workdir)
    os.environ["SCAFSCAN_EXTRACTS"] = str(extracts)
    p = str(Path(repo) / "pipeline")
    if p not in sys.path:
        sys.path.insert(0, p)


def extract_number(name):
    return int(name.lstrip("E"))


def load_runs(path):
    with gzip.open(path, "rt", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        r["level_s"] = float(r["level_s"])
        for k in ("P_before", "P_after"):
            r[k] = float(r[k])
        for k in ("rank_P_before", "rank_P_after", "rank_library_baseline_before", "rank_library_baseline_after"):
            r[k] = int(r[k])
    return rows


def load_compounds(workdir):
    d = json.load(open(Path(workdir) / "results_evaluations/spike_in_compound.json", encoding="utf-8"))
    return {c["inchikey_first_block"]: c for c in d["compounds"]}


def add_with_owner(rows, peaks, s, tol_h, tol_c):
    """Same merging as evaluate_spike_in.add(); also returns the added intensity of every output row."""
    M = max(abs(r[2]) for r in rows); out = [list(r) for r in rows]; added = [0.0] * len(rows)
    H = np.array([r[0] for r in rows]); C = np.array([r[1] for r in rows]); S = np.sign([r[2] for r in rows])
    for c, h, w, sign in peaks:
        I = s * M * w * sign
        k = np.where((np.abs(H - h) <= tol_h) & (np.abs(C - c) <= tol_c) & (S == np.sign(sign)))[0]
        if len(k):
            j = int(k[np.argmin(np.abs(H[k] - h) + np.abs(C[k] - c) / 15)]); out[j][2] += I; added[j] += I
        else:
            out.append([h, c, I]); added.append(I)
    return [tuple(r) for r in out], np.array(added, dtype=float)


# ------------------------------------------------------------------------------------------------------------------------------
# worker state
_W = {}


def init_worker(repo, workdir, extracts, threads):
    setup(repo, workdir, extracts)
    import torch
    torch.set_num_threads(threads)
    from locked_model import data, read_peaks, filter_hsqc
    import locked_model
    assert locked_model.check(), "weights differ from the MD5 sums of models/scafscan_locked.json"
    sc, T, nets, library = data()
    bg = {}
    for p in sorted(Path(extracts).glob("E*/hsqc_peaks.csv")):
        rows = read_peaks(p); keep, _, _ = filter_hsqc(rows, "DMSO-d6", "high"); bg[p.parent.name] = [rows[i] for i in keep]
    _W.update(sc=sc, T=T, nets=nets, library=library, bg=bg, comp=load_compounds(workdir))


def evaluate_run(task):
    """task = (extract, inchikey_first_block, level) -> per-run result with the evidence peaks of the added superclass."""
    name, ik, s = task
    from evaluate_spike_in import add, TOL_H, TOL_C
    from evaluate_evidence_peaks import occlude, evidence
    from analyse_stage1 import sigmoid
    from locked_model import net
    sc, T, nets, library = _W["sc"], _W["T"], _W["nets"], _W["library"]
    rows_bg = _W["bg"][name]; comp = _W["comp"][ik]
    rows_after, added = add_with_owner(rows_bg, comp["peaks"], s, TOL_H, TOL_C)
    if rows_after != add(rows_bg, comp["peaks"], s):
        raise RuntimeError(f"merging differs from evaluate_spike_in.add for {name} {ik} {s}")
    total = np.abs(np.array([r[2] for r in rows_after]))
    belongs_all = np.abs(added) >= OWNER_SHARE * total
    d = net(rows_after)
    t0 = time.time()
    idx, z, D = occlude(nets, library, d, "DMSO-d6")
    P = sigmoid(z / T)[:len(sc)]
    j = sc.index(comp["sc"])
    b = belongs_all[idx]
    delta = np.asarray(D[:, j], dtype=np.float32)
    ev = evidence(delta)
    strong = np.argsort(-d[idx, 2])[:5]
    n_bg = len(rows_bg)
    return {"extract": name, "inchikey_first_block": ik, "level": s, "superclass": comp["sc"], "P_after_recomputed": round(float(P[j]), 5),
            "n_peaks": int(len(idx)), "n_peaks_added_compound": int(b.sum()), "n_added_rows_merged": int(np.sum(added[:n_bg] != 0)),
            "n_evidence": int(len(ev)), "n_evidence_added_compound": int(b[ev].sum()),
            "precision_evidence": float(b[ev].mean()) if len(ev) else 0.0, "precision_random": float(b.mean()),
            "precision_strongest5": float(b[strong].mean()),
            "evidence_peaks": [{"order": t + 1, "dC": round(float(d[idx[k], 0]), 3), "dH": round(float(d[idx[k], 1]), 4),
                                "log10_rel_intensity": round(float(d[idx[k], 2]), 3), "sign": int(d[idx[k], 3]),
                                "delta_logit": round(float(delta[k]), 4), "added_compound": bool(b[k])} for t, k in enumerate(ev)],
            "seconds": round(time.time() - t0, 1)}


# ------------------------------------------------------------------------------------------------------------------------------
def select_example(a):
    runs = load_runs(a.runs); comp = load_compounds(a.workdir)
    pub = {r["inchikey_first_block"]: r for r in csv.DictReader(open(a.compounds, encoding="utf-8"))}
    elig = [r for r in runs if r["level_s"] == LEVEL and pub[r["inchikey_first_block"]]["source"] == "HSQC-Atlas"
            and len(comp[r["inchikey_first_block"]]["peaks"]) >= MIN_PEAKS_EXAMPLE and r["rank_P_before"] > 5 and r["P_after"] >= P_CALL]
    elig.sort(key=lambda r: (r["P_after"], extract_number(r["background_extract"]), r["inchikey_first_block"]))
    pick = elig[(len(elig) - 1) // 2]
    out = {"rule": "analysis plan A2: s = 0.3, HSQC-Atlas compound with >= 5 peaks, rank_P_before > 5, P_after >= 0.5; median P_after "
                   "(lower middle for an even count), ties by extract number and first InChIKey block",
           "n_eligible_runs": len(elig), "selected_index_ascending_P_after": (len(elig) - 1) // 2,
           "selected": {k: pick[k] for k in pick}, "compound_id": pub[pick["inchikey_first_block"]]["id"],
           "superclass": pub[pick["inchikey_first_block"]]["superclass"],
           "n_eligible_by_superclass": {}}
    for r in elig:
        k = pub[r["inchikey_first_block"]]["superclass"]; out["n_eligible_by_superclass"][k] = out["n_eligible_by_superclass"].get(k, 0) + 1
    Path(a.out).mkdir(parents=True, exist_ok=True)
    (Path(a.out) / "evidence_example_selection.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out, indent=1))


def run_example(a):
    sel = json.load(open(Path(a.out) / "evidence_example_selection.json", encoding="utf-8"))["selected"]
    init_worker(a.repo, a.workdir, a.extracts, a.threads)
    from evaluate_spike_in import TOL_H, TOL_C
    from evaluate_evidence_peaks import occlude, zbar_ds
    from analyse_stage1 import sigmoid
    from locked_model import net
    name, ik, s = sel["background_extract"], sel["inchikey_first_block"], sel["level_s"]
    res = evaluate_run((name, ik, s))
    sc, T, nets, library = _W["sc"], _W["T"], _W["nets"], _W["library"]
    rows_bg = _W["bg"][name]; comp = _W["comp"][ik]
    rows_after, added = add_with_owner(rows_bg, comp["peaks"], s, TOL_H, TOL_C)
    total = np.abs(np.array([r[2] for r in rows_after])); belongs = np.abs(added) >= OWNER_SHARE * total
    d = net(rows_after); idx, z, D = occlude(nets, library, d, "DMSO-d6")
    j = sc.index(comp["sc"]); delta = np.asarray(D[:, j], dtype=np.float32)
    z0 = zbar_ds(nets, library, [net(rows_bg)], "DMSO-d6")[0]
    P0 = sigmoid(z0 / T)[:len(sc)]; P1 = sigmoid(z / T)[:len(sc)]
    fatty = {"Fatty Acids and Conjugates", "Fatty acyls", "Fatty amides", "Fatty esters"}
    kb = [i for i, x in enumerate(sc) if x not in fatty]
    top = lambda P: [{"superclass": sc[i], "P": round(float(P[i]), 4)} for i in sorted(kb, key=lambda i: -P[i])[:5]]
    from evaluate_evidence_peaks import evidence
    ev_pos = {}
    for t, k in enumerate(evidence(delta)):
        ev_pos[int(idx[k])] = t + 1
    dpos = {int(idx[k]): float(delta[k]) for k in range(len(idx))}
    peaks = []
    n_bg = len(rows_bg)
    for r_i, (h, c, I) in enumerate(rows_after):
        origin = "extract" if r_i < n_bg and added[r_i] == 0 else ("added_compound" if r_i >= n_bg else "merged_extract_and_added")
        peaks.append({"row": r_i, "dC": round(c, 3), "dH": round(h, 4), "intensity": round(float(I), 6), "sign": int(np.sign(I)),
                      "log10_rel_intensity": round(float(d[r_i, 2]), 3), "origin": origin,
                      "added_share": round(float(abs(added[r_i]) / abs(I)), 4) if I != 0 else 0.0,
                      "belongs_to_added_compound": bool(belongs[r_i]), "evidence_rank": ev_pos.get(r_i, 0),
                      "delta_logit_added_superclass": round(dpos.get(r_i, float("nan")), 4)})
    smiles = None
    if a.novelty and Path(a.novelty).exists():
        for r in csv.DictReader(open(a.novelty, encoding="utf-8")):
            if r["evaluation"] == "spike_in" and r["inchikey_first_block"] == ik:
                smiles = {"smiles": r["smiles"], "scaffold": r["scaffold"], "stratum_primary": r["stratum_primary"]}
    out = {"extract": name, "level_s": s, "compound": {"id": comp["id"], "inchikey_first_block": ik, "superclass": comp["sc"],
                                                        "source_solvent": comp["solv"], "n_peaks_in_list": len(comp["peaks"])} | (smiles or {}),
           "released": {k: sel[k] for k in ("P_before", "P_after", "rank_P_before", "rank_P_after", "rank_library_baseline_before",
                                             "rank_library_baseline_after")},
           "recomputed": {"P_before": round(float(P0[j]), 4), "P_after": round(float(P1[j]), 4), "top5_before": top(P0), "top5_after": top(P1)},
           "n_extract_peaks_after_filter": n_bg, "n_rows_after_addition": len(rows_after),
           "n_added_peaks_appended": int(len(rows_after) - n_bg), "n_added_peaks_merged_into_extract_peaks": int(np.sum(added[:n_bg] != 0)),
           "n_peaks_belonging_to_added_compound": int(belongs.sum()),
           "evidence": {k: res[k] for k in ("n_evidence", "n_evidence_added_compound", "precision_evidence", "precision_random",
                                            "precision_strongest5", "evidence_peaks")},
           "ownership_rule": f"added intensity >= {OWNER_SHARE} of the total absolute intensity of the peak",
           "peaks": peaks}
    Path(a.out).mkdir(parents=True, exist_ok=True)
    (Path(a.out) / "evidence_example.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    with open(Path(a.out) / "evidence_example_peaks.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(peaks[0])); w.writeheader(); w.writerows(peaks)
    print(json.dumps({k: v for k, v in out.items() if k != "peaks"}, indent=1))


def generalization_set(a):
    runs = load_runs(a.runs)
    s = [r for r in runs if r["level_s"] == LEVEL and r["P_after"] >= P_CALL]
    s.sort(key=lambda r: (extract_number(r["background_extract"]), r["inchikey_first_block"]))
    n_all = len(s)
    if n_all > N_MAX:
        pick = sorted(np.random.default_rng(SEED_SUBSAMPLE).choice(n_all, N_MAX, replace=False))
        s = [s[i] for i in pick]
    return s, n_all


def run_set(a):
    s, n_all = generalization_set(a)
    out_dir = Path(a.out_internal); out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "evidence_spike_in_runs.jsonl"
    done = set()
    if path.exists():
        for line in open(path, encoding="utf-8"):
            d = json.loads(line); done.add((d["extract"], d["inchikey_first_block"], d["level"]))
    tasks = [(r["background_extract"], r["inchikey_first_block"], r["level_s"]) for r in s]
    todo = [t for t in tasks if t not in done]
    print(f"set {n_all} runs, evaluated {len(tasks)}, done {len(done)}, to do {len(todo)}", flush=True)
    t0 = time.time()
    with Pool(a.workers, initializer=init_worker, initargs=(a.repo, a.workdir, a.extracts, a.threads)) as pool, \
            open(path, "a", encoding="utf-8") as fo:
        for i, res in enumerate(pool.imap_unordered(evaluate_run, todo), 1):
            fo.write(json.dumps(res) + "\n"); fo.flush()
            if i % 10 == 0 or i == len(todo):
                print(f"{i}/{len(todo)} {time.time() - t0:.0f}s", flush=True)


def summarize(R, rng_seed):
    A = np.array([[r["precision_evidence"], r["precision_random"], r["precision_strongest5"], r["n_evidence_added_compound"] >= 3]
                  for r in R], dtype=float)
    comp = np.array([r["inchikey_first_block"] for r in R]); u = np.unique(comp)
    groups = {c: np.where(comp == c)[0] for c in u}
    rng = np.random.default_rng(rng_seed); bt = []
    for _ in range(N_BOOT):
        idx = np.concatenate([groups[c] for c in rng.choice(u, len(u), replace=True)])
        m = A[idx].mean(0); bt.append([m[0], m[1], m[2], m[3], m[0] - m[1], m[0] - m[2]])
    bt = np.array(bt); lo, hi = np.percentile(bt, [2.5, 97.5], 0)
    m = A.mean(0); est = [m[0], m[1], m[2], m[3], m[0] - m[1], m[0] - m[2]]
    names = ["precision_evidence", "precision_random", "precision_strongest5", "fraction_runs_ge3_of_5", "diff_evidence_minus_random",
             "diff_evidence_minus_strongest5"]
    out = {"n_runs": len(R), "n_compounds": int(len(u)), "n_extracts": len({r["extract"] for r in R})}
    for k, e, l, h in zip(names, est, lo, hi):
        out[k] = {"estimate": round(float(e), 4), "ci95": [round(float(l), 4), round(float(h), 4)]}
    out["criteria"] = {"precision_at_least_twice_random": bool(m[0] >= 2 * m[1]),
                       "ci_of_both_differences_above_zero": bool(lo[4] > 0 and lo[5] > 0)}
    out["distribution_n_evidence_added_compound"] = {str(k): int(sum(r["n_evidence_added_compound"] == k for r in R)) for k in range(6)}
    out["mean_n_evidence"] = round(float(np.mean([r["n_evidence"] for r in R])), 3)
    out["mean_n_peaks"] = round(float(np.mean([r["n_peaks"] for r in R])), 1)
    out["mean_n_peaks_added_compound"] = round(float(np.mean([r["n_peaks_added_compound"] for r in R])), 2)
    return out


def score(a):
    s, n_all = generalization_set(a)
    key = {(r["background_extract"], r["inchikey_first_block"], r["level_s"]): r for r in s}
    R = [json.loads(l) for l in open(Path(a.out_internal) / "evidence_spike_in_runs.jsonl", encoding="utf-8")]
    R = [r for r in R if (r["extract"], r["inchikey_first_block"], r["level"]) in key]
    if len(R) != len(key):
        raise SystemExit(f"{len(key) - len(R)} runs of the set are missing; run run-set first")
    pub = {r["inchikey_first_block"]: r for r in csv.DictReader(open(a.compounds, encoding="utf-8"))}
    nov = {r["inchikey_first_block"]: r for r in csv.DictReader(open(a.novelty, encoding="utf-8")) if r["evaluation"] == "spike_in"}
    for r in R:
        k = key[(r["extract"], r["inchikey_first_block"], r["level"])]
        r["P_after_released"] = k["P_after"]; r["rank_P_before"] = k["rank_P_before"]; r["P_before_released"] = k["P_before"]
        r["source"] = pub[r["inchikey_first_block"]]["source"].split(" ")[0]
        r["stratum_primary"] = nov[r["inchikey_first_block"]]["stratum_primary"]
    dP = np.array([abs(r["P_after_recomputed"] - r["P_after_released"]) for r in R])
    verification = {"n_runs": len(R), "max_abs_dP": round(float(dP.max()), 5), "mean_abs_dP": round(float(dP.mean()), 6),
                    "n_abs_dP_above_tolerance": int((dP > TOL_P).sum()), "tolerance": TOL_P,
                    "passed": bool((dP > TOL_P).mean() <= MAX_FRACTION_MISMATCH)}
    out = {"plan": "ANALYSIS_PLAN_A_B.txt, section A3", "level_s": LEVEL, "call_threshold_P": P_CALL,
           "n_runs_in_set": n_all, "subsampled": n_all > N_MAX, "n_runs_evaluated": len(R), "verification": verification}
    if not verification["passed"]:
        out["stopped"] = "recomputed P differs from the released P in more than 5% of runs; scoring stopped (plan A1)"
        (Path(a.out) / "evidence_spike_in_summary.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
        raise SystemExit(json.dumps(out, indent=1))
    out["all_runs"] = summarize(R, SEED_BOOTSTRAP)
    subgroups = {"not_in_top5_before_addition": lambda r: r["rank_P_before"] > 5, "in_top5_before_addition": lambda r: r["rank_P_before"] <= 5,
                 "source_HSQC-Atlas": lambda r: r["source"] == "HSQC-Atlas", "source_NP-MRD": lambda r: r["source"] == "NP-MRD",
                 "scaffold_novel": lambda r: r["stratum_primary"] == "novel", "scaffold_seen": lambda r: r["stratum_primary"] == "seen"}
    out["subgroups"] = {}
    for name, f in subgroups.items():
        sub = [r for r in R if f(r)]
        out["subgroups"][name] = summarize(sub, SEED_BOOTSTRAP) if len(sub) >= 2 else {"n_runs": len(sub)}
    by_sc = {}
    for r in R:
        by_sc.setdefault(r["superclass"], []).append(r)
    out["by_superclass_descriptive"] = {k: {"n_runs": len(v), "precision_evidence": round(float(np.mean([x["precision_evidence"] for x in v])), 3),
                                            "precision_random": round(float(np.mean([x["precision_random"] for x in v])), 3)}
                                        for k, v in sorted(by_sc.items())}
    (Path(a.out) / "evidence_spike_in_summary.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    cols = ["extract", "inchikey_first_block", "superclass", "source", "stratum_primary", "rank_P_before", "P_before_released", "P_after_released",
            "P_after_recomputed", "n_peaks", "n_peaks_added_compound", "n_added_rows_merged", "n_evidence", "n_evidence_added_compound",
            "precision_evidence", "precision_random", "precision_strongest5"]
    with open(Path(a.out) / "evidence_spike_in_run_metrics.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f); w.writerow(cols)
        for r in sorted(R, key=lambda r: (extract_number(r["extract"]), r["inchikey_first_block"])):
            w.writerow([round(r[c], 4) if isinstance(r[c], float) else r[c] for c in cols])
    print(json.dumps({k: v for k, v in out.items() if k != "by_superclass_descriptive"}, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=["select-example", "run-example", "run-set", "score"])
    ap.add_argument("--repo", default=str(REPOSITORY)); ap.add_argument("--workdir", required=True); ap.add_argument("--extracts", required=True)
    ap.add_argument("--runs", required=True); ap.add_argument("--compounds", required=True); ap.add_argument("--novelty")
    ap.add_argument("--out", required=True); ap.add_argument("--out-internal", required=True)
    ap.add_argument("--workers", type=int, default=5); ap.add_argument("--threads", type=int, default=3)
    a = ap.parse_args()
    need(Path(a.repo) / "pipeline/locked_model.py", "repository")
    need(a.runs, "spike_runs"); need(a.compounds, "spike_compounds")
    need(Path(a.workdir) / "results_evaluations/spike_in_compound.json", "workdir",
         "peak lists of the 216 spike-in compounds, not distributed")
    if a.command != "select-example":
        need(a.extracts, "extracts")
    if a.command == "score":
        need(Path(a.out_internal) / "evidence_spike_in_runs.jsonl", "workdir", "output of run-set")
    setup(a.repo, a.workdir, a.extracts)
    {"select-example": select_example, "run-example": run_example, "run-set": run_set, "score": score}[a.command](a)


if __name__ == "__main__":
    main()
