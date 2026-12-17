"""ScafScan inference on one or more HSQC peak lists.

python -m scafscan --peaks A.csv B.csv --solvent DMSO-d6 --out results
  --peaks     CSV peak lists with columns c (δC), h (δH) and i (signed intensity; CH2 negative in edited HSQC). The sample name is
              the file stem, or the parent folder name when the file is called hsqc_peaks*.csv. Wildcards (quoted, for shells that
              do not expand them, such as cmd.exe and PowerShell) and folders (the hsqc_peaks*.csv files below the folder, or every *.csv
              file if there is none) are accepted.
  --solvent   DMSO-d6 | CD3OD | CDCl3 (encoded solvents) or any other solvent known to the impurity filter (Acetone-d6): the three
              encodings are run and the median P and intensity share are reported.
  --mode      crude (default; extracts and fractions) | pure (isolated compounds; PEG peaks also removed)
  --no-filter       skip the impurity filter (impurity peaks are still marked)
  --no-evidence     skip the occlusion analysis (faster)
  --models DIR      folder with the locked weights and scafscan_locked.json (default models/)
  --library FILE    component library (default library/scafscan_component_library_predicted.jsonl.gz)
  --threads N       CPU threads used by PyTorch (default 8)
  --out DIR         output folder, created if missing
Outputs in --out: <sample>.md (report) and scafscan_batch.json (P and intensity share of all 36 superclasses, removed and marked
peaks, evidence peaks, fatty-chain flag; the options of the run in meta.run_options). The options are also printed at the start.
The same steps and display rules were used for the crude extracts of the article.
"""
import argparse
import glob
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

from . import __version__
from .encoding import SOLVENTS, peak_array, read_peak_csv
from .ensemble import Ensemble
from .evidence import evidence_peaks, occlusion
from .fatty_chain import FATTY_SUPERCLASSES, LEVELS, level_from_counts, region_counts
from .impurity_filter import SOLVENT_KEY, filter_hsqc

LIMITATION = ("Suggested scaffold classes to check on the spectrum; not an identification or a quantification. On real crude "
              "extracts the ranking was compared only with automatic scaffold labels of 20 extracts; read the output as a ranking "
              "within and across samples.")
EVIDENCE_NOTE = ("Evidence peaks are the peaks whose removal lowers the score of the superclass most; some may belong to compounds "
                 "of another superclass (on mixtures of known composition, 43.0% belonged to the called superclass).")
FATTY_NOTE = ("The absolute P of the fatty superclasses is systematically low; compare it across samples. Levels A/B/C follow a revised rule, "
              "which was revised after inspection of results and has not been tested on independent data.")
WEAK_CLASSES = ["Phenolic acids (C6-C1)", "Phenylpropanoids (C6-C3)"]
# Diagnostic regions of primary metabolites (DMSO-d6): name, δH, δC
PRIMARY_REGIONS = [("quaternary ammonium N+(CH3)3", 3.14, 52.2), ("quaternary ammonium N+(CH3)3", 3.10, 53.3),
                   ("sucrose Glc H-1", 5.18, 91.8), ("sucrose Fru H-3", 3.88, 77.2),
                   ("shikimate =CH", 6.58, 138.9), ("shikimate =CH", 6.53, 141.9), ("shikimate CH-O", 4.21, 65.5),
                   ("shikimate CH-O", 4.35, 65.4), ("shikimate CH-O", 3.86, 71.7), ("shikimate CH-O", 3.52, 71.8),
                   ("conduritol =CH", 5.50, 129.7), ("conduritol CH-O", 3.55, 72.7), ("conduritol CH-O", 3.91, 68.9),
                   ("O-methylinositol OCH3", 3.32, 56.6), ("O-methylinositol CH-OMe", 2.82, 81.7),
                   ("O-methylinositol OCH3", 3.41, 58.0), ("O-methylinositol CH-OMe", 2.84, 81.9)]
TOL_PRIMARY_H, TOL_PRIMARY_C = 0.05, 1.0


def sample_name(p):
    p = Path(p)
    return p.parent.name if p.name.lower().startswith("hsqc_peaks") else p.stem


def primary_region(h, c):
    return next((t for t, th, tc in PRIMARY_REGIONS if abs(h - th) <= TOL_PRIMARY_H and abs(c - tc) <= TOL_PRIMARY_C), None)


def tier(share, a, b):
    return "major" if share >= a else "minor" if share >= b else "trace"


def rank_in_batch(v, i):
    return int((v > v[i]).sum() + 1)


def run(files, solvent, mode="crude", no_filter=False, no_evidence=False, models=None, library=None, quiet=False):
    if solvent not in SOLVENTS and solvent not in SOLVENT_KEY:
        raise ValueError(f"unknown solvent {solvent}")
    ens = Ensemble(models, library)
    sc = ens.superclasses; ta, tb = ens.tiers["major"], ens.tiers["minor"]
    encs = [solvent] if solvent in SOLVENTS else list(SOLVENTS)
    sv_occl = encs[0] if solvent in SOLVENTS else "DMSO-d6"
    jf = [sc.index(l) for l in FATTY_SUPERCLASSES]; kb = [j for j in range(len(sc)) if j not in jf]
    samples = []
    for p in files:
        rows = read_peak_csv(p)
        kept, removed, marked = filter_hsqc(rows, solvent, mode)
        if no_filter:
            kept, removed = list(range(len(rows))), {}
        samples.append({"name": sample_name(p), "file": Path(p).name, "rows": rows, "kept": kept, "removed": removed,
                        "marked": marked, "peaks": peak_array([rows[i] for i in kept])})
    t0 = time.time()
    for s in samples:
        P, share, L = ens.predict([s["peaks"]] * len(encs), encs)
        s["P"] = np.median(P, 0)[:len(sc)]; s["share"] = np.median(share, 0)[:len(sc)]; s["L"] = np.median(L, 0)
    PP = np.array([s["P"] for s in samples]); batch = len(samples) >= 2
    for i, s in enumerate(samples):
        P, share = s["P"], s["share"]
        top = sorted(kb, key=lambda j: -P[j])[:5]
        ev = {}
        if not no_evidence:
            idx, z, D = occlusion(ens, s["peaks"], sv_occl)
            for j in top:
                lst = []
                for k in evidence_peaks(D[:, j]):
                    orig = s["kept"][int(idx[k])]; h, c, _ = s["rows"][orig]
                    lst.append({"dH": round(h, 3), "dC": round(c, 2), "delta_logit": round(float(D[k, j]), 3),
                                "possible_impurity": s["marked"].get(orig), "primary_metabolite_region": primary_region(h, c)})
                ev[sc[j]] = lst
        top5 = []
        for r_, j in enumerate(top, 1):
            lst = ev.get(sc[j], []); notes = []
            if sum(x["possible_impurity"] is not None for x in lst) >= 2:
                notes.append("weak suggestion (impurity peaks)")
            if lst and sum(x["primary_metabolite_region"] is not None for x in lst) > len(lst) / 2:
                notes.append("weak suggestion (primary-metabolite peaks)")
            if mode == "crude" and sc[j] in ("Triterpenoids", "Steroids") and share[j] < ta:
                notes.append("common in crude extracts; may be trace only")
            if sc[j] in WEAK_CLASSES:
                notes.append("poorly recognised by the model; check diagnostic regions")
            top5.append({"rank": r_, "superclass": sc[j], "P": round(float(P[j]), 3), "intensity_share": round(float(share[j]), 3),
                         "tier": tier(share[j], ta, tb), "rank_across_samples": rank_in_batch(PP[:, j], i) if batch else None,
                         "notes": notes, "evidence_peaks": lst})
        weak = [{"superclass": l, "P": round(float(P[sc.index(l)]), 3),
                 "rank_in_sample_32": int(sum(P[j] > P[sc.index(l)] for j in kb) + 1),
                 "rank_across_samples": rank_in_batch(PP[:, sc.index(l)], i) if batch else None} for l in WEAK_CLASSES]
        counts = region_counts(s["peaks"]); lvl = level_from_counts(counts)
        pf = PP[:, jf].max(1)
        s["result"] = {"sample": s["name"], "file": s["file"], "solvent": solvent, "encodings": encs, "mode": mode,
                       "impurity_filter": not no_filter, "n_peaks_in": len(s["rows"]), "n_peaks_removed": len(s["removed"]),
                       "n_peaks_used": len(s["kept"]),
                       "removed_peaks": [{"dH": s["rows"][k][0], "dC": s["rows"][k][1], "reason": v} for k, v in sorted(s["removed"].items())],
                       "marked_peaks": [{"dH": s["rows"][k][0], "dC": s["rows"][k][1], "impurity": v} for k, v in sorted(s["marked"].items())],
                       "top5": top5, "weakly_recognised_superclasses": weak,
                       "fatty_chain": {"level": lvl, "meaning": LEVELS[lvl], "region_counts": counts, "P_fatty": round(float(pf[i]), 3),
                                       "rank_P_fatty_across_samples": rank_in_batch(pf, i) if batch else None},
                       "P_36": {x: round(float(P[j]), 4) for j, x in enumerate(sc)},
                       "intensity_share_36": {x: round(float(share[j]), 4) for j, x in enumerate(sc)},
                       "library_baseline_36": {x: round(float(s["L"][j]), 4) for j, x in enumerate(sc)}}
        if not quiet:
            print(s["name"], f"{time.time() - t0:.0f}s", [(x["superclass"][:16], x["P"], x["tier"]) for x in top5], lvl, flush=True)
    meta = {"scafscan_version": __version__, "model": ens.lock["model"], "temperature": ens.T,
            "intensity_share_tiers": ens.tiers, "library": ens.library_path.name, "n_samples": len(samples)}
    return meta, [s["result"] for s in samples]


def report(k, n):
    f2 = lambda x: f"{x:.2f}"
    L = [f"# ScafScan: {k['sample']}", "", f"> {LIMITATION}", "",
         f"File: `{k['file']}`. Solvent {k['solvent']} (encoding: {', '.join(k['encodings'])}); mode {k['mode']}; batch of {n} samples.",
         f"Peaks: {k['n_peaks_in']} read, {k['n_peaks_removed']} removed by the impurity filter"
         f"{'' if k['impurity_filter'] else ' (filter off)'}, {k['n_peaks_used']} used.", "",
         "## Five highest-ranked superclasses (32 superclasses; fatty acids reported separately)", "",
         "| Rank | Superclass | P | Intensity share | Tier | Rank across samples | Notes |", "|---|---|---|---|---|---|---|"]
    for x in k["top5"]:
        rb = f"{x['rank_across_samples']}/{n}" if x["rank_across_samples"] else "—"
        L.append(f"| {x['rank']} | {x['superclass']} | {f2(x['P'])} | {x['intensity_share']:.3f} | {x['tier']} | {rb} | {'; '.join(x['notes'])} |")
    L += ["", "Tiers by intensity share: major ≥ 0.10; minor 0.03–0.10; trace < 0.03 (indicative only).",
          "Superclasses not listed are not suggested; this does not mean that they are absent.", ""]
    if any(x["evidence_peaks"] for x in k["top5"]):
        L += ["## Evidence peaks (δH/δC)", "", EVIDENCE_NOTE, ""]
        for x in k["top5"]:
            if not x["evidence_peaks"]:
                L.append(f"- **{x['superclass']}:** no peak raises the score."); continue
            items = []
            for y in x["evidence_peaks"]:
                tags = [t for t in (f"possible impurity: {y['possible_impurity']}" if y["possible_impurity"] else None,
                                    f"primary-metabolite region: {y['primary_metabolite_region']}" if y["primary_metabolite_region"] else None) if t]
                items.append(f"{y['dH']:.2f}/{y['dC']:.1f}" + (f" ({'; '.join(tags)})" if tags else ""))
            L.append(f"- **{x['superclass']}:** " + "; ".join(items))
        L.append("")
    L += ["## Superclasses poorly recognised by the model (always shown)", ""]
    for x in k["weakly_recognised_superclasses"]:
        rb = f", rank across samples {x['rank_across_samples']}/{n}" if x["rank_across_samples"] else ""
        L.append(f"- {x['superclass']}: P {f2(x['P'])}, rank in sample {x['rank_in_sample_32']}/32{rb}. P is systematically low even "
                 "when present; check the diagnostic regions.")
    b = k["fatty_chain"]
    rb = f", rank across samples {b['rank_P_fatty_across_samples']}/{n}" if b["rank_P_fatty_across_samples"] else ""
    L += ["", "## Fatty chains", "", f"**Level {b['level']}: {b['meaning']}.** P_fatty {f2(b['P_fatty'])}{rb}.",
          "Peaks in regions: " + ", ".join(f"{t} {v}" for t, v in b["region_counts"].items()) + ".", "", FATTY_NOTE, ""]
    L += ["## Peaks removed before inference (impurity filter)", ""]
    L += [f"- {x['dH']:.2f}/{x['dC']:.1f}: {x['reason']}" for x in k["removed_peaks"]] or ["- (none)"]
    L += ["", "## Peaks marked only (kept)", ""]
    L += [f"- {x['dH']:.2f}/{x['dC']:.1f}: {x['impurity']}" for x in k["marked_peaks"]] or ["- (none)"]
    L += ["", f"*ScafScan {__version__}*", ""]
    return "\n".join(L)


def expand_inputs(items):
    """Expand wildcards and folders in --peaks (cmd.exe and PowerShell pass wildcards unexpanded)."""
    files = []
    for x in items:
        p = Path(x)
        if p.is_dir():
            hit = sorted(p.rglob("hsqc_peaks*.csv")) or sorted(p.rglob("*.csv"))
        elif any(ch in x for ch in "*?["):
            hit = sorted(Path(f) for f in glob.glob(x, recursive=True))
        else:
            hit = [p]
        if not hit:
            sys.exit(f"--peaks {x}: no CSV file found")
        files += hit
    missing = [str(f) for f in files if not f.is_file()]
    if missing:
        sys.exit(f"--peaks: file not found: {', '.join(missing)}")
    names = [sample_name(f) for f in files]
    dup = sorted({n for n in names if names.count(n) > 1})
    if dup:
        sys.exit(f"--peaks: several files give the same sample name ({', '.join(dup)}); rename them or run them separately")
    return [str(f) for f in files]


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m scafscan", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--peaks", nargs="+", required=True, metavar="CSV_OR_FOLDER",
                    help="HSQC peak lists (CSV with columns c, h, i), folders or quoted wildcards; required")
    ap.add_argument("--solvent", required=True,
                    help="NMR solvent: DMSO-d6, CD3OD or CDCl3 (encoded), or Acetone-d6 (three encodings, median P); required")
    ap.add_argument("--mode", default="crude", choices=["crude", "pure"],
                    help="crude: extracts and fractions; pure: isolated compounds, PEG peaks also removed (default: crude)")
    ap.add_argument("--no-filter", action="store_true",
                    help="skip the impurity filter; impurity peaks are still marked (default: filter on)")
    ap.add_argument("--no-evidence", action="store_true",
                    help="skip the occlusion analysis that finds evidence peaks; faster (default: analysis on)")
    ap.add_argument("--out", required=True, metavar="DIR",
                    help="output folder for <sample>.md and scafscan_batch.json, created if missing; required")
    ap.add_argument("--models", metavar="DIR",
                    help="folder with the locked weights and scafscan_locked.json (default: models/)")
    ap.add_argument("--library", metavar="FILE",
                    help="component library (default: library/scafscan_component_library_predicted.jsonl.gz)")
    ap.add_argument("--threads", type=int, default=8, metavar="N", help="number of CPU threads used by PyTorch (default: 8)")
    a = ap.parse_args(argv)
    if a.solvent not in SOLVENTS and a.solvent not in SOLVENT_KEY:
        ap.error(f"unknown solvent {a.solvent}; accepted: {', '.join(SOLVENTS)} (encoded) and Acetone-d6 (three encodings, median P)")
    if a.threads < 1:
        ap.error("--threads must be at least 1")
    files = expand_inputs(a.peaks)
    torch.set_num_threads(a.threads)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    options = {"solvent": a.solvent, "mode": a.mode, "impurity_filter": not a.no_filter, "evidence_analysis": not a.no_evidence,
               "models": a.models or "models/ (default)", "library": a.library or "library/ (default)", "threads": a.threads,
               "n_files": len(files)}
    print("ScafScan " + __version__ + ": " + ", ".join(f"{k}={v}" for k, v in options.items()), flush=True)
    try:
        meta, res = run(files, a.solvent, a.mode, a.no_filter, a.no_evidence, a.models, a.library)
    except (FileNotFoundError, ValueError) as e:
        sys.exit(f"error: {e}")
    meta["run_options"] = options
    for k in res:
        (out / f"{k['sample']}.md").write_text(report(k, len(res)), encoding="utf-8")
    (out / "scafscan_batch.json").write_text(json.dumps({"meta": meta, "samples": res}, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"results in {out}")


if __name__ == "__main__":
    main()
