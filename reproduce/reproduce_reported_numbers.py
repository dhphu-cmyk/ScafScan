"""Recompute the numbers reported in the ScafScan article from the files of the Zenodo data record.

    python reproduce/reproduce_reported_numbers.py --data FOLDER [--quick] [--scafscan-output FILE] [--json OUT] [--strict]

FOLDER holds the archives of the Zenodo data record (https://doi.org/10.5281/zenodo.25064448) as downloaded:
ScafScan_predictions.zip, ScafScan_test_identifiers.zip and ScafScan_crude_extract_peak_lists.zip, or the folders
predictions/, test_identifiers/ and crude_extract_peak_lists/ unpacked from them. Optional: ScafScan_reproduction_additions.zip
(per-replicate values of the locked-test bootstrap and positive pathways of the locked-test mixtures) and
ScafScan_component_library_predicted_v1.0.0.zip (or library/ of the repository; superclass-to-pathway map), which add the
locked-test confidence intervals and pathway AUPRC. No network is run: the script reads the released per-mixture predictions,
labels and seeds and recomputes every metric with the definitions of the pipeline scripts named in each section (bootstrap
confidence intervals use the same seeds and the same order of random draws).

  --quick             skip the bootstrap confidence intervals (all point estimates are still computed; about 1 s instead of
                      about 20 s)
  --scafscan-output   scafscan_batch.json written by `python -m scafscan` on the 20 crude extracts with the released weights and
                      component library; it is compared with the released crude-extract predictions (made with the component
                      library of the article, which also held literature-derived and measured peak lists)
  --json OUT          also write all rows as JSON
  --strict            exit with status 1 when a recomputed value differs from the reported value

Each output row gives the quantity, the value reported in the article (main text, tables or ESI; for the comparison of the two
component libraries, README_DATA.md of the record), the recomputed value and the status: "match" (equal after rounding to the
reported precision), "last digit" (differs by at most one unit of the last reported digit, e.g. because the released
probabilities are rounded to four decimals) or "DIFFERS". Numbers that cannot be recomputed from the released files are listed
at the end with the file that would be needed.

Requirements: Python 3.10 or later and NumPy (no other package).
"""
import argparse
import csv
import gzip
import hashlib
import io
import json
import math
import sys
import time
import zipfile
from collections import defaultdict
from pathlib import Path

import numpy as np

ARCHIVES = {"predictions": "ScafScan_predictions.zip", "test_identifiers": "ScafScan_test_identifiers.zip",
            "crude_extract_peak_lists": "ScafScan_crude_extract_peak_lists.zip"}
# MD5 sums of the archives of record version 1.0.0 (MD5SUMS.txt of the record); other versions are reported, not rejected.
ARCHIVE_MD5 = {"ScafScan_predictions.zip": "51741d96fa9170156b4d49582ab96d6e",
               "ScafScan_test_identifiers.zip": "e4accf0cb6fef068b9c2d6057933202b",
               "ScafScan_crude_extract_peak_lists.zip": "9845453942a2e0d4db40c09288ec2464"}
FATTY = ["Fatty Acids and Conjugates", "Fatty acyls", "Fatty amides", "Fatty esters"]
MONO = "Monoterpenoids"
N_BOOT = 2000
# Plant family of the crude extracts E1-E20 (Table S3 of the ESI; extracts are numbered by family).
# Order of the 20 extracts in the original nearest-neighbour analysis (needed to repeat its permutation draws exactly).
ORIGINAL_EXTRACT_ORDER = ["E15", "E9", "E10", "E11", "E17", "E18", "E19", "E20", "E1", "E2", "E3", "E4", "E5", "E6", "E7", "E8",
                          "E12", "E13", "E14", "E16"]
FAMILY = dict(zip([f"E{i}" for i in range(1, 21)],
                  ["Myrtaceae"] * 8 + ["Calophyllaceae"] * 3 + ["Apocynaceae"] * 3 + ["Rubiaceae"] * 2 + ["Clusiaceae"] * 2
                  + ["Moraceae", "Theaceae"]))


# --------------------------------------------------------------------------------------------------------------------------
# Access to the released files (zip archives or unpacked folders)

OPTIONAL_ARCHIVES = ["ScafScan_reproduction_additions.zip", "ScafScan_component_library_predicted_v1.0.0.zip"]
REPO = Path(__file__).resolve().parents[1]


class Release:
    def __init__(self, folder):
        self.folder = Path(folder)
        self.zips = []
        self.md5_notes = []
        for name in list(ARCHIVES.values()) + OPTIONAL_ARCHIVES:
            p = self.folder / name
            if p.exists():
                self.zips.append(zipfile.ZipFile(p))
                h = hashlib.md5(p.read_bytes()).hexdigest()
                ref = ARCHIVE_MD5.get(name)
                self.md5_notes.append(f"{name}: MD5 {h}" + (f" ({'record version 1.0.0' if h == ref else 'differs from record version 1.0.0'})"
                                                              if ref else ""))
        missing = [top for top in ("predictions", "test_identifiers") if not self.has(f"{top}/")]
        if missing:
            sys.exit(f"{self.folder}: {', '.join(ARCHIVES[m] for m in missing)} (or the unpacked folder{'s' if len(missing) > 1 else ''} "
                     f"{', '.join(m + '/' for m in missing)}) not found. Download the archives from the Zenodo data record "
                     "https://doi.org/10.5281/zenodo.25064448 into one folder and pass it with --data.")

    def _zip_of(self, rel):
        return next((z for z in self.zips if rel in z.namelist() or (rel.endswith("/") and any(n.startswith(rel) for n in z.namelist()))), None)

    def has(self, rel):
        return (self.folder / rel).exists() or self._zip_of(rel) is not None

    def read(self, rel):
        p = self.folder / rel
        if p.exists():
            b = p.read_bytes()
        else:
            z = self._zip_of(rel)
            if z is None:
                raise FileNotFoundError(f"{rel}: neither {p} nor an archive of the record holding it in {self.folder}")
            b = z.read(rel)
        return gzip.decompress(b) if rel.endswith(".gz") else b

    def text(self, rel):
        return self.read(rel).decode("utf-8-sig")

    def json(self, rel):
        return json.loads(self.text(rel))

    def csv(self, rel):
        return list(csv.DictReader(io.StringIO(self.text(rel))))


# --------------------------------------------------------------------------------------------------------------------------
# Metrics (same definitions as the pipeline: scikit-learn average_precision_score, label_ranking_average_precision_score,
# ECE with 15 equal-width bins, Wilson interval with z = 1.96, percentile bootstrap intervals)

def average_precision(y, s):
    """Average precision of scores s for binary labels y (identical to sklearn.metrics.average_precision_score)."""
    y = np.asarray(y, dtype=bool)
    s = np.asarray(s, dtype=float)
    o = np.argsort(s, kind="mergesort")[::-1]
    s, y = s[o], y[o]
    last = np.r_[np.flatnonzero(np.diff(s)), len(s) - 1]
    tps = np.cumsum(y)[last]
    fps = last + 1 - tps
    precision = tps / (tps + fps)
    recall = tps / tps[-1]
    return float(np.sum(np.diff(np.r_[0.0, recall]) * precision))


def macro_ap(Y, S, columns):
    out = {}
    for j in columns:
        y = Y[:, j]
        if 0 < y.sum() < len(y):
            out[j] = average_precision(y, S[:, j])
    return out


def lrap(Y, S):
    """Label ranking average precision (sklearn.metrics.label_ranking_average_precision_score) over rows with a positive."""
    out = []
    for y, s in zip(Y.astype(bool), S):
        if not y.any() or y.all():
            out.append(1.0)
            continue
        rank_all = (s[None, :] >= s[y][:, None]).sum(1)
        rank_pos = (s[y][None, :] >= s[y][:, None]).sum(1)
        out.append(float(np.mean(rank_pos / rank_all)))
    return float(np.mean(out))


def ece(P, Y, n_bins=15):
    p, y = np.ravel(P), np.ravel(Y).astype(float)
    b = np.minimum((p * n_bins).astype(int), n_bins - 1)
    e = 0.0
    for k in range(n_bins):
        m = b == k
        if m.any():
            e += m.mean() * abs(p[m].mean() - y[m].mean())
    return float(e)


def wilson(k, n, z=1.96):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    e = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - e, c + e


def ci(values):
    v = np.asarray(values, dtype=float)
    if np.all(np.isnan(v)):
        return float("nan"), float("nan")
    return float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))


def ranks_among(V, kb):
    """Rank of every column j within the columns kb of the same row: 1 + number of columns of kb with a strictly larger score."""
    return 1 + (V[:, kb][:, :, None] > V[:, None, :]).sum(1)


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


# --------------------------------------------------------------------------------------------------------------------------
# Report

def _decimals(s):
    s = s.strip().lstrip("+")
    return len(s.split(".")[1]) if "." in s else 0


class Report:
    def __init__(self):
        self.rows = []
        self.section = ""
        self.not_recomputable = []

    def head(self, title):
        self.section = title
        print(f"\n=== {title}")

    def check(self, quantity, reported, value, scale=1.0):
        reps = tuple(reported) if isinstance(reported, (tuple, list)) else (reported,)
        vals = tuple(value) if isinstance(value, (tuple, list)) else (value,)
        status, shown = "match", []
        for r, v in zip(reps, vals):
            d = _decimals(r)
            if v is None or (isinstance(v, float) and math.isnan(v)):
                status = "n/a"
                shown.append("n/a")
                continue
            x = float(v) * scale
            shown.append(f"{x:.{d + 2}f}" if d else f"{x:.2f}".rstrip("0").rstrip("."))
            diff = abs(x - float(r.lstrip("+")))
            unit = 10.0 ** -d
            if diff <= 0.5 * unit + 1e-6:
                continue
            if diff <= 1.5 * unit + 1e-6:
                status = "DIFFERS" if status == "DIFFERS" else "last digit"
            else:
                status = "DIFFERS"
        rep_s, val_s = " to ".join(reps), " to ".join(shown)
        self.rows.append({"section": self.section, "quantity": quantity, "reported": rep_s, "recomputed": val_s, "status": status})
        print(f"  {quantity:<74} reported {rep_s:<17} recomputed {val_s:<21} {status}")

    def skip(self, quantity, reason):
        self.rows.append({"section": self.section, "quantity": quantity, "reported": "", "recomputed": "", "status": "skipped"})
        print(f"  {quantity:<74} skipped ({reason})")

    def missing(self, what, needed):
        self.not_recomputable.append({"section": self.section, "numbers": what, "needed": needed})


# --------------------------------------------------------------------------------------------------------------------------
# Locked test set and development set

def matrices(rows, sc, prefix):
    return np.array([[float(r[prefix + s]) for s in sc] for r in rows])


def labels(rows, sc, key="positive_superclasses"):
    return np.array([[s in set(r[key].split(";")) for s in sc] for r in rows], dtype=bool)


def superclass_pathways(rel):
    """Most frequent pathway of each superclass among the released training components (as in score_locked_test_stage2.py)."""
    name = "library/scafscan_component_library_predicted.jsonl.gz"
    local = REPO / name
    if rel.has(name):
        raw = rel.read(name)
    elif local.exists():
        raw = gzip.decompress(local.read_bytes())
    else:
        return None
    count = defaultdict(lambda: defaultdict(int))
    for line in raw.decode("utf-8").splitlines():
        if line.strip():
            x = json.loads(line)
            count[x["superclass"]][x["pathway"]] += 1
    return {s: max(c, key=c.get) for s, c in count.items()}


def locked_test(rel, rep):
    rep.head("Locked test set: primary endpoint, calibration and per-superclass AUPRC (main text; Table S5)")
    rows = rel.csv("predictions/locked_test_set/scafscan_locked_test_set.csv.gz")
    sc = [k[2:] for k in rows[0] if k.startswith("P|")]
    Y = labels(rows, sc)
    P, L, S = (matrices(rows, sc, p) for p in ("P|", "extended_library_baseline|", "S_rank_fusion|"))
    ini = rel.csv("predictions/locked_test_set/initial_ensemble_locked_test_set.csv.gz")
    assert [r["seed"] for r in ini] == [r["seed"] for r in rows] and np.array_equal(labels(ini, sc), Y)
    Pi, Li, Si = (matrices(ini, sc, p) for p in ("P|", "library_baseline|", "S_rank_fusion|"))
    comp = rel.csv("test_identifiers/npmrd_external_test_compounds.csv")
    n_hi = defaultdict(set)
    for c in comp:
        if c["set"] == "locked_test_set" and c["label_confidence"] == "high":
            n_hi[c["superclass"]].add(c["npmrd_id"])
    used = {x.split(":")[0] for r in rows for x in r["components_id_concentration"].split(";")}
    rep.check("number of mixtures", "3000", len(rows))
    rep.check("distinct compounds in the mixtures (all high-confidence)", "235", len(used))
    eligible = sorted(s for s in n_hi if len(n_hi[s]) >= 5)
    rep.check("superclasses with >= 5 high-confidence compounds", "17", len(eligible))
    cols = [sc.index(s) for s in eligible if s in sc]
    rep.check("of which in the model vocabulary (scored superclasses)", "16", len(cols))
    a_s, a_l, a_p = macro_ap(Y, S, cols), macro_ap(Y, L, cols), macro_ap(Y, P, cols)
    m_s, m_l = np.mean(list(a_s.values())), np.mean(list(a_l.values()))
    rep.check("macro AUPRC, ScafScan (S = rank(P) + 0.3 rank(L))", "0.5398", m_s)
    rep.check("macro AUPRC, extended library baseline", "0.4634", m_l)
    rep.check("difference", "0.0763", m_s - m_l)
    rep.check("macro AUPRC, ranking by P alone", "0.539", np.mean(list(a_p.values())))
    rep.check("mean prevalence of the 16 superclasses (AUPRC of a random ranking)", "0.22", float(np.mean(Y[:, cols].mean(0))))
    rep.check("ECE of P after temperature scaling (36 superclasses, 15 bins)", "0.0271", ece(P, Y))
    T = 1.1888
    z = T * np.log(np.clip(P, 1e-6, 1 - 1e-6) / (1 - np.clip(P, 1e-6, 1 - 1e-6)))
    rep.check("ECE at T = 1 (from P rounded to four decimals)", "0.0395", ece(sigmoid(z), Y))
    a_si, a_li = macro_ap(Y, Si, cols), macro_ap(Y, Li, cols)
    m_si, m_li = np.mean(list(a_si.values())), np.mean(list(a_li.values()))
    rep.check("initial ensemble (stage 2): macro AUPRC", "0.5048", m_si)
    rep.check("initial ensemble: library baseline", "0.4582", m_li)
    rep.check("initial ensemble: difference", "0.0466", m_si - m_li)
    rep.check("initial ensemble: ECE", "0.037", ece(Pi, Y))
    rep.check("gain of ScafScan over the initial ensemble, macro AUPRC (point difference)", "0.035", m_s - m_si)
    rep.check("extended minus plain library baseline", "0.005", m_l - m_li)
    table_s5 = {  # superclass: ScafScan, extended library baseline, difference, initial ensemble, positive mixtures
        "Flavonoids": ("0.680", "0.483", "0.197", "0.653", "727"), "Fatty esters": ("0.416", "0.273", "0.143", "0.323", "347"),
        "Tryptophan alkaloids": ("0.671", "0.544", "0.127", "0.641", "690"),
        "Fatty Acids and Conjugates": ("0.356", "0.252", "0.104", "0.365", "453"), "Steroids": ("0.548", "0.449", "0.099", "0.499", "704"),
        "Coumarins": ("0.571", "0.483", "0.088", "0.576", "575"),
        "Pseudoalkaloids (transamidation)": ("0.599", "0.517", "0.082", "0.588", "809"),
        "Meroterpenoids": ("0.495", "0.417", "0.078", "0.451", "541"), "Triterpenoids": ("0.688", "0.611", "0.078", "0.610", "880"),
        "Diterpenoids": ("0.629", "0.553", "0.075", "0.561", "931"), "Naphthalenes": ("0.495", "0.435", "0.060", "0.351", "514"),
        "Polycyclic aromatic polyketides": ("0.439", "0.383", "0.056", "0.381", "557"),
        "Sesquiterpenoids": ("0.588", "0.537", "0.051", "0.584", "882"), "Isoflavonoids": ("0.575", "0.555", "0.020", "0.573", "589"),
        "Monoterpenoids": ("0.437", "0.449", "-0.011", "0.457", "668"), "Phenolic acids (C6-C1)": ("0.450", "0.474", "-0.025", "0.464", "659")}
    for s, (r_s, r_l, r_d, r_i, r_n) in table_s5.items():
        j = sc.index(s)
        rep.check(f"{s}: ScafScan / ext. baseline / difference / initial / positives", (r_s, r_l, r_d, r_i, r_n),
                  (a_s[j], a_l[j], a_s[j] - a_l[j], a_si[j], int(Y[:, j].sum())))
    gains = {"Naphthalenes": "0.144", "Fatty esters": "0.093", "Triterpenoids": "0.079", "Diterpenoids": "0.068",
             "Polycyclic aromatic polyketides": "0.058", "Steroids": "0.050"}
    for s, g in gains.items():
        rep.check(f"gain of ScafScan over the initial ensemble: {s}", g, a_s[sc.index(s)] - a_si[sc.index(s)])
    gains_i = {"Flavonoids": "0.171", "Fatty Acids and Conjugates": "0.114", "Tryptophan alkaloids": "0.106", "Coumarins": "0.093"}
    for s, g in gains_i.items():
        rep.check(f"gain of the initial ensemble over the library baseline: {s}", g, a_si[sc.index(s)] - a_li[sc.index(s)])
    boot_file = "predictions/locked_test_set/bootstrap_replicates.csv"
    if rel.has(boot_file):
        rep.head("Locked test set: compound-level bootstrap (2,000 replicates; main text, Table S5)")
        b = rel.csv(boot_file)
        rep.check("replicates", "2000", len(b))
        m = np.array([float(x["auprc_scafscan"]) for x in b])
        lb = np.array([float(x["auprc_extended_library_baseline"]) for x in b])
        mi = np.array([float(x["auprc_initial_ensemble"]) for x in b])
        li = np.array([float(x["auprc_library_baseline"]) for x in b])
        d = m - lb
        rep.check("95% CI of the difference ScafScan minus extended library baseline", ("0.0486", "0.0982"), ci(d))
        rep.check("bootstrap mean / SD of the difference", ("0.0726", "0.0126"), (d.mean(), d.std(ddof=1)))
        rep.check("replicates with a difference <= 0", "0", int((d <= 0).sum()))
        rep.check("replicates with a difference < 0.05 (%)", "3.4", (d < 0.05).mean(), scale=100)
        rep.check("95% CI of the difference, initial ensemble", ("0.029", "0.060"), ci(mi - li))
        same = np.array([x["n_superclasses_scafscan"] == x["n_superclasses_initial_ensemble"] for x in b])
        g = (m - mi)[same]
        rep.check("paired gain of ScafScan over the initial ensemble: mean / 95% CI", ("0.034", "0.014", "0.057"), (g.mean(),) + ci(g))
    else:
        rep.missing("95% CI of the difference (0.0486-0.0982), bootstrap mean 0.0726 and SD 0.0126, 0 of 2,000 replicates <= 0, "
                    "3.4% < 0.05; CI of the initial ensemble (0.029-0.060); paired gain over the initial ensemble 0.034 (0.014-0.057)",
                    "the 2,000 bootstrap replicates rebuild the mixtures from resampled NP-MRD peak lists (not redistributable); "
                    "the per-replicate macro AUPRC values (predictions/locked_test_set/bootstrap_replicates.csv of "
                    "ScafScan_reproduction_additions.zip) allow these numbers to be recomputed")
    pw_file = "predictions/locked_test_set/positive_pathways.csv"
    sc_pw = superclass_pathways(rel)
    if rel.has(pw_file) and sc_pw:
        rep.head("Locked test set: pathway AUPRC, maximum over the superclasses of a pathway (Table S5, acceptance condition 2)")
        pw = rel.csv(pw_file)
        assert [x["seed"] for x in pw] == [r["seed"] for r in rows]
        table = {"Fatty acids": ("0.777", "0.513", "0.761", "1237"), "Alkaloids": ("0.866", "0.823", "0.865", "1597"),
                 "Polyketides": ("0.879", "0.808", "0.861", "1705"), "Shikimates and Phenylpropanoids": ("0.933", "0.913", "0.935", "1932"),
                 "Terpenoids": ("0.952", "0.940", "0.946", "2194")}
        ok = True
        for p, r in table.items():
            y = np.array([p in x["positive_pathways"].split(";") for x in pw])
            cols_p = [j for j, s in enumerate(sc) if sc_pw.get(s) == p]
            vals = (average_precision(y, S[:, cols_p].max(1)), average_precision(y, L[:, cols_p].max(1)),
                    average_precision(y, Si[:, cols_p].max(1)), int(y.sum()))
            ok &= vals[0] >= vals[1] - 0.05
            rep.check(f"{p}: ScafScan / extended library baseline / initial ensemble / positives", r, vals)
        rep.check("condition 2 met (no pathway more than 0.05 below the baseline; 1 = yes)", "1", int(ok))
    else:
        rep.missing("pathway AUPRC (lower part of Table S5) and acceptance condition 2",
                    "positive pathways of each mixture (pathway presence is decided from the peaks of the compounds and cannot be "
                    "derived from the positive superclasses): predictions/locked_test_set/positive_pathways.csv of "
                    "ScafScan_reproduction_additions.zip, and the component library (superclass-to-pathway map)")


def development_set(rel, rep):
    rep.head("Development set (1,000 mixtures of measured peak lists; Data availability, Section S4)")
    rows = rel.csv("predictions/development_set/scafscan_development_set.csv.gz")
    sc = [k[2:] for k in rows[0] if k.startswith("P|")]
    Y, P = labels(rows, sc), matrices(rows, sc, "P|")
    cols = [j for j in range(len(sc)) if 10 <= Y[:, j].sum() < len(Y)]
    rep.check("superclasses with >= 10 positive mixtures", "22", len(cols))
    rep.check("macro AUPRC of P (component library of the article)", "0.539", np.mean(list(macro_ap(Y, P, cols).values())))
    rep.check("ECE of P (component library of the article)", "0.0213", ece(P, Y))
    K = np.array([len(r["components_id_concentration"].split(";")) for r in rows])
    has = Y.any(1)
    s4 = {"all": ((2, 30), "890", "5.4", "0.535", "0.590", "0.643", "0.605", "1.23"),
          "K 2-5": ((2, 5), "30", "2.3", "0.401", "0.458", "0.333", "0.333", "0.80"),
          "K 6-9": ((6, 9), "172", "3.5", "0.509", "0.558", "0.622", "0.594", "0.81"),
          "K 10-14": ((10, 14), "289", "4.6", "0.515", "0.552", "0.602", "0.560", "1.13"),
          "K 15-20": ((15, 20), "217", "6.2", "0.558", "0.626", "0.668", "0.611", "1.42"),
          "K 21-30": ((21, 30), "182", "8.1", "0.586", "0.659", "0.747", "0.654", "1.62")}
    for name, ((a, b), *rep_vals) in s4.items():
        m = has & (K >= a) & (K <= b)
        y, p = Y[m], P[m]
        o = np.argsort(-p, 1)
        top5 = np.zeros_like(y)
        np.put_along_axis(top5, o[:, :5], True, 1)
        call = p >= 0.5
        vals = (int(m.sum()), y.sum(1).mean(), lrap(y, p), np.mean((top5 & y).sum(1) / np.minimum(5, y.sum(1))),
                np.mean(y[np.arange(len(y)), o[:, 0]]), (call & y).sum() / call.sum(), (call & ~y).sum(1).mean())
        rep.check(f"Section S4, {name}: n / true superclasses / LRAP / recall@5 / top one / precision / false per sample",
                  tuple(rep_vals), vals)
    rep.missing("development-set macro AUPRC of S (0.5564) and of the extended library baseline (0.4762), stage-2 values "
                "(0.5463 and 0.4761), the model-selection table and the shrinkage from the development to the locked test set",
                "library-baseline scores of the 1,000 development-set mixtures (36 columns), as released for the locked test set")
    rep.missing("released library versus article library on the development set (mean |dP| 0.003, top-ranked superclass "
                "unchanged in 97.2%, macro AUPRC 0.539, ECE 0.0187)",
                "P of the 1,000 development-set mixtures computed with the released library (the mixtures themselves are built "
                "from NP-MRD peak lists)")
    rep.missing("Section S3 (intensity-share tiers: 54%, 900 of 1,676) and the library-baseline, simulated-validation and "
                "fraction-like rows of Section S4", "true intensity shares, library-baseline scores and background fractions of "
                "the development-set mixtures; predictions on the simulated validation set")


# --------------------------------------------------------------------------------------------------------------------------
# Spike-in

def spike_in(rel, rep, boot):
    rep.head("Spike-in to 20 crude-extract backgrounds (main text; Table S6)")
    comp = {c["inchikey_first_block"]: c for c in rel.csv("test_identifiers/spike_in_compounds.csv")}
    R = rel.csv("predictions/spike_in/spike_in_runs.csv.gz")
    levels = [0.03, 0.1, 0.3, 1.0]
    rep.check("runs", "17280", len(R))
    rep.check("compounds / from HSQC-Atlas / measured in CD3OD", ("216", "172", "173"),
              (len(comp), sum(c["source"] == "HSQC-Atlas" for c in comp.values()), sum(c["source_solvent"] == "CD3OD" for c in comp.values())))
    for r in R:
        r["sc"] = comp[r["inchikey_first_block"]]["superclass"]
        r["level"] = float(r["level_s"])
        for k in ("rank_P_before", "rank_P_after", "rank_library_baseline_before", "rank_library_baseline_after",
                  "n_other_superclasses_new_in_top5_P", "n_other_superclasses_new_in_top5_library_baseline"):
            r[k] = int(r[k])
    classes = sorted({r["sc"] for r in R})
    rep.check("superclasses added", "15", len(classes))
    # counts per (class, compound, level): eligible and detected, model and library baseline
    keys = sorted({(r["sc"], r["inchikey_first_block"]) for r in R})
    kidx = {k: i for i, k in enumerate(keys)}
    lidx = {s: i for i, s in enumerate(levels)}
    cnt = np.zeros((len(keys), len(levels), 4))
    for r in R:
        i, l = kidx[(r["sc"], r["inchikey_first_block"])], lidx[r["level"]]
        if r["rank_P_before"] > 5:
            cnt[i, l, 0] += 1
            cnt[i, l, 1] += r["rank_P_after"] <= 5
        if r["rank_library_baseline_before"] > 5:
            cnt[i, l, 2] += 1
            cnt[i, l, 3] += r["rank_library_baseline_after"] <= 5
    members = {k: [kidx[x] for x in keys if x[0] == k] for k in classes}

    def dr(idx, l):
        c = cnt[idx, l].sum(0)
        return (c[1] / c[0] if c[0] else np.nan), (c[3] / c[2] if c[2] else np.nan), int(c[0]), int(c[2])

    point = {l: {k: dr(members[k], l) for k in classes} for l in range(len(levels))}
    # Macro rates and the macro difference dDR are taken over the superclasses scored for both methods (paired macro of the
    # analysis plan: dDR = mean over these superclasses of DR(ScafScan) - DR(library baseline)); each DR uses the pairs in which
    # the superclass was outside the top five of that method before addition. Eligibility does not depend on the level, so the
    # set is the same at every level; it is kept fixed in the bootstrap. predictions/spike_in/results.json of the record stores
    # the values of the prespecified evaluation code, in which each macro was taken over the superclasses scored for that method
    # (library baseline: 14 superclasses including Triterpenoids, macro 0.227; differences 0.252, 0.243, 0.274 and 0.322).
    both = {l: [i for i, k in enumerate(classes) if not np.isnan(point[l][k][0]) and not np.isnan(point[l][k][1])] for l in point}
    only_b = {l: [k for k in classes if np.isnan(point[l][k][0]) and not np.isnan(point[l][k][1])] for l in point}

    def macros(v, idx):
        """Macro DR of ScafScan, of the library baseline and paired macro difference over the superclasses idx."""
        a = np.array([v[i][0] for i in idx], dtype=float)
        c = np.array([v[i][1] for i in idx], dtype=float)
        return np.nanmean(a), np.nanmean(c), np.nanmean(a - c)

    macro = {l: macros([point[l][k] for k in classes], both[l]) for l in point}
    bt = None
    if boot:
        rng = np.random.default_rng(1608898946)
        comp_lists = {k: sorted(x[1] for x in keys if x[0] == k) for k in classes}
        bt = {l: {"P": np.zeros(N_BOOT), "B": np.zeros(N_BOOT), "D": np.zeros(N_BOOT), "cls": np.zeros((N_BOOT, len(classes)))} for l in point}
        for b in range(N_BOOT):
            sample = {k: [kidx[(k, ik)] for ik in rng.choice(comp_lists[k], len(comp_lists[k]), replace=True)] for k in classes}
            for l in point:
                v = [dr(sample[k], l) for k in classes]
                bt[l]["P"][b], bt[l]["B"][b], bt[l]["D"][b] = macros(v, both[l])
                bt[l]["cls"][b] = [x[0] for x in v]
    rep.check("superclasses scored for both methods (macro rates and dDR)", "13", len(both[0]))
    l = lidx[0.3]
    for k in only_b[l]:
        rr = [r for r in R if r["sc"] == k and r["level"] == 0.3 and r["rank_library_baseline_before"] > 5]
        rep.check(f"{k}, scored for the library baseline only: backgrounds / eligible pairs / DR (s = 0.3)", ("5", "75", "0.53"),
                  (len({r["background_extract"] for r in rr}), len(rr), np.mean([r["rank_library_baseline_after"] <= 5 for r in rr])))
    macro_rep = {0.03: ("0.48", "0.43", "0.53"), 0.1: ("0.47", "0.42", "0.52"), 0.3: ("0.50", "0.45", "0.55"), 1.0: ("0.55", "0.50", "0.60")}
    diff_rep = {0.03: ("0.28", "0.23", "0.33"), 0.1: ("0.27", "0.22", "0.32"), 0.3: ("0.30", "0.25", "0.35"), 1.0: ("0.35", "0.29", "0.40")}
    new_p, new_b = [], []
    for s in levels:
        l = lidx[s]
        rep.check(f"s = {s}: macro detection rate DR", macro_rep[s][0], macro[l][0])
        rep.check(f"s = {s}: macro DR, library baseline (same superclasses)", "0.20", macro[l][1])
        rep.check(f"s = {s}: paired macro difference dDR", diff_rep[s][0], macro[l][2])
        if bt:
            rep.check(f"s = {s}: 95% CI of the macro DR", macro_rep[s][1:], ci(bt[l]["P"]))
            rep.check(f"s = {s}: 95% CI of dDR", diff_rep[s][1:], ci(bt[l]["D"]))
            if s == 0.3:  # the library baseline does not depend on the level (Table S6 shows it once)
                rep.check("95% CI of the macro DR, library baseline (same superclasses)", ("0.17", "0.24"), ci(bt[l]["B"]))
        rr = [r for r in R if r["level"] == s]
        new_p.append(np.mean([r["n_other_superclasses_new_in_top5_P"] for r in rr]))
        new_b.append(np.mean([r["n_other_superclasses_new_in_top5_library_baseline"] for r in rr]))
    rep.check("other superclasses newly in the top five, ScafScan: lowest / highest over the four levels", ("0.53", "0.59"),
              (min(new_p), max(new_p)))
    rep.check("same for the library baseline: lowest / highest over the four levels", ("0.65", "0.65"), (min(new_b), max(new_b)))
    # superclass: DR at s = 0.03, 0.3, 1.0, library baseline, n of ScafScan, n of the library baseline, lowest detectable level
    table_s6 = {"Flavonoids": ("0.79", "0.81", "0.83", "0.47", "105", "225", "0.03"),
                "Lignans": ("0.77", "0.80", "0.86", "0.41", "255", "255", "0.03"),
                "Phenylpropanoids (C6-C3)": ("0.61", "0.62", "0.69", "0.14", "300", "300", "1.0"),
                "Diterpenoids": ("0.44", "0.59", "0.63", "0.15", "240", "255", None),
                "Monoterpenoids": ("0.57", "0.60", "0.63", "0.37", "195", "135", None),
                "Stilbenoids": ("0.61", "0.57", "0.57", "0.07", "190", "200", None),
                "Sesquiterpenoids": ("0.54", "0.51", "0.55", "0.63", "150", "30", None),
                "Isoflavonoids": ("0.46", "0.48", "0.52", "0.13", "285", "255", None),
                "Coumarins": ("0.42", "0.45", "0.48", "0.10", "300", "300", None),
                "Tryptophan alkaloids": ("0.41", "0.41", "0.48", "0.01", "270", "300", None),
                "Tyrosine alkaloids": ("0.23", "0.28", "0.37", "0.01", "209", "220", None),
                "Pseudoalkaloids (transamidation)": ("0.22", "0.20", "0.27", "0.15", "270", "255", None),
                "Phenolic acids (C6-C1)": ("0.15", "0.21", "0.26", "0.01", "270", "300", None)}
    ci_s6 = {"Flavonoids": (("0.69", "0.87"), ("0.70", "0.90"), ("0.72", "0.91")), "Lignans": (("0.63", "0.90"), ("0.66", "0.92"), ("0.72", "0.96")),
             "Phenylpropanoids (C6-C3)": (("0.43", "0.78"), ("0.43", "0.80"), ("0.51", "0.86")),
             "Diterpenoids": (("0.29", "0.59"), ("0.43", "0.74"), ("0.49", "0.77")), "Monoterpenoids": (("0.34", "0.81"), ("0.38", "0.82"), ("0.42", "0.83")),
             "Stilbenoids": (("0.36", "0.84"), ("0.32", "0.81"), ("0.34", "0.80")), "Sesquiterpenoids": (("0.37", "0.71"), ("0.34", "0.67"), ("0.37", "0.71")),
             "Isoflavonoids": (("0.32", "0.60"), ("0.33", "0.62"), ("0.38", "0.67")), "Coumarins": (("0.20", "0.63"), ("0.24", "0.64"), ("0.27", "0.68")),
             "Tryptophan alkaloids": (("0.24", "0.60"), ("0.23", "0.59"), ("0.27", "0.69")),
             "Tyrosine alkaloids": (("0.07", "0.42"), ("0.09", "0.50"), ("0.12", "0.62")),
             "Pseudoalkaloids (transamidation)": (("0.09", "0.37"), ("0.05", "0.38"), ("0.10", "0.46")),
             "Phenolic acids (C6-C1)": (("0.07", "0.25"), ("0.08", "0.36"), ("0.11", "0.41"))}
    for k, (d1, d3, d10, lb, n, nb, limit) in table_s6.items():
        rep.check(f"{k}: DR at s = 0.03 / 0.3 / 1.0 / library baseline (s = 0.3) / n ScafScan / n library baseline",
                  (d1, d3, d10, lb, n, nb), (point[0][k][0], point[2][k][0], point[3][k][0], point[2][k][1], point[2][k][2], point[2][k][3]))
        if bt:
            j = classes.index(k)
            for (lo, hi), l in zip(ci_s6[k], (0, 2, 3)):
                rep.check(f"{k}: 95% CI of DR at s = {levels[l]}", (lo, hi), ci(bt[l]["cls"][:, j]))
            detectable = [s for l, s in enumerate(levels) if np.nanpercentile(bt[l]["cls"][:, j], 2.5) >= 0.5]
            rep.check(f"{k}: lowest detectable level (lower CI bound >= 0.50; 0 = none)", limit or "0", detectable[0] if detectable else 0)
    for k in ("Triterpenoids", "Steroids"):
        rr = [r for r in R if r["sc"] == k]
        rep.check(f"{k}: fraction of pairs already in the top five before addition", "1", np.mean([r["rank_P_before"] <= 5 for r in rr]))
    l = lidx[0.3]
    rr = [r for r in R if r["level"] == 0.3]
    for name, f, rep_p, rep_b in (("rank before addition > 10", lambda r: r["rank_P_before"] > 10, "0.41", "0.14"),
                                  ("compounds from NP-MRD", lambda r: comp[r["inchikey_first_block"]]["source"].startswith("NP-MRD"), "0.28", "0.16"),
                                  ("compounds from HSQC-Atlas", lambda r: comp[r["inchikey_first_block"]]["source"] == "HSQC-Atlas", "0.53", "0.20")):
        sub = [r for r in rr if f(r)]
        a, b = [], []
        for k in classes:
            x = [r for r in sub if r["sc"] == k]
            e = [r["rank_P_after"] <= 5 for r in x if r["rank_P_before"] > 5]
            eb = [r["rank_library_baseline_after"] <= 5 for r in x if r["rank_library_baseline_before"] > 5]
            if e and eb:  # superclasses scored for both methods in this subset, as for the macro rates above
                a.append(np.mean(e))
                b.append(np.mean(eb))
        rep.check(f"s = 0.3, {name}: macro DR ScafScan / library baseline", (rep_p, rep_b), (np.mean(a), np.mean(b)))


# --------------------------------------------------------------------------------------------------------------------------
# Co-isolated and multi-scaffold mixtures (with the DeepSAT and one-carbon-group comparisons)

def read_score_csv(rel, path, sc):
    return {r.get("sample", r.get("mixture")): np.array([float(r[k]) for k in (["P|" + s for s in sc] if "P|" + sc[0] in r else sc)])
            for r in rel.csv(path)}


def mixture_metrics(V, R, Y, M, sub, columns, mono):
    y, s, r = Y[sub], V[sub], R[sub]
    ap = {}
    for j in columns:
        if 0 < y[:, j].sum() < len(sub):
            ap[j] = average_precision(y[:, j], s[:, j])
    hs, hc = r[y], r[M[sub]]
    no_mono = ~y[:, mono]
    return {"AUPRC_macro": float(np.mean(list(ap.values()))) if ap else float("nan"), "AUPRC": ap,
            "recall@3": float(np.mean(hs <= 3)), "recall@5": float(np.mean(hs <= 5)),
            "recall@3_major": float(np.mean(hc <= 3)) if len(hc) else float("nan"),
            "mono_false_top3": float(np.mean(r[no_mono, mono] <= 3)) if no_mono.any() else float("nan")}


class MixtureSet:
    def __init__(self, ids, pos, major, sc, kb_names, models):
        self.ids, self.sc = ids, sc
        self.kb = [sc.index(s) for s in kb_names]
        kbset = set(kb_names)
        self.Y = np.array([[s in pos[i] and s in kbset for s in sc] for i in ids])
        self.M = np.array([[s in major[i] and s in kbset for s in sc] for i in ids])
        self.V = {t: np.array([m[i] for i in ids]) for t, m in models.items()}
        self.R = {t: ranks_among(v, self.kb) for t, v in self.V.items()}
        self.mono = sc.index(MONO)

    def classes(self, sub):
        n = self.Y[sub][:, self.kb].sum(0)
        return [j for j, c in zip(self.kb, n) if 10 <= c <= len(sub) - 10]

    def metrics(self, sub, columns=None, models=None):
        cols = self.classes(sub) if columns is None else columns
        return {t: mixture_metrics(self.V[t], self.R[t], self.Y, self.M, sub, cols, self.mono) for t in (models or self.V)}


def co_isolated_and_multi_scaffold(rel, rep, boot, sc):
    co = rel.json("test_identifiers/co_isolated_mixtures.json")["mixtures"]
    ms = rel.json("test_identifiers/multi_scaffold_mixtures.json")["mixtures"]
    # The identifiers file numbers the mixtures P000-P191 and Q000-Q279; the prediction files call the same mixtures
    # CI000-CI191 and MS000-MS279 (same order).
    ci_id = {m["id"]: "CI" + m["id"][1:] for m in co}
    ms_id = {m["id"]: "MS" + m["id"][1:] for m in ms}
    ds = rel.json("predictions/deepsat_020321_predictions.json")
    names = ds["class_names"]
    oc = rel.json("predictions/one_carbon_group_baseline_predictions.json")

    def deepsat(group, channel):
        return {k: np.array([v["cls_name"][names.index(s)] for s in sc]) for k, v in ds["predictions"][group][channel].items()}

    def onecarbon(group):
        return {k: np.array([v[s] for s in sc]) for k, v in oc[group].items()}

    # ---- co-isolated mixtures
    rep.head("Mixtures of co-isolated compounds (main text; Table 3; DeepSAT and one-carbon-group comparisons)")
    P = {}
    for solv in ("DMSO-d6", "CD3OD", "CDCl3"):
        part = read_score_csv(rel, f"predictions/co_isolated_mixtures/scafscan_{solv}.csv", sc)
        for m in co:
            if ci_id[m["id"]] in part:
                assert m["solvent"] == solv, (m["id"], solv)
        P.update(part)
    B = read_score_csv(rel, "predictions/co_isolated_mixtures/library_baseline.csv", sc)
    ids = [ci_id[m["id"]] for m in co]
    pos = {ci_id[m["id"]]: set(m["positive_superclasses"]) for m in co}
    major = {ci_id[m["id"]]: set(m["dominant_superclasses"]) for m in co}
    kb = [s for s in sc if s not in FATTY]
    models = {"ScafScan": P, "library baseline": B, "DeepSAT (edited, 2 channels)": deepsat("co_isolated", "2ch"),
              "DeepSAT (1 channel)": deepsat("co_isolated", "1ch"), "one-carbon groups": onecarbon("co_isolated")}
    X = MixtureSet(ids, pos, major, sc, kb, models)
    rep.check("mixtures / articles / compounds", ("192", "192", "816"),
              (len(co), len({m["article"] for m in co}), sum(m["n_compounds"] for m in co)))
    rep.check("mean compounds / mean peaks per mixture", ("4.3", "60"),
              (np.mean([m["n_compounds"] for m in co]), np.mean([m["n_peaks"] for m in co])))
    rep.check("mixtures with a single positive superclass", "167", int((X.Y.sum(1) == 1).sum()))
    cols = X.classes(np.arange(len(ids)))
    rep.check("superclasses scored (>= 10 positive and >= 10 negative mixtures)", "6", len(cols))
    full = np.arange(len(ids))
    base = X.metrics(full, cols)
    s, b = base["ScafScan"], base["library baseline"]
    t3 = [("AUPRC_macro", "macro AUPRC", ("0.84", "0.43", "0.41")), ("recall@3", "recall at 3", ("0.91", "0.55", "0.36")),
          ("recall@5", "recall at 5", ("0.94", "0.73", "0.22")), ("recall@3_major", "recall at 3, main superclass", ("0.93", "0.55", "0.38"))]
    for key, label, r in t3:
        rep.check(f"{label}: ScafScan / library baseline / difference", r, (s[key], b[key], s[key] - b[key]))
    for name, r in (("Monoterpenoids", ("0.81", "0.15")), ("Sesquiterpenoids", ("0.69", "0.15")), ("Flavonoids", ("0.94", "0.40"))):
        j = sc.index(name)
        rep.check(f"AUPRC {name}: ScafScan / library baseline", r, (s["AUPRC"][j], b["AUPRC"][j]))
    for solv, r in (("DMSO-d6", "0.82"), ("CD3OD", "0.86"), ("CDCl3", "0.73")):
        sub = np.array([i for i, m in enumerate(co) if m["solvent"] == solv])
        rep.check(f"macro AUPRC in {solv}", r, X.metrics(sub, cols, ["ScafScan"])["ScafScan"]["AUPRC_macro"])
    d, o = base["DeepSAT (edited, 2 channels)"], base["one-carbon groups"]
    rep.check("DeepSAT (edited HSQC): macro AUPRC / recall at 3 / recall at 5", ("0.68", "0.81", "0.86"), (d["AUPRC_macro"], d["recall@3"], d["recall@5"]))
    rep.check("ScafScan minus DeepSAT, macro AUPRC", "0.16", s["AUPRC_macro"] - d["AUPRC_macro"])
    rep.check("one-carbon groups: macro AUPRC / recall at 3 / recall at 5", ("0.88", "0.91", "0.94"), (o["AUPRC_macro"], o["recall@3"], o["recall@5"]))
    rep.check("ScafScan minus one-carbon groups, macro AUPRC", "-0.04", s["AUPRC_macro"] - o["AUPRC_macro"])
    if boot:
        # Bootstrap over articles (evaluate_co_isolated.py, compare_deepsat.py and one_carbon_group_baseline.py share the seed
        # and the draws, so one loop reproduces the intervals of all three scripts).
        groups = defaultdict(list)
        for i, m in enumerate(co):
            groups[m["article"]].append(i)
        articles = sorted(groups)
        rng = np.random.default_rng(754905008)
        bt = defaultdict(list)
        for _ in range(N_BOOT):
            sub = np.array([i for a in rng.choice(articles, len(articles), replace=True) for i in groups[a]])
            c = X.metrics(sub, cols)
            for key in ("AUPRC_macro", "recall@3", "recall@5", "recall@3_major"):
                for t in c:
                    bt[(key, t)].append(c[t][key])
                bt[(key, "diff")].append(c["ScafScan"][key] - c["library baseline"][key])
                bt[(key, "diff DeepSAT")].append(c["ScafScan"][key] - c["DeepSAT (edited, 2 channels)"][key])
                bt[(key, "diff one-carbon")].append(c["ScafScan"][key] - c["one-carbon groups"][key])
        cis = {("AUPRC_macro",): (("0.79", "0.89"), ("0.39", "0.50"), ("0.32", "0.46")),
               ("recall@3",): (("0.87", "0.95"), ("0.49", "0.62"), ("0.29", "0.43")),
               ("recall@5",): (("0.91", "0.97"), ("0.67", "0.78"), ("0.16", "0.28")),
               ("recall@3_major",): (("0.89", "0.96"), ("0.49", "0.62"), ("0.31", "0.45"))}
        for (key,), (r_s, r_b, r_d) in cis.items():
            rep.check(f"95% CI {key}: ScafScan", r_s, ci(bt[(key, "ScafScan")]))
            rep.check(f"95% CI {key}: library baseline", r_b, ci(bt[(key, "library baseline")]))
            rep.check(f"95% CI {key}: difference", r_d, ci(bt[(key, "diff")]))
        rep.check("95% CI macro AUPRC, DeepSAT", ("0.62", "0.76"), ci(bt[("AUPRC_macro", "DeepSAT (edited, 2 channels)")]))
        rep.check("95% CI ScafScan minus DeepSAT", ("0.08", "0.22"), ci(bt[("AUPRC_macro", "diff DeepSAT")]))
        rep.check("95% CI ScafScan minus one-carbon groups", ("-0.09", "0.01"), ci(bt[("AUPRC_macro", "diff one-carbon")]))

    # ---- multi-scaffold mixtures
    rep.head("Multi-scaffold mixtures with measured primary metabolites (main text; Table 3)")
    P = {}
    for f in ("CD3OD_with_background", "CD3OD_without_background", "CDCl3_with_background", "DMSO-d6_with_background",
              "DMSO-d6_without_background"):
        P.update(read_score_csv(rel, f"predictions/multi_scaffold_mixtures/scafscan_{f}.csv", sc))
    B = read_score_csv(rel, "predictions/multi_scaffold_mixtures/library_baseline.csv", sc)
    ids = [ms_id[m["id"]] for m in ms]
    pos = {ms_id[m["id"]]: set(m["positive_superclasses"]) for m in ms}
    major = {ms_id[m["id"]]: set(m["dominant_superclasses"]) for m in ms}
    kb = [s for s in sc if s not in FATTY + ["Small peptides"]]
    models = {"ScafScan": P, "library baseline": B, "DeepSAT (edited, 2 channels)": deepsat("multi_scaffold", "2ch"),
              "DeepSAT (1 channel)": deepsat("multi_scaffold", "1ch"), "one-carbon groups": onecarbon("multi_scaffold")}
    X = MixtureSet(ids, pos, major, sc, kb, {t: {i: v[i] for i in ids} for t, v in models.items()})
    with_bg = [i for i, m in enumerate(ms) if m["background_fraction"] > 0]
    Xn = MixtureSet([ids[i] + "_no_background" for i in with_bg], {ids[i] + "_no_background": pos[ids[i]] for i in with_bg},
                    {ids[i] + "_no_background": major[ids[i]] for i in with_bg}, sc, kb,
                    {t: models[t] for t in ("ScafScan", "library baseline")})
    rep.check("mixtures in CDCl3 / CD3OD / DMSO-d6 / with background", ("120", "120", "40", "160"),
              tuple(sum(m["solvent"] == s for m in ms) for s in ("CDCl3", "CD3OD", "DMSO-d6")) + (len(with_bg),))
    rep.check("mean positive superclasses per mixture", "3.3", np.mean([len(set(m["positive_superclasses"]) - set(FATTY)) for m in ms]))
    full = np.arange(len(ids))
    rep.check("superclasses scored", "16", len(X.classes(full)))
    base = X.metrics(full)
    s, b = base["ScafScan"], base["library baseline"]
    t3 = [("AUPRC_macro", "macro AUPRC", ("0.64", "0.43", "0.21")), ("recall@3", "recall at 3", ("0.57", "0.32", "0.25")),
          ("recall@5", "recall at 5", ("0.71", "0.48", "0.22")), ("recall@3_major", "recall at 3, main superclass", ("0.70", "0.40", "0.30"))]
    for key, label, r in t3:
        rep.check(f"{label}: ScafScan / library baseline / difference", r, (s[key], b[key], s[key] - b[key]))
    for name, r in (("Isoflavonoids", "0.96"), ("Triterpenoids", "0.93"), ("Diterpenoids", "0.84"), ("Monoterpenoids", "0.83"),
                    ("Tyrosine alkaloids", "0.12"), ("Stilbenoids", "0.32"), ("Steroids", "0.44")):
        rep.check(f"AUPRC {name}", r, s["AUPRC"][sc.index(name)])
    for name, r in (("Lignans", ("0.54", "0.67")), ("Diarylheptanoids", ("0.39", "0.43"))):
        j = sc.index(name)
        rep.check(f"AUPRC {name}: ScafScan / library baseline", r, (s["AUPRC"][j], b["AUPRC"][j]))
    for k, r in ((2, ("0.82", "0.56")), (3, ("0.73", "0.51")), (4, ("0.64", "0.43"))):
        sub = np.array([i for i, m in enumerate(ms) if m["n_co_isolated_mixtures"] == k])
        c = X.metrics(sub, models=["ScafScan", "library baseline"])
        rep.check(f"recall at 5 with {k} combined studies: ScafScan / library baseline", r, (c["ScafScan"]["recall@5"], c["library baseline"]["recall@5"]))
    sub = np.array(with_bg)
    cw = X.metrics(sub, models=["ScafScan", "library baseline"])
    cn = Xn.metrics(np.arange(len(with_bg)), columns=X.classes(sub))
    rep.check("160 paired mixtures, macro AUPRC with / without background", ("0.615", "0.630"), (cw["ScafScan"]["AUPRC_macro"], cn["ScafScan"]["AUPRC_macro"]))
    rep.check("160 paired mixtures, recall at 5 with / without background", ("0.66", "0.69"), (cw["ScafScan"]["recall@5"], cn["ScafScan"]["recall@5"]))
    rep.check("false Monoterpenoids in the top three, with / without background", ("0.2947", "0.1474"),
              (cw["ScafScan"]["mono_false_top3"], cn["ScafScan"]["mono_false_top3"]))
    rep.check("same for the library baseline", ("0.3263", "0.2526"), (cw["library baseline"]["mono_false_top3"], cn["library baseline"]["mono_false_top3"]))
    d, o = base["DeepSAT (edited, 2 channels)"], base["one-carbon groups"]
    rep.check("DeepSAT (edited HSQC): macro AUPRC / recall at 3 / recall at 5", ("0.23", "0.45", "0.62"), (d["AUPRC_macro"], d["recall@3"], d["recall@5"]))
    rep.check("ScafScan minus DeepSAT, macro AUPRC", "0.41", s["AUPRC_macro"] - d["AUPRC_macro"])
    rep.check("one-carbon groups: macro AUPRC / recall at 3 / recall at 5", ("0.63", "0.57", "0.70"), (o["AUPRC_macro"], o["recall@3"], o["recall@5"]))
    rep.check("ScafScan minus one-carbon groups, macro AUPRC", "0.02", s["AUPRC_macro"] - o["AUPRC_macro"])
    if boot:
        where = {k: j for j, k in enumerate(ids)}
        rng = np.random.default_rng(1411852347)
        bt = defaultdict(list)
        for _ in range(N_BOOT):
            pick = rng.choice(ids, len(ids), replace=True)
            sub = np.array([where[i] for i in pick])
            c = X.metrics(sub)
            for key in ("AUPRC_macro", "recall@3", "recall@5", "recall@3_major"):
                for t in c:
                    bt[(key, t)].append(c[t][key])
                bt[(key, "diff")].append(c["ScafScan"][key] - c["library baseline"][key])
                bt[(key, "diff DeepSAT")].append(c["ScafScan"][key] - c["DeepSAT (edited, 2 channels)"][key])
                bt[(key, "diff one-carbon")].append(c["ScafScan"][key] - c["one-carbon groups"][key])
        cis = {"AUPRC_macro": (("0.59", "0.71"), ("0.40", "0.49"), ("0.17", "0.25")),
               "recall@3": (("0.54", "0.59"), ("0.29", "0.34"), ("0.22", "0.28")),
               "recall@5": (("0.67", "0.73"), ("0.45", "0.51"), ("0.18", "0.26")),
               "recall@3_major": (("0.66", "0.74"), ("0.36", "0.44"), ("0.25", "0.35"))}
        for key, (r_s, r_b, r_d) in cis.items():
            rep.check(f"95% CI {key}: ScafScan", r_s, ci(bt[(key, "ScafScan")]))
            rep.check(f"95% CI {key}: library baseline", r_b, ci(bt[(key, "library baseline")]))
            rep.check(f"95% CI {key}: difference", r_d, ci(bt[(key, "diff")]))
        rep.check("95% CI macro AUPRC, DeepSAT", ("0.21", "0.26"), ci(bt[("AUPRC_macro", "DeepSAT (edited, 2 channels)")]))
        rep.check("95% CI ScafScan minus DeepSAT", ("0.37", "0.47"), ci(bt[("AUPRC_macro", "diff DeepSAT")]))
        rep.check("95% CI ScafScan minus one-carbon groups", ("-0.03", "0.06"), ci(bt[("AUPRC_macro", "diff one-carbon")]))
    rep.missing("false Monoterpenoid calls by glycoside content (24 of 126, 11 of 261) and the origin of their evidence peaks "
                "(92 of 175, 39 of 92, 5 of 83)", "a glycoside flag per co-isolated and multi-scaffold mixture and the evidence "
                "peaks of these calls with the compound they belong to")
    pc = rel.json("predictions/deepsat_020321_predictions.json")["positive_control"]
    rep.head("DeepSAT positive control (main text), as recorded in the release")
    rep.check("top-1 accuracy on the 3,982 DeepSAT test spectra, edited / non-edited", ("84.7", "82.1"), (pc["2ch"], pc["1ch"]), scale=100)
    rep.missing("DeepSAT positive control (84.7% and 82.1%; read above from the released file, not recomputed)",
                "running the released DeepSAT model on its own test spectra (pipeline/deepsat_kernel.py; TensorFlow 2.21)")


# --------------------------------------------------------------------------------------------------------------------------
# Retraining strategies 2 and 3, Swertia case study

def strategies(rel, rep, boot, sc):
    rep.head("Retraining strategy 2 (main text; Table S10; Section S6)")
    # Keys of the strategy files: "co_isolated:CI###", "multi_scaffold:MS###" and "multi_scaffold:MS###_without_background"
    # (called MS###_no_background in multi_scaffold_mixtures/).
    PH = rel.json("predictions/retraining_strategies/strategy2_P_scafscan.json")
    PV = rel.json("predictions/retraining_strategies/strategy2_P_strategy2.json")
    vec = lambda d: {k: np.array([v[s] for s in sc]) for k, v in d.items()}
    PH, PV = vec(PH), vec(PV)
    co = rel.json("test_identifiers/co_isolated_mixtures.json")["mixtures"]
    ms = rel.json("test_identifiers/multi_scaffold_mixtures.json")["mixtures"]
    kb3 = [s for s in sc if s not in FATTY]
    ids3 = ["co_isolated:CI" + m["id"][1:] for m in co]
    X3 = MixtureSet(ids3, {i: set(m["positive_superclasses"]) for i, m in zip(ids3, co)},
                    {i: set() for i in ids3}, sc, kb3, {"ScafScan": PH, "strategy 2": PV})
    cols3 = X3.classes(np.arange(len(ids3)))
    g3 = X3.metrics(np.arange(len(ids3)), cols3)
    j_mono = sc.index(MONO)
    rep.check("co-isolated: macro AUPRC ScafScan / strategy 2", ("0.8398", "0.8286"), (g3["ScafScan"]["AUPRC_macro"], g3["strategy 2"]["AUPRC_macro"]))
    rep.check("co-isolated: change in macro AUPRC", "-0.0112", g3["strategy 2"]["AUPRC_macro"] - g3["ScafScan"]["AUPRC_macro"])
    rep.check("co-isolated: Monoterpenoids AUPRC ScafScan / strategy 2", ("0.8107", "0.7876"), (g3["ScafScan"]["AUPRC"][j_mono], g3["strategy 2"]["AUPRC"][j_mono]))
    for name, r in (("Sesquiterpenoids", "-0.037"), ("Diterpenoids", "-0.025")):
        j = sc.index(name)
        rep.check(f"co-isolated: change in AUPRC of {name}", r, g3["strategy 2"]["AUPRC"][j] - g3["ScafScan"]["AUPRC"][j])
    kb = [s for s in sc if s not in FATTY + ["Small peptides"]]
    ids = ["multi_scaffold:MS" + m["id"][1:] for m in ms]
    pos = {i: set(m["positive_superclasses"]) for i, m in zip(ids, ms)}
    Xm = MixtureSet(ids, pos, {i: set() for i in ids}, sc, kb, {"ScafScan": PH, "strategy 2": PV})
    has = [i for i, m in enumerate(ms) if m["background_fraction"] > 0]
    Xn = MixtureSet([ids[i] + "_without_background" for i in has], {ids[i] + "_without_background": pos[ids[i]] for i in has},
                    {ids[i] + "_without_background": set() for i in has}, sc, kb, {"ScafScan": PH, "strategy 2": PV})
    gm = Xm.metrics(np.arange(len(ids)))
    gw = Xm.metrics(np.array(has))
    gn = Xn.metrics(np.arange(len(has)))
    rep.check("multi-scaffold: macro AUPRC ScafScan / strategy 2", ("0.6443", "0.6530"), (gm["ScafScan"]["AUPRC_macro"], gm["strategy 2"]["AUPRC_macro"]))
    rep.check("multi-scaffold: change in macro AUPRC", "0.0087", gm["strategy 2"]["AUPRC_macro"] - gm["ScafScan"]["AUPRC_macro"])
    rep.check("multi-scaffold: Monoterpenoids AUPRC ScafScan / strategy 2", ("0.8346", "0.8197"), (gm["ScafScan"]["AUPRC"][j_mono], gm["strategy 2"]["AUPRC"][j_mono]))
    h, v = gw["ScafScan"]["mono_false_top3"], gw["strategy 2"]["mono_false_top3"]
    rep.check("false Monoterpenoid top-three rate with background: ScafScan / strategy 2", ("0.2947", "0.1684"), (h, v))
    rep.check("relative reduction (%)", "42.9", (h - v) / h, scale=100)
    rep.check("same without background: ScafScan / strategy 2", ("0.1474", "0.1579"), (gn["ScafScan"]["mono_false_top3"], gn["strategy 2"]["mono_false_top3"]))
    rep.check("mixtures without monoterpenes among the 160 with background", "95", int((~Xm.Y[np.array(has)][:, j_mono]).sum()))
    if boot:
        groups = defaultdict(list)
        for i, m in enumerate(co):
            groups[m["article"]].append(i)
        articles = sorted(groups)
        rng = np.random.default_rng(3475791144)
        d3 = []
        for _ in range(N_BOOT):
            c = X3.metrics(np.array([i for a in rng.choice(articles, len(articles), replace=True) for i in groups[a]]), cols3)
            d3.append(c["strategy 2"]["AUPRC_macro"] - c["ScafScan"]["AUPRC_macro"])
        rep.check("95% CI of the change in macro AUPRC, co-isolated", ("-0.0254", "0.0032"), ci(d3))
        where = {k: j for j, k in enumerate(ids)}
        rng = np.random.default_rng(3308834232)
        dm = []
        for _ in range(N_BOOT):
            pick = rng.choice(ids, len(ids), replace=True)
            c = Xm.metrics(np.array([where[i] for i in pick]))
            dm.append(c["strategy 2"]["AUPRC_macro"] - c["ScafScan"]["AUPRC_macro"])
        rep.check("95% CI of the change in macro AUPRC, multi-scaffold", ("-0.0025", "0.0192"), ci(dm))
        rng = np.random.default_rng(487379072)
        rr = []
        has_ids = [ids[i] for i in has]
        for _ in range(N_BOOT):
            pick = rng.choice(has_ids, len(has_ids), replace=True)
            c = Xm.metrics(np.array([where[i] for i in pick]))
            a, b = c["ScafScan"]["mono_false_top3"], c["strategy 2"]["mono_false_top3"]
            rr.append((a - b) / a if a > 0 else np.nan)
        rep.check("95% CI of the relative reduction (%)", ("25.0", "62.5"), ci(rr), scale=100)

    rep.head("Strategy 3: free-sugar flag (main text; Table S10)")
    smp = rel.json("predictions/retraining_strategies/strategy3_results.json")["samples"]
    with_bg = ["multi_scaffold:MS" + m["id"][1:] for m in ms if m["background_fraction"] > 0]
    c1 = [m for m in with_bg if not smp[m]["Monoterpenoids_present"] and smp[m]["rank_Monoterpenoids"] <= 3]
    c2 = [m for m, x in smp.items() if (m.startswith("co_isolated:") or (m.startswith("multi_scaffold:") and not m.endswith("_without_background")))
          and x["Monoterpenoids_present"] and x["rank_Monoterpenoids"] <= 3]
    c3 = [m for m in smp if m.startswith("co_isolated:") or m.endswith("_without_background")]
    k1, k2, k3 = sum(smp[m]["flagged"] for m in c1), sum(smp[m]["flagged"] for m in c2), sum(bool(smp[m]["sugars_matched"]) for m in c3)
    rep.check("C1: false top-three calls caught / calls", ("11", "28"), (k1, len(c1)))
    rep.check("C1: Wilson 95% CI", ("0.24", "0.58"), wilson(k1, len(c1)))
    rep.check("C2: false flags with true monoterpenoids / mixtures", ("0", "69"), (k2, len(c2)))
    rep.check("C2: Wilson 95% CI", ("0", "0.05"), wilson(k2, len(c2)))  # printed "0/69 (0–0.05)" in Table S10
    rep.check("C3: sugar detector fired / sugar-free mixtures", ("87", "352"), (k3, len(c3)))
    rep.check("C3: Wilson 95% CI", ("0.20", "0.29"), wilson(k3, len(c3)))

    rep.head("Strategy 1 (Table S10; Section S6)")
    rep.skip("gain over the four weak groups (+0.056) and over 20 superclasses (+0.024), Section S6 table", "labels not released")
    rep.missing("strategy 1: +0.056 (0.048-0.066) over the weak groups, +0.024 (0.020-0.029) over 20 superclasses and the table "
                "of Section S6", "positive superclasses of the 3,000 mixtures of the new locked set under the new and the original "
                "label definitions, with a background flag (the released npz holds only the scores); the CIs also need the "
                "per-replicate values of the 1,000 bootstrap replicates")


def swertia(rel, rep, sc):
    rep.head("Swertia chirayita case study (Section S5)")
    res = rel.json("predictions/swertia_case_study/results_one_sample.json")["main_analysis"]
    P = read_score_csv(rel, "predictions/swertia_case_study/scafscan_swertia.csv", sc)
    rep.check("samples scored (>= 10 peaks)", "57", len(P))
    top = res["top5_model"]
    cand = [k for k, p in P.items() if all(abs(p[sc.index(s)] - v) < 6e-4 for s, v in top)]
    kb = [s for s in sc if s not in FATTY]
    if len(cand) != 1:
        rep.skip("ranks of the four positive superclasses", f"{len(cand)} samples match the released top five")
        return
    p = P[cand[0]]
    rank = lambda s: int(sum(p[sc.index(t)] > p[sc.index(s)] for t in kb) + 1)
    rep.check("ScafScan rank of Xanthones / Triterpenoids / Flavonoids / Diterpenoids", ("4", "2", "7", "10"),
              tuple(rank(s) for s in ("Xanthones", "Triterpenoids", "Flavonoids", "Diterpenoids")))
    rep.check("P of Monoterpenoids (highest P)", "0.94", p[sc.index(MONO)])


# --------------------------------------------------------------------------------------------------------------------------
# Crude extracts

def crude_extracts(rel, rep, sc, scafscan_output):
    rep.head("Crude extracts: peak-list statistics (Table S2, first column; Table S3)")
    if not rel.has("crude_extract_peak_lists/summary.csv"):
        rep.skip("Table S2 and S3 values", "ScafScan_crude_extract_peak_lists.zip not found")
    else:
        stats = []
        for e in range(1, 21):
            r = rel.csv(f"crude_extract_peak_lists/E{e}/hsqc_peaks.csv")
            c = np.array([float(x["c"]) for x in r])
            h = np.array([float(x["h"]) for x in r])
            i = np.array([float(x["i"]) for x in r])
            li = np.log10(np.abs(i) / np.abs(i).max())
            stats.append({"n": len(c), "C<50": (c < 50).mean(), "C50-100": ((c >= 50) & (c < 100)).mean(),
                          "C100-160": ((c >= 100) & (c < 160)).mean(), "H<3": (h < 3).mean(), "H3-5.5": ((h >= 3) & (h < 5.5)).mean(),
                          "H>=5.5": (h >= 5.5).mean(), "range": li.max() - li.min(), "p10": np.percentile(li, 10), "neg": (i < 0).mean()})
        rep.check("peaks per extract, minimum / maximum", ("76", "279"), (min(s["n"] for s in stats), max(s["n"] for s in stats)))
        s2 = {"n": ("number of peaks", ("89", "124", "187")), "C<50": ("fraction with dC < 50", ("0.32", "0.49", "0.59")),
              "C50-100": ("fraction with dC 50-100", ("0.30", "0.38", "0.56")), "C100-160": ("fraction with dC 100-160", ("0.09", "0.11", "0.17")),
              "H<3": ("fraction with dH < 3", ("0.31", "0.52", "0.62")), "H3-5.5": ("fraction with dH 3-5.5", ("0.30", "0.38", "0.55")),
              "H>=5.5": ("fraction with dH >= 5.5", ("0.05", "0.10", "0.17")), "range": ("dynamic range (log10)", ("1.97", "2.17", "2.39")),
              "p10": ("10th percentile of log intensity", ("-2.36", "-2.13", "-1.90")), "neg": ("fraction of negative peaks", ("0.22", "0.29", "0.37"))}
        for k, (label, r) in s2.items():
            v = [s[k] for s in stats]
            rep.check(f"{label}: 10th percentile / median / 90th percentile", r, tuple(np.percentile(v, q) for q in (10, 50, 90)))

    rep.head("Crude extracts: nearest neighbours in P space (main text, descriptive)")
    rows = rel.csv("predictions/crude_extracts/scafscan_crude_extracts.csv")
    names = [r["sample"] for r in rows]
    X = matrices(rows, sc, "P|")
    # The original analysis held the extracts in another order; the permuted labels (and thus p) depend on that order.
    order = [names.index(e) for e in ORIGINAL_EXTRACT_ORDER]
    Xo = X[order]
    fam = np.array([FAMILY[names[i]] for i in order])
    # nearest neighbour = highest cosine similarity of the 36 P (the measure of the original analysis)
    U = Xo / np.linalg.norm(Xo, axis=1, keepdims=True)
    C = U @ U.T
    np.fill_diagonal(C, -np.inf)
    nn = C.argmax(1)
    hits = lambda f: int((f[nn] == f).sum())
    h0 = hits(fam)
    rng = np.random.default_rng(0)
    perm = np.array([hits(rng.permutation(fam)) for _ in range(10000)])
    rep.check("extracts whose nearest neighbour (cosine similarity of the 36 P) is in the same family", "9", h0)
    # p = fraction of 10,000 permutations of the family labels (numpy default_rng(0), original order) with at least the observed
    # count, as in the original analysis; the released P are those of the inference program with its impurity filter (Methods).
    # Monte Carlo standard error about 0.001 (1,000,000 permutations of another seed stream give 0.0142).
    rep.check("permutation p of the same-family count (10,000 permutations of the family labels, seed 0)", "0.014",
              float((perm >= h0).mean()))
    rep.missing("the same test for the library baseline (7 extracts, p = 0.073)", "the library-baseline scores of the 20 impurity-"
                "filtered crude-extract peak lists with the component library of the article (the released library differs)")

    rep.head("Crude extracts: released component library versus the library of the article (README, Zenodo README)")
    if not scafscan_output:
        rep.skip("mean / 95th percentile / maximum |dP|, top-ranked superclass, top-five overlap",
                 "run python -m scafscan on the 20 extracts and pass its scafscan_batch.json with --scafscan-output")
        return
    batch = {s["sample"]: s for s in json.load(open(scafscan_output, encoding="utf-8"))["samples"]}
    top5 = {s["sample"]: [x["superclass"] for x in s["top5"]] for s in rel.json("predictions/crude_extracts/scafscan_crude_extracts_top5.json")}
    missing = [n for n in names if n not in batch]
    if missing:
        rep.skip("comparison with the released predictions", f"samples missing from {scafscan_output}: {', '.join(missing)}")
        return
    d = np.concatenate([np.abs(X[k] - np.array([batch[n]["P_36"][s] for s in sc])) for k, n in enumerate(names)])
    rep.check("mean / 95th percentile / maximum |dP| over 20 x 36 values", ("0.005", "0.017", "0.110"), (d.mean(), np.percentile(d, 95), d.max()))
    rep.check("top-ranked superclass unchanged (of 20)", "20", sum(top5[n][0] == batch[n]["top5"][0]["superclass"] for n in names))
    rep.check("overlap of the five highest-ranked superclasses", "0.97",
              np.mean([len(set(top5[n]) & {x["superclass"] for x in batch[n]["top5"]}) / 5 for n in names]))


# --------------------------------------------------------------------------------------------------------------------------

def not_released(rep):
    rep.head("Other numbers that depend on data not distributed with the release")
    rep.missing("stage-1 and stage-2 results on the simulated validation set and the development set (Table S4 and the "
                "corresponding text)", "per-mixture predictions of the stage-1 networks and baselines (simulated mixtures; they "
                "can be regenerated with pipeline/ but need the in-house literature peak lists)")
    rep.missing("measured-deviation model and simulator comparison (Table 2, Section S1)",
                "HSQC peak lists reprocessed from the NP-MRD FIDs of the 228 reference compounds (rebuild with "
                "pipeline/build_reference_set.py and pipeline/estimate_deviation_model.py)")
    rep.missing("evidence-peak precision (43.0%, 95% CI 40.2-45.8%; 12.8% random; 8.3% strongest; differences 0.303 and 0.347; "
                "per-superclass precision)", "per (mixture, superclass) pair of the 501 pairs: number of evidence, random and "
                "strongest peaks and how many belong to compounds of the called superclass")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, help="folder with the Zenodo archives or the folders unpacked from them")
    ap.add_argument("--quick", action="store_true", help="skip the bootstrap confidence intervals")
    ap.add_argument("--scafscan-output", help="scafscan_batch.json of `python -m scafscan` on the 20 crude extracts")
    ap.add_argument("--json", help="write all rows and the list of numbers that cannot be recomputed to this JSON file")
    ap.add_argument("--strict", action="store_true", help="exit with status 1 if a recomputed value differs from the reported one")
    a = ap.parse_args(argv)
    t0 = time.time()
    rel = Release(a.data)
    for note in rel.md5_notes:
        print(note)
    sc = [k[2:] for k in rel.csv("predictions/crude_extracts/scafscan_crude_extracts.csv")[0] if k.startswith("P|")]
    rep = Report()
    boot = not a.quick
    locked_test(rel, rep)
    development_set(rel, rep)
    spike_in(rel, rep, boot)
    co_isolated_and_multi_scaffold(rel, rep, boot, sc)
    strategies(rel, rep, boot, sc)
    swertia(rel, rep, sc)
    crude_extracts(rel, rep, sc, a.scafscan_output)
    not_released(rep)
    print("\n=== Numbers that cannot be recomputed from the released files")
    for m in rep.not_recomputable:
        print(f"- [{m['section']}] {m['numbers']}.\n    Needed: {m['needed']}.")
    count = defaultdict(int)
    for r in rep.rows:
        count[r["status"]] += 1
    print(f"\nSummary: {count['match']} match, {count['last digit']} differ in the last digit, {count['DIFFERS']} differ, "
          f"{count['skipped'] + count['n/a']} skipped; {len(rep.not_recomputable)} groups of numbers cannot be recomputed "
          f"from the released files ({time.time() - t0:.0f} s{', bootstrap skipped' if a.quick else ''}).")
    if a.json:
        Path(a.json).write_text(json.dumps({"rows": rep.rows, "not_recomputable": rep.not_recomputable}, indent=1), encoding="utf-8")
    sys.exit(1 if a.strict and count["DIFFERS"] else 0)


if __name__ == "__main__":
    main()
