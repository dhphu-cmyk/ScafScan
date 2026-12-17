"""Impurity filter applied before inference.

Shifts of residual solvents and common laboratory impurities: Fulmer et al., Organometallics 2010, 29, 2176
(doi:10.1021/om100106e), Tables 1 and 2. Poly(ethylene glycol) (PEG): in-house observation.
Two levels: "remove" (peak dropped before inference) and "mark" (peak kept and only listed, because it can belong to a real
constituent: acyl chains, acetyl groups). Two modes: "pure" (isolated compounds: PEG removed) and "crude" (extracts and fractions:
PEG only marked). Ethanol and ethyl acetate CH3 peaks are removed only when the CH2-O anchor peak of the same impurity is present.
Water t1 streak: a column of at least four peaks within ±0.015 ppm δH, spanning at least 60 ppm δC, within ±0.15 ppm of the water
δH → the whole column is removed.
"""
import numpy as np

SOLVENT_KEY = {"DMSO": "DMSO", "DMSO-d6": "DMSO", "CDCl3": "CDCl3", "acetone": "acetone", "Acetone-d6": "acetone", "CD3OD": "CD3OD"}
# per solvent: residual solvent (dH, dC), water dH, impurities (name, dH, dC, level, anchor group)
TABLE = {
    "DMSO": {"solvent": (2.50, 39.52), "water": 3.33,
             "impurities": [("acetone", 2.09, 30.56, "remove", None), ("methanol", 3.16, 48.59, "remove", None),
                            ("ethanol CH2", 3.44, 56.07, "remove", "etoh"), ("ethanol CH3", 1.06, 18.51, "remove", "etoh*"),
                            ("EtOAc CH2", 4.03, 59.74, "remove", "etoac"), ("EtOAc CH3", 1.17, 14.40, "remove", "etoac*"),
                            ("EtOAc CH3CO", 1.99, 20.68, "mark", None), ("CH2Cl2", 5.76, 54.84, "remove", None),
                            ("CHCl3", 8.32, 79.16, "remove", None), ("TMS", 0.00, 0.0, "remove", None),
                            ("silicone grease", -0.06, 1.2, "remove", None), ("acetic acid CH3", 1.91, 20.95, "mark", None),
                            ("hexane/grease CH3", 0.86, 13.88, "mark", None), ("hexane CH2", 1.25, 22.05, "mark", None),
                            ("hexane CH2", 1.25, 30.95, "mark", None), ("grease CH2", 1.24, 29.5, "mark", None),
                            ("PEG (in-house)", 3.50, 69.8, "peg", None)]},
    "CDCl3": {"solvent": (7.26, 77.16), "water": 1.56,
              "impurities": [("acetone", 2.17, 30.92, "remove", None), ("methanol", 3.49, 50.41, "remove", None),
                             ("ethanol CH2", 3.72, 58.28, "remove", "etoh"), ("ethanol CH3", 1.25, 18.41, "remove", "etoh*"),
                             ("EtOAc CH2", 4.12, 60.49, "remove", "etoac"), ("EtOAc CH3", 1.26, 14.19, "remove", "etoac*"),
                             ("EtOAc CH3CO", 2.05, 21.04, "mark", None), ("CH2Cl2", 5.30, 53.52, "remove", None),
                             ("TMS", 0.00, 0.0, "remove", None), ("silicone grease", 0.07, 1.19, "remove", None),
                             ("acetic acid CH3", 2.10, 20.81, "mark", None), ("hexane/grease CH3", 0.88, 14.14, "mark", None),
                             ("hexane CH2", 1.26, 22.70, "mark", None), ("hexane CH2", 1.26, 31.64, "mark", None),
                             ("grease CH2", 1.25, 29.71, "mark", None), ("PEG (CDCl3)", 3.64, 70.6, "peg", None)]},
    "acetone": {"solvent": (2.05, 29.84), "water": 2.84,
                "impurities": [("methanol", 3.31, 49.77, "remove", None), ("ethanol CH2", 3.57, 57.72, "remove", "etoh"),
                               ("ethanol CH3", 1.12, 18.89, "remove", "etoh*"), ("EtOAc CH2", 4.05, 60.56, "remove", "etoac"),
                               ("EtOAc CH3", 1.20, 14.50, "remove", "etoac*"), ("EtOAc CH3CO", 1.97, 20.83, "mark", None),
                               ("CH2Cl2", 5.63, 54.95, "remove", None), ("CHCl3", 8.02, 79.19, "remove", None),
                               ("TMS", 0.00, 0.0, "remove", None), ("silicone grease", 0.13, 1.40, "remove", None),
                               ("acetic acid CH3", 1.96, 20.51, "mark", None), ("hexane/grease CH3", 0.88, 14.34, "mark", None),
                               ("hexane CH2", 1.28, 23.28, "mark", None), ("hexane CH2", 1.28, 32.30, "mark", None),
                               ("grease CH2", 1.29, 30.0, "mark", None)]},
    "CD3OD": {"solvent": (3.31, 49.00), "water": 4.87,
              "impurities": [("acetone", 2.15, 30.67, "remove", None), ("ethanol CH2", 3.60, 58.26, "remove", "etoh"),
                             ("ethanol CH3", 1.19, 18.40, "remove", "etoh*"), ("EtOAc CH2", 4.09, 61.50, "remove", "etoac"),
                             ("EtOAc CH3", 1.24, 14.49, "remove", "etoac*"), ("EtOAc CH3CO", 2.01, 20.88, "mark", None),
                             ("CH2Cl2", 5.49, 54.78, "remove", None), ("CHCl3", 7.90, 79.44, "remove", None),
                             ("TMS", 0.00, 0.0, "remove", None), ("silicone grease", 0.10, 2.10, "remove", None),
                             ("acetic acid CH3", 1.99, 20.56, "mark", None), ("hexane/grease CH3", 0.90, 14.45, "mark", None),
                             ("hexane CH2", 1.29, 23.68, "mark", None), ("hexane CH2", 1.29, 32.73, "mark", None),
                             ("grease CH2", 1.29, 30.0, "mark", None)]},
}
TOL_H, TOL_C = 0.03, 0.6


def _match(h, c, th, tc):
    return abs(h - th) <= TOL_H and abs(c - tc) <= TOL_C


def filter_hsqc(rows, solvent, mode="crude"):
    """rows = [(δH, δC, I)] → (kept indices, {index: reason} removed, {index: reason} marked only)."""
    b = TABLE[SOLVENT_KEY[solvent]]
    removed, marked = {}, {}
    for i, (h, c, _) in enumerate(rows):
        if abs(h - b["solvent"][0]) <= 0.05 and abs(c - b["solvent"][1]) <= 1.2:
            removed[i] = "residual solvent"
    anchor = {"etoh": any(_match(h, c, t[1], t[2]) for h, c, _ in rows for t in b["impurities"] if t[4] == "etoh"),
              "etoac": any(_match(h, c, t[1], t[2]) for h, c, _ in rows for t in b["impurities"] if t[4] == "etoac")}
    for i, (h, c, _) in enumerate(rows):
        if i in removed:
            continue
        for name, th, tc, level, group in b["impurities"]:
            if not _match(h, c, th, tc):
                continue
            if group and not anchor[group.rstrip("*")]:
                marked[i] = name + " (no anchor peak)"; break
            if level == "remove" or (level == "peg" and mode == "pure"):
                removed[i] = name
            else:
                marked[i] = name
            break
    H = np.array([r[0] for r in rows]); C = np.array([r[1] for r in rows])
    for i in np.argsort(H):
        col = np.where(np.abs(H - H[i]) <= 0.015)[0]
        if len(col) >= 4 and C[col].max() - C[col].min() >= 60 and abs(np.median(H[col]) - b["water"]) <= 0.15:
            for k in col:
                removed.setdefault(int(k), "water t1 streak")
    kept = [i for i in range(len(rows)) if i not in removed]
    return kept, removed, {k: v for k, v in marked.items() if k not in removed}
