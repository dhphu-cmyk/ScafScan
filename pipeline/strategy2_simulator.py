"""Simulator of retraining strategy 2: the deviation-aware simulator with the measured primary-metabolite background.
"""
import inputs
inputs.install()
import json

import numpy as np

from simulator import SOLVENT_PEAKS, SOLVENTS, ROOT, P_SOLVENTS
from simulator_deviation import _loss_intensity, shift_table_deviation, component_peaks_deviation, carbon_type, background_deviation

POLAR_GROUPS = {"sugar", "amino_acid", "organic_acid"}
SOLVENT_TRANSFER = {("D2O", "DMSO-d6"): (-0.235, 0.08, -0.43, 0.8), ("D2O", "CD3OD"): (-0.05, 0.05, 0.38, 0.6),
          ("CD3OD", "DMSO-d6"): (-0.185, 0.08, -0.81, 0.8), ("DMSO-d6", "CD3OD"): (0.185, 0.08, 0.81, 0.8)}
ADD_ION = (0.12, 1.5)
CF_STRATEGY2 = {"k_min": 2, "k_max": 30, "k_median": 14, "p_background": 0.8, "p_lit": 0.5, "p_edited": 0.8, "p_flip_sign": 0.18,
          "p_solvent_peak": 0.5, "threshold_min": 60, "threshold_max": 800, "drop_max": 0.0, "offset_c": 0.3, "offset_h": 0.03,
          "merge_c": 0.3, "merge_h": 0.02, "solvent": None,
          "p_background_group": {"lipid": 0.6, "sugar": 0.95, "choline": 0.4, "amino_acid": 0.5, "organic_acid": 0.5}, "background_conc_sd": 1.3,
          "p_measured": 0.3, "positive_max": 5, "positive_f_min": 0.05, "positive_f_max": 0.8, "anomer_concentration": 10.0,
          "background_sd_c": 0.3, "background_sd_h": 0.02}


class BackgroundStrategy2:
    def __init__(self, p=None):
        p = p or ROOT / "store/primary_background_strategy2.jsonl"
        self.ds = [json.loads(l) for l in open(p, encoding="utf-8")]
        self.by_group = {}
        for i, d in enumerate(self.ds):
            self.by_group.setdefault(d["background_group"], []).append(i)
        self.w = {}
        for nh, idx in self.by_group.items():
            w = np.array([float(self.ds[i].get("weights", 1.0)) for i in idx]); self.w[nh] = w / w.sum()


def peaks_background_strategy2(rng, compounds, solv, cc, MH, cf):
    form = [d for d in compounds["form"] if d["hsqc"].get(solv)]
    if not form:
        return None
    r = np.array([max(float(d["fraction"].get(solv, d["fraction"].get("default", 1.0))), 1e-3) for d in form]); r = r / r.sum()
    if len(r) > 1:
        r = rng.dirichlet(r * cf["anomer_concentration"])
    offset = {}
    for d in form:
        for s in set(d.get("transferred_from", {}).get(solv) or []):
            if s and s not in offset:
                nets_, sh_, mc_, sc_ = SOLVENT_TRANSFER[(s, solv)]
                if compounds.get("background_group") in ("amino_acid", "organic_acid") and s == "D2O":
                    sh_ = float(np.hypot(sh_, ADD_ION[0])); sc_ = float(np.hypot(sc_, ADD_ION[1]))
                offset[s] = (rng.normal(nets_, sh_), rng.normal(mc_, sc_))
    out = []
    for d, ri in zip(form, r):
        g = np.asarray(d["hsqc"][solv], dtype=np.float64)
        src = d.get("transferred_from", {}).get(solv) or [None] * len(g)
        oh = np.array([offset[s][0] if s else 0.0 for s in src]); oc = np.array([offset[s][1] if s else 0.0 for s in src])
        nh_c = g[:, 3]; t = carbon_type(g[:, 0], nh_c); e = np.maximum(g[:, 2], 1e-3)
        idx, lf = _loss_intensity(rng, MH, t, e)
        out.append(np.stack([g[idx, 0] + oc[idx] + rng.normal(0, cf["background_sd_c"], len(idx)),
                             g[idx, 1] + oh[idx] + rng.normal(0, cf["background_sd_h"], len(idx)),
                             e[idx] * cc * ri * np.exp(lf), np.where(nh_c[idx] == 2, -1.0, 1.0)], 1))
    return np.concatenate(out)


def simulate_mixture_strategy2(rng, store, background, MH, vocabulary=None, config=None, store_measured=None):
    cf = dict(CF_STRATEGY2)
    if config:
        cf.update(config)
    solv = cf["solvent"] or rng.choice(SOLVENTS, p=P_SOLVENTS)
    K = int(np.clip(round(rng.lognormal(np.log(cf["k_median"]), 0.5)), cf["k_min"], min(cf["k_max"], len(store.ds))))
    by_sc = {}
    for i, comp in enumerate(store.ds):
        by_sc.setdefault(comp.sc, []).append(i)
    cls_name = list(by_sc)
    w = np.array([len(by_sc[s]) for s in cls_name], float) ** 0.5; w /= w.sum()
    select = set()
    while len(select) < K:
        s = cls_name[rng.choice(len(cls_name), p=w)]
        select.add(by_sc[s][rng.integers(len(by_sc[s]))])
    comps = [store.ds[i] for i in select]
    if store_measured is not None:
        for k, comp in enumerate(comps):
            cand = store_measured.by_superclass.get(comp.sc)
            if cand and rng.random() < cf["p_measured"]:
                comps[k] = store_measured.ds[cand[rng.integers(len(cand))]]
    conc = rng.lognormal(0, 1.2, K)
    for j in rng.choice(K, size=min(K, rng.integers(1, 4)), replace=False):
        conc[j] *= rng.uniform(3, 20)
    all_peaks, owner, comp_info = [], [], []
    for k, (comp, cc) in enumerate(zip(comps, conc)):
        if comp.measured:
            a = comp.lit
            I = np.maximum(a[:, 2], 1e-3); I = I / I.max()
            a = np.stack([a[:, 0], a[:, 1], I, a[:, 3]], 1).astype(np.float64)
        elif comp.lit is not None and rng.random() < cf["p_lit"]:
            a = shift_table_deviation(rng, comp.lit, solv, MH)
        else:
            g = comp.gnn.get(solv)
            if g is None:
                g = next(iter(comp.gnn.values()))
            a = component_peaks_deviation(rng, g, solv, MH)
        a[:, 2] *= cc
        all_peaks.append(a); owner.append(np.full(len(a), k)); comp_info.append([comp.id, float(cc), 0])
    n_background, f_sugar, name_background = 0, 0.0, []
    if background is not None and rng.random() < cf["p_background"]:
        cmax, S = conc.max(), conc.sum()
        for nh_, p in cf["p_background_group"].items():
            if nh_ not in background.by_group or rng.random() >= p:
                continue
            if solv == "CDCl3" and nh_ in POLAR_GROUPS:
                continue
            pool = background.by_group[nh_]
            if nh_ == "sugar":
                n = int(rng.integers(1, cf["positive_max"] + 1))
                js = rng.choice(pool, size=min(n, len(pool)), replace=False, p=background.w[nh_])
                f_sugar = float(rng.uniform(cf["positive_f_min"], cf["positive_f_max"]))
                ccs = f_sugar / (1 - f_sugar) * S * rng.dirichlet(np.ones(len(js)))
            else:
                js = rng.choice(pool, size=min(len(pool), rng.integers(1, 4)), replace=False)
                ccs = cmax * rng.lognormal(0, cf["background_conc_sd"], len(js))
            for j, cc in zip(js, ccs):
                d = background.ds[j]
                if d.get("kind") == "scafscan":
                    g = d["hsqc_gnn"].get(solv) or []
                    a = background_deviation(rng, g, cc, MH) if g else None
                else:
                    a = peaks_background_strategy2(rng, d, solv, cc, MH, cf)
                if a is None or not len(a):
                    continue
                all_peaks.append(a); owner.append(np.full(len(a), -1 - n_background)); n_background += 1; name_background.append(d["name"])
    D = np.concatenate(all_peaks).astype(np.float64); C = np.concatenate(owner)
    D[:, 0] += rng.normal(0, cf["offset_c"]); D[:, 1] += rng.normal(0, cf["offset_h"])
    o = np.argsort(-D[:, 2]); D, C = D[o], C[o]
    keep = []; contrib = {}
    gc, gh = cf["merge_c"], cf["merge_h"]
    pos = np.zeros((0, 2))
    for r in range(len(D)):
        if len(pos):
            m = np.where((np.abs(pos[:, 0] - D[r, 0]) <= gc) & (np.abs(pos[:, 1] - D[r, 1]) <= gh))[0]
            if len(m):
                q = keep[m[0]]
                D[q, 2] += D[r, 2] * (1 if np.sign(D[q, 3]) == np.sign(D[r, 3]) else -1)
                contrib[q][C[r]] = contrib[q].get(C[r], 0) + D[r, 2]
                continue
        keep.append(r); contrib[r] = {C[r]: D[r, 2]}; pos = np.vstack([pos, D[r, :2]])
    D = D[keep]; contrib = [contrib[r] for r in keep]
    D[:, 2] = np.abs(D[:, 2])
    threshold = D[:, 2].max() / np.exp(rng.uniform(np.log(cf["threshold_min"]), np.log(cf["threshold_max"])))
    kept = D[:, 2] >= threshold
    kept &= rng.random(len(D)) >= rng.uniform(0, cf["drop_max"])
    kept[np.argmax(D[:, 2])] = True
    D = D[kept]; contrib = [x for x, k in zip(contrib, kept) if k]
    edited = rng.random() < cf["p_edited"]
    if edited:
        flip = rng.random(len(D)) < cf["p_flip_sign"] * 0.3
        sign = np.where(D[:, 3] == 0, 0, np.sign(D[:, 3]) * np.where(flip, -1, 1))
        has_sign = (D[:, 3] != 0).astype(float)
    else:
        sign = np.zeros(len(D)); has_sign = np.zeros(len(D))
    Imax = D[:, 2].max()
    out = [np.stack([D[:, 0], D[:, 1], np.log10(D[:, 2] / Imax), sign, has_sign], 1)]
    if rng.random() < cf["p_solvent_peak"] and solv in SOLVENT_PEAKS:
        c0, h0 = SOLVENT_PEAKS[solv]
        out.append(np.array([[c0, h0, np.log10(rng.uniform(0.01, 0.5)), (1 if edited else 0), float(edited)]]))
    nz = rng.poisson(3)
    if nz:
        shard = np.argsort(-D[:, 2])[:3]
        mix = D[rng.choice(shard, nz), 1] + rng.normal(0, 0.005, nz)
        cc_ = rng.uniform(10, 160, nz)
        out.append(np.stack([cc_, mix, np.log10(rng.uniform(0.003, 0.03, nz)), np.where(edited, rng.choice([-1, 1], nz), 0),
                             np.full(nz, float(edited))], 1))
    peaks = np.concatenate(out).astype(np.float32)
    counts = np.zeros(len(comps))
    for x in contrib:
        total = sum(x.values())
        for k, v in x.items():
            if k >= 0 and v >= 0.3 * total:
                counts[k] += 1
    for k in range(len(comps)):
        comp_info[k][2] = int(counts[k])
    label_vectors = {"sc": {}, "pw": {}, "cl": {}}
    for k, comp in enumerate(comps):
        for key, v in (("sc", comp.sc), ("pw", comp.pw), ("cl", comp.cl)):
            label_vectors[key][v] = label_vectors[key].get(v, 0) + counts[k]
    share = {}
    for x in contrib:
        for k, v in x.items():
            key = comps[k].sc if k >= 0 else "background"
            share[key] = share.get(key, 0) + v
    total = sum(share.values()) or 1
    return {"peaks": peaks, "solvent": solv, "edited": edited,
            "sc": sorted(k for k, v in label_vectors["sc"].items() if v >= 3), "pw": sorted(k for k, v in label_vectors["pw"].items() if v >= 3),
            "cl": sorted(k for k, v in label_vectors["cl"].items() if v >= 3),
            "share_sc": {k: v / total for k, v in share.items()}, "components": comp_info, "n_background": n_background,
            "n_measured": int(sum(comp.measured for comp in comps)), "f_sugar": f_sugar, "name_background": name_background}
