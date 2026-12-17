"""Deviation-aware simulator (stage 3).

DeviationModel.read(path) loads the measured-deviation model estimated on the estimation part of the reference set
(estimate_deviation_model.py). Predicted components receive paired shift deviations by carbon type, peak loss by carbon type and
intensity tertile, intensity dispersion, split CH2 signals and spurious peaks (number proportional to the number of CH-bearing
carbons); literature-derived components receive peak loss, intensity dispersion and spurious peaks; background receives peak loss
and intensity dispersion. With store_measured (MeasuredStore of the 73 high-confidence reference compounds), each component of a
superclass represented there is replaced by a measured component with probability p_measured (second stage-3 candidate).
library_scafscan() builds the extended library baseline (training store plus measured reference compounds)."""
import inputs
inputs.install()
import json

import numpy as np

import simulator as M
from simulator import SOLVENT_PEAKS, SOLVENTS, P_SOLVENTS, ComponentStore, Component

SOLVENT_GROUP = {"CD3OD": "CD3OD", "DMSO-d6": "DMSO-d6", "CDCl3": "CDCl3"}
CARBON_TYPE_NAMES = ["CH3", "CH2<100", "CH2>=100", "CH<100", "CH>=100"]
MIN_COUNT = 20


def carbon_type(dc, nh):
    nh = np.asarray(nh); dc = np.asarray(dc)
    return np.where(nh >= 3, 0, np.where(nh == 2, np.where(dc < 100, 1, 2), np.where(dc < 100, 3, 4))).astype(int)


def intensity_tertile(e):
    from scipy.stats import rankdata
    if len(e) == 1:
        return np.array([2])
    q = (rankdata(e) - 1) / (len(e) - 1)
    return np.minimum((q * 3).astype(int), 2)


class DeviationModel:
    def __init__(self, d):
        self.d = d
        all_ = [x for t in range(5) for x in d["deviation"][str(t)]]
        self.res = {t: np.array(d["deviation"][str(t)] if len(d["deviation"][str(t)]) >= MIN_COUNT else all_, dtype=float)
                    for t in range(5)}
        lf_all = [x for t in range(5) for x in d["log_f"][str(t)]]
        self.logf = {t: np.array(d["log_f"][str(t)] if len(d["log_f"][str(t)]) >= MIN_COUNT else lf_all, dtype=float)
                     for t in range(5)}
        self.p_loss = {(int(t), int(q)): v for t, qs in d["p_loss"].items() for q, v in qs.items()}
        self.pm = np.array([[self.p_loss.get((t, q), 0.0) for q in range(3)] for t in range(5)])
        self.p_split = {int(t): v for t, v in d["p_split"].items()}
        self.pt = np.array([self.p_split.get(t, 0.0) for t in range(5)])
        self.d_split = np.array(d["d_split"], dtype=float)
        self.k_spurious = {g: np.array(v, dtype=float) for g, v in d["k_spurious"].items()}
        self.r_spurious = {g: np.array(v, dtype=float) for g, v in d["r_spurious"].items()} if "r_spurious" in d else None
        self.spurious_peaks = {g: np.array(v, dtype=float).reshape(-1, 3) for g, v in d["spurious_peaks"].items()}

    @classmethod
    def read(cls, p):
        return cls(json.load(open(p, encoding="utf-8")))

    def group(self, solv):
        g = SOLVENT_GROUP.get(solv, "all_")
        return g if g in self.k_spurious and len(self.k_spurious[g]) >= MIN_COUNT else "all_"


def _draw(rng, pool, n):
    return pool[rng.integers(len(pool), size=n)]


def _spurious_peaks(rng, MH, solv, m, imax):
    group = MH.group(solv)
    if MH.r_spurious is not None:
        r = MH.r_spurious[group][rng.integers(len(MH.r_spurious[group]))]
        k = int(np.floor(r * m + rng.random()))
    else:
        k = int(MH.k_spurious[group][rng.integers(len(MH.k_spurious[group]))])
    pool = MH.spurious_peaks.get(group)
    if k <= 0 or pool is None or not len(pool):
        return None
    x = _draw(rng, pool, k)
    return np.stack([x[:, 0], x[:, 1], imax * 10 ** x[:, 2], rng.choice([-1.0, 1.0], k)], 1)


def _loss_intensity(rng, MH, t, e):
    q = intensity_tertile(e)
    keep = rng.random(len(t)) >= MH.pm[t, q]
    if not keep.any():
        keep[np.argmax(e)] = True
    idx = np.flatnonzero(keep)
    lf = np.empty(len(idx))
    for ty in np.unique(t[idx]):
        s = t[idx] == ty
        lf[s] = _draw(rng, MH.logf[int(ty)], int(s.sum()))
    return idx, lf


def component_peaks_deviation(rng, g, solv, MH, spurious_peaks=True):
    g = np.asarray(g, dtype=np.float64)
    c, h, nh, nc = g[:, 0], g[:, 1], g[:, 2], g[:, 3]
    t = carbon_type(c, nh); e = nh * nc
    idx, lf = _loss_intensity(rng, MH, t, e)
    comp_info = t[idx]; dC = np.empty(len(idx)); dH = np.empty(len(idx))
    for ty in np.unique(comp_info):
        s = comp_info == ty
        r = _draw(rng, MH.res[int(ty)], int(s.sum())); dC[s] = r[:, 0]; dH[s] = r[:, 1]
    cc_, mix_ = c[idx] + dC, h[idx] + dH
    I = e[idx] * np.exp(lf); sign = np.where(nh[idx] == 2, -1.0, 1.0)
    out = [None]
    sp = (nh[idx] == 2) & (rng.random(len(idx)) < MH.pt[comp_info])
    if sp.any() and len(MH.d_split):
        d = _draw(rng, MH.d_split, int(sp.sum())) * rng.choice([-1.0, 1.0], int(sp.sum()))
        I[sp] /= 2
        out.append(np.stack([cc_[sp] + rng.normal(0, 0.05, int(sp.sum())), mix_[sp] + d, I[sp], sign[sp]], 1))
    out[0] = np.stack([cc_, mix_, I, sign], 1)
    a = np.concatenate(out)
    if spurious_peaks:
        x = _spurious_peaks(rng, MH, solv, len(g), a[:, 2].max())
        if x is not None:
            a = np.concatenate([a, x])
    return a


def shift_table_deviation(rng, lit, solv, MH):
    a = np.asarray(lit, dtype=np.float64); nh = a[:, 2]
    c_round = np.round(a[:, 0], 1)
    u, inv, cnt = np.unique(c_round, return_inverse=True, return_counts=True)
    nh_d = np.where((nh == 2) & (cnt[inv] == 2), 1, nh)
    t = carbon_type(a[:, 0], nh)
    idx, lf = _loss_intensity(rng, MH, t, np.maximum(nh_d, 1e-3))
    I = nh_d[idx] * np.exp(lf); sign = np.where(nh[idx] == 2, -1.0, 1.0)
    out = np.stack([a[idx, 0] + rng.normal(0, 0.15, len(idx)), a[idx, 1] + rng.normal(0, 0.01, len(idx)), I, sign], 1)
    x = _spurious_peaks(rng, MH, solv, len(u), out[:, 2].max())
    return out if x is None else np.concatenate([out, x])


def background_deviation(rng, g, cc, MH):
    g = np.asarray(g, dtype=np.float64)
    t = carbon_type(g[:, 0], g[:, 2]); e = g[:, 2] * g[:, 3]
    idx, lf = _loss_intensity(rng, MH, t, e)
    return np.stack([g[idx, 0] + rng.normal(0, 0.5, len(idx)), g[idx, 1] + rng.normal(0, 0.05, len(idx)),
                     e[idx] * cc * np.exp(lf), np.where(g[idx, 2] == 2, -1.0, 1.0)], 1)


class MeasuredStore:

    def __init__(self, ds):
        self.ds = ds; self.by_superclass = {}
        for i, comp in enumerate(ds):
            self.by_superclass.setdefault(comp.sc, []).append(i)

    @classmethod
    def from_reference(cls, p, part="train"):
        ds = []
        for l in open(p, encoding="utf-8"):
            d = json.loads(l)
            n = d.get("nafm") or {}
            if d.get("excluded") or d.get("part") != part or n.get("confidence") != "high":
                continue
            a = np.array([[x[0], x[1], max(x[2], 1e-6), 0.0] for x in d["peaks_measured"]], dtype=np.float32)
            ds.append(Component(id=d["npid"], sc=n["super_class"], pw=n["pathway"], cl=n["class"], lit=a, gnn={},
                                source_solvent=d["solv_gnn"], measured=True))
        return cls(ds)


def library_scafscan(store_train, store_measured, class_list):
    from library_baseline import LibraryBaseline
    return LibraryBaseline(ComponentStore(list(store_train.ds) + list(store_measured.ds)), class_list)


def simulate_mixture_deviation(rng, store, background, MH, vocabulary=None, config=None, store_measured=None):
    cf = {"k_min": 2, "k_max": 30, "k_median": 14, "p_background": 0.7, "p_lit": 0.5, "p_edited": 0.8, "p_flip_sign": 0.18,
          "p_solvent_peak": 0.5, "threshold_min": 60, "threshold_max": 800, "drop_max": 0.0, "offset_c": 0.3, "offset_h": 0.03,
          "merge_c": 0.3, "merge_h": 0.02, "solvent": None,
          "p_background_group": {"lipid": 0.6, "sugar": 0.9, "choline": 0.4, "amino_acid": 0.4, "organic_acid": 0.3}, "background_conc_sd": 1.3,
          "p_measured": 0.3}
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
    n_background = 0
    if background is not None and rng.random() < cf["p_background"]:
        cmax = conc.max()
        for nh_, p in cf["p_background_group"].items():
            if rng.random() < p:
                for j in rng.choice(background.by_group[nh_], size=min(len(background.by_group[nh_]), rng.integers(1, 4)), replace=False):
                    g = background.ds[j]["hsqc_gnn"].get(solv) or []
                    if not g:
                        continue
                    a = background_deviation(rng, g, cmax * rng.lognormal(0, cf["background_conc_sd"]), MH)
                    all_peaks.append(a); owner.append(np.full(len(a), -1 - n_background)); n_background += 1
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
        strongest_idx = np.argsort(-D[:, 2])[:3]
        mix = D[rng.choice(strongest_idx, nz), 1] + rng.normal(0, 0.005, nz)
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
            "n_measured": int(sum(comp.measured for comp in comps))}
