"""Simulator of retraining strategy 1: the deviation-aware simulator extended with HSQC-Atlas components (measured peak lists).
"""
import inputs
inputs.install()
import gzip, json, math
from pathlib import Path

import numpy as np

from simulator import SOLVENT_PEAKS, SOLVENTS, ROOT, P_SOLVENTS, ComponentStore, Background, _component_peaks
from simulator_deviation import shift_table_deviation, component_peaks_deviation, background_deviation

STRATEGY1 = ROOT / "hsqc_atlas" / "strategy1"
SETS_DIR = -10 ** 6


class TP3:
    __slots__ = ("id", "sc", "pw", "cl", "lit", "gnn", "source_solvent", "measured", "m")

    def __init__(self, **k):
        for a in self.__slots__:
            setattr(self, a, k.get(a))


def start_tp(comp, m=None, lit=None):
    g = comp.gnn or {}
    if m is None:
        m = len(next(iter(g.values()))) if g else (len(comp.lit) if comp.lit is not None else 1)
    return TP3(id=comp.id, sc=comp.sc, pw=comp.pw, cl=comp.cl, lit=comp.lit if lit is None else lit, gnn=g, source_solvent=comp.source_solvent,
               measured=comp.measured, m=int(m))


def store_strategy1(part, atlas=True):
    store = ComponentStore.from_store(part)
    assigned = {}
    p = STRATEGY1 / "store_assign_lit.jsonl"
    if atlas and p.exists():
        for l in open(p, encoding="utf-8"):
            d = json.loads(l); assigned[d["inchikey_first_block"]] = np.array(d["lit"], dtype=np.float32)
    ds = [start_tp(t, lit=assigned.get(t.id) if t.lit is None else None) for t in store.ds]
    if atlas:
        for l in open(STRATEGY1 / "atlas_components.jsonl", encoding="utf-8"):
            d = json.loads(l)
            if d["part"] != part:
                continue
            ds.append(TP3(id=d["id"], sc=d["sc"], pw=d["pw"], cl=d["cl"], lit=np.array(d["lit"], dtype=np.float32), gnn={},
                          source_solvent=d.get("source_solvent"), measured=False, m=int(d["m"] or len(d["lit"]))))
    return ComponentStore(ds)


def store_lit(p):
    ds = []
    for l in open(p, encoding="utf-8"):
        d = json.loads(l)
        ds.append(TP3(id=d["id"], sc=d["sc"], pw=d["pw"], cl=d["cl"], lit=np.array(d["lit"], dtype=np.float32), gnn={},
                      source_solvent=d.get("source_solvent"), measured=False, m=int(d["m"] or len(d["lit"]))))
    return ComponentStore(ds)


def store_external_strategy1(part, m_json):
    m = json.load(open(m_json, encoding="utf-8"))
    return ComponentStore([start_tp(t, m=m.get(t.id) or len(t.lit)) for t in ComponentStore.from_external(part).ds])


class MeasuredStore:
    def __init__(self, ds):
        self.ds = ds; self.by_superclass = {}
        for i, comp in enumerate(ds):
            self.by_superclass.setdefault(comp.sc, []).append(i)

    @classmethod
    def from_reference(cls, p, part="train"):
        ds = []
        for l in open(p, encoding="utf-8"):
            d = json.loads(l); n = d.get("nafm") or {}
            if d.get("excluded") or d.get("part") != part or n.get("confidence") != "high":
                continue
            a = np.array([[x[0], x[1], max(x[2], 1e-6), 0.0] for x in d["peaks_measured"]], dtype=np.float32)
            ds.append(TP3(id=d["npid"], sc=n["super_class"], pw=n["pathway"], cl=n["class"], lit=a, gnn={}, source_solvent=d["solv_gnn"],
                          measured=True, m=len(d.get("peaks_gnn") or []) or len(a)))
        return cls(ds)


def store_measured_strategy1(p):
    return MeasuredStore.from_reference(p)


class BackgroundStrategy1(Background):
    def __init__(self):
        super().__init__()
        nf = json.load(open(STRATEGY1 / "background_nafm.json", encoding="utf-8"))
        self.label_vectors = [nf[d["name"]] for d in self.ds]


def library_strategy1(store_train, store_measured, class_list):
    from library_baseline import LibraryBaseline
    return LibraryBaseline(ComponentStore(list(store_train.ds) + list(store_measured.ds)), class_list)


def _threshold(m):
    return min(3, math.ceil(max(int(m or 1), 1) / 2))


def label_strategy1(contrib, comps, background_label):
    counts = {}
    for x in contrib:
        total = sum(x.values())
        for k, v in x.items():
            if v >= 0.3 * total:
                counts[k] = counts.get(k, 0) + 1
    new = {"sc": set(), "pw": set(), "cl": set()}
    for k, comp in enumerate(comps):
        if counts.get(k, 0) >= _threshold(comp.m):
            new["sc"].add(comp.sc); new["pw"].add(comp.pw); new["cl"].add(comp.cl)
    for j, nn in enumerate(background_label):
        if nn.get("sc") and counts.get(-1 - j, 0) >= _threshold(nn.get("m")):
            new["sc"].add(nn["sc"]); new["pw"].add(nn["pw"]); new["cl"].add(nn["cl"])
    old = {"sc": {}, "pw": {}, "cl": {}}
    for k, comp in enumerate(comps):
        for key, v in (("sc", comp.sc), ("pw", comp.pw), ("cl", comp.cl)):
            old[key][v] = old[key].get(v, 0) + counts.get(k, 0)
    share = {}
    for x in contrib:
        for k, v in x.items():
            key = comps[k].sc if k >= 0 else ("background" if k == SETS_DIR else (background_label[-1 - k].get("sc") or "other_background"))
            share[key] = share.get(key, 0) + v
    total = sum(share.values()) or 1
    out = {k: sorted(x for x in v if x) for k, v in new.items()}
    out.update({k + "_old": sorted(x for x, n in v.items() if n >= 3) for k, v in old.items()})
    out["share_sc"] = {k: v / total for k, v in share.items()}
    out["count_peaks"] = [int(counts.get(k, 0)) for k in range(len(comps))]
    return out


def _finalize(rng, cf, solv, D, C):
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
    return np.concatenate(out).astype(np.float32), contrib, edited


def _select_components(rng, store, K):
    by_sc = {}
    for i, comp in enumerate(store.ds):
        by_sc.setdefault(comp.sc, []).append(i)
    cls_name = list(by_sc)
    w = np.array([len(by_sc[s]) for s in cls_name], float) ** 0.5; w /= w.sum()
    select = set()
    while len(select) < K:
        s = cls_name[rng.choice(len(cls_name), p=w)]
        select.add(by_sc[s][rng.integers(len(by_sc[s]))])
    return list(select)


CF_INITIAL = {"k_min": 2, "k_max": 30, "k_median": 14, "p_background": 0.7, "p_lit": 0.5, "p_edited": 0.8, "p_flip_sign": 0.18,
         "p_solvent_peak": 0.5, "threshold_min": 60, "threshold_max": 800, "drop_max": 0.15, "offset_c": 0.3, "offset_h": 0.03,
         "merge_c": 0.3, "merge_h": 0.02, "solvent": None, "p_split_ch2": 0.1,
         "p_background_group": {"lipid": 0.6, "sugar": 0.9, "choline": 0.4, "amino_acid": 0.4, "organic_acid": 0.3}, "background_conc_sd": 1.3,
         "gnn_sd_c": 0.8, "gnn_sd_h": 0.12}


def simulate_mixture_initial(rng, store, background, config=None):
    cf = dict(CF_INITIAL)
    if config:
        cf.update(config)
    solv = cf["solvent"] or rng.choice(SOLVENTS, p=P_SOLVENTS)
    K = int(np.clip(round(rng.lognormal(np.log(cf["k_median"]), 0.5)), cf["k_min"], min(cf["k_max"], len(store.ds))))
    select = _select_components(rng, store, K)
    conc = rng.lognormal(0, 1.2, K)
    for j in rng.choice(K, size=min(K, rng.integers(1, 4)), replace=False):
        conc[j] *= rng.uniform(3, 20)
    all_peaks, owner, comp_info, comps = [], [], [], []
    for k, (i, cc) in enumerate(zip(select, conc)):
        comp = store.ds[i]; comps.append(comp)
        a, _ = _component_peaks(rng, comp, solv, cf["p_lit"], cf["p_split_ch2"], cf["gnn_sd_c"], cf["gnn_sd_h"])
        a[:, 2] *= cc
        all_peaks.append(a); owner.append(np.full(len(a), k)); comp_info.append([comp.id, float(cc), 0])
    n_background = 0; background_label = []
    if rng.random() < cf["p_background"]:
        cmax = conc.max()
        for nh, p in cf["p_background_group"].items():
            if rng.random() < p:
                for j in rng.choice(background.by_group[nh], size=min(len(background.by_group[nh]), rng.integers(1, 4)), replace=False):
                    g = background.ds[j]["hsqc_gnn"].get(solv) or []
                    if not g:
                        continue
                    g = np.array(g, dtype=np.float32)
                    cc = cmax * rng.lognormal(0, cf["background_conc_sd"])
                    a = np.stack([g[:, 0] + rng.normal(0, 0.5, len(g)), g[:, 1] + rng.normal(0, 0.05, len(g)),
                                  g[:, 2] * g[:, 3] * cc * rng.uniform(0.5, 1.5, len(g)), np.where(g[:, 2] == 2, -1.0, 1.0)], 1)
                    all_peaks.append(a); owner.append(np.full(len(a), -1 - n_background)); n_background += 1; background_label.append(background.label_vectors[j])
    D = np.concatenate(all_peaks).astype(np.float64); C = np.concatenate(owner)
    peaks, contrib, edited = _finalize(rng, cf, solv, D, C)
    nh = label_strategy1(contrib, comps, background_label)
    for k in range(len(comps)):
        comp_info[k][2] = nh["count_peaks"][k]
    return {"peaks": peaks, "solvent": solv, "edited": edited, "sc": nh["sc"], "pw": nh["pw"], "cl": nh["cl"],
            "sc_old": nh["sc_old"], "pw_old": nh["pw_old"], "cl_old": nh["cl_old"], "share_sc": nh["share_sc"], "components": comp_info,
            "n_background": n_background}


GROUP_SET = {"acetone": ["acetone"], "methanol": ["methanol"], "ethanol": ["ethanol CH2", "ethanol CH3"],
            "EtOAc": ["EtOAc CH2", "EtOAc CH3", "EtOAc CH3CO"], "CH2Cl2": ["CH2Cl2"], "CHCl3": ["CHCl3"], "TMS": ["TMS"],
            "silicone": ["silicone grease"], "acetic": ["acetic acid CH3"], "hexane": ["hexane/grease CH3", "hexane CH2"],
            "opened": ["grease CH2", "hexane/grease CH3"], "PEG": ["PEG"]}
_IN = {"grease CH2": 10.0, "hexane CH2": 2.0, "PEG": 4.0}


def _in_sign(name):
    base = name.split(" (")[0]
    ch2 = "CH2" in name or base == "PEG"
    if base in _IN:
        w = _IN[base]
    elif ch2:
        w = 2.0
    elif "CH3" in name or base in ("acetone", "methanol", "TMS", "silicone grease"):
        w = 3.0
    else:
        w = 1.0
    return w, (-1.0 if ch2 else 1.0)


def table_set(solv):
    import locked_model  # noqa: F401  (puts the repository root on sys.path)
    from scafscan.impurity_filter import SOLVENT_KEY, TABLE
    rank_columns = TABLE[SOLVENT_KEY[solv]]["impurities"]
    out = {}
    for g, name in GROUP_SET.items():
        r = [t for t in rank_columns if any(t[0] == x or (x == "PEG" and t[0].startswith("PEG")) for x in name)]
        if r:
            out[g] = np.array([[t[2], t[1], *_in_sign(t[0])] for t in r])
    return out


_BT = {}


def _set_mlp(rng, solv, imax):
    if solv not in _BT:
        _BT[solv] = table_set(solv)
    bt = _BT[solv]; name = sorted(bt)
    out = []
    for g in rng.choice(name, size=rng.integers(1, 5), replace=False):
        a = bt[g].copy()
        s = imax * 10 ** rng.uniform(-2.5, -0.5)
        out.append(np.stack([a[:, 0] + rng.normal(0, 0.05, len(a)), a[:, 1] + rng.normal(0, 0.005, len(a)), s * a[:, 2] / a[:, 2].max(),
                             a[:, 3]], 1))
    return np.concatenate(out)


CF_STRATEGY1 = {"k_min": 2, "k_max": 30, "k_median": 14, "p_background": 0.7, "p_lit": 0.5, "p_edited": 0.8, "p_flip_sign": 0.18,
         "p_solvent_peak": 0.5, "threshold_min": 60, "threshold_max": 800, "drop_max": 0.0, "offset_c": 0.3, "offset_h": 0.03,
         "merge_c": 0.3, "merge_h": 0.02, "solvent": None,
         "p_background_group": {"lipid": 0.6, "sugar": 0.9, "choline": 0.4, "amino_acid": 0.4, "organic_acid": 0.3}, "background_conc_sd": 1.3,
         "p_measured": 0.3, "p_set": 0.5, "p_it": 0.2}


def simulate_mixture_strategy1(rng, store, background, MH, config=None, store_measured=None):
    cf = dict(CF_STRATEGY1)
    if config:
        cf.update(config)
    solv = cf["solvent"] or rng.choice(SOLVENTS, p=P_SOLVENTS)
    it = rng.random() < cf["p_it"]
    if it:
        K = int(min(rng.integers(1, 7), len(store.ds))); p_background, he_background = 0.2, 0.1
    else:
        K = int(np.clip(round(rng.lognormal(np.log(cf["k_median"]), 0.5)), cf["k_min"], min(cf["k_max"], len(store.ds))))
        p_background, he_background = cf["p_background"], 1.0
    comps = [store.ds[i] for i in _select_components(rng, store, K)]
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
        elif comp.lit is not None and (not comp.gnn or rng.random() < cf["p_lit"]):
            a = shift_table_deviation(rng, comp.lit, solv, MH)
        else:
            g = comp.gnn.get(solv)
            if g is None:
                g = next(iter(comp.gnn.values()))
            a = component_peaks_deviation(rng, g, solv, MH)
        a[:, 2] *= cc
        all_peaks.append(a); owner.append(np.full(len(a), k)); comp_info.append([comp.id, float(cc), 0])
    imax = max(float(a[:, 2].max()) for a in all_peaks)
    n_background = 0; background_label = []
    if background is not None and rng.random() < p_background:
        cmax = conc.max()
        for nh_, p in cf["p_background_group"].items():
            if rng.random() < p:
                for j in rng.choice(background.by_group[nh_], size=min(len(background.by_group[nh_]), rng.integers(1, 4)), replace=False):
                    g = background.ds[j]["hsqc_gnn"].get(solv) or []
                    if not g:
                        continue
                    a = background_deviation(rng, g, he_background * cmax * rng.lognormal(0, cf["background_conc_sd"]), MH)
                    all_peaks.append(a); owner.append(np.full(len(a), -1 - n_background)); n_background += 1; background_label.append(background.label_vectors[j])
    if rng.random() < cf["p_set"]:
        a = _set_mlp(rng, solv, imax)
        all_peaks.append(a); owner.append(np.full(len(a), SETS_DIR))
    D = np.concatenate(all_peaks).astype(np.float64); C = np.concatenate(owner)
    peaks, contrib, edited = _finalize(rng, cf, solv, D, C)
    nh = label_strategy1(contrib, comps, background_label)
    for k in range(len(comps)):
        comp_info[k][2] = nh["count_peaks"][k]
    return {"peaks": peaks, "solvent": solv, "edited": edited, "sc": nh["sc"], "pw": nh["pw"], "cl": nh["cl"],
            "sc_old": nh["sc_old"], "share_sc": nh["share_sc"], "components": comp_info, "n_background": n_background,
            "n_measured": int(sum(comp.measured for comp in comps)), "it_compound": bool(it)}
