"""Initial mixture simulator.

ComponentStore.from_store(part) loads the high-confidence components of one library partition (train, val, test);
ComponentStore.from_external(part) loads the measured NP-MRD peak lists of the external test compounds (dev, locked);
Background() loads the primary-metabolite background. simulate_mixture(rng, store, background) returns a dict with the peak
array (dC, dH, log10 relative intensity, sign, sign available), the solvent, the detectable superclass, pathway and class labels,
the intensity share of each superclass and the components with their concentrations.
A superclass is labeled present when at least three remaining peaks receive at least 30% of their intensity from it.
Run directly for a short self-check on the validation partition."""
import inputs
inputs.install()
import gzip, json, os
from pathlib import Path

import numpy as np

ROOT = Path(os.environ.get("SCAFSCAN_ROOT", os.environ.get("SCAFSCAN_WORKDIR", "workdir")))
SOLVENTS = ["DMSO-d6", "CD3OD", "CDCl3"]
P_SOLVENTS = [0.4, 0.4, 0.2]
SOLVENT_PEAKS = {"DMSO-d6": (39.52, 2.50), "CD3OD": (49.00, 3.31), "CDCl3": (77.16, 7.26)}
SOLVENT_EXTERNAL = {"MeOD": "CD3OD", "DMSO": "DMSO-d6", "DMSO-d6": "DMSO-d6", "CDCl3": "CDCl3"}


class Component:
    __slots__ = ("id", "sc", "pw", "cl", "lit", "gnn", "source_solvent", "measured")

    def __init__(self, **k):
        for a in self.__slots__:
            setattr(self, a, k.get(a))


class ComponentStore:
    def __init__(self, ds):
        self.ds = ds

    @classmethod
    def from_store(cls, part):
        split = json.loads((ROOT / "store/split.json").read_text(encoding="utf-8"))
        ds = []
        for l in gzip.open(ROOT / "store/components.jsonl.gz", "rt", encoding="utf-8"):
            d = json.loads(l)
            n = d.get("nafm")
            if split.get(d["inchikey_first_block"]) != part or not n or n.get("confidence") != "high":
                continue
            g = {m: np.array(v, dtype=np.float32) for m, v in d["hsqc_gnn"].items() if v}
            if not g:
                continue
            lit = None
            if d["hsqc_lit"]:
                lit = np.array([[c, h, (nh if nh is not None else 1)] for c, h, nh, _ in d["hsqc_lit"]], dtype=np.float32)
            ds.append(Component(id=d["inchikey_first_block"], sc=n["super_class"], pw=n["pathway"], cl=n["class"], lit=lit, gnn=g,
                                source_solvent=d["source_solvent"], measured=False))
        return cls(ds)

    @classmethod
    def from_external(cls, part):
        ds = []
        for l in open(ROOT / f"external/{part}.jsonl", encoding="utf-8"):
            d = json.loads(l)
            n = d.get("nafm")
            if not n or n.get("confidence") != "high" or not d["hsqc"]:
                continue
            a = np.array([[x[0], x[1], x[2], x[3] if x[3] is not None else 0] for x in d["hsqc"]], dtype=np.float32)
            ds.append(Component(id=d["npid"], sc=n["super_class"], pw=n["pathway"], cl=n["class"], lit=a, gnn=None,
                                source_solvent=d["solvent"], measured=True))
        return cls(ds)


class Background:
    def __init__(self):
        self.ds = [json.loads(l) for l in open(ROOT / "store/primary_background.jsonl", encoding="utf-8")]
        self.by_group = {}
        for i, d in enumerate(self.ds):
            self.by_group.setdefault(d["background_group"], []).append(i)


def _component_peaks(rng, comp, solv, p_lit, p_split=0.35, sd_c=0.8, sd_h=0.12):
    if comp.measured:
        a = comp.lit
        I = np.maximum(a[:, 2], 1e-3); I = I / I.max()
        sign = a[:, 3].copy()
        return np.stack([a[:, 0], a[:, 1], I, sign], 1), True
    if comp.lit is not None and rng.random() < p_lit:
        a = comp.lit
        nh = a[:, 2]
        c_round = np.round(a[:, 0], 1)
        _, inv, cnt = np.unique(c_round, return_inverse=True, return_counts=True)
        nh_d = np.where((nh == 2) & (cnt[inv] == 2), 1, nh)
        I = nh_d * rng.uniform(0.5, 1.5, len(a))
        sign = np.where(nh == 2, -1.0, 1.0)
        out = np.stack([a[:, 0] + rng.normal(0, 0.15, len(a)), a[:, 1] + rng.normal(0, 0.01, len(a)), I, sign], 1)
        return out, True
    g = comp.gnn.get(solv)
    if g is None:
        g = next(iter(comp.gnn.values()))
    c, h, nh, nc = g[:, 0], g[:, 1], g[:, 2], g[:, 3]
    c = c + rng.normal(0, sd_c, len(g)); h = h + rng.normal(0, sd_h, len(g))
    I = nh * nc * rng.uniform(0.5, 1.5, len(g))
    sign = np.where(nh == 2, -1.0, 1.0)
    rows = [np.stack([c, h, I, sign], 1)]
    split_mask = (nh == 2) & (rng.random(len(g)) < p_split)
    if split_mask.any():
        d = rng.uniform(0.05, 0.6, split_mask.sum())
        r = rows[0]
        r2 = r[split_mask].copy(); r2[:, 1] += d / 2; r2[:, 2] /= 2
        r[split_mask, 1] -= d / 2; r[split_mask, 2] /= 2
        rows.append(r2)
    return np.concatenate(rows), False


def simulate_mixture(rng, store, background, vocabulary=None, config=None):
    cf = {"k_min": 2, "k_max": 30, "k_median": 14, "p_background": 0.7, "p_lit": 0.5, "p_edited": 0.8, "p_flip_sign": 0.18,
          "p_solvent_peak": 0.5, "threshold_min": 60, "threshold_max": 800, "drop_max": 0.15, "offset_c": 0.3, "offset_h": 0.03,
          "merge_c": 0.3, "merge_h": 0.02, "solvent": None, "p_split_ch2": 0.1,
          "p_background_group": {"lipid": 0.6, "sugar": 0.9, "choline": 0.4, "amino_acid": 0.4, "organic_acid": 0.3}, "background_conc_sd": 1.3,
          "gnn_sd_c": 0.8, "gnn_sd_h": 0.12}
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
    select = list(select)
    conc = rng.lognormal(0, 1.2, K)
    for j in rng.choice(K, size=min(K, rng.integers(1, 4)), replace=False):
        conc[j] *= rng.uniform(3, 20)
    all_peaks, owner = [], []
    comp_info = []
    for k, (i, cc) in enumerate(zip(select, conc)):
        comp = store.ds[i]
        a, _ = _component_peaks(rng, comp, solv, cf["p_lit"], cf["p_split_ch2"], cf["gnn_sd_c"], cf["gnn_sd_h"])
        a[:, 2] *= cc
        all_peaks.append(a); owner.append(np.full(len(a), k)); comp_info.append([comp.id, float(cc), 0])
    n_background = 0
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
    counts = np.zeros(len(select))
    for x in contrib:
        total = sum(x.values())
        for k, v in x.items():
            if k >= 0 and v >= 0.3 * total:
                counts[k] += 1
    for k in range(len(select)):
        comp_info[k][2] = int(counts[k])
    label_vectors = {"sc": {}, "pw": {}, "cl": {}}
    for k, i in enumerate(select):
        comp = store.ds[i]
        for key, v in (("sc", comp.sc), ("pw", comp.pw), ("cl", comp.cl)):
            label_vectors[key][v] = label_vectors[key].get(v, 0) + counts[k]
    share = {}
    for x in contrib:
        for k, v in x.items():
            key = store.ds[select[k]].sc if k >= 0 else "background"
            share[key] = share.get(key, 0) + v
    total = sum(share.values()) or 1
    return {"peaks": peaks, "solvent": solv, "edited": edited,
            "sc": sorted(k for k, v in label_vectors["sc"].items() if v >= 3), "pw": sorted(k for k, v in label_vectors["pw"].items() if v >= 3),
            "cl": sorted(k for k, v in label_vectors["cl"].items() if v >= 3),
            "share_sc": {k: v / total for k, v in share.items()}, "components": comp_info, "n_background": n_background}


if __name__ == "__main__":
    import time
    store = ComponentStore.from_store("val"); background = Background()
    print("validation store:", len(store.ds))
    rng = np.random.default_rng(0); t = time.time()
    hs = [simulate_mixture(rng, store, background) for _ in range(200)]
    print(f"{(time.time() - t) / 200 * 1000:.1f} ms/mixtures")
    n = [len(h["peaks"]) for h in hs]; k = [len(h["components"]) for h in hs]; s = [len(h["sc"]) for h in hs]
    print("median peaks", np.median(n), "p10/p90", np.percentile(n, [10, 90]), "| K", np.median(k), "| positive superclasses", np.median(s))
    print(hs[0]["sc"], hs[0]["solvent"], {k: round(v, 2) for k, v in hs[0]["share_sc"].items()})
    k2 = ComponentStore.from_external("dev"); print("development high-confidence:", len(k2.ds))
    h = simulate_mixture(rng, k2, background); print(len(h["peaks"]), h["sc"])
