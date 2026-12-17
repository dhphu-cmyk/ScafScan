"""Label vocabulary and fixed mixture sets with fixed seeds: simulated validation set (3,000), simulated test set
(3,000), development set (1,000) and locked test set (3,000, measured peak lists). Seed of mixture i = base seed of the set + i
(base seeds of the original runs in SET_SEEDS). Output: sets/<name>.pkl.gz, sets/MD5.txt, vocabulary.json."""
import inputs
inputs.install()
import collections, gzip, hashlib, json, pickle, sys, time
from pathlib import Path

import numpy as np
from simulator import ROOT, ComponentStore, Background, simulate_mixture

SETS_DIR = ROOT / "sets"
SETS = {"sim_val": ("store", "val", 3000), "sim_test": ("store", "test", 3000), "dev": ("external", "dev", 1000),
           "locked": ("external", "locked", 3000)}


SET_SEEDS = {'sim_val': 1635053200000, 'sim_test': 1302145900000, 'dev': 7355500000, 'locked': 795757400000, 'sim_val_deviation': 106162300000}


def seed_of(name):
    return SET_SEEDS[name]


def vocabulary():
    train = ComponentStore.from_store("train")
    sc = collections.Counter(t.sc for t in train.ds); cl = collections.Counter(t.cl for t in train.ds)
    pw = collections.Counter(t.pw for t in train.ds)
    voc = {"sc": sorted(k for k, v in sc.items() if v >= 20), "cl": sorted(k for k, v in cl.items() if v >= 20),
          "pw": sorted(pw), "n_train": len(train.ds)}
    (ROOT / "vocabulary.json").write_text(json.dumps(voc, ensure_ascii=False, indent=1), encoding="utf-8")
    print("vocabulary: sc", len(voc["sc"]), "cl", len(voc["cl"]), "pw", len(voc["pw"]), "| training store", len(train.ds))
    return voc


def main():
    SETS_DIR.mkdir(exist_ok=True)
    vocabulary()
    background = Background()
    md5 = []
    for name, (source, part, n) in SETS.items():
        store = ComponentStore.from_store(part) if source == "store" else ComponentStore.from_external(part)
        t = time.time(); h0 = seed_of(name)
        ds = []
        for i in range(n):
            h = simulate_mixture(np.random.default_rng(h0 + i), store, background)
            ds.append({k: h[k] for k in ["peaks", "solvent", "edited", "sc", "pw", "cl", "share_sc", "components", "n_background"]})
        p = SETS_DIR / f"{name}.pkl.gz"
        with gzip.open(p, "wb") as f:
            pickle.dump({"name": name, "source": source, "part": part, "base_seed": h0, "n_store_components": len(store.ds), "ds": ds}, f)
        m = hashlib.md5(p.read_bytes()).hexdigest(); md5.append(f"{m}  {p.name}")
        sc = collections.Counter(s for h in ds for s in h["sc"])
        print(f"{name}: {n} mixtures, store {len(store.ds)} compounds, {time.time() - t:.0f}s, md5 {m[:8]}; positive superclasses >=20: "
              f"{sum(v >= 20 for v in sc.values())}", flush=True)
    (SETS_DIR / "MD5.txt").write_text("\n".join(md5) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
