"""Retraining strategy 1: builds the fixed mixture sets (new locked set, development set, direct set). No model is opened.
"""
import inputs
inputs.install()
import gzip, hashlib, json, pickle, sys, time
from pathlib import Path

import numpy as np

seed_of = {"dev": 7355500000, "strategy1_locked": 1607464200000, "strategy1_direct": 1310568800000, "strategy1_dev": 259788700000, "sim_val_strategy1": 1322015900000, "sim_val_strategy2": 418170700000, "dev_strategy2": 389216400000}.__getitem__
from evaluation_utils import ROOT, load_set
from simulator_deviation import DeviationModel
from strategy1_simulator import BackgroundStrategy1, store_external_strategy1, store_lit, store_strategy1, simulate_mixture_initial, simulate_mixture_strategy1

LOCKED = ["peaks", "solvent", "edited", "sc", "pw", "cl", "sc_old", "pw_old", "cl_old", "share_sc", "components", "n_background"]
NETS_P = ROOT / "results_stage3/generate_batch/deviation_model.json"


def saved(name, ds, meta):
    p = ROOT / "sets" / f"{name}.pkl.gz"
    with gzip.open(p, "wb") as f:
        pickle.dump(dict(meta, name=name, ds=ds), f)
    m = hashlib.md5(p.read_bytes()).hexdigest()
    print(name, len(ds), "md5", m, flush=True)
    return f"{m}  {p.name}"


def create_m():
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from gnn_hsqc import HsqcGnn
    ds = [json.loads(l) for p in ("dev", "locked") for l in open(ROOT / f"external/external_{p}.jsonl", encoding="utf-8")]
    out = HsqcGnn(dev="cpu").predict([d["smiles"] for d in ds], "DMSO-d6")
    m = {d["npid"]: (len(o) if o else None) for d, o in zip(ds, out)}
    (ROOT / "external/external_m.json").write_text(json.dumps(m), encoding="utf-8")
    print("external_m:", len(m), "missing", sum(v is None for v in m.values()))


def set_():
    background = BackgroundStrategy1(); md5 = []; t0 = time.time()
    store_locked = store_lit(ROOT / "strategy1/strategy1_locked.jsonl"); store_direct = store_lit(ROOT / "strategy1/strategy1_direct.jsonl"); store_dev = store_lit(ROOT / "strategy1/strategy1_dev.jsonl")
    for name, store, n, cf in [("strategy1_locked", store_locked, 3000, {"p_lit": 1.0}), ("strategy1_locked_no_background", store_locked, 3000, {"p_lit": 1.0, "p_background": 0.0}),
                            ("strategy1_direct", store_direct, 3000, {"p_lit": 1.0}), ("strategy1_dev", store_dev, 1000, {"p_lit": 1.0})]:
        h0 = seed_of("strategy1_locked" if name.startswith("strategy1_locked") else name)
        ds = [{k: h[k] for k in LOCKED} for h in (simulate_mixture_initial(np.random.default_rng(h0 + i), store, background, cf) for i in range(n))]
        md5.append(saved(name, ds, {"source": "atlas", "base_seed": h0, "n_store_components": len(store.ds), "config": cf}))
    k2 = store_external_strategy1("dev", ROOT / "external/external_m.json"); old = load_set("dev")["ds"]; h0 = seed_of("dev"); ds = []
    for i in range(len(old)):
        h = simulate_mixture_initial(np.random.default_rng(h0 + i), k2, background)
        assert h["peaks"].shape == old[i]["peaks"].shape and np.array_equal(h["peaks"], old[i]["peaks"]), f"development set mismatch at mixture {i}"
        assert h["sc_old"] == old[i]["sc"], f"old label mismatch at mixture {i}"
        ds.append({k: h[k] for k in LOCKED})
    print("development set rebuilt: 1000/1000 identical (peaks and old labels)", flush=True)
    md5.append(saved("dev_strategy1", ds, {"source": "external", "part": "dev", "base_seed": h0, "n_store_components": len(k2.ds)}))
    MH = DeviationModel.read(NETS_P); store_val = store_strategy1("val"); h0 = seed_of("sim_val_strategy1")
    ds = [{k: h[k] for k in LOCKED if k in h} for h in (simulate_mixture_strategy1(np.random.default_rng(h0 + i), store_val, background, MH) for i in range(3000))]
    md5.append(saved("sim_val_strategy1", ds, {"source": "store_strategy1", "part": "val", "base_seed": h0, "n_store_components": len(store_val.ds)}))
    (ROOT / "sets/MD5_STRATEGY1.txt").write_text("\n".join(md5) + "\n", encoding="utf-8")
    print(f"done {time.time() - t0:.0f}s")


if __name__ == "__main__":
    {"m": create_m, "sets": set_}[sys.argv[1]]()
