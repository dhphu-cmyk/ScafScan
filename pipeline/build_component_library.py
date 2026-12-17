"""Builds the component library from the in-house NMR database (not distributed): structures merged by the first
InChIKey block, literature-derived HSQC peak lists (dC/dH pairs sharing an atom label, attached protons by Hungarian matching to
the predicted CH-bearing carbons), predicted HSQC peak lists in three solvents (gnn_hsqc.py) and NaFM labels.
Output: store/components.jsonl.gz and store/components_summary.json."""
import inputs
inputs.install()
import os
import argparse, collections, gzip, json, re, sqlite3, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

ROOT = Path(os.environ.get("SCAFSCAN_WORKDIR", "workdir"))
NPMRD659 = Path(os.path.join(os.environ.get("SCAFSCAN_NPMRD", "npmrd"), "npmrd659_evaluation_set.jsonl"))
OUT = ROOT / "store"
SOLVENTS = ["DMSO-d6", "CD3OD", "CDCl3"]


def hsqc_labels(a):
    a = (a or "").strip().replace("′", "'").replace("’", "'").replace("″", "''")
    a = re.sub(r"^(C|H)[-\s]?(?=\d)", "", a)
    return re.sub(r"\s+", "", a)


def strip_suffix(a):
    return re.sub(r"(ax|eq|exo|endo|[abαβAB])$", "", a) if re.match(r"^\d+'*(ax|eq|exo|endo|[abαβAB])$", a) else a


def pair_valid(dh, dc):
    if dh > 10.8 or dh < -1 or dc < -10:
        return False
    if dc >= 160 and not 7.5 <= dh <= 10.8:
        return False
    if dc < 60 and dh > 6.0:
        return False
    if 100 <= dc < 160 and dh < 3.5:
        return False
    return True


def hsqc_pairs(c13, initial):
    cmap = {}
    for d, a in c13:
        k = hsqc_labels(a)
        if k:
            cmap.setdefault(k, []).append(float(d))
    mix, counts = [], {}
    for d, a in initial:
        k = hsqc_labels(a)
        if not k:
            continue
        kk = k if k in cmap else strip_suffix(k)
        mix.append((kk, d)); counts[kk] = counts.get(kk, 0) + 1
    out = set()
    for kk, d in mix:
        if kk in cmap and len(cmap[kk]) == 1 and counts[kk] <= 2:
            dh, dc = round(float(d), 3), round(cmap[kk][0], 2)
            if pair_valid(dh, dc):
                out.add((dc, dh))
    return sorted(out)


_G = None


def _gnn_batch(smiles):
    global _G
    if _G is None:
        import sys
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from gnn_hsqc import HsqcGnn
        _G = HsqcGnn(count=4)
    return {solv: _G.predict(smiles, solv) for solv in SOLVENTS}


def assign_nh(lit, gnn):
    if not lit or not gnn:
        return [(c, h, None, None) for c, h in lit]
    A = np.array(lit); B = np.array([(g[0], g[1]) for g in gnn])
    cost = np.abs(A[:, None, 0] - B[None, :, 0]) + 10 * np.abs(A[:, None, 1] - B[None, :, 1])
    LIB = np.concatenate([cost, cost], axis=1)
    r, c = linear_sum_assignment(LIB)
    out = [None] * len(lit)
    for i, j in zip(r, c):
        g = gnn[j % len(gnn)]
        out[i] = (lit[i][0], lit[i][1], g[2], round(abs(lit[i][0] - g[0]), 2))
    return [o if o is not None else (lit[i][0], lit[i][1], None, None) for i, o in enumerate(out)]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--processes", type=int, default=4)
    ap.add_argument("--limit", type=int)
    a = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    found = sorted((ROOT / "assets/inhouse_db").glob("inhouse_nmr_database*.sqlite"))
    db_p = found[-1] if found else inputs.require(ROOT / "assets/inhouse_db/inhouse_nmr_database.sqlite")
    db = sqlite3.connect(f"file:{db_p.as_posix()}?mode=ro", uri=True)
    npmrd659 = {json.loads(l)["inchikey_first_block"] for l in open(NPMRD659, encoding="utf-8")}

    ct = db.execute("SELECT compound_id, substr(inchikey,1,14), smiles FROM structure "
                    "WHERE smiles IS NOT NULL AND smiles<>'' AND inchikey IS NOT NULL AND inchikey<>''").fetchall()
    solv = dict(db.execute("SELECT compound_id, solvent FROM compound"))
    nafm = {r[0]: r[1:] for r in db.execute(
        "SELECT compound_id, class, super_class, pathway, confidence, p_class, p_super_class, p_pathway FROM nafm_class")}
    sigmoid = collections.defaultdict(lambda: ([], []))
    for cid, nuc, atom, d in db.execute("SELECT compound_id, nucleus, atom, delta FROM signal"):
        sigmoid[cid][0 if nuc == "13C" else 1].append((d, atom))

    group = collections.defaultdict(list)
    for cid, ik, smi in ct:
        if ik in npmrd659:
            continue
        lit = hsqc_pairs(*sigmoid.get(cid, ([], [])))
        group[ik].append((len(lit), cid, smi, lit))
    ds = []
    for ik, v in group.items():
        v.sort(key=lambda x: (-x[0], x[1]))
        n, cid, smi, lit = v[0]
        ds.append({"inchikey_first_block": ik, "compound_id": cid, "smiles": smi, "source_solvent": (solv.get(cid) or "").strip(),
                   "n_records": len(v), "lit": lit if n >= 5 else [], "nafm": nafm.get(cid)})
    if a.limit:
        ds = ds[:a.limit]
    print(f"inchikey_first_block: {len(ds)} (excluded external {sum(1 for ik in {r[1] for r in ct} if ik in npmrd659)}); with literature peaks >= 5: {sum(bool(d['lit']) for d in ds)}",
          flush=True)

    t0 = time.time(); batch = 1000
    part = [ds[i:i + batch] for i in range(0, len(ds), batch)]
    import pickle
    count_p = OUT / f"_gnn_count_{len(ds)}.pkl"
    if count_p.exists():
        res = pickle.loads(count_p.read_bytes())
    else:
        with ProcessPoolExecutor(a.processes) as ex:
            res = list(ex.map(_gnn_batch, [[d["smiles"] for d in p] for p in part]))
        count_p.write_bytes(pickle.dumps(res))
    print(f"GNN done {time.time() - t0:.0f}s", flush=True)

    stats = collections.Counter(); offset = []
    with gzip.open(OUT / "components.jsonl.gz", "wt", encoding="utf-8") as fo:
        for p, r in zip(part, res):
            for i, d in enumerate(p):
                g = {m: r[m][i] for m in SOLVENTS}
                if any(v is None for v in g.values()):
                    stats["gnn_error"] += 1
                    g = {m: v for m, v in g.items() if v is not None}
                g_solvent = g.get(next((m for m in SOLVENTS if m.lower()[:4] in d["source_solvent"].lower()), "CDCl3")) or next(iter(g.values()), None)
                d["hsqc_lit"] = assign_nh(d.pop("lit"), g_solvent)
                offset += [x[3] for x in d["hsqc_lit"] if x[3] is not None]
                d["hsqc_gnn"] = g
                n = d["nafm"]
                d["nafm"] = None if n is None else dict(zip(
                    ["class", "super_class", "pathway", "confidence", "p_class", "p_super_class", "p_pathway"], n))
                stats["total"] += 1; stats["has_lit"] += bool(d["hsqc_lit"]); stats["nafm_" + str(n[3] if n else None)] += 1
                stats["no_ch"] += not any(g.values()) or not next(iter(g.values()), None)
                fo.write(json.dumps(d, ensure_ascii=False) + "\n")
    offset = np.array(offset)
    brief = dict(stats); brief["inhouse_database"] = db_p.name
    brief["matched_offset_dc"] = {"median": float(np.median(offset)), "p90": float(np.percentile(offset, 90)), "fraction_gt3": float((offset > 3).mean())} if len(offset) else None
    (OUT / "components_summary.json").write_text(json.dumps(brief, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(brief, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
