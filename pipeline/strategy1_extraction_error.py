"""Retraining strategy 1: estimates the extraction error of HSQC-Atlas peak lists from compounds shared with the component library.
"""
import inputs
inputs.install()
import os
import collections, json, sqlite3, sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_reference_set import matching
from build_component_library import hsqc_pairs

G = Path(os.environ.get("SCAFSCAN_WORKDIR", "workdir"))
V = G / "hsqc_atlas/strategy1"


def main():
    U = {json.loads(l)["inchikey_first_block"]: json.loads(l) for l in open(V / "atlas_u.jsonl", encoding="utf-8")}
    db = sqlite3.connect(f"file:{(G / 'assets/inhouse_db/inhouse_nmr_database.sqlite').as_posix()}?mode=ro", uri=True)
    ct = [(c, ik) for c, ik in db.execute("SELECT compound_id, substr(inchikey,1,14) FROM structure WHERE inchikey IS NOT NULL")
          if ik in U]
    cids = {c for c, _ in ct}
    change = dict(db.execute("SELECT c.compound_id, lower(s.doi) FROM compound c JOIN source s ON c.source_id = s.source_id"))
    sigmoid = collections.defaultdict(lambda: ([], []))
    for cid, nuc, atom, d in db.execute("SELECT compound_id, nucleus, atom, delta FROM signal"):
        if cid in cids:
            sigmoid[cid][0 if nuc == "13C" else 1].append((d, atom))
    tot = {}
    for cid, ik in ct:
        lit = hsqc_pairs(*sigmoid.get(cid, ([], [])))
        if len(lit) >= 3 and (ik not in tot or len(lit) > len(tot[ik][1])):
            tot[ik] = (cid, lit)
    collate = collections.defaultdict(lambda: {"dc": [], "dh": [], "n_pair": 0, "n_match": 0, "compounds": set()})
    for ik, (cid, lit) in tot.items():
        B = np.array(lit, dtype=float)
        for p in U[ik]["spectra"]:
            same = (change.get(cid) or "") == str(p["paper_id"]).replace("_", "/", 1).lower()
            T = np.array([[c[0], c[1]] for c in p["pairs"]], dtype=float)
            tier = [c[3] for c in p["pairs"]]
            scaffold_of = {i: (dc, dh) for i, _, dc, dh in matching(T, B)}
            for i in range(len(T)):
                for locked in (f"route:{p['route']}", f"tier:{tier[i]}", f"route_tier:{p['route']}|{tier[i]}",
                             f"route_source:{p['route']}|{'same_article' if same else 'other_article'}", "all_"):
                    g = collate[locked]; g["n_pair"] += 1; g["compounds"].add(ik)
                    if i in scaffold_of:
                        g["n_match"] += 1; g["dc"].append(abs(scaffold_of[i][0])); g["dh"].append(abs(scaffold_of[i][1]))
    out = {"n_compound_duplicate_has_lit": len(tot), "group": {}}
    for k, g in sorted(collate.items()):
        r = {"n_compound": len(g["compounds"]), "primary": g["n_pair"], "fraction_match": round(g["n_match"] / max(g["n_pair"], 1), 3),
             "voc_dc": round(float(np.median(g["dc"])), 3) if g["dc"] else None,
             "voc_dh": round(float(np.median(g["dh"])), 4) if g["dh"] else None,
             "p90_dc": round(float(np.percentile(g["dc"], 90)), 3) if g["dc"] else None,
             "p90_dh": round(float(np.percentile(g["dh"], 90)), 4) if g["dh"] else None}
        if k.startswith("route:"):
            r["passed"] = bool(r["n_compound"] >= 30 and r["voc_dc"] is not None and r["voc_dc"] <= 1.0 and r["voc_dh"] <= 0.10
                            and r["fraction_match"] >= 0.60)
        out["group"][k] = r
    out["routes_passed"] = sorted(k.split(":")[1] for k, r in out["group"].items() if r.get("passed"))
    (V / "extraction_error_by_route.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    for k, r in out["group"].items():
        print(k, r)
    print("LINEAR FIT PASSED:", out["linear_passed"])


if __name__ == "__main__":
    main()
