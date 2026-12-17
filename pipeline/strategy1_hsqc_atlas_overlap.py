"""Retraining strategy 1, steps 2-4: usable HSQC-Atlas compounds (at least three high-reliability pairs, known solvent) and their
overlap with the component library and the NP-MRD test compounds (first InChIKey block).
"""
import inputs
inputs.install()
import os
import gzip, json
from collections import Counter
from pathlib import Path

import pandas as pd

G = Path(os.environ.get("SCAFSCAN_WORKDIR", "workdir"))
A = G / "hsqc_atlas"
st = pd.read_csv(A / "structures.csv"); sp = pd.read_csv(A / "spectra.csv"); pk = pd.read_csv(A / "hsqc_peaks.csv", low_memory=False)
st["inchikey_first_block"] = st["inchikey"].str[:14]
sc_of = dict(zip(st["inchikey_first_block"], st["npclassifier_superclass"].fillna("?").astype(str).str.split("|").str[0]))
pk = pk.merge(sp[["spectrum_id", "inchikey", "structure_confidence"]], on="spectrum_id", how="left")
pk["inchikey_first_block"] = pk["inchikey"].str[:14]
tot = pk[(pk["extraction_confidence"] == "High") & pk["dc_ppm"].notna() & pk["dh_ppm"].notna()]
counts = tot.groupby("inchikey_first_block").size()
eligible = set(counts[counts >= 3].index)
solv = Counter(tot.drop_duplicates("inchikey_first_block")["solvent"].astype(str)).most_common(8)

split = json.loads((G / "store/split.json").read_text(encoding="utf-8"))
store = {}
for l in gzip.open(G / "store/components.jsonl.gz", "rt", encoding="utf-8"):
    d = json.loads(l); store[d["inchikey_first_block"]] = ("measured" if d.get("hsqc_lit") else "gnn", split.get(d["inchikey_first_block"]))
external = {p: {json.loads(l)["inchikey_first_block"] for l in open(G / f"external/external_{p}.jsonl", encoding="utf-8")} for p in ("dev", "locked")}
excluded = json.load(open(os.path.join(os.environ.get("SCAFSCAN_TMP", "tmp"), "excluded_sets", "excluded.json"), encoding="utf-8"))
mar = set(excluded.get("benchmark_inchikey_first_block", [])); nmr = set(excluded.get("inhouse_db_inchikey_first_block", []))

ik = set(st["inchikey_first_block"])
out = {"n_compound": len(ik), "n_compounds_>=3_high_confidence": len(eligible), "solvent_top": solv,
       "dup": {"store_total": len(ik & set(store)), "store_has_measured_spectrum": sum(1 for k in ik if store.get(k, ("",))[0] == "measured"),
                 "store_only_gnn": sum(1 for k in ik if store.get(k, ("",))[0] == "gnn"),
                 "store_by_part": dict(Counter(store[k][1] for k in ik if k in store)),
                 "DEV": len(ik & external["dev"]), "LOCKED": len(ik & external["locked"]), "BENCHMARK": len(ik & mar), "inhouse_database": len(ik & nmr)}}
type_drop = external["dev"] | external["locked"] | mar
new = {k for k in eligible if k not in type_drop and store.get(k, ("",))[0] != "measured"}
entirely_new = {k for k in new if k not in store}
out["eligible_after_removing_external_benchmark_and_measured"] = len(new)
out["of_which_entirely_new_to_store"] = len(entirely_new)
c_all = Counter(sc_of.get(k, "?") for k in new)
out["by_superclass"] = dict(c_all.most_common(40))
weak = ["Phenolic acids (C6-C1)", "Fatty Acids and Conjugates", "Fatty acyls", "Monoterpenoids", "Sesquiterpenoids",
       "Phenylpropanoids (C6-C3)", "Flavonoids", "Triterpenoids", "Steroids", "Diterpenoids"]
out["classes_of_interest"] = {l: {"new_eligible": c_all.get(l, 0), "entirely_new": sum(1 for k in entirely_new if sc_of.get(k) == l)} for l in weak}
json.dump(out, open(A / "DUPLICATE.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print(json.dumps({k: v for k, v in out.items() if k != "by_superclass"}, ensure_ascii=False, indent=1))
print("top superclass:", list(c_all.most_common(12)))
