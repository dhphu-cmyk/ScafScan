"""Retraining strategy 1, survey before the design was fixed: counts of HSQC-Atlas compounds available for the new locked set (no
model output is used).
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
pk = pk.merge(sp[["spectrum_id", "inchikey", "structure_confidence", "route"]], on="spectrum_id", how="left")
pk["inchikey_first_block"] = pk["inchikey"].str[:14]
ok = (pk["extraction_confidence"] == "High") & pk["dc_ppm"].notna() & pk["dh_ppm"].notna() & (pk["structure_confidence"] == "High")
tot = pk[ok]
out = {"carbon_type": dict(Counter(pk["carbon_type"].astype(str)).most_common(10)),
       "evidence_x_route": {f"{a}|{b}": int(v) for (a, b), v in tot.groupby(["evidence_tier", "route"]).size().items()},
       "solvent_top": dict(Counter(tot["solvent"].astype(str)).most_common(12))}
d = tot[tot["evidence_tier"] == "direct_hsqc_measured"]
counts = d.groupby("inchikey_first_block").size()
cand = set(counts[counts >= 3].index)
split = json.loads((G / "store/split.json").read_text(encoding="utf-8"))
store = set(split)
external = {json.loads(l)["inchikey_first_block"] for p in ("dev", "locked") for l in open(G / f"external/external_{p}.jsonl", encoding="utf-8")}
excluded = json.load(open(os.path.join(os.environ.get("SCAFSCAN_TMP", "tmp"), "excluded_sets", "excluded.json"), encoding="utf-8"))
mar = set(excluded["benchmark_inchikey_first_block"])
out["direct_ge3"] = len(cand)
out["direct_ge3_outside_store_EXTERNAL_BENCHMARK"] = len(cand - store - external - mar)
new = cand - store - external - mar
solv = d[d["inchikey_first_block"].isin(new)].drop_duplicates("inchikey_first_block")
out["new_solvent"] = dict(Counter(solv["solvent"].astype(str)).most_common(12))
out["new_route"] = dict(Counter(solv["route"].astype(str)).most_common())
out["new_superclass_atlas"] = dict(Counter(sc_of.get(k, "?") for k in new).most_common(40))
all_ = tot.groupby("inchikey_first_block").size(); all_ = set(all_[all_ >= 3].index)
out["all_ge3_outside_store_EXTERNAL_BENCHMARK"] = len(all_ - store - external - mar)
out["all_superclass_atlas"] = dict(Counter(sc_of.get(k, "?") for k in all_ - external - mar).most_common(40))
(A / "COUNT_STRATEGY1.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
print(json.dumps(out, ensure_ascii=False, indent=1))
