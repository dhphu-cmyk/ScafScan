"""Retraining strategy 1: builds the universe of HSQC-Atlas compounds and the SMILES file for NaFM labeling.
"""
import inputs
inputs.install()
import os
import csv, json
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd

from build_reference_set import solvent_group

G = Path(os.environ.get("SCAFSCAN_WORKDIR", "workdir"))
A = G / "hsqc_atlas"; V = A / "strategy1"; V.mkdir(exist_ok=True)


def main():
    st = pd.read_csv(A / "structures.csv"); sp = pd.read_csv(A / "spectra.csv"); pk = pd.read_csv(A / "hsqc_peaks.csv", low_memory=False)
    st["inchikey_first_block"] = st["inchikey"].str[:14]
    smi = {}
    for ik, s in zip(st["inchikey_first_block"], st["smiles_final"]):
        if isinstance(s, str) and s and ik not in smi:
            smi[ik] = s
    sp = sp[sp["structure_confidence"] == "High"].copy(); sp["inchikey_first_block"] = sp["inchikey"].str[:14]
    pk = pk[(pk["extraction_confidence"] == "High") & pk["dc_ppm"].notna() & pk["dh_ppm"].notna()]
    pk = pk[(pk["dc_ppm"] > -5) & (pk["dc_ppm"] < 230) & (pk["dh_ppm"] > -1) & (pk["dh_ppm"] < 14)]
    pk = pk.merge(sp[["spectrum_id", "inchikey_first_block", "route", "paper_id"]], on="spectrum_id", how="inner")
    external = {json.loads(l)["inchikey_first_block"] for p in ("dev", "locked") for l in open(G / f"external/external_{p}.jsonl", encoding="utf-8")}
    mar = set(json.load(open(os.path.join(os.environ.get("SCAFSCAN_TMP", "tmp"), "excluded_sets", "excluded.json"), encoding="utf-8"))["benchmark_inchikey_first_block"])
    stats = Counter()
    compounds = defaultdict(list)
    for sid, g in pk.groupby("spectrum_id", sort=True):
        ik = g["inchikey_first_block"].iloc[0]
        source_solvent = str(g["solvent"].dropna().iloc[0]) if g["solvent"].notna().any() else ""
        group, solv_gnn = solvent_group(source_solvent)
        if group == "water":
            stats["spectra_water"] += 1; continue
        pairs = [[round(float(c), 2), round(float(h), 3), (str(t) if isinstance(t, str) else None), e]
               for c, h, t, e in zip(g["dc_ppm"], g["dh_ppm"], g["carbon_type"], g["evidence_tier"])]
        compounds[ik].append({"spectrum_id": sid, "route": g["route"].iloc[0], "paper_id": g["paper_id"].iloc[0], "source_solvent": source_solvent,
                         "solvent_group": group, "solv_gnn": solv_gnn or "", "pairs": pairs})
    out = []
    for ik, spectrum_records in sorted(compounds.items()):
        if ik in external or ik in mar:
            stats["type_external_benchmark"] += 1; continue
        if ik not in smi:
            stats["no_smiles"] += 1; continue
        if max(len(p["pairs"]) for p in spectrum_records) < 3:
            stats["it_pair"] += 1; continue
        out.append({"inchikey_first_block": ik, "smiles": smi[ik], "article": sorted({p["paper_id"] for p in spectrum_records}), "spectra": spectrum_records})
    with open(V / "atlas_u.jsonl", "w", encoding="utf-8") as f:
        for d in out:
            f.write(json.dumps(d, ensure_ascii=False) + "\n")
    with open(V / "nafm_input.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f); w.writerow(["SMILES", "name"])
        for d in out:
            w.writerow([d["smiles"], d["inchikey_first_block"]])
        for l in open(G / "store/primary_background.jsonl", encoding="utf-8"):
            n = json.loads(l); w.writerow([n["smiles"], "BACKGROUND:" + n["name"]])
    brief = {"U": len(out), "counts": dict(stats),
           "has_direct_ge3": sum(1 for d in out if max(sum(c[3] == "direct_hsqc_measured" for c in p["pairs"]) for p in d["spectra"]) >= 3),
           "solvent_group_spectra": dict(Counter(p["solvent_group"] for d in out for p in d["spectra"])),
           "route_spectra": dict(Counter(p["route"] for d in out for p in d["spectra"]))}
    (V / "u_summary.json").write_text(json.dumps(brief, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(brief, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
