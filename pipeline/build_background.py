"""Primary-metabolite background: 36 sugars, lipids, quaternary ammonium compounds, amino acids and organic acids with
predicted HSQC peak lists. Output: store/primary_background.jsonl."""
import inputs
inputs.install()
import os
import csv, json
from pathlib import Path
from gnn_hsqc import HsqcGnn

ROOT = Path(os.environ.get("SCAFSCAN_WORKDIR", "workdir"))
SOLVENTS = ["DMSO-d6", "CD3OD", "CDCl3"]
GROUPS = {"sugar": ["D-glucose", "D-fructose", "sucrose", "D-galactose", "myo-inositol"],
        "lipid": ["glycerol", "1-palmitoyl-2-oleoyl-sn-glycero-3-phosphocholine", "triolein", "palmitic acid", "stearic acid",
                  "oleic acid", "linoleic acid", "alpha-linolenic acid"],
        "choline": ["choline", "phosphocholine", "betaine"],
        "amino_acid": ["L-alanine", "L-valine", "L-leucine", "L-isoleucine", "L-threonine", "L-proline", "L-glutamic acid",
                      "L-glutamine", "L-aspartic acid", "L-asparagine", "gamma-aminobutyric acid", "L-phenylalanine", "L-tyrosine"],
        "organic_acid": ["L-malic acid", "citric acid", "succinic acid", "fumaric acid", "lactic acid", "acetic acid", "quinic acid"]}
GROUP_OF = {t: n for n, ds in GROUPS.items() for t in ds}

rows = list(csv.DictReader(open(ROOT / "store/primary_background_pubchem.tsv", encoding="utf-8"), delimiter="\t"))
column_smi = next(c for c in rows[0] if "smiles" in c.lower())
rows = [r for r in rows if r.get(column_smi)]
seen, ds = set(), []
for r in rows:
    if r["query"] in seen:
        continue
    seen.add(r["query"]); ds.append(r)
g = HsqcGnn()
res = {m: g.predict([r[column_smi] for r in ds], m) for m in SOLVENTS}
with open(ROOT / "store/primary_background.jsonl", "w", encoding="utf-8") as f:
    for i, r in enumerate(ds):
        d = {"name": r["query"], "cid": r["CID"], "smiles": r[column_smi], "background_group": GROUP_OF.get(r["query"], "other"),
             "hsqc_gnn": {m: res[m][i] for m in SOLVENTS}}
        f.write(json.dumps(d, ensure_ascii=False) + "\n")
        print(d["name"], d["background_group"], len(d["hsqc_gnn"]["DMSO-d6"] or []), "CH peaks")
