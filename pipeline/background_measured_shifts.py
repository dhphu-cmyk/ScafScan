"""Replaces the predicted HSQC peak lists of choline, phosphocholine and betaine in the background by measured values
(BMRB bmse000285 and bmse000069, HMDB0001565)."""
import inputs
inputs.install()
import os
import json, shutil
from pathlib import Path

ROOT = Path(os.environ.get("SCAFSCAN_WORKDIR", "workdir"))
LIT_SHIFTS = {
    "choline": {"source": "BMRB bmse000285 (D2O)", "peaks": [(56.58, 3.195, 3, 3), (70.12, 3.514, 2, 1), (58.33, 4.053, 2, 1)]},
    "betaine": {"source": "BMRB bmse000069 (D2O)", "peaks": [(56.05, 3.255, 3, 3), (68.84, 3.895, 2, 1)]},
    "phosphocholine": {"source": "HMDB0001565 HSQC (H2O)", "peaks": [(56.52, 3.197, 3, 3), (68.90, 3.575, 2, 1), (60.61, 4.149, 2, 1)]},
}
p = ROOT / "store/primary_background.jsonl"
bak = ROOT / "store/primary_background.jsonl.bak-gnn"
if not bak.exists():
    shutil.copy2(p, bak)
out = []
for l in open(bak, encoding="utf-8"):
    d = json.loads(l)
    if d["name"] in LIT_SHIFTS:
        d["hsqc_gnn_source"] = d["hsqc_gnn"]
        d["hsqc_gnn"] = {m: [list(x) for x in LIT_SHIFTS[d["name"]]["peaks"]] for m in d["hsqc_gnn"]}
        d["source_hsqc"] = LIT_SHIFTS[d["name"]]["source"]
    else:
        d["source_hsqc"] = "predicted with the MANGROVE 1.1 GNN predictors"
    out.append(d)
with open(p, "w", encoding="utf-8") as f:
    for d in out:
        f.write(json.dumps(d, ensure_ascii=False) + "\n")
print("replaced:", [d["name"] for d in out if d["name"] in LIT_SHIFTS])
