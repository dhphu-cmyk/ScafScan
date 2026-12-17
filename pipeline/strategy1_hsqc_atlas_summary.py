"""Retraining strategy 1, step 1: summary of the HSQC-Atlas files (Zenodo record of HSQC-Atlas, five CSV files).
"""
import inputs
inputs.install()
import os
import json
from collections import Counter
from pathlib import Path

import pandas as pd

D = Path(os.path.join(os.environ.get("SCAFSCAN_WORKDIR", "workdir"), "hsqc_atlas"))
out = {}
for f in ["papers", "organisms", "structures", "spectra", "hsqc_peaks"]:
    df = pd.read_csv(D / f"{f}.csv", low_memory=False)
    r = {"n_contrib": len(df), "columns": list(df.columns), "example_first_row": {c: str(df[c].iloc[0])[:60] for c in df.columns}}
    part_type = {}
    for c in df.columns:
        n = df[c].nunique(dropna=False)
        if 1 < n <= 30:
            part_type[c] = {str(k)[:40]: int(v) for k, v in Counter(df[c].astype(str)).most_common(12)}
    r["part_type"] = part_type
    out[f] = r
    print("==", f, len(df), "rows |", list(df.columns))
    for c, v in part_type.items():
        print("   ", c, v)
json.dump(out, open(D / "SUMMARY.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
