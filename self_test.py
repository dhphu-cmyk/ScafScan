"""Run ScafScan on the two example peak lists and compare with the expected output.

python self_test.py
Expected output (examples/expected_output.json) was produced with the released component library
(library/scafscan_component_library_predicted.jsonl.gz) and the locked weights. P may differ in the last digits between platforms.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from scafscan.predict import run  # noqa: E402

TOL = 1e-3


def main():
    exp = json.load(open(ROOT / "examples" / "expected_output.json", encoding="utf-8"))
    files = [str(ROOT / "examples" / s["sample"] / "hsqc_peaks.csv") for s in exp["samples"]]
    _, res = run(files, "DMSO-d6", "crude", quiet=True)
    ok = True
    for r, e in zip(res, exp["samples"]):
        dP = max(abs(r["P_36"][k] - v) for k, v in e["P_36"].items())
        same_top = [x["superclass"] for x in r["top5"]] == [x["superclass"] for x in e["top5"]]
        same_ev = all([(p["dH"], p["dC"]) for p in x["evidence_peaks"]] == [(p["dH"], p["dC"]) for p in y["evidence_peaks"]]
                      for x, y in zip(r["top5"], e["top5"]))
        print(f"{r['sample']}: max |dP| = {dP:.2e}, same top-5 = {same_top}, same evidence peaks = {same_ev}")
        ok &= dP <= TOL and same_top
    print("self-test passed" if ok else "self-test FAILED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
