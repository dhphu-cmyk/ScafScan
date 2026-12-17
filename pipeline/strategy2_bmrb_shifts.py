"""Retraining strategy 2: retrieves measured chemical shifts of primary metabolites from BMRB (metabolomics entries) to build the
measured primary-metabolite background.
"""
import inputs
inputs.install()
import os
import json, sys, time
from pathlib import Path

import requests

ROOT = Path(os.environ.get("SCAFSCAN_WORKDIR", "workdir")); OUT = ROOT / "store/strategy2_source_delta/bmrb"; OUT.mkdir(parents=True, exist_ok=True)
API = "https://api.bmrb.io/deviation"
NAMES = {"D-glucose": "glucose", "D-fructose": "fructose", "sucrose": "sucrose", "D-galactose": "galactose", "D-mannose": "mannose",
       "D-xylose": "xylose", "L-arabinose": "arabinose", "L-rhamnose": "rhamnose", "raffinose": "raffinose", "myo-inositol": "inositol",
       "L-alanine": "alanine", "L-valine": "valine", "L-leucine": "leucine", "L-isoleucine": "isoleucine", "L-threonine": "threonine",
       "L-proline": "proline", "L-glutamic acid": "glutamic", "L-glutamine": "glutamine", "L-aspartic acid": "aspartic",
       "L-asparagine": "asparagine", "gamma-aminobutyric acid": "aminobutyric", "L-phenylalanine": "phenylalanine", "L-tyrosine": "tyrosine",
       "L-malic acid": "malic", "citric acid": "citric", "succinic acid": "succinic", "fumaric acid": "fumaric", "lactic acid": "lactic",
       "acetic acid": "acetic", "quinic acid": "quinic"}
HDR = {"User-Agent": "scafscan-strategy2/1.0 (research script)"}


def get(url, **k):
    time.sleep(1.0)
    r = requests.get(url, headers=HDR, timeout=60, **k); r.raise_for_status(); return r.json()


def find():
    out = {}
    for name, q in NAMES.items():
        try:
            res = get(f"{API}/instant", params={"term": q, "database": "metabolomics"})
        except Exception as e:
            out[name] = {"error": str(e)}; continue
        out[name] = [{"id": x["value"], "label": x.get("label"), "formula": x.get("formula"), "smiles": x.get("smiles")}
                    for x in res if str(x.get("value", "")).startswith("bmse")]
        print(name, [(x["id"], x["label"]) for x in out[name]][:8], flush=True)
    (OUT / "_find.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")


def loop(sf, cat):
    for lp in sf.get("loops", []):
        if lp["category"] == cat:
            return [dict(zip(lp["tags"], row)) for row in lp["data"]]
    return []


def extract_entry(entry):
    sfs = entry["saveframes"]; cond = {}; sol = []
    bond, cs = [], []
    for sf in sfs:
        cat = sf["category"]
        if cat == "sample":
            sol += [{k: v for k, v in r.items() if k in ("Mol_common_name", "Isotopic_labeling", "Concentration_val", "Concentration_val_units")}
                    for r in loop(sf, "_Sample_component")]
        if cat == "sample_conditions":
            cond.update({r.get("Type"): (r.get("Val"), r.get("Val_units")) for r in loop(sf, "_Sample_condition_variable")})
        if cat == "chem_comp":
            bond += loop(sf, "_Chem_comp_bond")
        if cat == "assigned_chemical_shifts":
            cs += loop(sf, "_Atom_chem_shift")
    dC = {}; dH = {}
    for r in cs:
        try:
            v = float(r["Val"])
        except (TypeError, ValueError):
            continue
        (dC if r.get("Atom_type") == "C" else dH if r.get("Atom_type") == "H" else {}).setdefault(r["Atom_ID"], []).append(v)
    ke = {}
    for b in bond:
        a1, a2 = b.get("Atom_ID_1"), b.get("Atom_ID_2")
        for x, y in ((a1, a2), (a2, a1)):
            if x and y and x.startswith("C") and y.startswith("H"):
                ke.setdefault(x, []).append(y)
    pairs = []
    for c, hs in ke.items():
        if c in dC:
            h = sorted({round(float(sum(dH[x]) / len(dH[x])), 4) for x in hs if x in dH})
            if h:
                pairs.append({"C": c, "H": hs, "dC": round(sum(dC[c]) / len(dC[c]), 3), "dH": h, "nH": len(hs)})
    return {"condition": cond, "sample": sol, "pairs": pairs, "n_dc": len(dC), "n_dh": len(dH)}


SELECT = {"D-glucose": "000855 000797 000015", "D-fructose": "001005 001012 000010", "sucrose": "000918 000804 000119",
        "D-galactose": "001006 000013", "D-mannose": "000882 000874 000018", "D-xylose": "000898 000026", "L-arabinose": "000213",
        "raffinose": "000221", "myo-inositol": "000901 000103", "L-alanine": "000994 000028", "L-valine": "000860 000811 000052",
        "L-leucine": "000920 000042", "L-isoleucine": "000884 000866 000041", "L-threonine": "000859 000810 000049",
        "L-proline": "000947 000047", "L-glutamic acid": "000913 001013 000037", "L-glutamine": "001014 000038",
        "L-aspartic acid": "000875 000031", "L-asparagine": "000912 000030", "gamma-aminobutyric acid": "000871 000820 000340",
        "L-phenylalanine": "000900 000921 001016 000045", "L-tyrosine": "000051", "L-malic acid": "000904 000046 000238",
        "citric acid": "000076", "succinic acid": "000968 000183", "fumaric acid": "000083", "lactic acid": "000979 000818 000208",
        "acetic acid": "000857 000817 000191", "quinic acid": "000306"}


def download():
    t = json.load(open(OUT / "_find.json", encoding="utf-8")); out = {}
    for name, code in SELECT.items():
        ds = [x for x in t[name] if x["id"][4:] in code.split()]
        assert len(ds) == len(code.split()), (name, code)
        for x in ds:
            p = OUT / f"{x['id']}.json"
            if not p.exists():
                try:
                    p.write_text(json.dumps(get(f"{API}/entry/{x['id']}", params={"format": "json"})), encoding="utf-8")
                except Exception as e:
                    print("error", x["id"], e); continue
            e = json.load(open(p, encoding="utf-8"))[x["id"]]
            r = extract_entry(e); r.update(id=x["id"], label=x["label"], smiles=x["smiles"])
            out.setdefault(name, []).append(r)
            print(name, x["id"], x["label"], r["condition"].get("pH"), [m.get("Mol_common_name") for m in r["sample"]][:3], len(r["pairs"]), "pairs", flush=True)
    (OUT / "bmrb_pair_hsqc.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")


HSQC_SELECT = {"sucrose": "bmse000119", "myo-inositol": "bmse000103", "D-fructose": "bmse000010", "D-xylose": "bmse000026",
             "L-arabinose": "bmse000213", "D-galactose": "bmse000013"}


def hsqc():
    out = {}
    for name, code in HSQC_SELECT.items():
        e = json.load(open(OUT / f"{code}.json", encoding="utf-8"))[code]; pk = {}; dept = []; cond = {}
        for sf in e["saveframes"]:
            tg = dict((t[0], t[1]) for t in sf["tags"])
            if sf["category"] == "sample_conditions":
                cond.update({r.get("Type"): r.get("Val") for r in loop(sf, "_Sample_condition_variable")})
            if sf["category"] != "spectral_peak_list":
                continue
            name_lit = str(tg.get("Experiment_name", ""))
            if "HSQC" in name_lit.upper():
                for r in loop(sf, "_Peak_char"):
                    pk.setdefault(r["Peak_ID"], {})[r["Spectral_dim_ID"]] = float(r["Chem_shift_val"])
            if "DEPT135" in name_lit.upper().replace(" ", "").replace("-", ""):
                dept += [(float(r["Chem_shift_val"]), r.get("Phase_val")) for r in loop(sf, "_Peak_char")]
        rows = []
        dims = sorted(pk.values(), key=lambda x: -x.get("2", 0))
        for p in dims:
            h, c = p.get("1"), p.get("2")
            if h is None or c is None:
                continue
            ph = min(dept, key=lambda x: abs(x[0] - c)) if dept else None
            ch2 = bool(ph and abs(ph[0] - c) <= 0.1 and str(ph[1]).lower().startswith("neg"))
            same = sum(abs(q.get("2", -99) - c) <= 0.05 for q in dims)
            rows.append([round(c, 3), round(h, 4), 1 if (ch2 and same >= 2) else (2 if ch2 else 1), 2 if ch2 else 1])
        out[name] = {"id": code, "pH": cond.get("pH"), "fit_temperature": cond.get("temperature"), "n_peaks": len(rows), "contrib": rows,
                    "has_dept135": bool(dept)}
        print(name, code, len(rows), "peaks; CH2:", sum(r[3] == 2 for r in rows), "| DEPT", bool(dept), rows[:4], flush=True)
    (OUT / "bmrb_hsqc.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    {"find": find, "download": download, "hsqc": hsqc}[sys.argv[1]]()
