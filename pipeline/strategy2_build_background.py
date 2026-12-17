"""Retraining strategy 2: builds the primary-metabolite background from measured shifts (with the source of every peak list).
"""
import inputs
inputs.install()
import os
import hashlib, json, sqlite3
from pathlib import Path

ROOT = Path(os.environ.get("SCAFSCAN_WORKDIR", "workdir")); SOURCE_DIR = ROOT / "store/strategy2_source_delta"
DB = os.environ.get("SCAFSCAN_INHOUSE_DB", "inhouse_nmr_database.sqlite")
SOLV = ["DMSO-d6", "CD3OD"]
POSITIVE = {"D-glucose": 3.0, "D-fructose": 3.0, "sucrose": 3.0, "myo-inositol": 1.5, "D-galactose": 1.0, "D-mannose": 1.0, "D-xylose": 1.0,
         "L-arabinose": 1.0, "L-rhamnose": 1.0, "raffinose": 1.0}
AMIN = ["L-alanine", "L-valine", "L-leucine", "L-isoleucine", "L-threonine", "L-proline", "L-glutamic acid", "L-glutamine",
        "L-aspartic acid", "L-asparagine", "gamma-aminobutyric acid", "L-phenylalanine", "L-tyrosine"]
ACID = ["L-malic acid", "citric acid", "succinic acid", "fumaric acid", "lactic acid", "acetic acid", "quinic acid", "shikimic acid"]
BMRB_SELECT = {"L-alanine": "bmse000028", "L-valine": "bmse000860", "L-leucine": "bmse000042", "L-isoleucine": "bmse000866",
             "L-threonine": "bmse000859", "L-proline": "bmse000947", "L-glutamic acid": "bmse000037", "L-glutamine": "bmse000038",
             "L-aspartic acid": "bmse000875", "L-asparagine": "bmse000030", "gamma-aminobutyric acid": "bmse000871",
             "L-phenylalanine": "bmse000045", "L-tyrosine": "bmse000051", "L-malic acid": "bmse000238", "citric acid": "bmse000076",
             "succinic acid": "bmse000183", "fumaric acid": "bmse000083", "lactic acid": "bmse000979", "acetic acid": "bmse000857",
             "quinic acid": "bmse000306"}
BMRB_DC = -2.02
INHOUSE_DB_D2O = {("D-glucose", "alpha-pyranose"): "S104:1a", ("D-glucose", "beta-pyranose"): "S104:1b",
             ("D-mannose", "alpha-pyranose"): "S2065:aMan", ("D-mannose", "beta-pyranose"): "S2065:bMan"}
NAME_STANDARD = {"glucose": "D-glucose", "fructose": "D-fructose", "galactose": "D-galactose", "mannose": "D-mannose", "xylose": "D-xylose",
             "arabinose": "L-arabinose", "rhamnose": "L-rhamnose", "inositol": "myo-inositol", "malic acid": "L-malic acid",
             "l-(-)-malic acid": "L-malic acid", "dl-malic acid": "L-malic acid", "(-)-quinic acid": "quinic acid", "d-(-)-quinic acid": "quinic acid",
             "(-)-shikimic acid": "shikimic acid", "l-lactic acid": "lactic acid", "dl-lactic acid": "lactic acid"}


def standard_name(t):
    k = t.strip().lower()
    for x in list(POSITIVE) + AMIN + ACID:
        if x.lower() == k:
            return x
    if k in NAME_STANDARD:
        return NAME_STANDARD[k]
    for locked, v in NAME_STANDARD.items():
        if k.endswith(locked) and len(locked) > 5:
            return v
    return t.strip()


def standard_form(d):
    k = (d or "single_form").strip().lower().replace("α", "alpha").replace("β", "beta").replace(" ", "-")
    return k


def peaks_from_positions(positions):
    out, residual = [], 0
    for v in positions:
        dC, dH = v.get("dC"), [x for x in (v.get("dH") or []) if x is not None]
        if dC is None or not dH:
            continue
        residual += 1
        nh = {"CH": 1, "CH2": 2, "CH3": 3}.get(str(v.get("excluded", "CH")).upper(), 1)
        if nh == 2 and len(dH) >= 2:
            out += [[float(dC), float(h), 1, 2] for h in dH[:2]]
        else:
            out.append([float(dC), float(dH[0]), nh, nh])
    return out if positions and residual >= 0.7 * len(positions) else None


def read_literature_deltas():
    ds = []
    for f in ("literature_deltas.json", "literature_deltas_2.json"):
        p = SOURCE_DIR / f
        if p.exists():
            ds += [dict(d, _file=f) for d in json.load(open(p, encoding="utf-8"))]
    return ds


def inhouse_db_d2o(cid):
    kept = sqlite3.connect(f"file:{inputs.require(DB).as_posix()}?mode=ro", uri=True)
    rows = kept.execute("select nucleus, atom, delta from signal where compound_id=?", (cid,)).fetchall()
    num = lambda a: "".join(variant for variant in a.replace("6R", "6").replace("6S", "6").replace("6a", "6").replace("6b", "6") if variant.isdigit())
    C = {num(a): d for n, a, d in rows if n == "13C"}; Hs = {}
    for n, a, d in rows:
        if n == "1H":
            Hs.setdefault(num(a), []).append(d)
    return peaks_from_positions([{"position": k, "excluded": "CH2" if k == "6" else "CH", "dH": Hs[k], "dC": C[k]} for k in sorted(C) if k in Hs])


def bmrb_d2o(code):
    d = json.load(open(SOURCE_DIR / "bmrb/bmrb_pair_hsqc.json", encoding="utf-8"))
    r = next(x for ds in d.values() for x in ds if x["id"] == code); out = []
    for c in r["pairs"]:
        dc = round(c["dC"] + BMRB_DC, 3); nh = c["nH"]
        if nh == 2 and len(c["dH"]) >= 2:
            out += [[dc, h, 1, 2] for h in c["dH"][:2]]
        else:
            out.append([dc, c["dH"][0], nh, nh])
    u = []
    for x in out:
        if x not in u:
            u.append(x)
    return u, r["condition"]


TUNING = {"hobley_D2O": (0.12, -0.11), "dss": (0.0, BMRB_DC)}
SOLVENT_PRIORITY = {"DMSO-d6": ["DMSO-d6", "CD3OD", "D2O"], "CD3OD": ["CD3OD", "D2O", "DMSO-d6"]}


def tuning_lit(d, rows):
    citation_text = str((d.get("source") or {}).get("citation", "")) + str(d.get("reference", ""))
    if d.get("solvent") == "D2O" and "Hobley" in citation_text:
        k = "hobley_D2O"
    elif d.get("solvent") == "D2O" and ("nmrshiftdb2" in citation_text or "DSS" in citation_text or "TSP" in citation_text):
        k = "dss"
    else:
        return rows, None
    dh, dc = TUNING[k]
    return [[round(r[0] + dc, 3), round(r[1] + dh, 4), r[2], r[3]] for r in rows], k


def main():
    compounds, drop = {}, []
    new = lambda: {"shifts": {}, "source": {}, "fraction": {}}
    for d in read_literature_deltas():
        name = standard_name(d["compounds"]); form = standard_form(d.get("form")); solv = d.get("solvent")
        if name == "raffinose":
            form = "single_form"
        x = compounds.setdefault(name, {}).setdefault(form, new())
        if d.get("fraction_can_table") is not None and solv not in x["fraction"]:
            x["fraction"][solv] = float(d["fraction_can_table"])
        rows = peaks_from_positions(d.get("position", []))
        if not rows:
            drop.append((name, form, solv, d["_file"], "missing δH–δC pairs")); continue
        if solv in x["shifts"] or solv not in SOLV + ["D2O"]:
            drop.append((name, form, solv, d["_file"], "duplicate or other solvent")); continue
        rows, hc = tuning_lit(d, rows)
        n = d.get("source") or {}
        x["shifts"][solv] = rows
        x["source"][solv] = f"{n.get('citation', '')}; doi:{n.get('doi', '')}; {n.get('table', '')}; p.{n.get('page', '')}" + (f"; corrected {hc}" if hc else "")
    for (name, form), cid in INHOUSE_DB_D2O.items():
        x = compounds.setdefault(name, {}).setdefault(form, new())
        if "D2O" not in x["shifts"]:
            x["shifts"]["D2O"] = inhouse_db_d2o(cid); x["source"]["D2O"] = f"in-house database {cid} (D2O)"
    hq = json.load(open(SOURCE_DIR / "bmrb/bmrb_hsqc.json", encoding="utf-8"))
    for name, v in hq.items():
        if v["contrib"] and not any(X in g["shifts"] for g in compounds.get(name, {}).values() for X in SOLV + ["D2O"]):
            compounds.setdefault(name, {})["equilibrium_mixture"] = {"shifts": {"D2O": [[round(r[0] + BMRB_DC, 3), r[1], r[2], r[3]] for r in v["contrib"]]},
                                                             "source": {"D2O": f"BMRB {v['id']} 2D HSQC peak list (D2O, pH {v['pH']}, δC - 2.02 for DSS to TMS)"},
                                                             "fraction": {}}
    for name, code in BMRB_SELECT.items():
        forms = compounds.setdefault(name, {})
        if not any(g["shifts"] for g in forms.values()):
            rows, conditions = bmrb_d2o(code); x = forms.setdefault("single_form", new())
            x["shifts"]["D2O"] = rows; x["source"]["D2O"] = f"BMRB {code} (D2O, pH {conditions.get('pH', ['?'])[0]}, δC−2.02 DSS→TMS)"
    ds = []
    for name, forms in compounds.items():
        group = "sugar" if name in POSITIVE else "amino_acid" if name in AMIN else "organic_acid" if name in ACID else None
        if group is None:
            drop.append((name, "", "", "", "not in the list")); continue
        out = []
        for form, x in forms.items():
            if not x["shifts"]:
                continue
            hs, cd, source_info = {}, {}, {}
            for X in SOLV:
                Y = next((y for y in SOLVENT_PRIORITY[X] if y in x["shifts"]), None)
                if Y is None:
                    continue
                rows = [list(r) for r in x["shifts"][Y]]; src = [None if Y == X else Y] * len(rows); sources = [x["source"][Y]]
                if Y != "D2O" and "D2O" in x["shifts"] and not any(r[3] == 2 for r in rows):
                    add = [list(r) for r in x["shifts"]["D2O"] if r[3] == 2]
                    rows += add; src += ["D2O"] * len(add)
                    if add:
                        sources.append(f"CH2 added from {x['source']['D2O']}")
                hs[X] = rows; cd[X] = src; source_info[X] = " | ".join(sources)
            fractions = {X: x["fraction"][X] for X in SOLV if X in x["fraction"]}
            if not fractions:
                fractions = {"default": 1.0}
            out.append({"form_name": form, "fraction": fractions, "hsqc": hs, "transferred_from": cd, "source": source_info})
        for X in SOLV:
            if not all(X in g["fraction"] for g in out):
                for g in out:
                    g["fraction"].pop(X, None)
        for g in out:
            g["fraction"].setdefault("default", 1.0)
        if out:
            ds.append({"name": name, "background_group": group, "kind": "shifts", "weights": POSITIVE.get(name, 1.0), "form": out})
    for l in open(ROOT / "store/primary_background.jsonl", encoding="utf-8"):
        d = json.loads(l)
        if d["background_group"] in ("lipid", "choline"):
            d["kind"] = "scafscan"; ds.append(d)
    p = ROOT / "store/primary_background_strategy2.jsonl"
    with open(p, "w", encoding="utf-8") as f:
        for d in ds:
            f.write(json.dumps(d, ensure_ascii=False) + "\n")
    brief = lambda s: sorted({str(v) for v in s})
    table = {"compounds": {d["name"]: {"group": d["background_group"], "kind": d["kind"],
                                "form": {g["form_name"]: {"fraction": g["fraction"], **{X: {"source_contrib": brief(g["transferred_from"].get(X, [])), "source": g["source"].get(X),
                                                                                  "n_contrib": len(g["hsqc"].get(X, []))} for X in SOLV}}
                                         for g in d.get("form", [])}} for d in ds},
            "dropped_records": [list(b) for b in drop]}
    (SOURCE_DIR / "background_strategy2_source.json").write_text(json.dumps(table, ensure_ascii=False, indent=1), encoding="utf-8")
    from collections import Counter
    print("n compounds", len(ds), dict(Counter(d["background_group"] for d in ds)), "| records dropped", len(drop))
    for d in ds:
        if d["kind"] == "shifts":
            print(d["name"], [(g["form_name"], {X: brief(g["transferred_from"][X]) for X in g["hsqc"]}, len(g["hsqc"].get("DMSO-d6", [])), g["fraction"]) for g in d["form"]])
    print("md5 primary_background_strategy2.jsonl", hashlib.md5(p.read_bytes()).hexdigest())


if __name__ == "__main__":
    main()
