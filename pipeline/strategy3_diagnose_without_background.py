"""Strategy 3, diagnosis: false Monoterpenoids calls in mixtures without a primary-metabolite background (descriptive). Every peak is
removed in turn and the drop of the Monoterpenoids score is recorded.
"""
import inputs
inputs.install()
import csv, json, time
from collections import Counter, defaultdict

import numpy as np
import torch
from rdkit import Chem, RDLogger

from evaluation_utils import ROOT

RDLogger.DisableLog("rdApp.*")
OUT = ROOT / "results_strategy3"; OUT.mkdir(exist_ok=True)
EVAL_DIR = ROOT / "results_evaluations"
FATTY_CLASSES = ["Fatty Acids and Conjugates", "Fatty acyls", "Fatty amides", "Fatty esters"]
MONO = "Monoterpenoids"
TOL_H, TOL_C = 0.02, 0.3
GLY = [Chem.MolFromSmarts(s) for s in (
    "[#6]-[OX2]-[CH1;R]1-[OX2;R]-[#6;R]-[#6;R](-[OX2])-[#6;R](-[OX2])-[#6;R]1-[OX2]",
    "[#6;!R]-[CH1;R]1-[OX2;R]-[#6;R]-[#6;R](-[OX2])-[#6;R](-[OX2])-[#6;R]1-[OX2]",
    "[#6;R2,R1]-[CH1;R]1-[OX2;R]-[#6;R]-[#6;R](-[OX2])-[#6;R](-[OX2])-[#6;R]1-[OX2]")]


def is_glycosid(smi):
    m = Chem.MolFromSmiles(smi) if smi else None
    return bool(m is not None and any(m.HasSubstructMatch(p) for p in GLY))


def region(h, c):
    if 4.2 <= h <= 6.0 and 88 <= c <= 112:
        return "anomeric/acetal"
    if 2.9 <= h <= 4.6 and 55 <= c < 88:
        return "C-O"
    if c > 112:
        return "olefin/aromatic"
    return "fatty"


def wilson(k, n):
    if n == 0:
        return [None, None]
    z = 1.96; p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d; e = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(c - e, 3), round(c + e, 3)]


def rank_columns(V, l, kb):
    return int(sum(V[s] > V[l] for s in kb) + 1)


def main():
    from locked_model import data
    from evaluate_evidence_peaks import evidence, occlude
    from locked_model import filter_hsqc
    from evaluate_multi_scaffold import compound_peaks, compound_store
    from strategy2_score import load_strategy2
    from locked_model import read_peaks, net
    torch.set_num_threads(8)
    sc, T_scafscan, nets_scafscan, library = data(); jm = sc.index(MONO)
    select = json.load(open(ROOT / "results_strategy2/select_strategy2.json", encoding="utf-8"))
    nets_v = load_strategy2(ROOT / "results_strategy2", select, "scafscan-strategy2-", torch.device("cpu"))
    PH = json.load(open(ROOT / "results_strategy2/score_set/P_SCAFSCAN.json", encoding="utf-8"))
    PV = json.load(open(ROOT / "results_strategy2/score_set/P_strategy2.json", encoding="utf-8"))
    u = compound_store()
    co_isolated = {x["id"]: x for x in json.load(open(EVAL_DIR / "co_isolated/co_isolated_mixture.json", encoding="utf-8"))["mixture"]}
    multi_scaffold = json.load(open(EVAL_DIR / "multi_scaffold/multi_scaffold_mixture.json", encoding="utf-8"))["mixture"]

    kb3 = [s for s in sc if s not in FATTY_CLASSES]; kb3b = [s for s in kb3 if s != "Small peptides"]
    set_ = []
    for x in co_isolated.values():
        set_.append(("co_isolated:" + x["id"], EVAL_DIR / "co_isolated/peaks" / x["id"] / "hsqc_peaks.csv", x["solv"], set(x["cls_name"]),
                    [(c["inchikey_first_block"], c["w"]) for c in x["compounds"]], kb3, "co_isolated"))
    for x in multi_scaffold:
        i = x["id"] if x["b_background"] == 0 else x["id"] + "_no_background"
        compounds = [(c["inchikey_first_block"], c["w"]) for b in x["article"] for c in co_isolated[b]["compounds"]]
        set_.append(("multi_scaffold:" + i, EVAL_DIR / "multi_scaffold/peaks" / i / "hsqc_peaks.csv", x["solv"], set(x["cls_name"]), compounds, kb3b,
                    "multi_scaffold_CDCl3" if x["b_background"] == 0 else "multi_scaffold_no_background"))

    gly_cache = {}
    def has_gly(compounds):
        return any(gly_cache.setdefault(k, is_glycosid(u[k].get("smiles"))) for k, _ in compounds)
    table_gly = defaultdict(lambda: [0, 0])
    wrong = {"SCAFSCAN": [], "strategy2": []}
    for code, path_, solv, cls_name, compounds, kb, group in set_:
        if MONO in cls_name:
            continue
        g = has_gly(compounds)
        for name, V in (("SCAFSCAN", PH), ("strategy2", PV)):
            s = rank_columns(V[code], MONO, kb) <= 3
            for k in (group, "all_"):
                table_gly[f"{name}|{k}|{'has_glycosid' if g else 'no_glycosid'}"][0] += int(s)
                table_gly[f"{name}|{k}|{'has_glycosid' if g else 'no_glycosid'}"][1] += 1
            if s:
                wrong[name].append(code)
    fraction_gly = {k: {"false_call": v[0], "n": v[1], "fraction": round(v[0] / v[1], 3), "CI_WILSON": wilson(*v)} for k, v in sorted(table_gly.items())}
    print(json.dumps({k: (v["false_call"], v["n"]) for k, v in fraction_gly.items()}), flush=True)

    by_code = {t[0]: t for t in set_}; res = {}; counts = {"SCAFSCAN": defaultdict(Counter), "strategy2": defaultdict(Counter)}; t0 = time.time()
    for name, nets in (("SCAFSCAN", nets_scafscan), ("strategy2", nets_v)):
        for code in wrong[name]:
            _, path_, solv, cls_name, compounds, kb, group = by_code[code]
            rows = read_peaks(path_); keep, _, _ = filter_hsqc(rows, solv, "high"); d = net([rows[i] for i in keep])
            idx, z, D = occlude(nets, library, d, solv); bc = evidence(D[:, jm], k=5)
            ref = []
            for k, w in compounds:
                x = u[k]
                ref += [(h, c, k) for h, c, _ in compound_peaks(x, w)]
            ds = []
            for kk in bc:
                h, c = float(d[idx[kk], 1]), float(d[idx[kk], 0])
                source_info = sorted({k for a, b, k in ref if abs(a - h) <= TOL_H and abs(b - c) <= TOL_C})
                src = [{"inchikey_first_block": k, "sc": u[k].get("sc"), "cl": u[k].get("cl"), "glycosid": gly_cache.setdefault(k, is_glycosid(u[k].get("smiles")))}
                       for k in source_info]
                region_name = region(h, c)
                ds.append({"dH": round(h, 3), "dC": round(c, 1), "delta": round(float(D[kk, jm]), 3), "region": region_name, "source": src})
                counts[name]["region"][region_name] += 1
                if not src:
                    counts[name]["cls_source"]["(no match)"] += 1
                for s in src:
                    counts[name]["cls_source"][s["sc"]] += 1 / len(src)
                    counts[name]["class_source"][s["cl"]] += 1 / len(src)
                    counts[name]["glycosid_source"]["has" if s["glycosid"] else "no"] += 1 / len(src)
                    counts[name][f"region|{'gly' if s['glycosid'] else 'no_gly'}"][region_name] += 1 / len(src)
            res.setdefault(name, {})[code] = {"group": group, "solv": solv, "cls_name": sorted(cls_name), "rank_mono": rank_columns((PH if name == "SCAFSCAN" else PV)[code], MONO, kb),
                                          "peaks_evidence": ds}
            print(name, code, f"{time.time() - t0:.0f}s", [(x["dH"], x["dC"], x["region"], (x["source"][0]["cl"] if x["source"] else "-")) for x in ds], flush=True)

    has_n = Counter(); n_compounds = 0
    for code, path_, solv, cls_name, compounds, kb, group in set_:
        if MONO in cls_name:
            continue
        for k, _ in compounds:
            has_n[u[k].get("sc")] += 1; n_compounds += 1

    from strategy2_simulator import SOLVENT_TRANSFER
    zen = defaultdict(list)
    for r in list(csv.reader(open(ROOT / "measured_primary_metabolites/peaklists_compounds.csv", encoding="utf-8-sig"), delimiter="\t"))[1:]:
        zen[r[0].strip()].append((float(r[1]), float(r[2])))
    background = {json.loads(l)["name"]: json.loads(l) for l in open(ROOT / "store/primary_background_strategy2.jsonl", encoding="utf-8")}
    offset = {}
    for label, positions in (("D-Glucose", "D-glucose"), ("D-Mannose", "D-mannose"), ("D-Xylose", "D-xylose"), ("Raffinose", "raffinose")):
        R = []
        for share in background[positions]["form"]:
            src = share.get("transferred_from", {}).get("DMSO-d6") or [None] * len(share["hsqc"]["DMSO-d6"])
            for (c, h, *_), s in zip(share["hsqc"]["DMSO-d6"], src):
                nets_, _, mc_, _ = SOLVENT_TRANSFER[(s, "DMSO-d6")] if s else (0, 0, 0, 0)
                R.append((h + nets_, c + mc_, s or "DMSO"))
        dd = []
        for h, c in zen[label]:
            cand = [(abs(c - (rc)), rc, rh, s) for rh, rc, s in R if abs(h - rh) <= 0.05]
            if cand:
                _, rc, rh, s = min(cand); dd.append((round(c - rc, 2), s))
        v = np.array([a for a, _ in dd]); dc_offsets_dmso = np.array([a for a, s in dd if s == "DMSO"])
        offset[label] = {"primary": len(dd), "median_dc": round(float(np.median(v)), 2) if len(v) else None,
                    "IQR": [round(float(np.percentile(v, 25)), 2), round(float(np.percentile(v, 75)), 2)] if len(v) else None,
                    "median_dc_only_contrib_from_DMSO": round(float(np.median(dc_offsets_dmso)), 2) if len(dc_offsets_dmso) else None, "n_from_DMSO": int(len(dc_offsets_dmso))}

    def compact(c):
        return {k: round(v, 2) for k, v in sorted(c.items(), key=lambda x: -x[1])}
    out = {"design": "analysis plan of strategies 2 and 3, section 1",
           "n_sample_false_call": {t: len(v) for t, v in wrong.items()},
           "false_call_by_group": {t: dict(Counter(by_code[m][6] for m in v)) for t, v in wrong.items()},
           "fraction_false_call_by_glycosid": fraction_gly,
           "counts": {t: {k: compact(c) for k, c in v.items()} for t, v in counts.items()},
           "frequency_has_n_cls_compound": {k: round(v / n_compounds, 3) for k, v in has_n.most_common(15)},
           "offset_dc_zenodo_minus_strategy2_DMSO": offset,
           "sample": res}
    (OUT / "diagnosis_no_background.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({k: out[k] for k in ("n_sample_false_call", "false_call_by_group", "counts", "frequency_has_n_cls_compound", "offset_dc_zenodo_minus_strategy2_DMSO")},
                     ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
