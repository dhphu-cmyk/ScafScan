"""Retraining strategy 1: splits HSQC-Atlas and builds the compound lists of the new locked set, the development set and the
HSQC-Atlas training and validation components.
"""
import inputs
inputs.install()
import os
import collections, csv, gzip, hashlib, json, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_external_test_set import scaffold

G = Path(os.environ.get("SCAFSCAN_WORKDIR", "workdir"))
V = G / "hsqc_atlas/strategy1"; STRATEGY1 = G / "strategy1"
SALTS = bytes.fromhex("6578736361662d76332d636869612d7631").decode()
DIRECT = "direct_hsqc_measured"


class UF:
    def __init__(self, ks):
        self.p = {k: k for k in ks}

    def find(self, k):
        while self.p[k] != k:
            self.p[k] = self.p[self.p[k]]; k = self.p[k]
        return k

    def union(self, a, b):
        a, b = self.find(a), self.find(b)
        if a != b:
            self.p[max(a, b)] = min(a, b)


def read_nafm():
    out = {}
    with open(V / "nafm_out.csv", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            out[r.get("name") or r.get("name")] = r
    return out


def group(ds, correct_article):
    uf = UF([d["inchikey_first_block"] for d in ds])
    scaffold_of = collections.Counter(d["scaffold"] for d in ds)
    by_ = collections.defaultdict(list)
    for d in ds:
        if not d["scaffold"].startswith("acyc:") and scaffold_of[d["scaffold"]] <= 15:
            by_["k:" + d["scaffold"]].append(d["inchikey_first_block"])
        if correct_article:
            for b in d["article"]:
                by_["b:" + b].append(d["inchikey_first_block"])
    for v in by_.values():
        for x in v[1:]:
            uf.union(v[0], x)
    return {d["inchikey_first_block"]: uf.find(d["inchikey_first_block"]) for d in ds}


def part(k):
    b = int(hashlib.md5((SALTS + k).encode()).hexdigest()[:8], 16) % 100
    return "strategy1" if b < 35 else ("val" if b < 45 else "train")


def main():
    STRATEGY1.mkdir(exist_ok=True)
    voc = json.loads((G / "vocabulary.json").read_text(encoding="utf-8")); vocab = set(voc["sc"])
    U = [json.loads(l) for l in open(V / "atlas_u.jsonl", encoding="utf-8")]
    gnn = {json.loads(l)["inchikey_first_block"]: json.loads(l) for l in open(V / "atlas_gnn.jsonl", encoding="utf-8")}
    nf = read_nafm()
    allowed_routes = set(json.load(open(V / "extraction_error_by_route.json", encoding="utf-8"))["routes_passed"])
    split = json.loads((G / "store/split.json").read_text(encoding="utf-8"))
    has_lit = {}
    for l in gzip.open(G / "store/components.jsonl.gz", "rt", encoding="utf-8"):
        d = json.loads(l); has_lit[d["inchikey_first_block"]] = bool(d.get("hsqc_lit"))
    for d in U:
        d["scaffold"] = scaffold(d["smiles"], d["inchikey_first_block"])
    g = group(U, True)
    large = collections.Counter(g.values()).most_common(1)[0][1]
    method = "article+scaffold"
    if large > 0.2 * len(U):
        method = "only_scaffold"
        scaffold_of = collections.Counter(d["scaffold"] for d in U)
        g = {d["inchikey_first_block"]: (d["scaffold"] if scaffold_of[d["scaffold"]] <= 15 else d["scaffold"] + "|" + d["inchikey_first_block"]) for d in U}
    stats = collections.Counter(); out_tp, out_store, strategy1, adev, new_locked_test = [], [], [], [], []
    for d in U:
        ik = d["inchikey_first_block"]; ph = part(g[ik]); gx = gnn.get(ik) or {"spectra": [], "m": None}
        res = {p["spectrum_id"]: p for p in gx["spectra"]}
        spectra = [(p, res[p["spectrum_id"]]) for p in d["spectra"] if res.get(p["spectrum_id"], {}).get("passed") and p["route"] in allowed_routes]
        if not spectra:
            stats["drop_check_structure"] += 1; continue
        if ik in split:
            stats[f"in_store_{split[ik]}"] += 1
            if ph != "strategy1" and not has_lit.get(ik):
                p, k = max(spectra, key=lambda x: len(x[0]["pairs"]))
                out_store.append({"inchikey_first_block": ik, "lit": [[c[0], c[1], n] for c, n in zip(p["pairs"], k["nh"])], "spectrum_id": p["spectrum_id"],
                               "route": p["route"]})
            continue
        n = nf.get(ik) or {}
        label_vectors = {"sc": n.get("super_class"), "pw": n.get("pathway"), "cl": n.get("class"), "level": n.get("confidence")}
        if label_vectors["level"] != "high" or label_vectors["sc"] not in vocab:
            stats[f"drop_nafm_{ph}"] += 1; continue
        base = {"id": "ATL:" + ik, "inchikey_first_block": ik, "smiles": d["smiles"], "scaffold": d["scaffold"], "group": g[ik], "part": ph,
                "sc": label_vectors["sc"], "pw": label_vectors["pw"], "cl": label_vectors["cl"], "m": gx["m"]}
        if ph in ("train", "val"):
            p, k = max(spectra, key=lambda x: len(x[0]["pairs"]))
            out_tp.append(dict(base, lit=[[c[0], c[1], nn] for c, nn in zip(p["pairs"], k["nh"])], spectrum_id=p["spectrum_id"],
                              route=p["route"], source_solvent=p["source_solvent"]))
            stats[f"tp_{ph}"] += 1
        if ph in ("strategy1", "val"):
            p, k = max(spectra, key=lambda x: len(x[0]["pairs"]))
            r = dict(base, lit=[[c[0], c[1], nn] for c, nn in zip(p["pairs"], k["nh"])], spectrum_id=p["spectrum_id"], route=p["route"],
                     source_solvent=p["source_solvent"], article=p["paper_id"], n_direct=sum(c[3] == DIRECT for c in p["pairs"]))
            (strategy1 if ph == "strategy1" else adev).append(r); stats[f"set_{ph}"] += 1
        if ph == "strategy1":
            p, k = max(spectra, key=lambda x: sum(c[3] == DIRECT for c in x[0]["pairs"]))
            comp_info = [[c[0], c[1], nn] for c, nn in zip(p["pairs"], k["nh"]) if c[3] == DIRECT]
            if len(comp_info) >= 3:
                new_locked_test.append(dict(base, lit=comp_info, spectrum_id=p["spectrum_id"], route=p["route"], source_solvent=p["source_solvent"], article=p["paper_id"]))
    background = {}
    for l in open(G / "store/primary_background.jsonl", encoding="utf-8"):
        x = json.loads(l); n = nf.get("BACKGROUND:" + x["name"]) or {}
        has = float(n.get("p_super_class") or 0) >= 0.7
        background[x["name"]] = {"sc": n.get("super_class") if has else None, "pw": n.get("pathway") if has else None,
                         "cl": n.get("class") if has else None, "sc_nafm": n.get("super_class"), "level": n.get("confidence"),
                         "xs_sc": n.get("p_super_class"), "m": len(next(iter(x["hsqc_gnn"].values())) or [])}
    (V / "background_nafm.json").write_text(json.dumps(background, ensure_ascii=False, indent=1), encoding="utf-8")
    for p, v in ((V / "atlas_components.jsonl", out_tp), (V / "store_assign_lit.jsonl", out_store), (STRATEGY1 / "strategy1_locked.jsonl", strategy1), (STRATEGY1 / "strategy1_dev.jsonl", adev),
                 (STRATEGY1 / "strategy1_direct.jsonl", new_locked_test)):
        with open(p, "w", encoding="utf-8") as f:
            for x in v:
                f.write(json.dumps(x, ensure_ascii=False) + "\n")
    md5 = lambda p: hashlib.md5(p.read_bytes()).hexdigest()
    (STRATEGY1 / "MD5.txt").write_text("".join(f"{md5(STRATEGY1 / f)}  {f}\n" for f in ("strategy1_locked.jsonl", "strategy1_direct.jsonl", "strategy1_dev.jsonl")), encoding="utf-8")
    sc = lambda v: dict(collections.Counter(x["sc"] for x in v).most_common())
    brief = {"method_group": method, "group_large_pick": large, "U": len(U), "n_group": len(set(g.values())), "counts": dict(stats),
           "strategy1_n_compound": len(strategy1), "strategy1_superclass": sc(strategy1), "strategy1_route": dict(collections.Counter(x["route"] for x in strategy1)),
           "strategy1_n_articles": len({x["article"] for x in strategy1}), "strategy1_direct_n_compound": len(new_locked_test), "strategy1_direct_superclass": sc(new_locked_test),
           "adev_n_compound": len(adev), "adev_superclass": sc(adev),
           "tp_train_superclass": sc([x for x in out_tp if x["part"] == "train"]), "tp_val": sum(x["part"] == "val" for x in out_tp),
           "store_assign_lit": len(out_store), "background": {k: v["sc"] for k, v in background.items()},
           "md5": (STRATEGY1 / "MD5.txt").read_text(encoding="utf-8")}
    (V / "split_summary.json").write_text(json.dumps(brief, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(brief, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
