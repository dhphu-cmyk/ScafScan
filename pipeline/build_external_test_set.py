"""External test compounds: NP-MRD compounds with HSQC peak lists reprocessed from deposited FIDs (development set of
MANGROVE), NaFM labels, scaffold split into the development set (30%) and the locked test set; the MD5 of the locked test set is
recorded. Output: external/dev.jsonl, external/locked.jsonl, external/LOCKED.md5."""
import inputs
inputs.install()
import os
import collections, csv, gzip, hashlib, json, sys
from pathlib import Path

from rdkit import Chem, RDLogger
from rdkit.Chem.Scaffolds import MurckoScaffold

RDLogger.DisableLog("rdApp.*")
ROOT = Path(os.environ.get("SCAFSCAN_WORKDIR", "workdir"))
NP = Path(os.environ.get("SCAFSCAN_NPMRD", "npmrd"))
EXTERNAL = ROOT / "external"
SALTS = bytes.fromhex("636332362d74322d7631").decode()


def scaffold(smi, ik):
    m = Chem.MolFromSmiles(smi)
    s = ""
    if m is not None:
        try:
            s = MurckoScaffold.MurckoScaffoldSmiles(mol=m, includeChirality=False)
        except Exception:
            s = ""
    return s or "acyc:" + ik


def md5(p):
    return hashlib.md5(Path(p).read_bytes()).hexdigest()


def main():
    EXTERNAL.mkdir(exist_ok=True)
    npmrd659 = [json.loads(l) for l in open(NP / "npmrd659_evaluation_set.jsonl", encoding="utf-8")]
    if sys.argv[1] == "smi":
        with open(EXTERNAL / "npmrd659.smi", "w", encoding="utf-8") as f:
            for d in npmrd659:
                f.write(f"{d['smiles']} {d['npid']}\n")
        print(len(npmrd659), "->", EXTERNAL / "npmrd659.smi")
        return
    sign = {json.loads(l)["npid"]: json.loads(l) for l in open(NP / "npmrd659_hsqc_sign.jsonl", encoding="utf-8")}
    nh = {}
    with open(EXTERNAL / "npmrd659_nafm.csv", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            nh[r.get("name") or r.get("name")] = r
    store_ik = {json.loads(l)["inchikey_first_block"] for l in gzip.open(ROOT / "store/components.jsonl.gz", "rt", encoding="utf-8")}
    out = {"dev": [], "locked": []}; stats = collections.Counter(); sc = collections.defaultdict(collections.Counter)
    scaffold_of = {d["npid"]: scaffold(d["smiles"], d["inchikey_first_block"]) for d in npmrd659}
    has = collections.Counter(scaffold_of.values())
    for d in npmrd659:
        k = scaffold_of[d["npid"]]
        kk = k if has[k] <= 15 else k + "|" + d["inchikey_first_block"]
        p = "dev" if int(hashlib.md5((SALTS + kk).encode()).hexdigest()[:8], 16) % 100 < 30 else "locked"
        if sign.get(d["npid"], {}).get("hsqc"):
            peaks = [[x[0], x[1], x[2], x[3], x[4]] for x in sign[d["npid"]]["hsqc"]]; stats["has_sign"] += 1
        else:
            peaks = [[x[0], x[1], x[2], None, None] for x in d["hsqc"]]
        r = nh.get(d["npid"]) or {}
        nafm = {kk: r.get(kk) for kk in ["class", "super_class", "pathway", "confidence", "p_class", "p_super_class",
                                         "p_pathway", "hierarchy_consistent"]} if r else None
        stats["in_store"] += d["inchikey_first_block"] in store_ik
        stats[p] += 1; stats["nafm_" + str((nafm or {}).get("confidence"))] += 1
        if nafm and nafm["confidence"] == "high":
            sc[p][nafm["super_class"]] += 1
        out[p].append({"npid": d["npid"], "inchikey_first_block": d["inchikey_first_block"], "smiles": d["smiles"], "solvent": d["solvent"], "scaffold": k,
                       "hsqc": peaks, "nafm": nafm, "in_inhouse_db": d.get("in_inhouse_db")})
    for p, v in out.items():
        with open(EXTERNAL / f"{p}.jsonl", "w", encoding="utf-8") as f:
            for x in v:
                f.write(json.dumps(x, ensure_ascii=False) + "\n")
    (EXTERNAL / "LOCKED.md5").write_text(f"{md5(EXTERNAL / 'locked.jsonl')}  locked.jsonl\n{md5(EXTERNAL / 'dev.jsonl')}  dev.jsonl\n",
                                 encoding="utf-8")
    brief = dict(stats); brief["superclass_high"] = {p: dict(c.most_common()) for p, c in sc.items()}
    (EXTERNAL / "external_summary.json").write_text(json.dumps(brief, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(brief, ensure_ascii=False, indent=1)); print((EXTERNAL / "LOCKED.md5").read_text())


if __name__ == "__main__":
    main()
