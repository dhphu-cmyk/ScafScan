"""Scaffold novelty of the spike-in compounds and of the constituents of the co-isolated mixtures relative to the training data.

Non-generic Bemis-Murcko scaffold (primary) and generic cyclic skeleton (sensitivity S1) are compared with those of
  - the training reference: all structures of the training partition of the component library plus the estimation part of the
    reference set (primary), or
  - the structures that entered training as labeled components or library entries (sensitivity S2): high-confidence label and at
    least one predicted peak list in the training partition, plus the high-confidence compounds of the estimation part.

This script needs the working directory of the pipeline (training structures), which is built from data that are not
distributed, so it cannot be rerun from public data. Its public output, scaffold_novelty_compounds.csv, is released
instead (ScafScan_additional_analyses.zip of the Zenodo record).

python -B scaffold_novelty.py --workdir WORKDIR --atlas-structures structures.csv --identifiers TEST_IDENTIFIERS_DIR
                              --out PUBLIC_RESULTS_DIR --out-internal INTERNAL_DIR

Outputs: PUBLIC_RESULTS_DIR/scaffold_novelty_compounds.csv (one row per evaluated compound; public compounds only) and
INTERNAL_DIR/training_scaffold_counts.json.gz (scaffold counts of the training data; derived from data that are not distributed).
"""
import argparse
import csv
import gzip
import json
from collections import Counter
from pathlib import Path

from rdkit import Chem, RDLogger
from rdkit.Chem.Scaffolds import MurckoScaffold

from ab_inputs import need

RDLogger.DisableLog("rdApp.*")


def largest_fragment(mol):
    frags = Chem.GetMolFrags(mol, asMols=True, sanitizeFrags=True)
    return max(frags, key=lambda m: m.GetNumHeavyAtoms()) if len(frags) > 1 else mol


def scaffolds(smiles):
    """-> (non-generic Murcko scaffold, generic cyclic skeleton) as canonical SMILES without stereochemistry; None if unparsable;
    empty strings for acyclic structures."""
    mol = Chem.MolFromSmiles(smiles) if smiles else None
    if mol is None:
        return None
    mol = largest_fragment(mol)
    Chem.RemoveStereochemistry(mol)
    core = MurckoScaffold.GetScaffoldForMol(mol)
    if core.GetNumAtoms() == 0:
        return "", ""
    s = Chem.MolToSmiles(core, isomericSmiles=False)
    generic = MurckoScaffold.GetScaffoldForMol(MurckoScaffold.MakeScaffoldGeneric(core))
    return s, Chem.MolToSmiles(generic, isomericSmiles=False)


def stratum(scaf, reference):
    if scaf is None:
        return "unparsable"
    if scaf == "":
        return "acyclic"
    return "seen" if scaf in reference else "novel"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workdir", required=True)
    ap.add_argument("--atlas-structures", required=True)
    ap.add_argument("--identifiers", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--out-internal", required=True)
    a = ap.parse_args()
    W, out, out_int = Path(a.workdir), Path(a.out), Path(a.out_internal)
    for rel in ("store/split.json", "store/components.jsonl.gz", "results_reference/reference_labeled.jsonl",
                "external/locked.jsonl"):
        need(W / rel, "workdir", "training structures and locked-test SMILES, not distributed")
    need(a.atlas_structures, "atlas_structures"); need(a.identifiers, "identifiers")
    out.mkdir(parents=True, exist_ok=True); out_int.mkdir(parents=True, exist_ok=True)

    # training reference structures
    split = json.loads((W / "store/split.json").read_text(encoding="utf-8"))
    all_ref, used_ref = [], []
    for line in gzip.open(W / "store/components.jsonl.gz", "rt", encoding="utf-8"):
        d = json.loads(line)
        if split.get(d["inchikey_first_block"]) != "train":
            continue
        all_ref.append(d["smiles"])
        n = d.get("nafm") or {}
        if n.get("confidence") == "high" and any(v for v in (d.get("hsqc_gnn") or {}).values()):
            used_ref.append(d["smiles"])
    for line in open(W / "results_reference/reference_labeled.jsonl", encoding="utf-8"):
        d = json.loads(line)
        if d.get("part") != "train":
            continue
        all_ref.append(d["smiles"])
        if (d.get("nafm") or {}).get("confidence") == "high" and not d.get("excluded"):
            used_ref.append(d["smiles"])
    cache = {}

    def sc(smi):
        if smi not in cache:
            cache[smi] = scaffolds(smi)
        return cache[smi]

    counts = {}
    for name, ref in (("all", all_ref), ("used", used_ref)):
        ng, gen, bad = Counter(), Counter(), 0
        for smi in ref:
            r = sc(smi)
            if r is None:
                bad += 1; continue
            if r[0]:
                ng[r[0]] += 1; gen[r[1]] += 1
        counts[name] = {"n_structures": len(ref), "n_unparsable": bad, "non_generic": dict(ng), "generic": dict(gen)}
        print(name, "structures", len(ref), "unparsable", bad, "non-generic scaffolds", len(ng), "generic", len(gen), flush=True)
    with gzip.open(out_int / "training_scaffold_counts.json.gz", "wt", encoding="utf-8") as f:
        json.dump(counts, f)

    # evaluated compounds
    atlas = {}
    for r in csv.DictReader(open(a.atlas_structures, encoding="utf-8")):
        ik = (r["inchikey"] or "")[:14]
        if ik and r["smiles_final"]:
            atlas.setdefault(ik, set()).add(r["smiles_final"])
    locked = {}
    for line in open(W / "external/locked.jsonl", encoding="utf-8"):
        d = json.loads(line); locked[d["inchikey_first_block"]] = d.get("smiles")
    ident = Path(a.identifiers)
    rows = []
    for r in csv.DictReader(open(ident / "spike_in_compounds.csv", encoding="utf-8")):
        ik = r["inchikey_first_block"]
        npmrd = r["source"].startswith("NP-MRD")
        smi = locked.get(ik) if npmrd else min(atlas.get(ik, {""}))
        n_variants = 1 if npmrd else len(atlas.get(ik, ()))
        rows.append({"evaluation": "spike_in", "compound_id": r["id"], "inchikey_first_block": ik,
                     "source": "NP-MRD" if npmrd else "HSQC-Atlas", "superclass": r["superclass"], "smiles": smi, "n_smiles_variants": n_variants})
    co = json.load(open(ident / "co_isolated_mixtures.json", encoding="utf-8"))["mixtures"]
    seen_ik = set()
    for m in co:
        for c in m["compounds"]:
            ik = c["inchikey_first_block"]
            if ik in seen_ik:
                continue
            seen_ik.add(ik)
            rows.append({"evaluation": "co_isolated", "compound_id": "ATL:" + ik, "inchikey_first_block": ik, "source": "HSQC-Atlas",
                         "superclass": c["superclass"], "smiles": min(atlas.get(ik, {""})), "n_smiles_variants": len(atlas.get(ik, ()))})
    ref_sets = {("all", "non_generic"): set(counts["all"]["non_generic"]), ("all", "generic"): set(counts["all"]["generic"]),
                ("used", "non_generic"): set(counts["used"]["non_generic"])}
    variant_disagree = 0
    for r in rows:
        res = sc(r["smiles"])
        if r["source"] == "HSQC-Atlas" and r["n_smiles_variants"] > 1:
            alt = {sc(s) for s in atlas[r["inchikey_first_block"]]}
            variant_disagree += len({x[0] if x else None for x in alt}) > 1
        r["scaffold"] = res[0] if res else ""
        r["generic_scaffold"] = res[1] if res else ""
        r["stratum_primary"] = stratum(res[0] if res else None, ref_sets[("all", "non_generic")])
        r["stratum_S1_generic"] = stratum(res[1] if res else None, ref_sets[("all", "generic")])
        r["stratum_S2_used"] = stratum(res[0] if res else None, ref_sets[("used", "non_generic")])
        r["n_training_structures_with_scaffold"] = counts["all"]["non_generic"].get(r["scaffold"], 0) if r["scaffold"] else 0
    cols = ["evaluation", "compound_id", "inchikey_first_block", "source", "superclass", "smiles", "n_smiles_variants", "scaffold",
            "generic_scaffold", "stratum_primary", "stratum_S1_generic", "stratum_S2_used", "n_training_structures_with_scaffold"]
    with open(out / "scaffold_novelty_compounds.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols); w.writeheader(); w.writerows(rows)
    summary = {}
    for ev in ("spike_in", "co_isolated"):
        rr = [r for r in rows if r["evaluation"] == ev]
        summary[ev] = {"n_compounds": len(rr)} | {k: dict(Counter(r[k] for r in rr)) for k in ("stratum_primary", "stratum_S1_generic", "stratum_S2_used")}
    summary["hsqc_atlas_blocks_with_disagreeing_scaffolds_across_smiles_variants"] = variant_disagree
    summary["training_reference"] = {k: {"n_structures": v["n_structures"], "n_unparsable": v["n_unparsable"],
                                         "n_non_generic_scaffolds": len(v["non_generic"]), "n_generic_scaffolds": len(v["generic"])}
                                     for k, v in counts.items()}
    (out / "scaffold_novelty_summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
