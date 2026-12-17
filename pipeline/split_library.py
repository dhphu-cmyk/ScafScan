"""Splits the component library into train/val/test partitions (80/10/10) by Bemis-Murcko scaffold, with large scaffolds split
at the structure level. Output: store/split.json and store/split_summary.json.

Rule as implemented (this code defined the released split; changing it would change the partitions and every trained model):
the structures are visited in the order of store/components.jsonl.gz. The running count of a scaffold with n members starts at
n and is increased by one after each of its members has been assigned, so the j-th member (j = 1, 2, ...) is assigned by its
scaffold (partition drawn from the scaffold key) while n + j - 1 <= 50, and by its own first InChIKey block (partition drawn
from the scaffold key plus the InChIKey block) thereafter. Consequently, scaffolds with at most 25 members are kept whole;
for a scaffold with 26 to 50 members, only the first 51 - n members are assigned by scaffold and the others by InChIKey, so
such a scaffold can occur in more than one partition; scaffolds with more than 50 members are split at the structure level
from their first member. Acyclic structures and SMILES that RDKit cannot parse form one-member groups keyed by their InChIKey
block. split_summary.json reports, by scaffold size (1-25, 26-50, more than 50 members), the number of scaffolds, of structures,
of structures assigned by InChIKey and of scaffolds that occur in more than one partition."""
import inputs
inputs.install()
import os
import collections, gzip, hashlib, json
from pathlib import Path

from rdkit import Chem, RDLogger
from rdkit.Chem.Scaffolds import MurckoScaffold

RDLogger.DisableLog("rdApp.*")
ROOT = Path(os.environ.get("SCAFSCAN_WORKDIR", "workdir"))
SALTS = bytes.fromhex("636332362d636869612d7631").decode()


def scaffold(smi, ik):
    m = Chem.MolFromSmiles(smi)
    if m is None:
        return "error:" + ik
    try:
        s = MurckoScaffold.MurckoScaffoldSmiles(mol=m, includeChirality=False)
    except Exception:
        s = ""
    return s or "acyc:" + ik


def part(k):
    b = int(hashlib.md5((SALTS + k).encode()).hexdigest()[:8], 16) % 100
    return "train" if b < 80 else ("val" if b < 90 else "test")


THRESHOLD_LARGE = 50


def size_band(n):
    """Size band of a scaffold with n members: kept whole (n <= 25), partly split (26-50) or split from the first member."""
    return "1-25" if n <= THRESHOLD_LARGE // 2 else ("26-50" if n <= THRESHOLD_LARGE else "more_than_50")


def main():
    split, size, scaffold_of = {}, collections.Counter(), {}
    sc = collections.defaultdict(collections.Counter); lit = collections.Counter(); counts = collections.Counter()
    by_inchikey = collections.Counter()
    ds = [json.loads(l) for l in gzip.open(ROOT / "store/components.jsonl.gz", "rt", encoding="utf-8")]
    for d in ds:
        d["_k"] = scaffold(d["smiles"], d["inchikey_first_block"]); size[d["_k"]] += 1
    # running count of each scaffold: its size n plus the number of its members already assigned (rule in the docstring)
    running = collections.Counter(size)
    for d in ds:
        k = d["_k"]
        p = part(k if running[k] <= THRESHOLD_LARGE else k + "|" + d["inchikey_first_block"])
        by_inchikey[k] += running[k] > THRESHOLD_LARGE
        split[d["inchikey_first_block"]] = p; running[k] += 1; scaffold_of[d["inchikey_first_block"]] = k; counts[p] += 1
        lit[p] += bool(d["hsqc_lit"])
        n = d.get("nafm")
        if n and n.get("confidence") == "high":
            sc[p][n["super_class"]] += 1
    (ROOT / "store/split.json").write_text(json.dumps(split), encoding="utf-8")
    kp = collections.defaultdict(set)
    for ik, p in split.items():
        kp[scaffold_of[ik]].add(p)
    bands = {b: {"scaffolds": 0, "structures": 0, "structures_assigned_by_inchikey_block": 0, "scaffolds_in_several_partitions": 0}
             for b in ("1-25", "26-50", "more_than_50")}
    for k, n in size.items():
        x = bands[size_band(n)]
        x["scaffolds"] += 1; x["structures"] += n; x["structures_assigned_by_inchikey_block"] += by_inchikey[k]
        x["scaffolds_in_several_partitions"] += len(kp[k]) > 1
    all_sc = collections.Counter()
    for c in sc.values():
        all_sc.update(c)
    table = [[s, sc["train"][s], sc["val"][s], sc["test"][s]] for s, _ in all_sc.most_common()]
    brief = {"salt": SALTS, "large_scaffold_threshold": THRESHOLD_LARGE,
             "assignment_rule": "member j of a scaffold with n members is assigned by scaffold while n + j - 1 <= "
                                f"{THRESHOLD_LARGE}, by its first InChIKey block otherwise",
             "n_inchikey_first_block": counts, "has_hsqc_lit": lit, "n_scaffold": len(size),
             "scaffolds_by_size": bands,
             "superclass_high_train_val_test": table,
           "superclass_ge20_train_missing_val_or_test": [b[0] for b in table if b[1] >= 20 and (b[2] == 0 or b[3] == 0)]}
    (ROOT / "store/split_summary.json").write_text(json.dumps(brief, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in brief.items() if k != "superclass_high_train_val_test"}, ensure_ascii=False, indent=1))
    for b in table[:25]:
        print("\t".join(map(str, b)))


if __name__ == "__main__":
    main()
