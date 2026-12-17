"""Clear messages for missing inputs of the pipeline scripts.

Every pipeline script calls inputs.install() before its other imports. An uncaught FileNotFoundError (missing input file or
folder) or ModuleNotFoundError (missing package or external code) then ends the script with a short message that names the
missing input, says where it comes from (public source, earlier pipeline step or data not distributed) and points to
pipeline/README.md, instead of a raw traceback. Set SCAFSCAN_TRACEBACK=1 to see the full traceback.
"""
import errno
import os
import sys
from pathlib import Path

WORKDIR = os.environ.get("SCAFSCAN_WORKDIR", "workdir")

# (substring of the missing path, origin of the input); the first match is used.
ORIGINS = [
    ("assets/inhouse_db", "the in-house NMR database of literature data, which is not distributed (set SCAFSCAN_INHOUSE_DB or "
                          "place it under SCAFSCAN_WORKDIR/assets/inhouse_db)"),
    ("inhouse_nmr_database", "the in-house NMR database of literature data, which is not distributed (SCAFSCAN_INHOUSE_DB)"),
    ("assets/gnn", "the MANGROVE 1.1 code and graph neural network predictors (not part of this repository; see gnn_hsqc.py)"),
    ("npmrd", "HSQC peak lists reprocessed from NP-MRD FIDs, which are not redistributed (NP-MRD data are CC BY-NC 4.0); the "
              "compounds are listed in ScafScan_test_identifiers.zip of the Zenodo record and the FIDs can be downloaded from "
              "NP-MRD (SCAFSCAN_NPMRD)"),
    ("excluded_sets", "the list of external benchmark compounds of MANGROVE excluded from the reference and HSQC-Atlas sets "
                      "(internal working file, not distributed; SCAFSCAN_TMP)"),
    ("region_tables", "the region tables of the in-house extract-fingerprinting workflow, which are not distributed "
                      "(SCAFSCAN_REGION_TABLES)"),
    ("hsqc_atlas/strategy1", "an output of the strategy-1 scripts that process HSQC-Atlas (run them in the order of "
                             "pipeline/README.md)"),
    ("hsqc_atlas", "HSQC-Atlas, which is public (CC BY 4.0): download it from https://doi.org/10.5281/zenodo.24566285 into "
                   "SCAFSCAN_WORKDIR/hsqc_atlas"),
    ("measured_primary_metabolites", "the measured HSQC peak lists of single primary metabolites of Mitschke et al., which are "
                                     "public: download peaklists_compounds.csv from https://doi.org/10.5281/zenodo.14888536 into "
                                     "SCAFSCAN_WORKDIR/measured_primary_metabolites"),
    ("crude_extract_peak_lists", "the crude-extract peak lists, which are public: unpack ScafScan_crude_extract_peak_lists.zip of "
                                 "the Zenodo record (https://doi.org/10.5281/zenodo.25064448) and set SCAFSCAN_EXTRACTS"),
    ("scafscan_locked.json", "the released weights: run python download_weights.py in the repository root (SCAFSCAN_MODELS)"),
    ("scafscan_component_library", "the released component library: run python download_weights.py in the repository root "
                                   "(SCAFSCAN_LIBRARY)"),
]
MODULES = {"dc_gnn": "the MANGROVE 1.1 code (see gnn_hsqc.py)", "dh_gnn": "the MANGROVE 1.1 code (see gnn_hsqc.py)",
           "tensorflow": "TensorFlow (only for the DeepSAT comparison, which was run on Kaggle; see requirements-pipeline.txt)",
           "tf_keras": "tf-keras (only for the DeepSAT comparison; see requirements-pipeline.txt)"}


def origin(path):
    p = str(path).replace("\\", "/")
    low = p.lower()
    for key, text in ORIGINS:
        if key in low:
            return text
    work = Path(WORKDIR).resolve().as_posix().lower()
    if low.startswith(work) or low.startswith(WORKDIR.replace("\\", "/").lower()) or not Path(p).is_absolute():
        text = (f"an output of an earlier pipeline step in the working directory SCAFSCAN_WORKDIR ({WORKDIR}); run the steps in "
                "the order of the table in pipeline/README.md (most steps need data that are not distributed)")
        if not Path(WORKDIR).is_dir():
            text += (f". The working directory {Path(WORKDIR).resolve()} does not exist: set SCAFSCAN_WORKDIR to the folder that "
                     "holds the inputs and the outputs of the earlier steps")
        return text
    return "an input listed in pipeline/README.md"


def require(path, what=None):
    """Raise FileNotFoundError for a missing input (formatted by the hook below)."""
    if not Path(path).exists():
        raise FileNotFoundError(errno.ENOENT, what or "required input not found", str(path))
    return Path(path)


def _hook(exc_type, exc, tb, _previous=sys.excepthook):
    if os.environ.get("SCAFSCAN_TRACEBACK") or not issubclass(exc_type, (FileNotFoundError, ModuleNotFoundError)):
        return _previous(exc_type, exc, tb)
    script = Path(sys.argv[0]).name if sys.argv and sys.argv[0] else "pipeline"
    if issubclass(exc_type, ModuleNotFoundError):
        name = (exc.name or "").split(".")[0]
        text = MODULES.get(name, f"the Python package '{name}'; install the pipeline requirements with "
                                 "pip install -r requirements-pipeline.txt (repository root)")
        msg = f"missing module '{exc.name}': {text}."
    else:
        path = exc.filename or str(exc)
        msg = f"missing input {path}\n  This is {origin(path)}."
    sys.stderr.write(f"{script}: {msg}\n  See pipeline/README.md for the inputs of each script; set SCAFSCAN_TRACEBACK=1 for "
                     "the full traceback.\n")


def install():
    if sys.excepthook is not _hook:
        sys.excepthook = _hook
