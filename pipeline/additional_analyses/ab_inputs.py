"""Clear messages for missing inputs of the two additional analyses (evidence peaks on spike-in runs and scaffold novelty).

need(path, key) stops the script with a short message that names the missing input, says whether it is public (and where to
get it) or built from data that are not distributed, and points to pipeline/additional_analyses/README.md.
"""
import sys
from pathlib import Path

ZENODO = "https://doi.org/10.5281/zenodo.25064448"
REPOSITORY = Path(__file__).resolve().parents[2]

ORIGINS = {
    "spike_runs": f"public: predictions/spike_in/spike_in_runs.csv.gz of ScafScan_predictions.zip ({ZENODO})",
    "spike_compounds": f"public: test_identifiers/spike_in_compounds.csv of ScafScan_test_identifiers.zip ({ZENODO})",
    "co_mixtures": f"public: test_identifiers/co_isolated_mixtures.json of ScafScan_test_identifiers.zip ({ZENODO})",
    "co_predictions": f"public: the folder predictions/co_isolated_mixtures of ScafScan_predictions.zip ({ZENODO}), with "
                      "scafscan_<solvent>.csv, library_baseline.csv and results.json",
    "identifiers": f"public: the unpacked folder of ScafScan_test_identifiers.zip ({ZENODO})",
    "extracts": f"public: the unpacked ScafScan_crude_extract_peak_lists.zip ({ZENODO}), folders E1 ... E20 with hsqc_peaks.csv",
    "novelty": "public: scaffold_novelty_compounds.csv of ScafScan_additional_analyses.zip (Zenodo record), or the output of "
               "scaffold_novelty.py",
    "atlas_structures": "public: structures.csv of HSQC-Atlas (CC BY 4.0, https://doi.org/10.5281/zenodo.24566285)",
    "workdir": "the working directory of the pipeline (SCAFSCAN_WORKDIR), which is built from data that are not distributed "
               "(in-house database of literature data, HSQC peak lists reprocessed from NP-MRD FIDs); see pipeline/README.md",
    "results": "the public outputs of evidence_peaks_spike_in.py (also in ScafScan_additional_analyses.zip of the Zenodo record)",
    "repository": "the ScafScan repository root (folders pipeline/ and models/); the released weights are downloaded with "
                  "python download_weights.py",
    "plan": "the analysis plan whose checksum is recorded",
}


def need(path, key, what=None):
    """Return Path(path) if it exists; otherwise print what the input is and where it comes from, and exit with status 2."""
    if path is not None and Path(path).exists():
        return Path(path)
    script = Path(sys.argv[0]).name if sys.argv and sys.argv[0] else "script"
    label = f" ({what})" if what else ""
    sys.stderr.write(f"{script}: missing input {path}{label}\n  This is {ORIGINS[key]}.\n"
                     "  See pipeline/additional_analyses/README.md for the inputs of each script.\n")
    raise SystemExit(2)
