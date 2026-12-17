# Additional analyses: evidence peaks on spike-in runs and scaffold novelty

These scripts ran the two analyses that were added after the evaluations of the article had been completed: evidence peaks of
ScafScan on spike-in runs in real crude-extract backgrounds (Fig. 5a,b and Table S9 of the ESI) and the spike-in and co-isolated
results stratified by scaffold novelty (Tables S7 and S8). The locked model was not changed and no network was retrained.

**Analysis plan.** `ANALYSIS_PLAN_A_B.txt`, written in English before any of these results was computed (first version MD5
`27b9326c3d30a11471f9037b9b94c960`, recorded on 2026-12-11 at 20:17:31 +07:00). Two dated post hoc addenda, descriptive and
without decision rules, were appended after the stratified results had been seen (current MD5
`2a4ac977549bf1b01eb1e42ab0167e61`). The plan is in the ESI ZIP of the article
(`analysis_plans/analysis_plan_evidence_peaks_spike_in_and_scaffold_novelty.txt`) and in `ScafScan_additional_analyses.zip`
of the Zenodo record, together with the public results and the checksum records.

## Scripts and inputs

Run the scripts from this folder (`cd pipeline/additional_analyses`). A missing input stops a script with a message that names
the file and where it comes from (`ab_inputs.py`).

| Script | Plan section | Inputs | Can be rerun from public data |
|---|---|---|---|
| `record_plan_checksum.py` | before scoring | the plan | yes |
| `scaffold_novelty.py` | B1 | working directory of the pipeline (training structures, locked-test SMILES); HSQC-Atlas `structures.csv`; unpacked `ScafScan_test_identifiers.zip` | no: the training structures are built from data that are not distributed; its output `scaffold_novelty_compounds.csv` is released instead |
| `novelty_stratified_results.py` | B2, B3, B4 | `scaffold_novelty_compounds.csv`; `spike_in_runs.csv.gz` and the folder `co_isolated_mixtures` of `ScafScan_predictions.zip`; `spike_in_compounds.csv` and `co_isolated_mixtures.json` of `ScafScan_test_identifiers.zip` | yes |
| `novelty_spike_in_post_hoc.py` | addendum 1 (post hoc) | as above (spike-in files only) | yes |
| `novelty_co_isolated_post_hoc.py` | addendum 2 (post hoc) | as above (co-isolated files only) | yes |
| `evidence_peaks_spike_in.py` | A1, A2, A3 | released weights (`python download_weights.py`), crude-extract peak lists, spike-in run and compound files of the Zenodo record, and the working directory of the pipeline (peak lists of the 216 added compounds and the library of the article) | no: the added peak lists include NP-MRD peak lists (CC BY-NC 4.0) and the library includes literature-derived peak lists, which are not distributed; the public outputs are released instead |
| `plot_evidence_peaks_spike_in.py` | A4 (draft figure) | `evidence_example.json`, `evidence_spike_in_summary.json` | yes |

Requirements: those of `requirements-pipeline.txt` (NumPy, scikit-learn, RDKit, matplotlib; PyTorch for
`evidence_peaks_spike_in.py`).

## Recomputing Tables S7 and S8 from public files

Unpack `ScafScan_predictions.zip`, `ScafScan_test_identifiers.zip` and `ScafScan_additional_analyses.zip` of the Zenodo record
(https://doi.org/10.5281/zenodo.25064448) into `DATA`, then run

```
python novelty_stratified_results.py --novelty DATA/additional_analyses/results/scaffold_novelty_compounds.csv \
    --spike-runs DATA/predictions/spike_in/spike_in_runs.csv.gz \
    --spike-compounds DATA/test_identifiers/spike_in_compounds.csv \
    --co-mixtures DATA/test_identifiers/co_isolated_mixtures.json \
    --co-predictions DATA/predictions/co_isolated_mixtures --out OUT
python novelty_spike_in_post_hoc.py --novelty DATA/additional_analyses/results/scaffold_novelty_compounds.csv \
    --spike-runs DATA/predictions/spike_in/spike_in_runs.csv.gz \
    --spike-compounds DATA/test_identifiers/spike_in_compounds.csv --out OUT
python novelty_co_isolated_post_hoc.py --novelty DATA/additional_analyses/results/scaffold_novelty_compounds.csv \
    --co-mixtures DATA/test_identifiers/co_isolated_mixtures.json \
    --co-predictions DATA/predictions/co_isolated_mixtures --out OUT
```

With record version 1.0.0, the four JSON files written to `OUT` (`novelty_spike_in.json`, `novelty_co_isolated.json`,
`novelty_spike_in_post_hoc.json`, `novelty_co_isolated_post_hoc.json`) are byte-identical to the released ones (bootstrap seeds as in
the plan). `novelty_stratified_results.py` also writes `novelty_spike_in_table_s7.json`, which is not part of the record (see
below).

**Library-baseline columns of Table S7.** In `novelty_spike_in.json` (as written by `novelty_stratified_results.py` and released),
each macro detection rate is the mean over the superclasses with eligible pairs for that method, so the library-baseline macros
(`macro_library_*`) and the differences from the library baseline (`macro_diff_model_minus_library_*`) also include
Triterpenoids, which was never outside the top five of ScafScan before addition: 13 superclasses for the library baseline against
12 for ScafScan in the primary definition, 9 against 8 in S1 and 13 against 12 in S2. Table S7 of the ESI reports these
library-baseline macros and differences over the superclasses with eligible pairs for both methods (12, 8 and 12), as in the
paired macro difference of the spike-in evaluation, with the same bootstrap draws; the ScafScan columns and the novel-minus-seen
differences are the same in both. These paired values are written to `novelty_spike_in_table_s7.json` by
`novelty_stratified_results.py`: for each definition and level, the macro rates of both methods over the superclasses with
eligible pairs for both methods (`macro_model_common_*`, `macro_library_common_*`), the paired differences
(`paired_diff_model_minus_library_*`) with their 95% CIs, computed on the bootstrap replicates of `novelty_spike_in.json`
(same seed, no further random draw), the superclasses used, the eligible-pair counts within them and the pairs that only the
library baseline had (Triterpenoids). Values are not rounded. The pooled rates of Table S7 are those of `novelty_spike_in.json`
(`pooled_*`), which follow plan B2 (all eligible pairs of all superclasses). Run on the files of the record, the script
reproduces every cell of Table S7 of the ESI.

## Public results (Zenodo, `ScafScan_additional_analyses.zip`)

`scaffold_novelty_compounds.csv` and `scaffold_novelty_summary.json` (scaffold and stratum of every spike-in compound and
co-isolated constituent), `novelty_spike_in.json`, `novelty_co_isolated.json`, the two post hoc files,
`evidence_example_selection.json`, `evidence_example.json` and `evidence_example_peaks.csv` (example run: peak list of extract
E10, which is public, and HSQC-Atlas shifts of irigenin S, CC BY 4.0), `evidence_spike_in_summary.json`,
`evidence_spike_in_run_metrics.csv` (per-run metrics without peak coordinates) and `evidence_spike_in_panel_b.csv`.
The peak-level outputs of the 600 runs are not released, because they contain NP-MRD peak lists.
