# Pipeline scripts

These scripts built the data sets, simulated the training mixtures, trained, selected and locked ScafScan and ran the evaluations
of the article. They are released so that every step can be inspected and, where the inputs are available, rerun. **Most steps need
data that are not distributed** (section 2), so the pipeline cannot be rerun end to end from public data. The reported numbers can
be recomputed from the released per-mixture predictions without these scripts: see `reproduce/reproduce_reported_numbers.py` and
section 6 of the main README. Inference on new peak lists needs only the `scafscan` package (`python -m scafscan`).

## 1. How to run

- Install the pipeline requirements from the repository root: `pip install -r requirements-pipeline.txt` (versions used for the
  evaluations; training on Kaggle used the default Kaggle image).
- Run the scripts from this folder (`cd pipeline`; they import each other and `inputs.py`).
- Inputs and outputs are read from and written to the working directory `SCAFSCAN_WORKDIR` (default `workdir/` below the current
  folder). Other locations are set with `SCAFSCAN_NPMRD` (NP-MRD peak lists), `SCAFSCAN_INHOUSE_DB` (in-house database used by
  `strategy2_build_background.py`), `SCAFSCAN_GNN` (MANGROVE 1.1 code and models; default `SCAFSCAN_WORKDIR/assets/gnn`),
  `SCAFSCAN_EXTRACTS` (crude-extract peak lists), `SCAFSCAN_REGION_TABLES`, `SCAFSCAN_TMP`, `SCAFSCAN_MODELS` and
  `SCAFSCAN_LIBRARY` (released weights and component library, used by `locked_model.py`).
- When an input is missing, the script stops with a short message that names the file and says whether it is public, an output
  of an earlier step or not distributed (`inputs.py`); `SCAFSCAN_TRACEBACK=1` shows the full traceback.
- Training and batch generation were run on Kaggle (NVIDIA T4 GPU and four-core CPU sessions); the Kaggle job submission scripts
  are not included. `deepsat_kernel.py` is a Kaggle kernel template (filled in by `compare_deepsat.py`) and does not import
  `inputs.py`.

## 2. Primary inputs

| Input | Availability | Location expected by the scripts | Used by |
|---|---|---|---|
| Released weights and component library | public (Zenodo record, `python download_weights.py`) | `../models`, `../library` (`SCAFSCAN_MODELS`, `SCAFSCAN_LIBRARY`) | `locked_model.py` and the evaluations |
| 20 crude-extract peak lists | public (CC BY 4.0; `ScafScan_crude_extract_peak_lists.zip` of the Zenodo record) | `SCAFSCAN_EXTRACTS` (`E1/hsqc_peaks.csv` … `E20/hsqc_peaks.csv`) | `extract_statistics.py`, `tune_simulator.py`, `evaluate_spike_in.py`, `evaluate_evidence_peaks.py` |
| HSQC-Atlas | public (CC BY 4.0; https://doi.org/10.5281/zenodo.24566285) | `SCAFSCAN_WORKDIR/hsqc_atlas` (the CSV files of the record) | strategy-1 scripts, co-isolated and multi-scaffold mixtures, spike-in compounds, one-carbon-group baseline |
| Measured HSQC peak lists of single primary metabolites (Mitschke et al.) | public (`peaklists_compounds.csv` of https://doi.org/10.5281/zenodo.14888536; CC BY-NC 4.0) | `SCAFSCAN_WORKDIR/measured_primary_metabolites` | `evaluate_multi_scaffold.py` (primary-metabolite background), diagnosis scripts of strategies 2 and 3 |
| BMRB and HMDB entries of primary metabolites | public (BMRB bmse000285, bmse000069 and the BMRB API; HMDB0001565) | shift values in `background_measured_shifts.py`; downloaded by `strategy2_bmrb_shifts.py` | primary-metabolite background, strategy 2 |
| PubChem SMILES of the 36 background metabolites | public (CIDs in `test_identifiers/primary_metabolite_background.csv` of the Zenodo record) | `SCAFSCAN_WORKDIR/store/primary_background_pubchem.tsv` (columns name and SMILES) | `build_background.py` |
| DeepSAT code and weights | public (commit e50336b, weights 020321, see the article) | Kaggle kernel built by `compare_deepsat.py` | DeepSAT comparison |
| MANGROVE 1.1 code and GNN predictors of δC and δH | separate record of the authors (`gnn_hsqc.py` gives its DOI); not part of this repository | `SCAFSCAN_GNN` | predicted peak lists (`gnn_hsqc.py`, component library, background, strategy 1) |
| NaFM labels | produced with the calibrated NaFM ensemble, which is not distributed; the labels of all test compounds are in `ScafScan_test_identifiers.zip`, those of the 14,346 training components in the released library | `*_nafm.csv`, `nafm_out.csv` in the working directory | component library, external test compounds, strategy 1 |
| HSQC peak lists reprocessed from NP-MRD FIDs | **not redistributed** (NP-MRD data are CC BY-NC 4.0); the compounds are listed in `ScafScan_test_identifiers.zip` (`npmrd_external_test_compounds.csv`, `npmrd_reference_set.csv`) and the FIDs can be downloaded from NP-MRD; the reprocessing of FIDs into peak lists is not part of this repository | `SCAFSCAN_NPMRD` (`npmrd659_evaluation_set.jsonl`, `npmrd659_hsqc_sign.jsonl`) and `r_source.jsonl` in the folder given by `build_reference_set.py --input_path` | external test compounds (development and locked test sets), reference set and deviation model, stage 3, spike-in (NP-MRD compounds), evidence peaks |
| In-house NMR database of literature data | **not distributed** | `SCAFSCAN_WORKDIR/assets/inhouse_db/inhouse_nmr_database*.sqlite`, `SCAFSCAN_INHOUSE_DB` | component library (literature-derived peak lists), strategy 2 (literature sugar shifts in D₂O) |
| Region tables of the in-house extract-fingerprinting workflow | **not distributed** | `SCAFSCAN_REGION_TABLES/hsqc_boxes.csv` | region baseline of stage 1 (`baselines.py`) |
| List of the external benchmark compounds of MANGROVE | internal working file, **not distributed** | `SCAFSCAN_TMP/excluded_sets/excluded.json`; `excluded.json` in the `--input_path` folder of `build_reference_set.py` | exclusions in the reference set and strategy 1 |

## 3. Steps and their inputs

P: public input; N: input that is not distributed; W: output of an earlier step in `SCAFSCAN_WORKDIR`.

| Step | Scripts | Inputs | Output in the working directory |
|---|---|---|---|
| Component library | `build_component_library.py`, `gnn_hsqc.py`, `split_library.py` | N in-house database; N NP-MRD compound list (exclusion); MANGROVE predictors; NaFM labels | `store/components.jsonl.gz`, `store/split.json` |
| Primary-metabolite background | `build_background.py`, `background_measured_shifts.py` | P PubChem SMILES; P BMRB/HMDB values; MANGROVE predictors | `store/primary_background.jsonl` |
| External test compounds | `build_external_test_set.py` | N NP-MRD peak lists; NaFM labels; W component library | `external/dev.jsonl`, `external/locked.jsonl` |
| Fixed mixture sets | `build_fixed_sets.py` | W component library, background, external test compounds | `sets/*.pkl.gz`, `vocabulary.json` |
| Simulator | `simulator.py` (initial), `simulator_deviation.py` (deviation-aware) | W | |
| Simulator settings | `extract_statistics.py`, `tune_simulator.py` | P crude extracts; W sets | `baselines/` |
| Baselines | `baselines.py`, `library_baseline.py` | W sets; N region tables (region baseline only) | `baselines/` |
| Stage 1 | `train_stage1.py`, `analyse_stage1.py`, `late_fusion.py` | W | `results_stage1/` |
| Stage 2 | `generate_batches_stage2.py`, `train_stage2.py`, `select_stage2.py`, `score_locked_test_stage2.py` | W (the locked test set is built from N NP-MRD peak lists) | `results_stage2/` |
| Reference set and deviation model | `build_reference_set.py`, `estimate_deviation_model.py` | N NP-MRD peak lists of the 228 reference compounds; N exclusion list; MANGROVE predictors | `results_reference/` |
| Stage 3 | `generate_batches_stage3.py`, `train_stage3.py`, `select_stage3.py`, `score_locked_test_stage3.py` | W; N (measured components and deviation model from NP-MRD) | `results_stage3/` |
| Locked model for evaluations | `locked_model.py` | P released weights; component library: P released library (`SCAFSCAN_LIBRARY`) or W library of the article | |
| Spike-in to crude extracts | `evaluate_spike_in.py` | P crude extracts; P HSQC-Atlas (W after strategy-1 processing); N NP-MRD locked-test peak lists; W training store (exclusion) | `results_evaluations/` |
| Co-isolated and multi-scaffold mixtures | `evaluate_co_isolated.py`, `evaluate_multi_scaffold.py` | P HSQC-Atlas (W after strategy-1 processing); P measured primary metabolites (Mitschke et al.); W training store and development set (exclusion) | `results_evaluations/` |
| DeepSAT and one-carbon-group baselines | `compare_deepsat.py`, `deepsat_kernel.py`, `one_carbon_group_baseline.py` | P DeepSAT (Kaggle); W co-isolated and multi-scaffold mixtures; W training store (structures) | `results_evaluations/` |
| Evidence peaks on mixtures of known composition | `evaluate_evidence_peaks.py` | W development set (N NP-MRD peak lists); P crude extracts | `results_evaluations/` |
| Additional analyses: evidence peaks on spike-in runs, scaffold novelty (Fig. 5a,b, Tables S7–S9) | `additional_analyses/` (own README and input messages) | P Zenodo predictions, identifiers and crude extracts; P HSQC-Atlas structures; N peak lists of the spike-in compounds and training structures (only `scaffold_novelty.py` and `evidence_peaks_spike_in.py`) | folder given by `--out` |
| Retraining strategy 1 (HSQC-Atlas components, new locked set) | `strategy1_hsqc_atlas_summary.py`, `strategy1_hsqc_atlas_overlap.py`, `strategy1_count_candidates.py`, `strategy1_build_atlas_universe.py`, `strategy1_attached_protons.py`, `strategy1_extraction_error.py`, `strategy1_split.py`, `strategy1_build_fixed_sets.py`, `strategy1_fix_criteria.py`, `strategy1_simulator.py`, `strategy1_generate_batches.py`, `strategy1_train.py`, `strategy1_select_and_score.py` | P HSQC-Atlas; N exclusion list; MANGROVE predictors; NaFM labels; W | `hsqc_atlas/strategy1/`, `strategy1/` |
| Retraining strategy 2 (measured primary-metabolite background) | `diagnose_monoterpenoid_false_calls.py`, `strategy2_bmrb_shifts.py`, `strategy2_build_background.py`, `strategy2_simulator.py`, `strategy2_generate_batches.py`, `strategy2_train.py`, `strategy2_select.py`, `strategy2_score.py` | P BMRB; N in-house database (literature sugar shifts); W | `results_strategy2/` |
| Strategy 3 (free-sugar warning flag) | `strategy3_diagnose_without_background.py`, `strategy3_free_sugar_flag.py` | W | `results_strategy3/` |

Not included: the Kaggle submission scripts, the script of the *Swertia chirayita* case study (Section S5), and the scripts of the
per-stratum statistics of Section S4 and of the nearest-neighbour comparison of the crude extracts; the development-set values of
Section S4 and the nearest-neighbour count and permutation p of ScafScan are recomputed by
`reproduce/reproduce_reported_numbers.py`.

## 4. Measured-deviation model

The deviation model of stage 3 was estimated from NP-MRD spectra and is not distributed. To rebuild it: (1) download the FIDs of
the 228 reference compounds listed in `npmrd_reference_set.csv` of the Zenodo record from NP-MRD and reprocess the edited HSQC
spectra into peak lists (the format read by `build_reference_set.py`); (2) run `build_reference_set.py` (assignment of measured to
predicted peaks, estimation and check parts) and `estimate_deviation_model.py`, which writes the model read by
`simulator_deviation.py`. The split into estimation and check parts is reproduced from the stored seed salt.

## 5. Seeds

The mixtures of the fixed sets and of the evaluations were generated with the seeds of the original runs. The base seeds of the
fixed sets are listed in `build_fixed_sets.py` (`SET_SEEDS`), the evaluation seeds are integer constants, and the seed salts that
are combined with a compound, article or candidate key are stored as hexadecimal strings, so that the generated mixtures are
identical to those of the article. The seeds are also listed in `test_identifiers/mixture_seeds.json` of the Zenodo record.

## 6. Tests

Before release, with data converted to the formats read by these scripts: the initial simulator reproduced the first 30 mixtures
of the development set exactly from their seeds; the deviation-aware simulator gave the same mixtures as the implementation used
for training for 30 seeds; `locked_model.py` with the full component library reproduced the stored probabilities of 50
development-set mixtures (maximum difference 3 × 10⁻⁷); `train_stage1.py` ran three training steps. After its docstring and
summary statistics were corrected to describe the scaffold rule as implemented (December 2026), `split_library.py` was rerun on
the stored component file and reproduced the stored partition file byte for byte. The other scripts, including
those of the evidence-peak evaluation and of the retraining strategies, were checked for syntax and imports only. Seeds of the
retraining strategies that were derived from text keys are stored as the integer values of the original runs.

After the internal identifiers were translated into English (December 2026), the scoring parts of `evaluate_co_isolated.py`,
`evaluate_multi_scaffold.py`, `evaluate_spike_in.py`, `compare_deepsat.py`, `one_carbon_group_baseline.py`, `strategy2_score.py`
and `strategy3_free_sugar_flag.py` were checked against the released results by recomputing the same metrics from the released
predictions (`reproduce/reproduce_reported_numbers.py`, which follows the definitions and seeds of these scripts); four
renaming errors found in this check were corrected (criterion keys in `evaluate_co_isolated.py` and `evaluate_multi_scaffold.py`,
source codes in the spike-in coverage table of `evaluate_spike_in.py`, template path in `compare_deepsat.py`).
