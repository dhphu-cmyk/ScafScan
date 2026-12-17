# ScafScan: ranking natural-product scaffold classes in mixtures from HSQC peak lists

ScafScan reads the edited HSQC peak list of a natural-product mixture (crude extract or fraction) and ranks 36 NPClassifier
superclasses by calibrated probability. It is an ensemble of four Set Transformer networks (the mean logit of three main
networks, averaged with the logit of a library-input network that also receives the library-baseline scores) trained on
simulated mixtures of 14,346 labeled structures, with an empirical model of the deviations between measured and predicted HSQC
peak lists.

Version 1.0.0. This is the code of the article "ScafScan: ranking natural-product scaffold classes in mixtures from HSQC peak
lists" (manuscript in preparation). The trained weights, the component library and the data behind the article are in the Zenodo
data record https://doi.org/10.5281/zenodo.25064448 (section 5).

## 1. What it reports

For every peak list:

1. **Superclass ranking.** The calibrated probability P of each of 36 superclasses. The five highest-ranked of 32 superclasses are
   reported; the four superclasses of the fatty acid pathway (Fatty Acids and Conjugates, Fatty acyls, Fatty amides, Fatty esters)
   are reported separately, because acyl chains occur in almost all crude extracts and overlap the signals of grease.
2. **Intensity share** of each superclass (estimated fraction of the HSQC intensity); for the five reported superclasses it is
   given in three tiers: major (≥ 0.10), minor (0.03–0.10) and trace (< 0.03), with the thresholds stored in
   `models/scafscan_locked.json` (labels and thresholds as in Section S3 of the ESI). The tiers were evaluated only for
   superclasses with P ≥ 0.5 (correct tier for 54% of the present superclasses called on the development set) and are
   indicative.
3. **Evidence peaks** for each of the five superclasses: the peaks whose removal lowers the score of the superclass most (occlusion).
   On mixtures of known composition, 43.0% of evidence peaks belonged to compounds of the called superclass (12.8% for random
   peaks).
4. **Fatty-chain flag** (A acyl chain present, B alkyl chain only, C no fatty chain) from seven diagnostic regions.
5. **Impurity filter.** Residual solvent, common laboratory impurities, tetramethylsilane and water t1 streaks are removed before
   inference and listed; peaks that may belong to impurities or to primary metabolites are marked.

Read the output as a ranking within and across samples. A fixed threshold of P ≥ 0.5 missed many present superclasses in crude
extracts. Phenolic acids (C6-C1) and Phenylpropanoids (C6-C3) are poorly recognised and are always listed with their rank.

## 2. How it was built (summary)

- Components: 38,647 structures, 38,561 of them with predicted (MANGROVE 1.1 graph neural networks) HSQC peak lists in DMSO-d6,
  CD3OD and CDCl3 and 6,129 with literature-derived peak lists; superclass, pathway and class labels from a calibrated NaFM
  ensemble; split into training, validation and test partitions by Bemis–Murcko scaffold, with scaffolds of more than 25
  structures split partly or wholly at the structure level (rule in `pipeline/split_library.py`). Training mixtures were drawn
  from the 14,346 high-confidence structures of the training partition (in stage 3 also from the measured peak lists of the 73
  high-confidence NP-MRD compounds of the estimation part of the reference set).
- Simulator: mixtures of 2–30 components with concentrations, a primary-metabolite background, merging of overlapping peaks,
  dynamic range, multiplicity editing, solvent and t1-noise peaks. For training (stages 1–3), the simulator settings (median number
  of components, detection threshold, share of literature-derived peak lists, background, axis offset and, in stages 1 and 2,
  predicted-shift noise and CH2 splitting) were drawn anew for every mixture; the ranges are listed in `config/parameters.json`,
  and the fixed values given there for the initial simulator are those of the fixed mixture sets. Stage 3 adds the
  measured-deviation model (shift deviations, peak loss, spurious peaks, split CH2 signals and intensity dispersion estimated on
  160 measured NP-MRD spectra).
- Networks: peak encoding (sine/cosine features of δC and δH, log intensity, sign, solvent), four induced set attention blocks,
  attention pooling and heads for 36 superclasses, 7 pathways, 119 classes and the intensity share. The fourth network also
  receives the 36 scores of the library baseline.
- Ensemble: z̄ = (mean of the three main networks + library-input network) / 2, so the library-input network has weight 1/2
  and each main network 1/6; P = sigmoid(z̄ / T) with T = 1.1888.
- On the locked test set (3,000 mixtures of measured peak lists of 235 compounds absent from training), the macro AUPRC over
  16 superclasses of the rank-fusion score S = rank(P) + 0.3 rank(L) was 0.5398 against 0.4634 for the extended library
  baseline, whose library also held the measured peak lists of the 73 high-confidence NP-MRD compounds of the estimation part
  of the reference set (difference 0.0763, 95% CI 0.0486–0.0982; P alone 0.539).

## 3. Installation

Python ≥ 3.10 and about 1 GB of disk space; a CPU is sufficient (no GPU is used). Tested from a fresh clone in a new virtual
environment with Python 3.12 on Windows 11 and on Ubuntu 24.04 (WSL 2).

```
git clone https://github.com/dhphu-cmyk/ScafScan
cd ScafScan
python -m venv .venv
.venv\Scripts\activate                  # Windows (cmd or PowerShell)
source .venv/bin/activate               # Linux or macOS (instead of the line above)
pip install -r requirements.txt
python download_weights.py              # or: python download_weights.py --from-dir FOLDER (see below)
python verify_weights.py
python self_test.py
```

- On Debian or Ubuntu, `python3 -m venv` needs the system package `python3-venv` (`sudo apt install python3-venv`); use
  `python3` instead of `python` if `python` is not defined.
- On Linux, `pip install -r requirements.txt` installs the default PyTorch wheel, which includes CUDA libraries (several GB). To
  install the CPU-only build instead, run `pip install torch --index-url https://download.pytorch.org/whl/cpu` before
  `pip install -r requirements.txt`.

`download_weights.py` downloads `ScafScan_weights_v1.0.0.zip` (109 MB) and `ScafScan_component_library_predicted_v1.0.0.zip`
(4 MB) from the Zenodo data record, checks their MD5 sums and the MD5 sums of the unpacked files (`weights_md5.json`) and unpacks
them into `models/` and `library/`. If the record cannot be reached (for example before it is public), download the two archives
by hand, or obtain them from the authors, put them in one folder and run `python download_weights.py --from-dir FOLDER`; the
MD5 sums are checked in the same way. `verify_weights.py` prints `weights verified`, and `self_test.py` runs the two example peak
lists (about 15 s) and prints `self-test passed`.

## 4. Usage

```
python -m scafscan --peaks sample1.csv sample2.csv --solvent DMSO-d6 --out results
```

| Option | Meaning |
|---|---|
| `--peaks` | CSV peak lists with columns `c` (δC, ppm), `h` (δH, ppm) and `i` (signed intensity; CH2 negative in edited HSQC); the sample name is the file stem, or the folder name for files called `hsqc_peaks*.csv`. A folder (the `hsqc_peaks*.csv` files below it, or all `*.csv` files if there is none) or a quoted wildcard such as `"data/*/hsqc_peaks.csv"` is also accepted, which is needed in cmd.exe and PowerShell because they do not expand wildcards |
| `--solvent` | `DMSO-d6`, `CD3OD` or `CDCl3`; for `Acetone-d6` the three encodings are run and the median P is reported |
| `--mode` | `crude` (default; extracts and fractions) or `pure` (isolated compounds; PEG peaks are also removed) |
| `--no-filter` | skip the impurity filter (impurity peaks are still marked) |
| `--no-evidence` | skip the occlusion analysis (faster) |
| `--out` | output folder (required; created if missing) |
| `--models` | folder with the locked weights and `scafscan_locked.json` (default `models/`) |
| `--library` | component library file (default `library/scafscan_component_library_predicted.jsonl.gz`) |
| `--threads` | number of CPU threads used by PyTorch (default 8) |

`python -m scafscan --help` lists the same options. The options of a run are printed when it starts and stored in
`meta.run_options` of `scafscan_batch.json`.

Outputs in `--out`: one Markdown report per sample and `scafscan_batch.json` (P, intensity share and library-baseline score of
all 36 superclasses, removed and marked peaks, evidence peaks, fatty-chain flag). A few seconds per sample on a desktop CPU
(about 2 min for the 20 crude extracts with evidence peaks).

`examples/E1` and `examples/E2` hold the peak lists of two crude extracts of the article (CC BY 4.0, see `examples/README.md`)
and `examples/expected_output.json` the expected output. All 20 crude extracts of the article are in
`ScafScan_crude_extract_peak_lists.zip` of the Zenodo record:

```
python -m zipfile -e ScafScan_crude_extract_peak_lists.zip data
python -m scafscan --peaks data/crude_extract_peak_lists --solvent DMSO-d6 --out results_crude
```

Their predictions in the record (`predictions/crude_extracts/`) were made with the component library of the article; with the
released library, `reproduce/reproduce_reported_numbers.py --scafscan-output results_crude/scafscan_batch.json` reports the
differences (mean |ΔP| 0.005, maximum 0.110, top-ranked superclass unchanged in 20 of 20 extracts).

## 5. Weights, component library and data

The Zenodo data record (https://doi.org/10.5281/zenodo.25064448) holds:

| Archive | Content | Licence |
|---|---|---|
| `ScafScan_weights_v1.0.0.zip` | four networks, temperature, intensity-share tiers, label vocabulary (`models/`) | CC BY-NC 4.0 |
| `ScafScan_component_library_predicted_v1.0.0.zip` | library of the library baseline and of the library-input network (`library/`) | CC BY-NC 4.0 |
| `ScafScan_predictions.zip` | per-mixture predictions of the evaluations | CC BY-NC 4.0 |
| `ScafScan_test_identifiers.zip` | identifiers of the test compounds from public sources and mixture seeds | CC BY-NC 4.0 |
| `ScafScan_crude_extract_peak_lists.zip` | HSQC peak lists of the 20 crude extracts | CC BY 4.0 |
| `ScafScan_reproduction_additions.zip` | per-replicate macro AUPRC of the compound-level bootstrap of the locked test set and positive pathways of the locked-test mixtures (derived numbers only) | CC BY-NC 4.0 |
| `ScafScan_additional_analyses.zip` | plan and public results of the evidence peaks on spike-in runs and of the results by scaffold novelty | CC BY-NC 4.0 |

**Weights.** The released files contain the tensors of the model locked before the locked test set was opened, re-saved with
English metadata keys (a field that held a local file path was removed). The MD5 of each locked checkpoint was recorded when the
model was locked; the tensor content (shape, dtype and bytes of every tensor in state-dict order) is identical in the locked and
the released files. `models/scafscan_locked.json` lists the three checksums and `python verify_weights.py` recomputes the file and
tensor-content MD5 sums.

| Network | MD5 of the locked checkpoint | MD5 of the released file | Tensor-content MD5 |
|---|---|---|---|
| main_seed0 | a0d45317eec2341ae45d609e2040bc79 | 5a1c82f12dd18ec166fe53afee1d3e52 | 21bf29acce2335561cfd977aae6ac1b1 |
| main_seed1 | 9d7c1d8526b0c22ae4e79d84ed5c4420 | a99698cee49092a5c424c0b3ccc54158 | 18953489fe3aa36b3a0203ef9e9b4c48 |
| main_seed2 | 6ea3e39e2293f8b1e5e6b69b8b9d48dc | cd0ae7639f5d5f9e05f81c66c11cf12e | c6a8c27ba4a509baa9faeba0988a1ec9 |
| library_input | 532bf096c90452bea63330365802936c | c3b7a80e72604641e661b8a6e4f67c6e | 3235d6e3235ae7699b53dfbfba3a6e81 |

**Component library.** The released library holds only the predicted HSQC peak lists (three solvents) and the labels of the 14,346
high-confidence training components, identified by anonymous codes (LIB000001 to LIB014346); structures and InChIKeys are not
included. The library of the article also contained literature-derived peak lists of 2,820 of these components (abstracted from an
in-house database that is not redistributed) and the measured peak lists of the 73 high-confidence NP-MRD compounds of the
estimation part of the reference set (CC BY-NC 4.0; not redistributed). With the released library and the same weights, P
differed from that of the article on the 1,000 mixtures of the development set by 0.003 on average (95th percentile 0.012,
maximum 0.134); the top-ranked superclass was the same in 97.2% of mixtures and the macro AUPRC of P was 0.539 with both
libraries. On the 20 crude extracts the mean difference was 0.005 (maximum 0.110) and the top-ranked superclass was the same in
20 of 20. Measured peak lists can be added to a library file under the key `hsqc_measured` (format in `scafscan/library.py`).

**Not distributed.** Literature-derived peak lists and structures of the in-house database, NP-MRD and HSQC-Atlas peak lists, the
measured-deviation model (estimated from NP-MRD spectra; rebuild it with `pipeline/build_reference_set.py` and
`pipeline/estimate_deviation_model.py` from HSQC peak lists reprocessed from NP-MRD FIDs, see `pipeline/README.md`).

## 6. Reproducing the article

**Reported numbers from the released predictions.** `reproduce/reproduce_reported_numbers.py` recomputes the evaluation results of
the article from the files of the Zenodo record, without running the networks and without any non-distributed data. It needs
only NumPy. Download `ScafScan_predictions.zip`, `ScafScan_test_identifiers.zip` and `ScafScan_crude_extract_peak_lists.zip` into
one folder (they can stay zipped) and run

```
python reproduce/reproduce_reported_numbers.py --data FOLDER
python reproduce/reproduce_reported_numbers.py --data FOLDER --scafscan-output results_crude/scafscan_batch.json
```

The second form also compares a run of `python -m scafscan` on the 20 crude extracts (section 4) with the released predictions.
Each row prints one or more values next to the values reported in the article (main text, Tables 3, S2, S3, S5, S6 and S10,
Sections S4–S6) or in `README_DATA.md` of the record (comparison of the two component libraries), with the status `match` or
`last digit`; the count of 95 mixtures without monoterpenes is an intermediate value. The bootstrap confidence intervals are
recomputed with the seeds of the original analyses (about 30 s; `--quick` skips them). With the three archives of record
version 1.0.0 and the crude-extract run, the script compares 267 rows (602 values): 263 rows match, 3 rows (4 values) differ
only in the last reported digit, none differs further, and 1 row is skipped (the Section S6 table of strategy 1, whose labels
are not released). The 3 rows come from the released probabilities and fusion scores, which are rounded to four decimals; the
unrounded scores of the original analysis give the reported values (Table S5: Fatty esters, initial ensemble, 0.32252;
Triterpenoids, extended library baseline, 0.61050; Section S4, K 21-30: LRAP 0.58561, precision 0.65416).
If the folder also holds `ScafScan_reproduction_additions.zip` (per-replicate values of the compound-level bootstrap of the
locked test set, which rebuilds mixtures from NP-MRD peak lists, and the positive pathways of the locked-test mixtures), the
confidence interval of the primary endpoint and the pathway AUPRC of Table S5 are recomputed as well (280 rows, 635 values: 275
rows match, 4 rows (5 values) differ in the last digit, 1 row is skipped; the fourth row is the Polyketides pathway, 0.87852
unrounded).
In the spike-in evaluation, the macro detection rates of ScafScan and of the library baseline and the macro difference ΔDR are
taken over the 13 superclasses scored for both methods (paired macro difference of the analysis plan); Triterpenoids, scored
only for the library baseline, and Steroids, scored for neither, are left out. `predictions/spike_in/results.json` of the
record holds the output of the prespecified evaluation code, in which the macro of each method was taken over its own scored
superclasses (library baseline 0.227 over 14 superclasses); the script recomputes the reported values from
`spike_in_runs.csv.gz`. The nearest-neighbour test of the crude extracts (family count and permutation p, 10,000 permutations of
the family labels with seed 0) is recomputed from the released probabilities, which were obtained with the impurity filter of
the inference program; its library-baseline counterpart needs the component library of the article. The script lists at the
end the numbers that cannot be recomputed from the released files (for example the evidence-peak evaluation) and the file that
each would need.

**Additional analyses.** The released results behind Tables S7 and S8 of the ESI (spike-in and co-isolated results stratified by
scaffold novelty) are recomputed from the same archives and `ScafScan_additional_analyses.zip` by the scripts in
`pipeline/additional_analyses/`, whose outputs are byte-identical to the released files. As in the spike-in evaluation, Table S7
reports the library-baseline macro rates and the differences from the library baseline over the superclasses with eligible
pairs for both methods, whereas the released files hold the macro of each method over its own superclasses;
`novelty_stratified_results.py` also writes these paired values with their CIs (`novelty_spike_in_table_s7.json`, same
bootstrap replicates), from which every cell of Table S7 is reproduced (see the README of that folder). The evidence peaks on spike-in runs (Fig. 5a,b, Table S9) need peak lists that are not distributed, so their
public outputs are released instead.

**Pipeline.** `pipeline/` holds the scripts that built the data sets, simulated the mixtures, trained, selected and locked the model
and ran the evaluations, the evidence-peak evaluation and the three further strategies (two retraining strategies and a post hoc
free-sugar flag). Most of them need data that are not distributed with this repository: the in-house NMR database, HSQC peak
lists reprocessed from NP-MRD FIDs and the MANGROVE 1.1 predictors; HSQC-Atlas is public. `pipeline/README.md` lists, for each group of scripts, which inputs are public, how to obtain
them and which are not distributed. `config/parameters.json` lists the simulator, training, ensemble, inference and evaluation
parameters in machine-readable form.

## 7. License and citation

- Source code: MIT License (`LICENSE`).
- Model weights, component library and other data derived from the training data (predictions, test identifiers): CC BY-NC 4.0
  (`LICENSE-WEIGHTS.md`), because part of the training data (NP-MRD) is distributed under a non-commercial licence.
- HSQC peak lists of the 20 crude extracts (`examples/` and the Zenodo record): CC BY 4.0.

If you use ScafScan, please cite the accompanying article (manuscript in preparation), this software (see `CITATION.cff`) and the
data record:

T. H. Tran, K. X. Nguyen, Q.-H. Le-Ngoc, N. D. D. Nguyen, N. T. Nguyen and P. H. Dang, ScafScan: ranking natural-product scaffold
classes in mixtures from HSQC peak lists, software version 1.0.0, 2026 [manuscript in preparation].

T. H. Tran, K. X. Nguyen, Q.-H. Le-Ngoc, N. D. D. Nguyen, N. T. Nguyen and P. H. Dang, ScafScan: trained models, component library
of predicted HSQC peak lists, predictions and crude-extract HSQC peak lists, version 1.0.0, Zenodo, 2026,
https://doi.org/10.5281/zenodo.25064448.

## Contact

Phu Hoang Dang, Faculty of Chemistry, University of Science, Vietnam National University Ho Chi Minh City
(dhphu@hcmus.edu.vn).
