`E1/hsqc_peaks.csv` and `E2/hsqc_peaks.csv` are the edited HSQC peak lists (DMSO-d6) of two of the 20 crude plant extracts of the
article (columns `h` = δH, `c` = δC, `i` = signed intensity). They are licensed under CC BY 4.0; all 20 peak lists are in
`ScafScan_crude_extract_peak_lists.zip` of the Zenodo data record. `expected_output.json` is the output of
`python -m scafscan --peaks examples/E1/hsqc_peaks.csv examples/E2/hsqc_peaks.csv --solvent DMSO-d6` with the released weights and
component library (checked by `self_test.py`).
