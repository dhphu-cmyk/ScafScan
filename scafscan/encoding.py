"""Peak list input and peak encoding (pipeline counterpart: pipeline/train_stage1.py, encode_peaks)."""
import csv

import numpy as np

SOLVENTS = ["DMSO-d6", "CD3OD", "CDCl3"]  # solvents of the one-hot code, in this order
MAX_PEAKS = 512
N_FREQ = 8
N_FEATURES = 4 * N_FREQ + 1 + 2 + 3  # 38

_ALIASES = {"c": ("c", "dc", "delta_c", "13c", "f1"), "h": ("h", "dh", "delta_h", "1h", "f2"),
            "i": ("i", "intensity", "int", "volume", "height")}


def read_peak_csv(path):
    """Read a CSV peak list with columns c (δC, ppm), h (δH, ppm) and i (signed intensity; CH2 negative in edited HSQC).

    Returns a list of (δH, δC, I) tuples in file order.
    """
    rows = list(csv.DictReader(open(path, encoding="utf-8-sig")))
    if not rows:
        raise ValueError(f"{path}: no peaks")
    keys = {k.strip().lower(): k for k in rows[0].keys()}
    col = {}
    for want, names in _ALIASES.items():
        hit = next((keys[n] for n in names if n in keys), None)
        if hit is None:
            raise ValueError(f"{path}: column for {want} not found (accepted: {', '.join(names)})")
        col[want] = hit
    return [(float(r[col["h"]]), float(r[col["c"]]), float(r[col["i"]])) for r in rows]


def peak_array(rows):
    """(δH, δC, I) rows → float32 [n, 5]: δC, δH, log10(|I|/max|I|), sign of I, sign available (1)."""
    h = np.array([r[0] for r in rows]); c = np.array([r[1] for r in rows]); i = np.array([r[2] for r in rows])
    return np.stack([c, h, np.log10(np.abs(i) / np.abs(i).max()), np.sign(i), np.ones(len(i))], 1).astype(np.float32)


def encode_peaks(peaks, solvent, drop_sign=False):
    """[n, 5] peak array → [min(n, 512), 38] features (sine/cosine of δC/220 and δH/12 at 8 frequencies, clipped log intensity,
    sign and sign flag, solvent one-hot). Peaks beyond 512 are dropped from the weakest."""
    d = peaks
    if len(d) > MAX_PEAKS:
        d = d[np.argsort(-d[:, 2])[:MAX_PEAKS]]
    c = d[:, 0:1] / 220.0; h = d[:, 1:2] / 12.0
    f = (2.0 ** np.arange(N_FREQ))[None, :] * np.pi
    enc = [np.sin(c * f), np.cos(c * f), np.sin(h * f), np.cos(h * f)]
    li = np.clip(d[:, 2:3], -4, 0) / 4 + 1
    sign = np.zeros((len(d), 2), np.float32) if drop_sign else d[:, 3:5]
    oh = np.zeros((len(d), 3), np.float32); oh[:, SOLVENTS.index(solvent) if solvent in SOLVENTS else 0] = 1
    return np.concatenate(enc + [li, sign, oh], 1).astype(np.float32)
