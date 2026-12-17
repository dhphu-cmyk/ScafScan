"""Evidence peaks by occlusion (evaluated on 300 development-set mixtures).

Each peak is removed in turn, the log intensities are renormalized to the strongest remaining peak, the library score is
recomputed, and the decrease of z̄_j (the mean logit of the three main networks averaged with the logit of the library-input
network) is recorded. Up to five peaks with the largest positive decreases are the evidence peaks of superclass j. On 300
development-set mixtures, 43.0% of evidence peaks belonged to compounds of the called superclass (12.8% for random peaks).
"""
import numpy as np

from .encoding import MAX_PEAKS


def occlusion(ensemble, peaks, solvent):
    """→ indices of the peaks considered (into `peaks`), z̄ of the full list [36], decreases Δ [n, 36]."""
    idx = np.argsort(-peaks[:, 2])[:MAX_PEAKS] if len(peaks) > MAX_PEAKS else np.arange(len(peaks))
    d = peaks[idx]
    batch = [d]
    for i in range(len(d)):
        e = np.delete(d, i, 0).copy(); e[:, 2] -= e[:, 2].max(); batch.append(e)
    z, _, _ = ensemble.logits(batch, [solvent] * len(batch), bs=128)
    return idx, z[0], z[0][None, :] - z[1:]


def evidence_peaks(delta_j, k=5):
    o = np.argsort(-delta_j)[:k]
    return o[delta_j[o] > 0]
