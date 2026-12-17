"""Fatty-chain flag, reported separately from the superclass ranking.

The four superclasses of the fatty acid pathway are ranked separately, because acyl chains occur in almost all crude extracts and
overlap the signals of grease. The flag counts peaks in seven diagnostic regions (revised rule, Section S2 of the supplementary information).
"""
import numpy as np

FATTY_SUPERCLASSES = ["Fatty Acids and Conjugates", "Fatty acyls", "Fatty amides", "Fatty esters"]
# (δH low, δH high, δC low, δC high)
REGIONS = {"chain_CH2": (1.18, 1.36, 28.6, 30.2), "terminal_CH3": (0.82, 0.91, 13.7, 14.4), "alpha_CH2": (2.14, 2.40, 33.2, 34.6),
           "beta_CH2": (1.44, 1.66, 24.2, 25.4), "olefinic_CH": (5.25, 5.42, 127.0, 131.0), "allylic_CH2": (1.95, 2.08, 26.5, 27.6),
           "bis_allylic_CH2": (2.70, 2.82, 25.0, 25.9)}
LEVELS = {"A": "acyl chain present",
          "B": "alkyl chain only; saturated acyl chain or grease/hexane impurity",
          "C": "no fatty chain seen"}


def level_from_counts(counts):
    """Revised rule: A when chain CH2 and (bis-allylic CH2, or olefinic CH and allylic CH2); B when chain CH2 only; C otherwise."""
    has = {k: v > 0 for k, v in counts.items()}
    if not has["chain_CH2"]:
        return "C"
    return "A" if has["bis_allylic_CH2"] or (has["olefinic_CH"] and has["allylic_CH2"]) else "B"


def region_counts(peaks):
    """peaks: [n, >=2] array with δC, δH in the first two columns."""
    c, h = peaks[:, 0], peaks[:, 1]
    return {k: int(((h >= a) & (h <= b) & (c >= x) & (c <= y)).sum()) for k, (a, b, x, y) in REGIONS.items()}
