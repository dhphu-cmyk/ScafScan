"""Draft figure panel: evidence peaks of ScafScan on a spike-in run (example) and over spike-in runs at s = 0.3.

python -B plot_evidence_peaks_spike_in.py --results RESULTS_DIR --out FIGURE.png [--compound-label "irigenin S"]

Reads evidence_example.json and evidence_spike_in_summary.json (written by evidence_peaks_spike_in.py) and writes the PNG and
the plotting data of the right-hand panel (evidence_spike_in_panel_b.csv in RESULTS_DIR).
"""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from ab_inputs import need  # noqa: E402

BLUE, RED, GREEN, PURPLE, ORANGE, BLACK, GRAY = "#0534FF", "#FF2701", "#01C701", "#BD38E9", "#FF9301", "#010101", "#595959"
plt.rcParams.update({"font.family": "Arial", "font.size": 8, "axes.linewidth": 0.8, "xtick.major.width": 0.8,
                     "ytick.major.width": 0.8, "pdf.fonttype": 42, "svg.fonttype": "none"})


def size(logi):
    return 6 + 60 * (np.clip(np.asarray(logi, float), -3, 0) + 3) / 3


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--compound-label", default=None)
    a = ap.parse_args()
    R = Path(a.results)
    need(R / "evidence_example.json", "results"); need(R / "evidence_spike_in_summary.json", "results")
    ex = json.load(open(R / "evidence_example.json", encoding="utf-8"))
    sm = json.load(open(R / "evidence_spike_in_summary.json", encoding="utf-8"))
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(7.2, 3.4), gridspec_kw={"width_ratios": [1.45, 1]})

    # (a) example
    pk = ex["peaks"]
    ext = [p for p in pk if not p["belongs_to_added_compound"]]
    add = [p for p in pk if p["belongs_to_added_compound"]]
    for group, color, label in ((ext, GRAY, "Extract peaks"), (add, BLUE, "Added compound peaks")):
        pos = [p for p in group if p["sign"] > 0]; neg = [p for p in group if p["sign"] < 0]
        ax.scatter([p["dH"] for p in pos], [p["dC"] for p in pos], s=size([p["log10_rel_intensity"] for p in pos]), c=color,
                   alpha=0.75, linewidths=0, label=label, zorder=2)
        ax.scatter([p["dH"] for p in neg], [p["dC"] for p in neg], s=size([p["log10_rel_intensity"] for p in neg]), facecolors="none",
                   edgecolors=color, linewidths=0.8, alpha=0.9, zorder=2)
    ev = sorted([p for p in pk if p["evidence_rank"] > 0], key=lambda p: p["evidence_rank"])
    ax.scatter([p["dH"] for p in ev], [p["dC"] for p in ev], s=150, facecolors="none", edgecolors=RED, linewidths=1.3,
               label="Evidence peaks", zorder=3)
    for p in ev:
        ax.annotate(str(p["evidence_rank"]), (p["dH"], p["dC"]), xytext=(5, 4), textcoords="offset points", color=RED,
                    fontsize=8, fontweight="bold", zorder=4)
    ax.set_xlim(10.0, 0.0); ax.set_ylim(180, 0)
    ax.set_xlabel("δH (ppm)"); ax.set_ylabel("δC (ppm)")
    comp = a.compound_label or ex["compound"]["id"]
    n_ev, n_add = ex["evidence"]["n_evidence"], ex["evidence"]["n_evidence_added_compound"]
    ax.set_title(f"{ex['extract']} + {comp} ({ex['compound']['superclass']}), s = {ex['level_s']}", fontsize=8, loc="left")
    txt = (f"P({ex['compound']['superclass']}): {ex['recomputed']['P_before']:.2f} → {ex['recomputed']['P_after']:.2f}\n"
           f"Rank: {ex['released']['rank_P_before']} → {ex['released']['rank_P_after']}\n"
           f"{n_add} of {n_ev} evidence peaks from the added compound")
    ax.text(0.98, 0.03, txt + "\nOpen symbols: negative (CH$_2$) peaks", transform=ax.transAxes, fontsize=7, va="bottom", ha="right",
            color=BLACK)
    ax.legend(loc="upper left", fontsize=7, frameon=False, handletextpad=0.3, borderaxespad=0.3)
    ax.text(-0.13, 1.04, "a", transform=ax.transAxes, fontsize=10, fontweight="bold")

    # (b) generalization
    groups = [("All called runs", sm["all_runs"]), ("Not in top five\nbefore addition", sm["subgroups"]["not_in_top5_before_addition"])]
    kinds = [("precision_evidence", "Evidence peaks", RED), ("precision_strongest5", "Five strongest peaks", ORANGE),
             ("precision_random", "Random peaks", GRAY)]
    rows = []
    w = 0.25
    for gi, (gname, g) in enumerate(groups):
        for ki, (key, lab, col) in enumerate(kinds):
            e = g[key]["estimate"]; lo, hi = g[key]["ci95"]
            x = gi + (ki - 1) * w
            bx.bar(x, e, w * 0.92, color=col, label=lab if gi == 0 else None, zorder=2)
            bx.errorbar(x, e, yerr=[[e - lo], [hi - e]], color=BLACK, capsize=2, lw=0.8, zorder=3)
            rows.append({"group": gname.replace("\n", " "), "reference": lab, "estimate": e, "ci95_low": lo, "ci95_high": hi,
                         "n_runs": g["n_runs"], "n_compounds": g["n_compounds"]})
        bx.text(gi, -0.16, f"n = {g['n_runs']} runs\n{g['n_compounds']} compounds", ha="center", va="top", fontsize=6.5,
                transform=bx.get_xaxis_transform())
    bx.set_xticks(range(len(groups))); bx.set_xticklabels([g for g, _ in groups])
    bx.set_ylim(0, 1); bx.set_ylabel("Fraction of peaks from the added compound")
    bx.legend(fontsize=7, frameon=False, loc="upper right")
    bx.spines[["top", "right"]].set_visible(False); ax.spines[["top", "right"]].set_visible(False)
    bx.text(-0.2, 1.04, "b", transform=bx.transAxes, fontsize=10, fontweight="bold")
    fig.tight_layout()
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.out, dpi=300)
    with open(R / "evidence_spike_in_panel_b.csv", "w", encoding="utf-8", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0])); wr.writeheader(); wr.writerows(rows)
    print("written", a.out)


if __name__ == "__main__":
    main()
