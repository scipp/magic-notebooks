#!/usr/bin/env python3
"""Figures for the slide "standard Mantid against magic_workflow" (17 Nov 2026).

    python3 mantid_workflow/talk/make_custom_vs_standard_figures.py   (from the folder AI)

c1: the measured peak size along and across Q (resolution function of the
    reduction, Union order 1 runs) against the fixed sphere radii of IntegratePeaksMD;
c2: indexing and R(F^2) of the variants (numbers from processed/logs/
    compare_standard_mantid.log and ablation_union_order1.log, typed in below).
"""
import os
import re

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                                # noqa: E402

OUT = "processed/talk_2026-11-17"
plt.rcParams.update({"font.size": 15, "axes.titlesize": 17, "axes.labelsize": 17,
                     "legend.fontsize": 12, "savefig.dpi": 300, "savefig.bbox": "tight"})

# c1 -------------------------------------------------------------------------
log = open("processed/logs/reduction_fe4o5_union_order1.log").read()
fits = re.findall(r"clouds; along Q ([\d.]+) \+ ([\d.]+) \|Q\|; across ([\d.]+) \+ ([\d.]+) \|Q\|",
                  log)
q = np.linspace(1, 11, 100)
fig, ax = plt.subplots(figsize=(9, 6))
for i, (a0, a1, t0, t1) in enumerate(fits):
    ax.plot(q, float(a0) + float(a1) * q, color="#c44e52", alpha=0.7,
            label="sigma along Q (time of flight)" if i == 0 else None)
    ax.plot(q, float(t0) + float(t1) * q, color="#4c72b0", alpha=0.7,
            label="sigma across Q (angle)" if i == 0 else None)
for r in (0.08, 0.12, 0.20):
    ax.axhline(r / 3.0, color="gray", ls=":", lw=1.2)
    ax.text(10.9, r / 3.0, "sphere r = %.2f / 3" % r, ha="right", va="bottom", fontsize=11,
            color="gray")
ax.set_xlabel(r"$|Q|$ ($\AA^{-1}$)")
ax.set_ylabel(r"peak width $\sigma$ ($\AA^{-1}$)")
ax.set_title("Bragg peak size on MAGiC (4 runs): elongated along Q, growing with |Q|")
ax.legend(loc="upper left")
ax.set_ylim(0, 0.23)
fig.savefig(os.path.join(OUT, "c1_peak_shape_vs_sphere.png"))
plt.close(fig)

# c2 -------------------------------------------------------------------------
# numbers: processed/logs/compare_standard_mantid.log, ablation_union_order1.log
fig, axes = plt.subplots(1, 3, figsize=(19, 6.2))
ax = axes[0]
idx = [("FindUBUsing\nLatticeParameters", 7, 14),
       ("IndexPeaks,\nTRUE UB,\nisotropic tol.", 25, 21),
       ("magic_workflow", 82, 105)]
x = np.arange(len(idx))
ax.bar(x - 0.2, [v[1] for v in idx], 0.4, label=r"$\omega$ = 0", color="#4c72b0")
ax.bar(x + 0.2, [v[2] for v in idx], 0.4, label=r"$\omega$ = 20", color="#55a868")
ax.set_xticks(x)
ax.set_xticklabels([v[0] for v in idx], fontsize=12)
ax.set_ylabel("peaks indexed (of ~400 found)")
ax.set_title("Indexing (FindUBUsingFFT: fails)")
ax.legend()

ax = axes[1]
integ = [("magic_workflow", 51, 60, 0.156, 0.153),
         ("sphere\nr = 0.12", 29, 32, 0.463, 0.122),
         ("sphere\nr = 0.20", 30, 33, 0.286, 0.106),
         ("Integrate\nEllipsoids", 31, 33, 0.982, 0.078)]
x = np.arange(len(integ))
ax.bar(x - 0.2, [v[1] for v in integ], 0.4, color="#4c72b0", label=r"$\omega$ = 0 (of 51)")
ax.bar(x + 0.2, [v[2] for v in integ], 0.4, color="#55a868", label=r"$\omega$ = 20 (of 60)")
for k, v in enumerate(integ):
    ax.text(k - 0.2, v[1] + 1, "R %.2f" % v[3], ha="center", fontsize=10, rotation=90, va="bottom")
    ax.text(k + 0.2, v[2] + 1, "R %.2f" % v[4], ha="center", fontsize=10, rotation=90, va="bottom")
ax.set_xticks(x)
ax.set_xticklabels([v[0] for v in integ], fontsize=12)
ax.set_ylabel("reflections with an intensity > 0")
ax.set_ylim(0, 85)
ax.set_title("Integration of the same reflections")
ax.legend(loc="upper right")

ax = axes[2]
var = [("full\nworkflow", 0.127, 216, "#55a868"),
       ("t0 constant\n(no lambda\nterm)", 0.124, 213, "#999999"),
       ("normalisation:\n2theta x L2\ntable", 0.128, 216, "#999999"),
       ("no vanadium\nnormalisation", 0.486, 216, "#c44e52")]
x = np.arange(len(var))
bars = ax.bar(x, [v[1] for v in var], 0.6, color=[v[3] for v in var])
for b, v in zip(bars, var):
    ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.01, "%.2f" % v[1],
            ha="center", va="bottom", fontsize=13)
ax.set_xticks(x)
ax.set_xticklabels([v[0] for v in var], fontsize=12)
ax.set_ylabel(r"R(F$^2$), 4 runs, 216 reflections")
ax.set_ylim(0, 0.6)
ax.set_title("Intensities: one ingredient changed")
fig.tight_layout()
fig.savefig(os.path.join(OUT, "c2_standard_vs_workflow.png"))
plt.close(fig)
print("written: %s/c1_peak_shape_vs_sphere.png, c2_standard_vs_workflow.png" % OUT)
