#!/usr/bin/env python3
"""Slide figures for the 17 Nov 2026 talk: Fe4O5, Union detector, Single_crystal order 1.

    python3 mantid_workflow/talk/make_figures_2026-11-17.py   (from the folder AI)

Reads processed/reduction/fe4o5_union_order1 and processed/logs/diamond_t0_L1.log;
writes processed/talk_2026-11-17/*.png and prints the numbers of summary.md.
(The previous version is in archive/talk_2026-11-17_before_union_order1/.)
"""
import contextlib
import io
import os
import re
import runpy
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                                # noqa: E402

OUT = "processed/talk_2026-11-17"
CSV = "processed/reduction/fe4o5_union_order1/fe4o5_o1_all.csv"
REF = "raw_data/reference/cif_fe4o5_xtal.hkl"
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"font.size": 16, "axes.titlesize": 18, "axes.labelsize": 18,
                     "legend.fontsize": 13, "xtick.labelsize": 15, "ytick.labelsize": 15,
                     "lines.linewidth": 2.2, "savefig.dpi": 300, "savefig.bbox": "tight"})

# a) emission time from the diamond powder ------------------------------------
text = open("processed/logs/diamond_t0_L1.log").read()
tab = re.findall(r"^\s+(\d\.\d\d)\s+(\d+)\s+(-?[\d.]+)\s+(-?[\d.]+)\s+([\d.]+)\s*$", text, re.M)
lam_b = np.array([float(t[0]) for t in tab])
meas = np.array([float(t[2]) for t in tab])
true = np.array([float(t[3]) for t in tab])
m = (lam_b > 0.5) & (lam_b < 2.3)
fig, ax = plt.subplots(figsize=(10, 6))
ax.plot(lam_b[m], true[m], "s--", color="#4c72b0", ms=8, label="McStas truth")
ax.plot(lam_b[m], meas[m], "o", color="#55a868", ms=9,
        label="measured from the diamond rings (L1 = 159.397 m)")
x = np.linspace(0.55, 2.25, 50)
ax.plot(x, 2095.8 - 260.9 * x, "k-", label=r"$t_{emit} = 2095.8 - 260.9\,\lambda$ $\mu$s")
ax.set_xlabel(r"wavelength $\lambda$ ($\AA$)")
ax.set_ylabel(r"effective emission time ($\mu$s)")
ax.set_ylim(1000, 2150)
ax.set_title("Calibration: diamond powder, 4 bank positions")
ax.legend(loc="lower left")
fig.savefig(os.path.join(OUT, "a_diamond_emission_time.png"))
plt.close(fig)

# b) intensities against F^2 ---------------------------------------------------
sys.argv = ["x", CSV, REF]
with contextlib.redirect_stdout(io.StringIO()):
    g = runpy.run_path("mantid_workflow/data_reduction/tools/extinction_r.py", run_name="lib")
rows, fit, y_of, r_values = g["rows"], g["fit"], g["y_of"], g["r_values"]
eps = fit([r for r in rows if r["F"] >= 5], "Zachariasen")["eps"]
I = np.array([r["I"] for r in rows])
s = np.array([r["s"] for r in rows])
F = np.array([r["F"] for r in rows])
lam = np.array([r["lam"] for r in rows])
tth = np.array([r["tth"] for r in rows])
run = np.array([r["run"] for r in rows])
runs = sorted(set(run), key=lambda n: int(re.search(r"omega_(\d+)", n).group(1)))
y = y_of("Zachariasen", eps * F * lam ** 3 / np.sin(tth), tth)
import csv                                                     # noqa: E402
dmap = {(r["run"], float(r["intensity"])): float(r["d"]) for r in csv.DictReader(open(CSV))}
d = np.array([dmap.get((r["run"], r["I"]), 0.0) for r in rows])
every = np.ones(len(rows), bool)
lim = (d >= 0.7) & (lam <= 1.4)


def table(mask, corr_y=True):
    Ic, sc = (I / y, s / y) if corr_y else (I, s)
    sub = {k: v[mask] for k, v in (("I", Ic), ("F", F), ("s", sc), ("run", run))}
    return r_values(sub["I"], sub["F"], sub["s"], sub["run"], runs, np.ones(mask.sum(), bool))


res = {"all": table(every), "lim": table(lim), "all_noext": table(every, False),
       "lim_noext": table(lim, False)}
fig, ax = plt.subplots(figsize=(8.5, 8))
kmed = {}
for rn in runs:
    msk = run == rn
    Ic, f2 = I[msk] / y[msk], F[msk]
    up = f2 >= np.median(f2)
    kmed[rn] = np.median(Ic[up] / f2[up])
    ax.scatter(f2, Ic / kmed[rn], s=32, alpha=0.8,
               label=r"$\omega$ = %s deg" % re.search(r"omega_(\d+)", rn).group(1))
lo, hi = F.min() * 0.5, F.max() * 2
ax.plot((lo, hi), (lo, hi), "k-", lw=1)
ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xlabel(r"$F^2$ of the simulated crystal (barn)")
ax.set_ylabel(r"$I\,/\,(k\,y)$  (barn)")
ax.set_title("Fe$_4$O$_5$: Mantid reduction of 4 orientations")
ax.legend(title="R(F$^2$) = %.2f, corr = %.2f, n = %d" % (res["all"][3], res["all"][4],
                                                           res["all"][0]),
          loc="upper left", title_fontsize=14)
fig.savefig(os.path.join(OUT, "b_intensities_vs_F2.png"))
plt.close(fig)

# numbers for summary.md --------------------------------------------------------
q = np.array([I[i] / y[i] / kmed[run[i]] / F[i] for i in range(len(rows))])
print("eps %.4g" % eps)
for key, label in (("all_noext", "all, no extinction"), ("all", "all, extinction"),
                   ("lim_noext", "d>=0.7 lambda<=1.4, no extinction"),
                   ("lim", "d>=0.7 lambda<=1.4, extinction")):
    n, rw, rmed, rls, corr, ks = res[key]
    print("%-40s n %d  R_med %.3f  R_ls %.3f  corr %.3f  k max/min %.2f"
          % (label, n, rmed, rls, corr, ks))
for lo_, hi_ in ((0, 1), (1, 10), (10, 1e9)):
    sel = (F >= lo_) & (F < hi_)
    print("F2 %g-%g: median I/(k y F2) %.2f (n %d)" % (lo_, hi_, np.median(q[sel]), sel.sum()))
for rn in runs:
    for tag, msk in (("all", run == rn), ("lim", (run == rn) & lim)):
        v = r_values(I[msk] / y[msk], F[msk], s[msk] / y[msk], run[msk], [rn],
                     np.ones(msk.sum(), bool))
        print("%-45s %s n %d R_med %.3f R_ls %.3f corr %.3f" % (rn, tag, v[0], v[2], v[3], v[4]))
print("written: %s/a_diamond_emission_time.png, b_intensities_vs_F2.png" % OUT)
