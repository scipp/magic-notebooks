#!/usr/bin/env python3
"""diagnose_intensities.py - what drives R(F^2): integrated intensities against
the F^2 of the simulation, broken down by reflection properties.

    python3 diagnose_intensities.py STEM_all.csv reference.hkl [--lambda-min-spectrum=0.55]

Uses the same definitions as check_intensities.py (kept reflections with
I/sigma > 3; per run k weighted, k_med = median I/F^2 of the stronger half,
k_ls unweighted; R = sum|I/k - F^2| / sum F^2).  Prints:
  1. R per run with the three scales;
  2. q = I/(k_med F^2) and the share of sum|I/k_med - F^2| per bin of F^2,
     lambda, 2theta, d, depth n_c, coverage, I/sigma;
  3. harmonics: in time of flight, (n h, n k, n l) at lambda/n lands on the
     same voxel at the same time as (h k l) at lambda, so the measured
     intensity is I(hkl) + sum_n I(nh nk nl, lambda/n).  For each reflection
     the expected harmonic fraction  sum_n F^2(n hkl) / F^2(hkl)  (n = 2, 3,
     lambda/n inside the spectrum) is compared with q - 1;
  4. R for selection rules, each with a physical reason.
"""
import csv
import sys

import numpy as np

args = [a for a in sys.argv[1:] if not a.startswith("--")]
opts = dict(a[2:].split("=", 1) for a in sys.argv[1:] if a.startswith("--") and "=" in a)
LAM_MIN_SPECTRUM = float(opts.get("lambda-min-spectrum", 0.55))
LEVELS = 120 * 128

ref = {}
for line in open(args[1]):
    if line.lstrip().startswith("#") or len(line.split()) < 6:
        continue
    p = line.split()
    ref[tuple(abs(int(v)) for v in p[:3])] = float(p[5])


def f2(h, k, l):
    return ref.get((abs(h), abs(k), abs(l)), 0.0)


rows = []
for r in csv.DictReader(open(args[0])):
    if r["kept"] != "1":
        continue
    h, k, l = int(r["h"]), int(r["k"]), int(r["l"])
    F = f2(h, k, l)
    if F <= 0:
        continue
    I, s = float(r["intensity"]), float(r["sigma"])
    if I / max(s, 1e-12) <= 3:
        continue
    lam = float(r["lambda"])
    harm = 0.0
    for n in (2, 3):
        if lam / n >= LAM_MIN_SPECTRUM:
            harm += f2(n * h, n * k, n * l)
    rows.append(dict(run=r["run"], h=h, k=k, l=l, I=I, s=s, F=F, lam=lam,
                     d=float(r["d"]), tth=float(r["two_theta"]),
                     cov=float(r["coverage"]), det=int(r["detector"]),
                     nc=(int(r["detector"]) - 1) // LEVELS, harm=harm / F))
runs = sorted({r["run"] for r in rows})


def scales(sel):
    I = np.array([r["I"] for r in sel])
    s = np.array([r["s"] for r in sel])
    F = np.array([r["F"] for r in sel])
    w = 1 / s ** 2
    kw = np.sum(w * I * F) / np.sum(w * F * F)
    up = F >= np.median(F)
    kmed = np.median(I[up] / F[up])
    kls = np.sum(I * F) / np.sum(F * F)
    return kw, kmed, kls


def rvals(sel):
    """R with each run's own scales (as check_intensities 'all runs' per run k)."""
    if len(sel) < 3:
        return None
    num = {"w": 0.0, "med": 0.0, "ls": 0.0}
    den = 0.0
    corr_i, corr_f = [], []
    for run in runs:
        part = [r for r in sel if r["run"] == run]
        if len(part) < 3:
            continue
        kw, kmed, kls = scales(part)
        I = np.array([r["I"] for r in part])
        F = np.array([r["F"] for r in part])
        num["w"] += np.abs(I / kw - F).sum()
        num["med"] += np.abs(I / kmed - F).sum()
        num["ls"] += np.abs(I / kls - F).sum()
        den += F.sum()
        corr_i += list(I / kmed)
        corr_f += list(F)
    if den == 0:
        return None
    n = sum(1 for r in sel if sum(x["run"] == r["run"] for x in sel) >= 3)
    return (n, num["w"] / den, num["med"] / den, num["ls"] / den,
            float(np.corrcoef(corr_i, corr_f)[0, 1]))


# 1. per run
print("1. per run (kept, I/sigma > 3)")
print("  run                            n    k_w      k_med    k_ls     R_w    R_med  R_ls   corr")
kmed_run = {}
for run in runs:
    part = [r for r in rows if r["run"] == run]
    kw, kmed, kls = scales(part)
    kmed_run[run] = kmed
    I = np.array([r["I"] for r in part])
    F = np.array([r["F"] for r in part])
    print("  %-30s %3d  %7.1f  %7.1f  %7.1f   %.3f  %.3f  %.3f  %.3f"
          % (run, len(part), kw, kmed, kls, np.abs(I / kw - F).sum() / F.sum(),
             np.abs(I / kmed - F).sum() / F.sum(), np.abs(I / kls - F).sum() / F.sum(),
             np.corrcoef(I, F)[0, 1]))
k = np.array(list(kmed_run.values()))
print("  k_med spread max/min %.2f" % (k.max() / k.min()))
for r in rows:
    r["q"] = r["I"] / (kmed_run[r["run"]] * r["F"])
    r["dev"] = abs(r["I"] / kmed_run[r["run"]] - r["F"])
total_dev = sum(r["dev"] for r in rows)
total_F = sum(r["F"] for r in rows)
print("  all runs: n %d, R_med (per-run k_med) %.3f" % (len(rows), total_dev / total_F))


def breakdown(name, key, edges, fmt="%.3g"):
    v = np.array([r[key] for r in rows])
    print("\n  by %s" % name)
    print("    bin                 n   median q   q 16-84 %%       share of sum|I/k-F2|   share of sum F2")
    for lo, hi in zip(edges[:-1], edges[1:]):
        sel = [r for r, x in zip(rows, v) if lo <= x < hi]
        if not sel:
            continue
        q = np.array([r["q"] for r in sel])
        print("    %-18s %4d   %6.2f    %5.2f .. %5.2f      %5.1f %%               %5.1f %%"
              % ((fmt + " .. " + fmt) % (lo, hi), len(sel), np.median(q),
                 np.percentile(q, 16), np.percentile(q, 84),
                 100 * sum(r["dev"] for r in sel) / total_dev,
                 100 * sum(r["F"] for r in sel) / total_F))


print("\n2. q = I / (k_med F^2) per bin")
Fs = np.array([r["F"] for r in rows])
breakdown("F^2 (quartiles)", "F", np.quantile(Fs, [0, 0.25, 0.5, 0.75, 1.0]) * [1, 1, 1, 1, 1.0001])
breakdown("lambda (A)", "lam", [0.6, 0.9, 1.2, 1.5, 1.8, 2.3])
breakdown("2theta (deg)", "tth", [0, 40, 60, 80, 100, 180])
breakdown("d (A)", "d", [0, 0.6, 0.8, 1.0, 1.5, 10])
breakdown("depth n_c", "nc", [0, 8, 20, 32])
breakdown("coverage", "cov", [0.6, 0.9, 0.99, 1.01])
for r in rows:
    r["isig"] = r["I"] / r["s"]
breakdown("I/sigma", "isig", [3, 10, 30, 100, 1e9])
breakdown("harmonic fraction sum F2(n hkl)/F2(hkl)", "harm", [0, 1e-9, 0.1, 1, 10, 1e9])

print("\n3. harmonics: reflections with q > 3")
bad = sorted([r for r in rows if r["q"] > 3], key=lambda r: -r["q"])
print("  %d reflections with q > 3; %d of them have a harmonic (2h2k2l or 3h3k3l "
      "inside the spectrum) with F2 >= F2(hkl)"
      % (len(bad), sum(1 for r in bad if r["harm"] >= 1)))
print("  run                            h   k   l   lambda  d      F2       q      harm F2 ratio")
for r in bad[:25]:
    print("  %-30s %3d %3d %3d   %.3f  %.3f  %7.3f  %6.2f   %8.2f"
          % (r["run"], r["h"], r["k"], r["l"], r["lam"], r["d"], r["F"], r["q"], r["harm"]))

print("\n4. selection rules (R with per-run scales: weighted / median / least squares, corr)")
rules = [
    ("all kept, I/sigma > 3", lambda r: True),
    ("I/sigma > 10 (counting statistics)", lambda r: r["isig"] > 10),
    ("coverage >= 0.9 (ellipsoid inside the bank)", lambda r: r["cov"] >= 0.9),
    ("no harmonic overlap: sum F2(n hkl) < 0.1 F2(hkl)", lambda r: r["harm"] < 0.1),
    ("lambda >= 1.1 (2h2k2l at lambda/2 below the spectrum)", lambda r: r["lam"] < 2 * LAM_MIN_SPECTRUM or True),
    ("d >= 0.7, lambda <= 1.4 (as before)", lambda r: r["d"] >= 0.7 and r["lam"] <= 1.4),
    ("lambda < 2 x %.2f A (no 2nd harmonic in the spectrum)" % LAM_MIN_SPECTRUM,
     lambda r: r["lam"] < 2 * LAM_MIN_SPECTRUM),
    ("no harmonic overlap and coverage >= 0.9", lambda r: r["harm"] < 0.1 and r["cov"] >= 0.9),
    ("no harmonic overlap, coverage >= 0.9, I/sigma > 10",
     lambda r: r["harm"] < 0.1 and r["cov"] >= 0.9 and r["isig"] > 10),
]
print("  rule                                                       n     R_w    R_med  R_ls   corr")
for name, rule in rules:
    if name.startswith("lambda >= 1.1"):
        continue
    sel = [r for r in rows if rule(r)]
    v = rvals(sel)
    if v:
        print("  %-56s %4d   %.3f  %.3f  %.3f  %.3f" % (name, *v))
