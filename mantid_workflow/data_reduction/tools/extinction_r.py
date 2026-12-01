#!/usr/bin/env python3
"""extinction_r.py - R(F^2) after a one-parameter extinction correction.

    python3 extinction_r.py STEM_all.csv reference.hkl

One eps for the crystal, one k per run (the SHELXL EXTI step of a refinement):
    I = k_run F^2 y(x),  x = eps F^2 lambda^3 / sin(2 theta)
with
    Zachariasen (SHELXL):        y = (1 + x)^(-1/2)       (as check_intensities.py)
    Becker-Coppens type I, Gaussian / Lorentzian mosaic:
        y = (1 + 2x + A x^2 / (1 + B x))^(-1/2)
        Gaussian:   A = 0.58 + 0.48 c + 0.24 c^2,  B = 0.02 - 0.025 c
        Lorentzian: A = 0.025 + 0.285 c,  B = 0.15 - 0.2 (0.75 - c)^2 (c > 0), -0.45 c (c <= 0)
        c = cos 2 theta
eps is scanned on a log grid, k per run fitted on log I (weights (I/sigma)^2 capped
at 100^2, as check_intensities.py), I/sigma > 3, kept.  Printed for "all kept" and
"no harmonic overlap + coverage >= 0.9", and for reflections with y > 0.5:
R_w, R_med, R_ls, corr of I/(k y) against F^2, and whether eps is determined
(minimum inside the grid, chi^2 curvature).
"""
import csv
import sys

import numpy as np

LAM_MIN_SPECTRUM = 0.55

ref = {}
for line in open(sys.argv[2]):
    if line.lstrip().startswith("#") or len(line.split()) < 6:
        continue
    p = line.split()
    ref[tuple(abs(int(v)) for v in p[:3])] = float(p[5])


def f2(h, k, l):
    return ref.get((abs(h), abs(k), abs(l)), 0.0)


rows = []
for r in csv.DictReader(open(sys.argv[1])):
    if r["kept"] != "1":
        continue
    h, k, l = int(r["h"]), int(r["k"]), int(r["l"])
    F = f2(h, k, l)
    I, s = float(r["intensity"]), float(r["sigma"])
    if F <= 0 or I / max(s, 1e-12) <= 3:
        continue
    lam = float(r["lambda"])
    harm = sum(f2(n * h, n * k, n * l) for n in (2, 3) if lam / n >= LAM_MIN_SPECTRUM)
    rows.append(dict(run=r["run"], I=I, s=s, F=F, lam=lam,
                     tth=np.radians(float(r["two_theta"])),
                     cov=float(r["coverage"]), harm=harm / F))


def y_of(model, x, tth):
    c = np.cos(tth)
    if model == "none":
        return np.ones_like(x)
    if model == "Zachariasen":
        return (1 + x) ** -0.5
    if model == "BC Gaussian":
        A = 0.58 + 0.48 * c + 0.24 * c * c
        B = 0.02 - 0.025 * c
    else:
        A = 0.025 + 0.285 * c
        B = np.where(c > 0, 0.15 - 0.2 * (0.75 - c) ** 2, -0.45 * c)
    return (1 + 2 * x + A * x * x / (1 + B * x)) ** -0.5


def fit(sel, model):
    I = np.array([r["I"] for r in sel])
    s = np.array([r["s"] for r in sel])
    F = np.array([r["F"] for r in sel])
    lam = np.array([r["lam"] for r in sel])
    tth = np.array([r["tth"] for r in sel])
    run = np.array([r["run"] for r in sel])
    runs = sorted(set(run))
    w = np.minimum((I / s) ** 2, 1e4)
    base = F * lam ** 3 / np.sin(tth)
    grid = [0.0] if model == "none" else 10 ** np.linspace(-6, 6, 241) / np.median(base)
    best = None
    curve = []
    for eps in grid:
        y = y_of(model, eps * base, tth)
        resid = np.log(I) - np.log(F * y)
        chi = 0.0
        logk = {}
        for rn in runs:
            m = run == rn
            logk[rn] = np.sum(w[m] * resid[m]) / np.sum(w[m])
            chi += np.sum(w[m] * (resid[m] - logk[rn]) ** 2)
        curve.append(chi)
        if best is None or chi < best[0]:
            best = (chi, eps, logk, y)
    chi, eps, logk, y = best
    curve = np.array(curve)
    i = int(np.argmin(curve))
    edge = i in (0, len(curve) - 1) and model != "none"
    # "determined": chi^2 rises by > 1 % within a factor 10 of eps on both sides
    det = None
    if model != "none":
        lo = curve[max(i - 20, 0)]
        hi = curve[min(i + 20, len(curve) - 1)]
        det = (not edge) and lo > 1.01 * chi and hi > 1.01 * chi
    corrected = I / y
    return dict(chi=chi, eps=eps, x_med=float(np.median(eps * base)), edge=edge,
                det=det, y=y, Ic=corrected, F=F, run=run, runs=runs, s=s / y,
                k={rn: np.exp(v) for rn, v in logk.items()})


def r_values(Ic, F, s, run, runs, mask):
    num = {"w": 0.0, "med": 0.0, "ls": 0.0}
    den = 0.0
    xi, xf = [], []
    ks = []
    for rn in runs:
        m = mask & (run == rn)
        if m.sum() < 3:
            continue
        I, f, sg = Ic[m], F[m], s[m]
        wt = 1 / sg ** 2
        kw = np.sum(wt * I * f) / np.sum(wt * f * f)
        up = f >= np.median(f)
        kmed = np.median(I[up] / f[up])
        kls = np.sum(I * f) / np.sum(f * f)
        ks.append(kmed)
        num["w"] += np.abs(I / kw - f).sum()
        num["med"] += np.abs(I / kmed - f).sum()
        num["ls"] += np.abs(I / kls - f).sum()
        den += f.sum()
        xi += list(I / kmed)
        xf += list(f)
    return (int(mask.sum()), num["w"] / den, num["med"] / den, num["ls"] / den,
            float(np.corrcoef(xi, xf)[0, 1]), max(ks) / min(ks))


selections = (("all kept", lambda r: True),
              ("no harmonic overlap + coverage >= 0.9",
               lambda r: r["harm"] < 0.1 and r["cov"] >= 0.9))
print("selection / model                               eps        median x  eps determined   "
      "n    R_w    R_med  R_ls   corr   k max/min")
for sname, rule in selections:
    sel = [r for r in rows if rule(r)]
    for model in ("none", "Zachariasen", "BC Gaussian", "BC Lorentzian"):
        f = fit(sel, model)
        allm = np.ones(len(sel), bool)
        v = r_values(f["Ic"], f["F"], f["s"], f["run"], f["runs"], allm)
        det = "-" if f["det"] is None else ("yes" if f["det"] else
                                           ("NO (at grid edge)" if f["edge"] else "NO (flat)"))
        print("%-46s  %9.3g  %8.3g  %-16s %4d   %.3f  %.3f  %.3f  %.3f  %.2f"
              % (sname + " / " + model, f["eps"], f["x_med"], det, *v))
        if model != "none":
            m = f["y"] > 0.5
            if m.sum() >= 12:
                v = r_values(f["Ic"], f["F"], f["s"], f["run"], f["runs"], m)
                print("%-46s  %9s  %8s  %-16s %4d   %.3f  %.3f  %.3f  %.3f  %.2f"
                      % ("    ... only y > 0.5", "", "", "", *v))
            else:
                print("    ... only y > 0.5: %d reflections, too few" % m.sum())
