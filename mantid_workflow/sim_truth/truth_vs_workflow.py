#!/usr/bin/env python3
"""truth_vs_workflow.py - workflow reflections against the simulation truth.

    python3 truth_vs_workflow.py TRUTH_reflections.csv WORKFLOW_run.csv --epw 210

SIMULATION-ONLY DIAGNOSTICS (13 Nov 2026); the reduction never reads this.
TRUTH_reflections.csv comes from truth_diagnostics.py (signed hkl from
Q = kf - ki, summed McStas weight per reflection).  Workflow and truth hkl
may differ by sign conventions, so one global sign triple (sh, sk, sl) is
chosen that matches most reflections (lambda within 3 %).  Matching on signed
hkl keeps the mirror partners (h k l) / (h k -l), which share lambda and
2theta, apart.  Prints the integration fraction raw / (epw * true weight)
and R(F^2) (robust k = median I/F^2) for the workflow and for "perfect
integration" (I * epw * true / raw: workflow normalisation, true counts).
"""
import csv
import itertools
import sys

import numpy as np

truth_csv, wf_csv = sys.argv[1], sys.argv[2]
epw = float(sys.argv[sys.argv.index("--epw") + 1])
truth = {}
for r in csv.DictReader(open(truth_csv)):
    truth[(int(r["h"]), int(r["k"]), int(r["l"]))] = r
wf = [r for r in csv.DictReader(open(wf_csv)) if r.get("kept", "1") in ("1", "True", "true")]


def match(sg):
    out = []
    for r in wf:
        hkl = tuple(s * int(float(r[c])) for s, c in zip(sg, "hkl"))
        t = truth.get(hkl)
        if t is not None and abs(float(t["lambda_true"]) / float(r["lambda"]) - 1) < 0.03:
            out.append((r, t))
        else:
            out.append((r, None))
    return out


best = max(itertools.product((1, -1), repeat=3), key=lambda sg: sum(t is not None for _, t in match(sg)))
pairs = match(best)
ok = [(r, t) for r, t in pairs if t is not None and float(r["raw"]) > 0]
print(f"{wf_csv}\n  sign triple {best}: {len(ok)} of {len(pairs)} kept reflections matched")
fr = np.array([float(r["raw"]) / (epw * float(t["true_weight"])) for r, t in ok])
lam = np.array([float(r["lambda"]) for r, _ in ok])
tt = np.array([float(r["two_theta"]) for r, _ in ok])
print(f"  integration fraction raw/(epw*true): median {np.median(fr):.3f}  p16 {np.percentile(fr,16):.3f}  p84 {np.percentile(fr,84):.3f}  min {fr.min():.3f}  max {fr.max():.3f}")
for lo in np.arange(0.5, 2.3, 0.3):
    m = (lam >= lo) & (lam < lo + 0.3)
    if m.sum():
        print(f"     lambda {lo:.1f}-{lo+0.3:.1f}  n {m.sum():3d}  median {np.median(fr[m]):.3f}")
for lo in range(0, 80, 15):
    m = (tt >= lo) & (tt < lo + 15)
    if m.sum():
        print(f"     2theta {lo:2d}-{lo+15:2d}  n {m.sum():3d}  median {np.median(fr[m]):.3f}")
F2 = np.array([float(t["F2"]) for _, t in ok])
I = np.array([float(r["intensity"]) for r, _ in ok])
It = I / fr
g = np.isfinite(F2) & (F2 > 0)
for name, X in (("workflow", I[g]), ("perfect integration", It[g])):
    k = np.median(X / F2[g])
    R = np.sum(np.abs(X / k - F2[g])) / np.sum(F2[g])
    print(f"  R(F^2) robust k  {name:20s} n {g.sum():3d}  R_med {R:.3f}  corr(log) {np.corrcoef(np.log(np.maximum(X,1e-9)), np.log(F2[g]))[0,1]:.3f}")
print("  worst integration fractions (h k l lambda 2theta fraction):")
for i in np.argsort(fr)[:6]:
    r, t = ok[i]
    print(f"     {r['h']:>3} {r['k']:>3} {r['l']:>3}  {lam[i]:.3f}  {tt[i]:5.1f}  {fr[i]:.3f}")
