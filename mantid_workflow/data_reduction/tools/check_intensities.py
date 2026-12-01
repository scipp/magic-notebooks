"""Integrated intensities against the F^2 the simulation was made from.

    python3 check_intensities.py fe4o5_om_all.csv [fe4o5.hkl] [--no-plot]
                                 [--no-extinction] [--d-min=0.7]
                                 [--lambda-max=1.4] [--two-theta-max=DEG]

--d-min / --lambda-max / --two-theta-max (12 Nov 2026) keep only the
reflections inside these limits, for every table below; the limits are printed
in the header.  R_ls is R(F^2) with the unweighted least-squares scale
k = sum(I F^2)/sum(F^4) (every reflection counts by its F^2, not by its sigma).

Per run: one scale k from a weighted fit I = k F^2, then the correlation of I
with F^2 and R(F^2) = sum|I/k - F^2| / sum F^2 - the two numbers section 57 of
the plan used, so the result can be read against sx_magic's 0.93-0.97 / 0.31-0.37.
Reflections with I/sigma > 3 and coverage >= 0.6, and all kept ones.

The reference is looked up as the file's (h, k, l).  (The old (k, h, l)
lookup for the McStas a/b swap, plan sections 55 and 109, is gone: the
simulations now give the lattice as vectors, and the swap is fixed.)

Extinction (plan section 126).  McStas Single_crystal takes secondary
extinction into account: the scattering point is drawn with the beam
attenuated by the Bragg cross-section of the mosaic crystal (Single_crystal.comp,
"taking secondary extinction into account"), so strong reflections come out
weaker than k F^2.  The second table fits one isotropic extinction parameter
for the crystal, the Zachariasen form SHELXL uses (EXTI), with the wavelength
of each reflection:

    I = k_run F^2 y,   y = (1 + eps F^2 lambda^3 / sin 2theta)^(-1/2)

eps is one number for all runs (a property of the crystal), k one per run.
Fitted on log I of the I/sigma > 3 reflections, weights (I/sigma)^2 capped at
100^2 so a few very strong reflections do not decide alone.  The slope of
log I against log F^2 is printed before and after: 1 means no extinction
left; this model cannot go below 0.5.  Extinction is a property of the crystal,
not of the instrument, so it is fitted here, where F^2 is known, and in a
real experiment in the structure refinement; the reduction does not apply it.

Two numbers that do not need the reference at all (plan section 94):
R_int over mmm equivalents, and how many reflections come out below -3 sigma.

Figures, <table>_check.png (unless --no-plot):
  row 1  I/k against F^2, one panel per run and one for all, k from the
         I/sigma > 3 fit of that run; coloured = I/sigma > 3, grey = the rest
  row 2  I/(k F^2) against d, lambda and 2theta (all runs; a trend here is a
         correction that is missing or wrong), and mmm equivalents measured in
         the same run plotted against each other (no reference needed)
"""
import csv
import sys

import numpy as np

args = [a for a in sys.argv[1:] if not a.startswith("--")]


def option(name):
    for a in sys.argv[1:]:
        if a.startswith(name + "="):
            return float(a.split("=", 1)[1])
    return None


D_MIN = option("--d-min")
LAMBDA_MAX = option("--lambda-max")
TWO_THETA_MAX = option("--two-theta-max")
plot = "--no-plot" not in sys.argv
table = args[0] if len(args) > 0 else "fe4o5_om_all.csv"
source = args[1] if len(args) > 1 else "fe4o5.hkl"

reference = {}
for line in open(source):
    if line.lstrip().startswith("#") or len(line.split()) < 6:
        continue
    parts = line.split()
    h, k, l = (abs(int(v)) for v in parts[:3])
    reference[(h, k, l)] = float(parts[5])


def key(r):
    return tuple(abs(int(r[c])) for c in ("h", "k", "l"))


rows = list(csv.DictReader(open(table)))
limits = []
if D_MIN is not None:
    rows = [r for r in rows if float(r["d"]) >= D_MIN]
    limits.append("d >= %g A" % D_MIN)
if LAMBDA_MAX is not None:
    rows = [r for r in rows if float(r["lambda"]) <= LAMBDA_MAX]
    limits.append("lambda <= %g A" % LAMBDA_MAX)
if TWO_THETA_MAX is not None:
    rows = [r for r in rows if float(r["two_theta"]) <= TWO_THETA_MAX]
    limits.append("2theta <= %g deg" % TWO_THETA_MAX)
print("limits: %s" % (", ".join(limits) if limits else "none"))
runs = sorted({r["run"] for r in rows})


def stats(sel):
    if len(sel) < 3:
        return None
    i = np.array([float(r["intensity"]) for r in sel])
    s = np.array([float(r["sigma"]) for r in sel])
    f = np.array([reference[key(r)] for r in sel])
    w = 1.0/np.maximum(s, 1e-12)**2
    k = float(np.sum(w*i*f)/np.sum(w*f*f))
    corr = float(np.corrcoef(i, f)[0, 1])
    r = float(np.sum(np.abs(i/k - f))/np.sum(f))
    # section 127: the weighted k is set by the few strongest reflections, and
    # those are the ones extinction lowers - so R is also given with a robust
    # k, the median of I/F^2 over the stronger half of the reflections
    upper = f >= np.median(f)
    k_med = float(np.median(i[upper]/f[upper]))
    r_med = float(np.sum(np.abs(i/k_med - f))/np.sum(f))
    k_ls = float(np.sum(i*f)/np.sum(f*f))
    r_ls = float(np.sum(np.abs(i/k_ls - f))/np.sum(f))
    return len(sel), k, corr, r, r_med, r_ls


def r_int(sel):
    groups = {}
    for r in sel:
        groups.setdefault(key(r), []).append(float(r["intensity"]))
    num = den = 0.0
    pairs = 0
    for values in groups.values():
        if len(values) > 1:
            v = np.array(values)
            num += np.abs(v - v.mean()).sum()
            den += np.abs(v).sum()
            pairs += 1
    return (num/den if den > 0 else np.nan), pairs


print("%-12s %-14s %5s %10s %7s %7s %7s %7s %7s %6s %6s" % (
    "run", "selection", "n", "scale k", "corr", "R(F2)", "R_med", "R_ls",
    "R_int", "groups", "<-3s"))
for run in runs + ["all runs"]:
    mine = [r for r in rows if (run == "all runs" or r["run"] == run)
            and r["kept"] == "1" and key(r) in reference]
    strong = [r for r in mine if float(r["sigma"]) > 0
              and float(r["intensity"])/float(r["sigma"]) > 3
              and float(r["coverage"]) >= 0.6]
    negative = sum(1 for r in mine if float(r["sigma"]) > 0
                   and float(r["intensity"])/float(r["sigma"]) < -3)
    for label, sel in (("I/sigma > 3", strong), ("all kept", mine)):
        out = stats(sel)
        if out:
            ri, groups = r_int(sel)
            print("%-12s %-14s %5d %10.4g %7.3f %7.3f %7.3f %7.3f %7.3f %6d %6s"
                  % ((run, label) + out + (ri, groups,
                     negative if label == "all kept" else "")))
# -------------------------------------------------------------- extinction
def extinction_fit(sel_by_run):
    """One eps for the crystal, one k per run; see the docstring."""
    data = []
    for run, sel in sel_by_run.items():
        for r in sel:
            i, s = float(r["intensity"]), float(r["sigma"])
            f = reference[key(r)]
            tth = np.radians(float(r["two_theta"]))
            data.append((run, i, s, f, float(r["lambda"]), np.sin(tth)))
    if len(data) < 5:
        return None
    run_of = np.array([d[0] for d in data])
    i, s, f, lam, s2t = (np.array([d[j] for d in data]) for j in range(1, 6))
    w = np.minimum((i/s)**2, 100.0**2)
    x0 = f*lam**3/np.maximum(s2t, 1e-6)

    def solve(eps):
        logy = -0.5*np.log1p(eps*x0)
        resid = np.log(i) - np.log(f) - logy
        logk = {}
        chi = 0.0
        for run in set(run_of):
            m = run_of == run
            logk[run] = float(np.sum(w[m]*resid[m])/np.sum(w[m]))
            chi += float(np.sum(w[m]*(resid[m] - logk[run])**2))
        return chi, logk, logy

    grid = np.concatenate(([0.0], np.logspace(-8, 8, 321)))
    chis = [solve(e)[0] for e in grid]
    best = int(np.argmin(chis))
    lo, hi = grid[max(best - 1, 0)], grid[min(best + 1, grid.size - 1)]
    for _ in range(60):                     # golden refinement of the minimum
        a, b = lo + 0.382*(hi - lo), lo + 0.618*(hi - lo)
        if solve(a)[0] < solve(b)[0]:
            hi = b
        else:
            lo = a
    eps = 0.5*(lo + hi)
    chi, logk, logy = solve(eps)
    saturated = bool(np.median(eps*x0) > 100)
    return dict(eps=eps, saturated=saturated, chi=chi, chi0=chis[0], logk=logk, y=np.exp(logy),
                run=run_of, i=i, f=f, x0=x0)


def slope(i, f):
    ok = (i > 0) & (f > 0)
    return float(np.polyfit(np.log(f[ok]), np.log(i[ok]), 1)[0])


use_extinction = "--no-extinction" not in sys.argv
if use_extinction:
    strong_by_run = {}
    for r in rows:
        if r["kept"] == "1" and key(r) in reference and float(r["sigma"]) > 0 \
                and float(r["intensity"])/float(r["sigma"]) > 3 \
                and float(r["coverage"]) >= 0.6:
            strong_by_run.setdefault(r["run"], []).append(r)
    fit = extinction_fit(strong_by_run)
    if fit is None:
        print("\nextinction: too few reflections")
    else:
        y_min = float(fit["y"].min())
        print("\nextinction (Zachariasen/SHELXL form, one eps for the crystal):"
              " eps = %.4g  (eps F^2 lambda^3/sin2theta: median %.3g, max %.3g;"
              " y down to %.3f)" % (fit["eps"], np.median(fit["eps"]*fit["x0"]),
                                    (fit["eps"]*fit["x0"]).max(), y_min))
        print("  weighted chi^2 of log I: %.4g without, %.4g with extinction"
              % (fit["chi0"], fit["chi"]))
        if fit["saturated"]:
            print("  NOTE: eps F^2 lambda^3/sin2theta >> 1 for most reflections:"
                  " the crystal is in the\n  limit of full extinction, I ~ F"
                  " sqrt(sin2theta/lambda^3); eps itself is not determined"
                  " (only k/sqrt(eps)),\n  and F^2 can hardly be recovered."
                  " Simulate a smaller or more mosaic crystal.")
        print("%-12s %5s %10s %7s %7s %9s %9s" % (
            "run", "n", "k", "corr", "R(F2)", "slope 0", "slope y"))
        for run in runs + ["all runs"]:
            m = (fit["run"] == run) if run != "all runs" else \
                np.ones(fit["run"].size, bool)
            if m.sum() < 3:
                continue
            k = np.array([np.exp(fit["logk"][rr]) for rr in fit["run"][m]])
            fy = fit["f"][m]*fit["y"][m]           # what the crystal gives
            ik = fit["i"][m]/k
            corr = float(np.corrcoef(ik, fy)[0, 1])
            rr_ = float(np.sum(np.abs(ik - fy))/np.sum(fy))
            kk = float(np.exp(fit["logk"][run])) if run != "all runs" else \
                float(np.exp(np.median(list(fit["logk"].values()))))
            print("%-12s %5d %10.4g %7.3f %7.3f %9.2f %9.2f"
                  % (run, int(m.sum()), kk, corr, rr_,
                     slope(fit["i"][m]/k, fit["f"][m]),
                     slope(fit["i"][m]/k/fit["y"][m], fit["f"][m])))
        ks = np.exp(np.array(list(fit["logk"].values())))
        print("  k per run spread (max/min) %.2f with extinction" % (ks.max()/ks.min()))


missing = [r for r in rows if key(r) not in reference]
print("\n%d of %d rows have no entry in %s (F^2 = 0 or forbidden)"
      % (len(missing), len(rows), source))


# ------------------------------------------------------------------ figures
if plot:
    try:
        import matplotlib
    except ImportError:
        print("\nmatplotlib is not installed in this python: no figure"
              " (conda install matplotlib)")
        plot = False
if plot:
    import os
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    def column(sel, name):
        return np.array([float(r[name]) for r in sel])

    colours = {run: "C%d" % (i % 10) for i, run in enumerate(runs)}
    scale = {}
    for run in runs:
        sel = [r for r in rows if r["run"] == run and r["kept"] == "1"
               and key(r) in reference and float(r["sigma"]) > 0
               and float(r["intensity"])/float(r["sigma"]) > 3
               and float(r["coverage"]) >= 0.6]
        out = stats(sel)
        if out:
            scale[run] = out[1]
    ncol = max(len(runs) + 1, 4)
    fig, axes = plt.subplots(2, ncol, figsize=(4.2*ncol, 8.4))
    everything = []
    for i, run in enumerate(runs + ["all runs"]):
        ax = axes[0, i]
        for rr in (runs if run == "all runs" else [run]):
            if rr not in scale:
                continue
            sel = [r for r in rows if r["run"] == rr and r["kept"] == "1"
                   and key(r) in reference]
            if not sel:
                continue
            f = np.array([reference[key(r)] for r in sel])
            i_ = column(sel, "intensity")/scale[rr]
            s_ = column(sel, "sigma")/scale[rr]
            strong = (s_ > 0) & (i_/np.maximum(s_, 1e-30) > 3)
            ax.errorbar(f[~strong], i_[~strong], yerr=s_[~strong], fmt="o",
                        ms=3, color="0.6", alpha=0.6, lw=0.5)
            ax.errorbar(f[strong], i_[strong], yerr=s_[strong], fmt="o", ms=4,
                        color=colours[rr], lw=0.7,
                        label=rr if run == "all runs" else None)
            if run == "all runs":
                everything.extend(zip(sel, i_, s_, f))
        top = max(reference.values())
        ax.plot([0, top], [0, top], "k--", lw=0.8)
        ax.axhline(0, color="k", lw=0.5)
        ax.set_xlabel("F$^2$ (reference, h,k,l)")
        ax.set_ylabel("I / k")
        ax.set_title(run if run == "all runs" or run not in scale
                     else "%s   k = %.3g" % (run, scale[run]))
        if run == "all runs":
            ax.legend(fontsize=8)
    for j in range(len(runs) + 1, ncol):
        axes[0, j].axis("off")
    for ax, name, label in zip(axes[1, :3], ("d", "lambda", "two_theta"),
                               ("d (A)", "lambda (A)", "2theta (deg)")):
        for r, i_, s_, f in everything:
            ok = s_ > 0 and i_/s_ > 3
            ax.plot(float(r[name]), i_/f, "o", ms=4 if ok else 3,
                    color=colours[r["run"]] if ok else "0.7",
                    alpha=1.0 if ok else 0.6)
        ax.axhline(1, color="k", ls="--", lw=0.8)
        ax.axhline(0, color="k", lw=0.5)
        ax.set_ylim(-1.5, 4.0)
        ax.set_xlabel(label)
        ax.set_ylabel("I / (k F$^2$)")
    ax = axes[1, 3]
    peak = 0.0
    for run in runs:
        groups = {}
        for r in rows:
            if r["run"] == run and r["kept"] == "1":
                groups.setdefault(key(r), []).append(r)
        for members in groups.values():
            for a in range(len(members)):
                for b in range(a + 1, len(members)):
                    ia = float(members[a]["intensity"])
                    ib = float(members[b]["intensity"])
                    ax.errorbar(ia, ib, xerr=float(members[a]["sigma"]),
                                yerr=float(members[b]["sigma"]), fmt="o",
                                ms=4, color=colours[run], lw=0.6)
                    peak = max(peak, abs(ia), abs(ib))
    ax.plot([-peak, peak], [-peak, peak], "k--", lw=0.8)
    ax.axhline(0, color="k", lw=0.5)
    ax.axvline(0, color="k", lw=0.5)
    ax.set_xlabel("I (hkl)")
    ax.set_ylabel("I (mmm equivalent, same run)")
    ax.set_title("equivalents, no reference needed")
    fig.suptitle("%s against %s" % (table, source))
    fig.tight_layout()
    name = os.path.splitext(table)[0] + "_check.png"
    fig.savefig(name, dpi=110)
    print("figure: %s" % name)
