#!/usr/bin/env python3
"""compare_detector_models.py - analytical against Union (abslogger) detector,
from two vanadium simulations of the same instrument (no Mantid).

    python3 compare_detector_models.py raw_data/mcstas/sim_vanadium.h5 \
        raw_data/mcstas/sim_vanadium_union.h5 \
        --out processed/diagnostics/vanadium_analytic_vs_abslogger

Each file is normalised to its own incident flux (the lambda_at_sample monitor),
so the absolute efficiency is compared.  Bank A, voxelization.py (CODA map).
Printed with statistical errors (sqrt(sum p^2) per bin):
  (1) events / weight inside the voxel model;
  (2) detected weight per incident weight vs lambda (efficiency curve);
  (3) depth profile n_c per lambda band;
  (4) the two sides of a blade (n_vs even / odd);
  (5) vertical profile n_a;
  (6) distance of the event from the blade plane.
Ratios are analytical / abslogger.
"""
import argparse
import os
import sys

import h5py
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "dependencies"))
import read_h5                                                 # noqa: E402
import voxelization                                            # noqa: E402

H_OVER_M = 3956.034
EVENTS = "entry1/data/A_abs_logger_dat_list_p_x_y_z_vx_vy_vz_t_U0/events"
LAM_EDGES = np.arange(0.5, 2.45, 0.1)
BANDS = ((0.6, 1.0), (1.0, 1.5), (1.5, 2.2))
LAMBDA_FROM = "tof"          # --lambda-from tof|velocity
L1, T0_US, T0_SLOPE = 159.397, 2095.8, -260.9   # diamond calibration, 12 Nov 2026


def load(path):
    par = read_h5.simulation_params_to_dict(path)
    with h5py.File(path, "r") as f:
        ev = f[EVENTS][()]
        data = f["entry1/data"]
        key = [k for k in data if k.startswith("lambda_at_sample")][0]
        mon_l = data[key]["Wavelength__Angs_"][()]
        mon_w = data[key]["data"][()]
        mon_e = data[key]["errors"][()]
    omega = np.radians(float(par.get("A_casette_omega", -9.101)))
    det = voxelization.bank_a(omega)
    nv, na, nc = det._calc_n_vsac_by_xyz(ev[:, 1:4].T)
    ok = ((nv >= 0) & (nv < 2 * det.N_vs) & (na >= 0) & (na < det.N_a)
          & (nc >= 0) & (nc < det.N_c))
    if LAMBDA_FROM == "velocity":
        lam = H_OVER_M / np.linalg.norm(ev[:, 4:7], axis=1)
    else:
        # lambda from the time of flight, as the instrument measures it: the
        # Union abs_logger does not log the flight velocity of the absorbed
        # neutron (12 Nov 2026: vy of the wrong sign, several rows with p = 0
        # at one position), so its velocity cannot be used
        l2 = np.linalg.norm(ev[:, 1:4], axis=1)
        lam = H_OVER_M * (ev[:, 7] - T0_US * 1e-6) / (
            L1 + l2 + T0_SLOPE * 1e-6 * H_OVER_M)
    # distance from the blade plane (+ towards larger gamma)
    k = nv // 2
    g = det.gamma_d + k * det.delta_gamma_vs
    al = g + det.omega_vs
    dist = ((ev[:, 1] - det.r_d * np.sin(g)) * np.cos(al)
            - (ev[:, 3] - det.r_d * np.cos(g)) * np.sin(al))
    # incident weight per LAM_EDGES bin from the monitor
    width = np.median(np.diff(mon_l))
    inc = np.zeros(len(LAM_EDGES) - 1)
    inc_e = np.zeros(len(LAM_EDGES) - 1)
    for i in range(len(inc)):
        s = (mon_l >= LAM_EDGES[i]) & (mon_l < LAM_EDGES[i + 1])
        inc[i] = mon_w[s].sum()
        inc_e[i] = np.sqrt((mon_e[s] ** 2).sum())
    return dict(p=ev[:, 0], ok=ok, nv=nv, na=na, nc=nc, lam=lam, dist=dist,
                inc=inc, inc_e=inc_e, inc_total=mon_w.sum(), n=len(ev),
                gamma=par.get("da_gamma"), mon_width=width)


def hist(d, sel, key, bins, norm):
    w = d["p"][sel]
    h = np.histogram(d[key][sel], bins=bins, weights=w)[0]
    e = np.sqrt(np.histogram(d[key][sel], bins=bins, weights=w * w)[0])
    return h / norm, e / norm


def ratio(a, ea, b, eb):
    r = a / np.where(b > 0, b, np.nan)
    er = np.abs(r) * np.sqrt((ea / np.where(a > 0, a, np.nan)) ** 2
                             + (eb / np.where(b > 0, b, np.nan)) ** 2)
    return r, er


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("analytical")
    ap.add_argument("abslogger")
    ap.add_argument("--out", default=None)
    ap.add_argument("--lambda-from", choices=("tof", "velocity"), default="tof",
                    help="tof (default): lambda from t, L1 + L2 and the diamond "
                         "t_emit(lambda); velocity: from the logged velocity "
                         "(not valid for Union abs_logger)")
    a = ap.parse_args(argv)
    global LAMBDA_FROM
    LAMBDA_FROM = a.lambda_from
    A, U = load(a.analytical), load(a.abslogger)
    lines = []

    def out(text=""):
        print(text)
        lines.append(text)
    out("analytical: %s (da_gamma %s), abslogger: %s (da_gamma %s)"
        % (os.path.basename(a.analytical), A["gamma"], os.path.basename(a.abslogger),
           U["gamma"]))
    out("\n(1) inside the voxel model")
    for tag, d in (("analytical", A), ("abslogger", U)):
        out("  %-10s %8d events, inside %.3f %% of the events, %.3f %% of the weight; "
            "incident weight (lambda_at_sample) %.4e"
            % (tag, d["n"], 100 * d["ok"].mean(),
               100 * d["p"][d["ok"]].sum() / d["p"].sum(), d["inc_total"]))
    tot_a = A["p"][A["ok"]].sum() / A["inc_total"]
    tot_u = U["p"][U["ok"]].sum() / U["inc_total"]
    ea = np.sqrt((A["p"][A["ok"]] ** 2).sum()) / A["inc_total"]
    eu = np.sqrt((U["p"][U["ok"]] ** 2).sum()) / U["inc_total"]
    r, er = ratio(np.array([tot_a]), np.array([ea]), np.array([tot_u]), np.array([eu]))
    out("  detected / incident: analytical %.5e, abslogger %.5e, ratio %.4f +- %.4f"
        % (tot_a, tot_u, r[0], er[0]))

    out("\n(2) efficiency vs lambda (detected / incident weight), ratio analytical/abslogger")
    eff = {}
    for tag, d in (("A", A), ("U", U)):
        h, e = hist(d, d["ok"], "lam", LAM_EDGES, 1.0)
        inc = np.where(d["inc"] > 0, d["inc"], np.nan)
        eff[tag] = (h / inc, np.abs(h / inc) * np.sqrt((e / np.where(h > 0, h, np.nan)) ** 2
                                                      + (d["inc_e"] / inc) ** 2))
    r_l, er_l = ratio(eff["A"][0], eff["A"][1], eff["U"][0], eff["U"][1])
    out("  lambda (A)   incident A / U          eff analytical    eff abslogger     ratio")
    for i in range(len(LAM_EDGES) - 1):
        out("  %.2f-%.2f   %.3e / %.3e   %.3e        %.3e         %.3f +- %.3f"
            % (LAM_EDGES[i], LAM_EDGES[i + 1], A["inc"][i], U["inc"][i],
               eff["A"][0][i], eff["U"][0][i], r_l[i], er_l[i]))

    out("\n(3) depth profile n_c, per lambda band: share of the band's detected weight, "
        "ratio analytical/abslogger of the efficiency")
    depth = {}
    for lo, hi in BANDS:
        rows = []
        for tag, d in (("A", A), ("U", U)):
            band = d["ok"] & (d["lam"] >= lo) & (d["lam"] < hi)
            inc = d["inc"][(LAM_EDGES[:-1] >= lo - 1e-9) & (LAM_EDGES[1:] <= hi + 1e-9)].sum()
            rows.append(hist(d, band, "nc", np.arange(33), inc))
        r, er = ratio(rows[0][0], rows[0][1], rows[1][0], rows[1][1])
        depth[(lo, hi)] = (rows, r, er)
        out("  lambda %.1f-%.1f A:" % (lo, hi))
        for c0 in range(0, 32, 4):
            sa = rows[0][0][c0:c0 + 4].sum()
            su = rows[1][0][c0:c0 + 4].sum()
            esa = np.sqrt((rows[0][1][c0:c0 + 4] ** 2).sum())
            esu = np.sqrt((rows[1][1][c0:c0 + 4] ** 2).sum())
            rr, err = ratio(np.array([sa]), np.array([esa]), np.array([su]), np.array([esu]))
            out("    n_c %2d-%2d  share A %5.1f %%  U %5.1f %%   ratio %.3f +- %.3f"
                % (c0, c0 + 3, 100 * sa / rows[0][0].sum(), 100 * su / rows[1][0].sum(),
                   rr[0], err[0]))

    out("\n(4) blade sides: weight share of n_vs odd (larger-gamma side)")
    for tag, d in (("analytical", A), ("abslogger", U)):
        s = d["ok"]
        w = d["p"][s]
        odd = (d["nv"][s] % 2 == 1)
        f = w[odd].sum() / w.sum()
        ef = np.sqrt((w[odd] ** 2).sum() * (1 - f) ** 2 + (w[~odd] ** 2).sum() * f ** 2) / w.sum()
        out("  %-10s odd side %.4f +- %.4f" % (tag, f, ef))

    out("\n(5) vertical profile n_a (8 groups of 16 rows, top -> bottom): "
        "ratio analytical/abslogger of the efficiency")
    va = hist(A, A["ok"], "na", np.arange(0, 129, 16), A["inc_total"])
    vu = hist(U, U["ok"], "na", np.arange(0, 129, 16), U["inc_total"])
    r, er = ratio(va[0], va[1], vu[0], vu[1])
    out("  " + "  ".join("%.3f+-%.3f" % (x, y) for x, y in zip(r, er)))

    out("\n(6) distance from the blade plane (mm), |d| quantiles and histogram")
    bins = np.linspace(-6, 6, 49)
    dist_h = {}
    for tag, d in (("analytical", A), ("abslogger", U)):
        s = d["ok"]
        x = 1e3 * d["dist"][s]
        w = d["p"][s]
        o = np.argsort(np.abs(x))
        c = np.cumsum(w[o]) / w.sum()
        q = [np.abs(x[o])[np.searchsorted(c, f)] for f in (0.5, 0.9, 0.99)]
        dist_h[tag] = np.histogram(x, bins=bins, weights=w)[0] / w.sum()
        out("  %-10s |d| median %.3f mm, 90 %% %.3f mm, 99 %% %.3f mm"
            % (tag, *q))

    if a.out:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(2, 2, figsize=(12, 8))
        c = 0.5 * (LAM_EDGES[1:] + LAM_EDGES[:-1])
        ax[0, 0].errorbar(c, eff["A"][0], eff["A"][1], fmt="o-", label="analytical")
        ax[0, 0].errorbar(c, eff["U"][0], eff["U"][1], fmt="s-", label="Union abslogger")
        ax[0, 0].set_xlabel("lambda (A)")
        ax[0, 0].set_ylabel("detected / incident weight")
        ax[0, 0].legend()
        ax[0, 1].errorbar(c, r_l, er_l, fmt="o")
        ax[0, 1].axhline(1, c="k", lw=0.5)
        ax[0, 1].set_xlabel("lambda (A)")
        ax[0, 1].set_ylabel("efficiency analytical / abslogger")
        for (lo, hi), (rows, r, er) in depth.items():
            ax[1, 0].errorbar(np.arange(32), r, er, fmt="o-", ms=3,
                              label="%.1f-%.1f A" % (lo, hi))
        ax[1, 0].axhline(1, c="k", lw=0.5)
        ax[1, 0].set_xlabel("depth n_c")
        ax[1, 0].set_ylabel("efficiency analytical / abslogger")
        ax[1, 0].set_ylim(0, 3)
        ax[1, 0].legend(fontsize=8)
        cb = 0.5 * (bins[1:] + bins[:-1])
        for tag in dist_h:
            ax[1, 1].step(cb, dist_h[tag], where="mid", label=tag)
        ax[1, 1].set_yscale("log")
        ax[1, 1].set_xlabel("distance from the blade plane (mm)")
        ax[1, 1].set_ylabel("weight share")
        ax[1, 1].legend()
        fig.tight_layout()
        fig.savefig(a.out + ".png", dpi=120)
        with open(a.out + ".txt", "w") as handle:
            handle.write("\n".join(lines) + "\n")
        print("written: %s.png, %s.txt" % (a.out, a.out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
