#!/usr/bin/env python3
"""diamond_t0_l1.py - t0 (and L1) calibration from simulated diamond powder runs.

    python3 diamond_t0_l1.py raw_data/mcstas/sim_diamond_da_gamma_*.h5 \
        --out processed/diagnostics/diamond_t0_L1

Bank A events inside the voxel model (voxelization.py, CODA voxel centres).
Each event is given the diamond ring (Fd-3m, a = --a) its TRUE d (from the
McStas velocity, elastic) is closest to (within --tol).  With only what the
NeXus file keeps - voxel position (L2, 2theta) and time of flight - the time
an event of ring hkl should have is
    t = t0 + (L1 + L2) lambda_hkl m/h,   lambda_hkl = 2 d_hkl sin(theta_vox).
Fits (weights = McStas p):
  * L1 fixed (--l1), t0 alone;
  * t0 and L1 free (they are correlated: t0 + c lambda with L1 fixed is
    the same model as a constant t0 with L1' = L1 + c h/m);
  * the effective emission time t_emit(lambda) = t - (L1 + L2) lambda_hkl m/h
    in lambda bins (L1 fixed), and t0 + c lambda fitted to it.
Ring residuals d_meas/d_hkl - 1 are printed for each calibration.
"""
import argparse
import glob
import os
import sys

import h5py
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "dependencies"))
import voxelization                                            # noqa: E402
from check_peak_positions import EVENTS, H_OVER_M, component, param  # noqa: E402


def rings(a, d_min):
    out = {}
    for h in range(0, 16):
        for k in range(0, h + 1):
            for l in range(0, k + 1):
                if h == k == l == 0:
                    continue
                allodd = h % 2 and k % 2 and l % 2
                alleven = not (h % 2 or k % 2 or l % 2)
                if not (allodd or (alleven and (h + k + l) % 4 == 0)):
                    continue
                n = h * h + k * k + l * l
                d = a / np.sqrt(n)
                if d >= d_min:
                    out.setdefault(n, (d, []))[1].append((h, k, l))
    keys = sorted(out, key=lambda n: -out[n][0])
    return np.array([out[n][0] for n in keys]), \
        ["/".join("%d%d%d" % hkl for hkl in out[n][1]) for n in keys]


def load(path, d_ring, tol, placement):
    with h5py.File(path, "r") as f:
        ev = f["entry1/data/" + EVENTS + "/events"][()]
        r_da = component(f, "arm_da")["Rotation"][()]
        omega_a = param(f, "A_casette_omega", -9.101)
        gamma = param(f, "da_gamma", 0.0)
    det = voxelization.bank_a(np.radians(omega_a))
    n_vs, n_a, n_c = det._calc_n_vsac_by_xyz(ev[:, 1:4].T)
    inside = ((n_vs >= 0) & (n_vs < 2 * det.N_vs) & (n_a >= 0) & (n_a < det.N_a)
              & (n_c >= 0) & (n_c < det.N_c))
    ev, n_vs, n_a, n_c = ev[inside], n_vs[inside], n_a[inside], n_c[inside]
    ids = det._calc_id_by_n_vsac(n_vs, n_a, n_c)
    vox = det.calc_xyz_by_id(ids, placement=placement).T @ r_da
    vel = ev[:, 4:7] @ r_da
    pos = ev[:, 1:4] @ r_da
    v = np.linalg.norm(vel, axis=1)
    lam_true = H_OVER_M / v
    # true scattering angle from the velocity (beam along +z)
    cos_true = vel[:, 2] / v
    d_true = lam_true / (2 * np.sqrt(0.5 * (1 - cos_true)))
    l2 = np.linalg.norm(vox, axis=1)
    sin_vox = np.sqrt(0.5 * (1 - vox[:, 2] / l2))
    ring = np.searchsorted(-d_ring, -d_true)          # d_ring descending
    ring = np.clip(ring, 0, len(d_ring) - 1)
    alt = np.clip(ring - 1, 0, len(d_ring) - 1)
    pick = np.where(np.abs(d_true / d_ring[alt] - 1) < np.abs(d_true / d_ring[ring] - 1),
                    alt, ring)
    good = np.abs(d_true / d_ring[pick] - 1) < tol
    tth = np.degrees(2 * np.arcsin(sin_vox))
    return dict(p=ev[good, 0], t=ev[good, 7], l2=l2[good], sin=sin_vox[good],
                ring=pick[good], lam_true=lam_true[good], d_true=d_true[good],
                l2_true=np.linalg.norm(pos[good], axis=1), tth=tth[good],
                gamma=np.full(good.sum(), gamma)), good.mean(), gamma


def wmedian(x, w):
    """weighted median: the peak position, robust against the long tails of
    the emission-time distribution (a weighted mean is pulled by them)"""
    o = np.argsort(x)
    c = np.cumsum(w[o])
    return x[o][np.searchsorted(c, 0.5 * c[-1])]


def ring_table(d, d_ring, names, t0_us, l1, c_us_per_a=0.0):
    lam_hkl = 2 * d_ring[d["ring"]] * d["sin"]
    # t = t0 + c lambda + (L1 + L2) lambda / H  ->  lambda_meas
    lam = H_OVER_M * (d["t"] - t0_us * 1e-6) / (l1 + d["l2"] + c_us_per_a * 1e-6 * H_OVER_M)
    dm = lam / (2 * d["sin"])
    out = []
    for i in np.unique(d["ring"]):
        s = d["ring"] == i
        w = d["p"][s]
        out.append((names[i], d_ring[i], int(s.sum()),
                    100 * (wmedian(dm[s], w) / d_ring[i] - 1),
                    100 * (np.average(d["d_true"][s], weights=w) / d_ring[i] - 1),
                    np.average(lam_hkl[s], weights=w)))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mcstas", nargs="+")
    ap.add_argument("--a", type=float, default=3.5668, help="diamond lattice, A")
    ap.add_argument("--l1", type=float, default=159.397)
    ap.add_argument("--t0", type=float, default=1715.0, help="us, the current value")
    ap.add_argument("--tol", type=float, default=0.01)
    ap.add_argument("--d-min", type=float, default=0.3)
    ap.add_argument("--placement", choices=("centre", "plane"), default="centre")
    ap.add_argument("--out", default=None)
    ap.add_argument("--min-share", type=float, default=0.002,
                    help="rings with less of the total weight are background")
    ap.add_argument("--no-a-from-truth", dest="a_from_truth", action="store_false",
                    help="use --a as given (default: scale it so the McStas "
                         "true d of the rings matches)")
    a = ap.parse_args(argv)
    files = sorted(set(sum((glob.glob(x) for x in a.mcstas), [])))
    d_ring, names = rings(a.a, a.d_min)
    parts = []
    for path in files:
        d, share, gamma = load(path, d_ring, a.tol, a.placement)
        print("%s: da_gamma %.1f deg, %d events on rings (%.1f %% of those inside)"
              % (os.path.basename(path), gamma, d["p"].size, 100 * share))
        parts.append(d)
    d = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    # rings that carry intensity: the .laz of the simulation may leave
    # reflections out (then only background lands near their d)
    wr = np.bincount(d["ring"], weights=d["p"], minlength=len(d_ring))
    strong = wr >= a.min_share * wr.sum()
    print("\nrings with intensity (>= %.2f %% of the weight): %s"
          % (100 * a.min_share, ", ".join(names[i] for i in np.nonzero(strong)[0])))
    print("left out (background only): %s" % ", ".join(
        "%s (%.2g %%)" % (names[i], 100 * wr[i] / wr.sum())
        for i in np.nonzero(~strong & (wr > 0))[0]))
    keep = strong[d["ring"]]
    d = {k: v[keep] for k, v in d.items()}
    if a.a_from_truth:
        scale = np.average(d["d_true"] / d_ring[d["ring"]], weights=d["p"])
        print("lattice from the McStas truth: a = %.5f A (given %.4f A, %+.3f %%)"
              % (a.a * scale, a.a, 100 * (scale - 1)))
        d_ring = d_ring * scale
    w = d["p"]
    lam_hkl = 2 * d_ring[d["ring"]] * d["sin"]
    x = lam_hkl / H_OVER_M                                  # s per m
    # L1 fixed: t0 = <t - (L1 + L2) x>
    temit = d["t"] - (a.l1 + d["l2"]) * x
    t0_fix = 1e6 * wmedian(temit, w)
    # free t0, L1
    y = d["t"] - d["l2"] * x
    A = np.stack([np.ones_like(x), x], 1) * np.sqrt(w)[:, None]
    (t0_lsq, l1_lsq), *_ = np.linalg.lstsq(A, y * np.sqrt(w), rcond=None)
    t0_lsq *= 1e6
    cov = np.linalg.inv(A.T @ A)
    corr = cov[0, 1] / np.sqrt(cov[0, 0] * cov[1, 1])
    # emission time vs lambda (measured, L1 fixed) and McStas truth
    temit_true = d["t"] - (a.l1 + d["l2_true"]) / (H_OVER_M / d["lam_true"])
    edges = np.arange(0.5, 2.45, 0.1)
    idx = np.digitize(lam_hkl, edges) - 1
    rows = []
    for i in range(len(edges) - 1):
        s = idx == i
        if s.sum() < 1000:
            continue
        rows.append((0.5 * (edges[i] + edges[i + 1]), int(s.sum()),
                     1e6 * wmedian(temit[s], w[s]),
                     1e6 * wmedian(temit_true[s], w[s]),
                     1e6 * np.sqrt(np.average((temit[s] - np.average(temit[s], weights=w[s])) ** 2,
                                              weights=w[s]))))
    lam_b = np.array([r[0] for r in rows])
    te_b = np.array([r[2] for r in rows])
    # t0 + c lambda through the bin medians inside the band 0.6..2.1 A
    band = (lam_b > 0.6) & (lam_b < 2.1)
    c1, c0 = np.polyfit(lam_b[band], te_b[band], 1)
    # free t0, L1 from the same medians (the robust version of the free fit)
    t0_free, l1_free = c0, a.l1 + c1 * 1e-6 * H_OVER_M
    print("\nrings: a = %.4f A, |d_true/d_hkl - 1| < %.1f %%" % (a.a, 100 * a.tol))
    print("\ncalibration (L1 fixed %.4f m):  t0 = %.1f us   (current %.1f us)"
          % (a.l1, t0_fix, a.t0))
    print("free fit (per-event least squares, mean): t0 = %.1f us, L1 = %.4f m"
          "  (correlation t0-L1 %.3f)" % (t0_lsq, l1_lsq, corr))
    print("free fit (bin medians, 0.6..2.1 A):       t0 = %.1f us, L1 = %.4f m"
          % (t0_free, l1_free))
    print("t_emit(lambda), L1 fixed: t0 + c lambda = %.1f us + %.1f us/A x lambda"
          "  (equivalent to t0 %.1f us with L1' = %.4f m)"
          % (c0, c1, c0, a.l1 + c1 * 1e-6 * H_OVER_M))
    print("\n  lambda (A)   events     t_emit meas (us)   t_emit McStas (us)   spread rms (us)")
    for r in rows:
        print("  %5.2f     %9d     %8.1f            %8.1f              %7.1f" % r)
    calibs = (("current t0 %.0f us" % a.t0, a.t0, a.l1, 0.0),
              ("t0 %.1f us, L1 fixed" % t0_fix, t0_fix, a.l1, 0.0),
              ("free t0 %.1f, L1 %.3f" % (t0_free, l1_free), t0_free, l1_free, 0.0),
              ("t0 %.1f + %.1f us/A lambda" % (c0, c1), c0, a.l1, c1))
    tables = []
    print("\nring residual d_meas/d_hkl - 1 (%), weighted median of the ring")
    header = "  ring        d_hkl   events  d_true-1  " + "  ".join(
        "%-24s" % c[0] for c in calibs)
    print(header)
    for c in calibs:
        tables.append(ring_table(d, d_ring, names, c[1], c[2], c[3]))
    for j, row in enumerate(tables[0]):
        print("  %-10s %6.4f %8d  %+7.4f  " % (row[0], row[1], row[2], row[4])
              + "  ".join("%+9.4f %-14s" % (t[j][3], "") for t in tables))
    for c, t in zip(calibs, tables):
        r = np.array([x[3] for x in t])
        print("  %-28s median %+.4f %%, rms %.4f %%, max |.| %.4f %%"
              % (c[0], np.median(r), np.sqrt(np.mean(r ** 2)), np.abs(r).max()))
    if a.out:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
        ax[0].plot(lam_b, te_b, "o-", label="measured (d_hkl, voxel, L1 fixed)")
        ax[0].plot(lam_b, [r[3] for r in rows], "s--", label="McStas truth (velocity, event position)")
        ax[0].plot(lam_b, c0 + c1 * lam_b, "k:", label="t0 + c lambda")
        ax[0].axhline(a.t0, c="gray", lw=0.8, label="current t0")
        ax[0].set_xlabel("lambda (A)")
        ax[0].set_ylabel("effective emission time (us), weighted median")
        ax[0].set_ylim(min(te_b[band].min(), a.t0) - 300, max(te_b.max(), a.t0) + 300)
        ax[0].legend(fontsize=8)
        for c, t in zip(calibs, tables):
            ax[1].plot([x[5] for x in t], [x[3] for x in t], "o", label=c[0])
        ax[1].axhline(0, c="k", lw=0.5)
        ax[1].set_xlabel("mean lambda of the ring (A)")
        ax[1].set_ylabel("d_meas / d_hkl - 1 (%)")
        ax[1].legend(fontsize=8)
        fig.tight_layout()
        os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
        fig.savefig(a.out + ".png", dpi=120)
        print("written: %s.png" % a.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
