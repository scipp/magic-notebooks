#!/usr/bin/env python3
"""peak_offset_study.py - where the systematic shift of the measured peak
positions comes from (companion of check_peak_positions.py, same method).

    python3 peak_offset_study.py raw_data/mcstas/sim_SC_fe4o5_sample_omega_*.h5 \
        --out processed/diagnostics/peak_positions_hi_new

For every McStas event of bank A inside the voxel model, assigned to a
reflection from its TRUE Q exactly as check_peak_positions.py does:

* lambda_true = h / (m v) from the McStas velocity;
* lambda_meas = h (t - t0) / m (L1 + L2_vox), L2_vox from the voxel
  (pair-plane position of voxelization.py, as in the embedded IDF);
* L2_true = |event position|, 2theta_true from the velocity, 2theta_vox from
  the voxel.

The measured dQ/Q of a reflection is split into
  time part      |Q| from lambda_meas and the TRUE direction,
  geometry part  |Q| from lambda_true and the VOXEL direction,
so one sees whether the offset comes from t0/L1/L2 or from the voxel position.
t0 and L1 are fitted per event, t = t0 + (L1 + L2) lambda_true m/h, with
L2 = L2_vox (what the reduction uses) and L2 = L2_true (the McStas truth).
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
from check_peak_positions import (EVENTS, H_OVER_M, component,  # noqa: E402
                                  lattice, param)


def load(path, l1, t0_us, cutoff, placement="centre"):
    with h5py.File(path, "r") as f:
        ev = f["entry1/data/" + EVENTS + "/events"][()]
        r_da = component(f, "arm_da")["Rotation"][()]
        r_s = component(f, "sampleMantid")["Rotation"][()]
        omega_a = param(f, "A_casette_omega", -9.101)
        real_local = lattice(f)
    real = real_local @ r_s
    recip = 2 * np.pi * np.linalg.inv(real).T
    det = voxelization.bank_a(np.radians(omega_a))
    n_vs, n_a, n_c = det._calc_n_vsac_by_xyz(ev[:, 1:4].T)
    inside = ((n_vs >= 0) & (n_vs < 2 * det.N_vs) & (n_a >= 0) & (n_a < det.N_a)
              & (n_c >= 0) & (n_c < det.N_c))
    ev = ev[inside]
    n_c = n_c[inside]
    ids = det._calc_id_by_n_vsac(n_vs[inside], n_a[inside], n_c)
    vox = det.calc_xyz_by_id(ids, placement=placement).T @ r_da
    pos = ev[:, 1:4] @ r_da
    vel = ev[:, 4:7] @ r_da
    v = np.linalg.norm(vel, axis=1)
    lam_true = H_OVER_M / v
    k = 2 * np.pi / lam_true
    q_true = vel / v[:, None] * k[:, None]
    q_true[:, 2] -= k
    frac = q_true @ real.T / (2 * np.pi)
    hkl = np.rint(frac)
    good = np.all(np.abs(frac - hkl) < cutoff, axis=1) & np.any(hkl != 0, axis=1)
    l2v = np.linalg.norm(vox, axis=1)
    l2t = np.linalg.norm(pos, axis=1)
    d = dict(p=ev[:, 0], t=ev[:, 7], lam_true=lam_true, l2v=l2v, l2t=l2t,
             dirv=vox / l2v[:, None], dirt=vel / v[:, None], n_c=n_c,
             hkl=hkl.astype(int), q_true=q_true)
    d = {key: val[good] for key, val in d.items()}
    d["recip"] = recip
    return d


def qnorm(direction, lam):
    k = 2 * np.pi / lam
    q = direction * k[:, None]
    q[:, 2] -= k
    return q


def per_reflection(d, l1, t0_us, min_events):
    lam_meas = H_OVER_M * (d["t"] - t0_us * 1e-6) / (l1 + d["l2v"])
    q_meas = qnorm(d["dirv"], lam_meas)
    q_time = qnorm(d["dirt"], lam_meas)
    q_geom = qnorm(d["dirv"], d["lam_true"])
    keys, inv = np.unique(d["hkl"], axis=0, return_inverse=True)
    inv = inv.ravel()
    rows = []
    for i, key in enumerate(keys):
        sel = inv == i
        if sel.sum() < min_events:
            continue
        w = d["p"][sel]
        qc = key @ d["recip"]
        qn = np.linalg.norm(qc)

        def rad(q):
            return 100 * (np.linalg.norm(np.average(q[sel], axis=0, weights=w)) / qn - 1)

        def ang(q):
            c = np.average(q[sel], axis=0, weights=w)
            return np.degrees(np.arccos(np.clip(c @ qc / np.linalg.norm(c) / qn, -1, 1)))
        tth = np.degrees(np.arccos(np.clip(d["dirt"][sel, 2], -1, 1)))
        rows.append(dict(
            hkl=tuple(key), events=int(sel.sum()), weight=float(w.sum()),
            lam=np.average(d["lam_true"][sel], weights=w),
            tth=np.average(tth, weights=w),
            n_c=np.average(d["n_c"][sel], weights=w),
            true=rad(d["q_true"]), meas=rad(q_meas), time=rad(q_time),
            geom=rad(q_geom), meas_angle=ang(q_meas)))
    return rows


def fit_t0_l1(d, l2):
    """weighted least squares t = t0 + (L1 + L2) lambda_true / H."""
    x = d["lam_true"] / H_OVER_M
    y = d["t"] - l2 * x
    a = np.stack([np.ones_like(x), x], 1)
    w = d["p"]
    sol, *_ = np.linalg.lstsq(a * np.sqrt(w)[:, None], y * np.sqrt(w), rcond=None)
    return sol[0] * 1e6, sol[1]


def stats(rows, key):
    v = np.array([r[key] for r in rows])
    return np.median(v), np.sqrt(np.mean(v ** 2))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mcstas", nargs="+")
    ap.add_argument("--l1", type=float, default=159.397)
    ap.add_argument("--t0", type=float, default=1715.0, help="us")
    ap.add_argument("--cutoff", type=float, default=0.15)
    ap.add_argument("--min-events", type=int, default=30)
    ap.add_argument("--strong-events", type=int, default=1000)
    ap.add_argument("--top", type=int, default=50)
    ap.add_argument("--out", default=None, help="stem of the PNG output")
    ap.add_argument("--placement", choices=("centre", "plane"), default="centre")
    a = ap.parse_args(argv)
    files = sorted(set(sum((glob.glob(x) for x in a.mcstas), [])))
    data = [load(p, a.l1, a.t0, a.cutoff, a.placement) for p in files]
    print("voxel position: %s" % a.placement)
    rows = sum((per_reflection(d, a.l1, a.t0, a.min_events) for d in data), [])
    strong = [r for r in rows if r["events"] >= a.strong_events]
    top = sorted(rows, key=lambda r: -r["weight"])[:a.top]

    def report(sub, label):
        print("  %-34s n=%3d  measured dQ/Q median %+.3f %% rms %.3f %%; "
              "angle median %.3f rms %.3f deg; time part median %+.3f %%, "
              "geometry part median %+.3f %%, McStas %+.3f %%"
              % (label, len(sub), *stats(sub, "meas"), *stats(sub, "meas_angle"),
                 stats(sub, "time")[0], stats(sub, "geom")[0], stats(sub, "true")[0]))
    print("L1 %.4f m, t0 %.1f us (as the reduction)" % (a.l1, a.t0))
    report(rows, "all (>= %d events)" % a.min_events)
    report(strong, ">= %d McStas events" % a.strong_events)
    report(top, "%d strongest (weight)" % a.top)

    # per-event calibration, on the events of the strong reflections
    def code(h):
        h = np.asarray(h, dtype=np.int64) + 500
        return (h[..., 0] * 1000 + h[..., 1]) * 1000 + h[..., 2]
    keyset = np.array([code(r["hkl"]) for r in strong])
    masks = [np.isin(code(d["hkl"]), keyset) for d in data]
    sub = {}
    for key in ("p", "t", "lam_true", "l2v", "l2t", "n_c"):
        parts = []
        for d, m in zip(data, masks):
            parts.append(d[key][m])
        sub[key] = np.concatenate(parts)
    for label, l2 in (("L2 from the voxel (IDF)", sub["l2v"]),
                      ("L2 true event position", sub["l2t"])):
        t0, l1 = fit_t0_l1(sub, l2)
        res = sub["t"] - (t0 * 1e-6 + (l1 + l2) * sub["lam_true"] / H_OVER_M)
        lam_m = H_OVER_M * (sub["t"] - t0 * 1e-6) / (l1 + l2)
        r = 100 * (lam_m / sub["lam_true"] - 1)
        print("  fit with %-24s t0 = %.1f us, L1 = %.4f m; dlambda/lambda "
              "median %+.4f %% rms %.3f %% (time residual rms %.1f us)"
              % (label, t0, l1, np.median(r), np.sqrt(np.mean(r ** 2)),
                 1e6 * np.sqrt(np.mean(res ** 2))))
    lam_m = H_OVER_M * (sub["t"] - a.t0 * 1e-6) / (a.l1 + sub["l2v"])
    r = 100 * (lam_m / sub["lam_true"] - 1)
    print("  with the reduction's t0/L1: dlambda/lambda median %+.4f %% rms %.3f %%"
          % (np.median(r), np.sqrt(np.mean(r ** 2))))
    print("  depth: n_c   <L2_vox - L2_true> (mm)   <dlambda/lambda> (%)")
    for c in range(0, 32, 4):
        m = (sub["n_c"] >= c) & (sub["n_c"] < c + 4)
        if m.any():
            print("        %2d-%2d   %+7.2f            %+.4f"
                  % (c, c + 3, 1e3 * np.average(sub["l2v"][m] - sub["l2t"][m],
                                                 weights=sub["p"][m]),
                     np.average(r[m], weights=sub["p"][m])))
    # refit per reflection with the fitted t0/L1 (voxel L2)
    t0f, l1f = fit_t0_l1(sub, sub["l2v"])
    rows_f = sum((per_reflection(d, l1f, t0f, a.min_events) for d in data), [])
    strong_f = [r for r in rows_f if r["events"] >= a.strong_events]
    report(strong_f, "after fit, >= %d events" % a.strong_events)
    report(rows_f, "after fit, all")

    if a.out:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(2, 2, figsize=(11, 8))
        for j, (xk, xl) in enumerate((("lam", "lambda (A)"), ("tth", "2theta (deg)"))):
            for i, src in enumerate((rows, strong)):
                x = np.array([r[xk] for r in src])
                s = 4 + 40 * np.sqrt(np.array([r["weight"] for r in src]) /
                                     max(r["weight"] for r in rows))
                for key, col, lab in (("true", "C0", "McStas truth"),
                                      ("meas", "C3", "measured"),
                                      ("time", "C2", "time part"),
                                      ("geom", "C1", "geometry part")):
                    ax[i, j].scatter(x, [r[key] for r in src], s=s, c=col,
                                     alpha=0.6, label=lab)
                ax[i, j].axhline(0, c="k", lw=0.5)
                ax[i, j].set_xlabel(xl)
                ax[i, j].set_ylabel("dQ/Q (%)")
                ax[i, j].set_title("%s reflections" % ("all" if i == 0 else
                                   ">= %d events" % a.strong_events))
                ax[i, j].set_ylim(-5, 5)
        ax[0, 0].legend(fontsize=8)
        fig.suptitle("Fe4O5 omega 0/10/20, L1 %.3f m, t0 %.0f us" % (a.l1, a.t0))
        fig.tight_layout()
        fig.savefig(a.out + ".png", dpi=120)
        print("written: %s.png" % a.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
