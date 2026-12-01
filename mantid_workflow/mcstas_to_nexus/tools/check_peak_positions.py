#!/usr/bin/env python3
"""
check_peak_positions.py - where the Bragg peaks land, McStas truth against what
the NeXus file lets the reduction see.  Validation of the conversion chain
(stage 1); it needs no Mantid and reads only the McStas file.

    python3 check_peak_positions.py raw_data/mcstas/sim_SC_fe4o5_sample_omega_*.h5 \
        --out processed/diagnostics/peak_positions

For every McStas event of bank A it computes two scattering vectors:

* TRUE      Q = k_f - k_i from the McStas velocity of the neutron (k_i along
            the beam, |k_i| = |k_f|, elastic) - where McStas put the neutron;
* MEASURED  Q from what the file keeps: the detector voxel (voxelization.py,
            boron-plane position, as in the embedded IDF), the time of flight
            and lambda = h (t - t0) / m (L1 + L2), with --l1 / --t0 as the
            reduction uses them.

The crystal is known exactly (Single_crystal lattice vectors and the rotation
matrix of sampleMantid), so every event is given the reflection its TRUE Q is
closest to; per reflection the weighted centroids of both Q are compared with
the calculated Q_hkl.  Printed and written to CSV: radial error dQ/Q (= -dd/d)
and the angle between measured and calculated direction, per reflection and as
a summary (weighted by intensity, median and rms).
"""
import argparse
import csv
import glob
import os
import sys

import h5py
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "dependencies"))
import voxelization                                            # noqa: E402

H_OVER_M = 3956.034          # m/s * Angstrom
EVENTS = "A_abs_logger_dat_list_p_x_y_z_vx_vy_vz_t_U0"


def param(f, name, default=None):
    p = f["entry1/simulation/Param"]
    if name not in p:
        return default
    v = p[name][()][0]
    return float(v.decode() if isinstance(v, bytes) else v)


def component(f, short):
    comps = f["entry1/instrument/components"]
    for k in comps:
        if "_".join(k.split("_")[1:]) == short:
            return comps[k]
    return None


def lattice(f):
    """Real-space lattice vectors (rows, Angstrom) of the Single_crystal, in
    its own frame, read from the instrument source of the file."""
    text = f["entry1/instrument/description"][()]
    text = text[0] if np.ndim(text) else text
    text = text.decode() if isinstance(text, bytes) else str(text)
    i = text.index("COMPONENT sampleMantid")
    block = text[i:text.index(")", i)]
    vals = {}
    for key in ("ax", "ay", "az", "bx", "by", "bz", "cx", "cy", "cz"):
        j = block.index(" %s = " % key) + len(key) + 4
        vals[key] = float(block[j:].split(",")[0].split(")")[0])
    return np.array([[vals["ax"], vals["ay"], vals["az"]],
                     [vals["bx"], vals["by"], vals["bz"]],
                     [vals["cx"], vals["cy"], vals["cz"]]])


def analyse(path, l1, t0_us, min_events, cutoff, placement="centre",
            max_events=None, seed=0, t0_slope=0.0):
    with h5py.File(path, "r") as f:
        ev = f["entry1/data/" + EVENTS + "/events"][()]
    if max_events and len(ev) > max_events:
        # random subsample, weights kept: the centroids are weighted
        # averages, so they are unbiased; only the statistics drop
        pick = np.sort(np.random.default_rng(seed).choice(
            len(ev), int(max_events), replace=False))
        ev = ev[pick]
    with h5py.File(path, "r") as f:
        r_da = component(f, "arm_da")["Rotation"][()]
        r_s = component(f, "sampleMantid")["Rotation"][()]
        omega_a = param(f, "A_casette_omega", -9.101)
        real_local = lattice(f)
    # McStas rotation matrices: rows are the local axes in absolute
    # coordinates, so v_abs = R^T v_local
    real = real_local @ r_s                  # rows: a, b, c in absolute frame
    recip = 2 * np.pi * np.linalg.inv(real).T  # rows: a*, b*, c* (2 pi)

    p = ev[:, 0]
    pos_local = ev[:, 1:4]
    vel = ev[:, 4:7] @ r_da                  # absolute frame
    t = ev[:, 7]

    # TRUE: from the McStas velocity
    v = np.linalg.norm(vel, axis=1)
    k = 2 * np.pi * v / H_OVER_M
    kf = vel / v[:, None] * k[:, None]
    ki = np.zeros_like(kf)
    ki[:, 2] = k
    q_true = kf - ki

    # MEASURED: voxel centre + TOF
    kept, ids, xyz_vox, _, _, _, _ = \
        voxelization.voxelization_of_mcstas_events_for_detector_a(
            ev, np.radians(omega_a))
    inside = np.zeros(len(ev), bool)
    # voxelization keeps the order of the events it keeps
    det = voxelization.bank_a(np.radians(omega_a))
    if placement != "centre":
        # the measured position on the blade (old pair-on-the-plane model)
        xyz_vox = det.calc_xyz_by_id(ids, placement="plane").T
    n_vs, n_a, n_c = det._calc_n_vsac_by_xyz(pos_local.T)
    inside = ((n_vs >= 0) & (n_vs < 2 * det.N_vs) & (n_a >= 0) & (n_a < det.N_a)
              & (n_c >= 0) & (n_c < det.N_c))
    vox = xyz_vox @ r_da                     # absolute, sample at origin
    l2 = np.linalg.norm(vox, axis=1)
    # emission time t0 + C lambda (--t0-slope, us/A), as magic_workflow.py:
    # lambda = h (t - t0) / m (L1 + L2 + C h/m)
    lam = H_OVER_M * (t[inside] - t0_us * 1e-6) / (
        l1 + l2 + t0_slope * 1e-6 * H_OVER_M)
    km = 2 * np.pi / lam
    q_meas = vox / l2[:, None] * km[:, None]
    q_meas[:, 2] -= km

    p, q_true = p[inside], q_true[inside]
    # reflection of each event from its TRUE Q
    # NOTE (12 Nov 2026): needs the McStas flight velocity.  The Union abs_logger
    # does not log it, so this check cannot be used on Union files.  Assigning from
    # the measured Q instead was tried and hides a global offset (-0.02 % where the
    # true assignment gives -0.83 %), so it is not offered.
    frac = q_true @ real.T / (2 * np.pi)
    hkl = np.rint(frac)
    good = np.all(np.abs(frac - hkl) < cutoff, axis=1) & np.any(hkl != 0, axis=1)
    # one integer key per reflection (lexicographic in h, k, l, as
    # np.unique(axis=0) sorted them), then all sums per reflection at once
    # with bincount - one pass instead of a mask over all events per
    # reflection (90 -> ~15 s per file)
    hk = hkl[good].astype(np.int64) + 512
    code = (hk[:, 0] * 1024 + hk[:, 1]) * 1024 + hk[:, 2]
    keys, inverse = np.unique(code, return_inverse=True)
    inverse = inverse.ravel()
    keys = np.stack([keys // (1024 * 1024), (keys // 1024) % 1024, keys % 1024],
                    1) - 512
    pg, qt, qm = p[good], q_true[good], q_meas[good]
    lam_ev = H_OVER_M / np.linalg.norm(vel[inside][good], axis=1)
    n_key = keys.shape[0]
    count = np.bincount(inverse, minlength=n_key)
    wsum = np.bincount(inverse, weights=pg, minlength=n_key)
    safe = np.where(wsum > 0, wsum, 1.0)

    def centroid(q):
        return np.stack([np.bincount(inverse, weights=pg * q[:, i],
                                     minlength=n_key) for i in range(3)], 1) \
            / safe[:, None]
    ct, cm = centroid(qt), centroid(qm)
    qc = keys @ recip
    qn = np.linalg.norm(qc, axis=1)

    def radial(c):
        return 100.0 * (np.linalg.norm(c, axis=1) / qn - 1.0)

    def angle(c):
        return np.degrees(np.arccos(np.clip(np.sum(c * qc, axis=1)
                                            / np.linalg.norm(c, axis=1) / qn, -1, 1)))
    lam_c = np.bincount(inverse, weights=pg * lam_ev, minlength=n_key) / safe
    rad_m = radial(cm)
    dev = np.linalg.norm(qm, axis=1) / qn[inverse] - 1 - rad_m[inverse] / 100
    width = 100 * np.sqrt(np.bincount(inverse, weights=pg * dev ** 2,
                                      minlength=n_key) / safe)
    rad_t, ang_t, ang_m = radial(ct), angle(ct), angle(cm)
    rows = []
    for i in np.nonzero(count >= min_events)[0]:
        rows.append({"h": keys[i, 0], "k": keys[i, 1], "l": keys[i, 2],
                     "d": 2 * np.pi / qn[i], "lambda": lam_c[i],
                     "events": int(count[i]), "weight": float(wsum[i]),
                     "true_dQ_over_Q_pct": rad_t[i], "true_angle_deg": ang_t[i],
                     "meas_dQ_over_Q_pct": rad_m[i], "meas_angle_deg": ang_m[i],
                     "meas_width_radial_pct": width[i]})
    share = pg.sum() / p.sum() if p.sum() else 0
    return rows, share


def summary(rows, label):
    if not rows:
        return "  %s: no reflection" % label
    w = np.array([r["weight"] for r in rows])
    out = []
    for kind in ("true", "meas"):
        dq = np.array([r["%s_dQ_over_Q_pct" % kind] for r in rows])
        an = np.array([r["%s_angle_deg" % kind] for r in rows])
        out.append("    %-8s dQ/Q: mean %+.3f %%, median %+.3f %%, rms %.3f %% "
                   "(weighted mean %+.3f %%);  angle: median %.3f deg, rms %.3f deg"
                   % ("McStas" if kind == "true" else "measured",
                      dq.mean(), np.median(dq), np.sqrt((dq ** 2).mean()),
                      np.average(dq, weights=w), np.median(an),
                      np.sqrt((an ** 2).mean())))
    return "  %s: %d reflections\n%s" % (label, len(rows), "\n".join(out))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mcstas", nargs="+", help="McStas .h5 files (globs allowed)")
    ap.add_argument("--l1", type=float, default=159.397)
    ap.add_argument("--t0", type=float, default=1715.0, help="us")
    ap.add_argument("--t0-slope", type=float, default=0.0,
                    help="us per A: emission time t0 + C lambda, as in "
                         "magic_workflow.py (diamond, 12 Nov 2026: --t0 2095.8 "
                         "--t0-slope -260.9 at L1 159.397 m)")
    ap.add_argument("--min-events", type=int, default=30,
                    help="McStas events a reflection needs to be listed")
    ap.add_argument("--cutoff", type=float, default=0.15,
                    help="max |hkl - integer| of an event's TRUE Q")
    ap.add_argument("--d-min", type=float, default=0.0)
    ap.add_argument("--out", default=None, help="stem of the CSV output")
    ap.add_argument("--max-events", type=float, default=None,
                    help="random subsample of the McStas events per file (fast check)")
    ap.add_argument("--placement", choices=("centre", "plane"), default="centre",
                    help="measured position: the CODA voxel centre (default) or "
                         "the blade plane (old pair-on-the-plane model)")
    a = ap.parse_args(argv)
    files = sorted(set(sum((glob.glob(x) for x in a.mcstas), [])))
    print("L1 %.4f m, t0 %.1f us + %.1f us/A x lambda, voxel position: %s; dQ/Q > 0 "
          "means the peak sits at larger Q (smaller d)"
          % (a.l1, a.t0, a.t0_slope, a.placement))
    every = []
    for path in files:
        rows, share = analyse(path, a.l1, a.t0, a.min_events, a.cutoff,
                              a.placement, a.max_events, t0_slope=a.t0_slope)
        rows = [r for r in rows if r["d"] >= a.d_min]
        name = os.path.splitext(os.path.basename(path))[0]
        for r in rows:
            r["run"] = name
        every += rows
        print(summary(rows, "%s (%.0f %% of the weight in Bragg spots)"
                      % (name, 100 * share)))
    print(summary(every, "ALL RUNS"))
    if a.out and every:
        os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
        with open(a.out + ".csv", "w", newline="") as handle:
            wr = csv.DictWriter(handle, fieldnames=list(every[0].keys()))
            wr.writeheader()
            wr.writerows(every)
        print("written: %s.csv" % a.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
