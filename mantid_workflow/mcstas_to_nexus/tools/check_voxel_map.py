#!/usr/bin/env python3
"""check_voxel_map.py - voxelization.py bank A against the voxel map of a CODA file.

    python3 check_voxel_map.py raw_data/coda/coda_magic_999999_00029329.hdf \
        [--mcstas 'raw_data/mcstas/sim_*.h5']

For every id of magic_detector_a: |calc_xyz_by_id - CODA pixel position|
(detector_centre + pixel offset, bank rotation of the template), the
position -> id round trip of the CODA positions, and with --mcstas the
fraction of McStas events kept by the old and the new model.
"""
import argparse
import glob
import os
import sys

import h5py
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "dependencies"))
import voxelization                                            # noqa: E402

EVENTS = "entry1/data/A_abs_logger_dat_list_p_x_y_z_vx_vy_vz_t_U0/events"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("coda")
    ap.add_argument("--omega", type=float, default=-9.101, help="A_casette_omega, deg")
    ap.add_argument("--mcstas", default=None)
    a = ap.parse_args(argv)
    with h5py.File(a.coda, "r") as f:
        g = f["entry/instrument/magic_detector_a"]
        t = g["transformations/detector_centre"]
        centre = t[()] * np.asarray(t.attrs["vector"], float)
        ids = g["detector_number"][()].astype(np.int64)
        pos = np.stack([g["%s_pixel_offset" % c][()] for c in "xyz"], 1) + centre
        rot = float(f["entry/instrument/detector_a_rotation/value/value"][0])
    if abs(rot) > 1e-9:
        print("note: detector_a_rotation = %.4f deg in the template" % rot)
        c, s = np.cos(np.radians(-rot)), np.sin(np.radians(-rot))
        pos = pos @ np.array([[c, 0, -s], [0, 1, 0], [s, 0, c]]).T
    det = voxelization.bank_a(np.radians(a.omega))
    old = voxelization.bank_a(np.radians(a.omega), coda_layout=False)
    print("bank A: %d ids %d..%d (model %d..%d)" % (
        ids.size, ids.min(), ids.max(), det.n_id_0,
        det.n_id_0 + 2 * det.N_vs * det.N_a * det.N_c - 1))
    for label, d, place in (("new, voxel centre", det, "centre"),
                            ("new, blade plane", det, "plane"),
                            ("old voxelization", old, "centre")):
        dist = np.linalg.norm(d.calc_xyz_by_id(ids, placement=place).T - pos, axis=1) \
            if d is det else np.linalg.norm(d.calc_xyz_by_id(ids).T - pos, axis=1)
        print("  %-20s |model - CODA|: median %.4f mm, p99 %.4f mm, max %.4f mm"
              % (label, 1e3 * np.median(dist), 1e3 * np.percentile(dist, 99),
                 1e3 * dist.max()))
    back = det.calc_id_by_xyz(pos.T.copy())
    print("  CODA position -> id: %.4f %% give the CODA id" % (100 * np.mean(back == ids)))
    mine = det.calc_xyz_by_id(ids)
    back = det.calc_id_by_xyz(mine.copy())
    print("  model id -> position -> id: %.4f %% round trip" % (100 * np.mean(back == ids)))
    if a.mcstas:
        for path in sorted(glob.glob(a.mcstas)):
            with h5py.File(path, "r") as f:
                ev = f[EVENTS][()]
            out = []
            for d in (old, det):
                n_vs, n_a, n_c = d._calc_n_vsac_by_xyz(ev[:, 1:4].T)
                ok = ((n_vs >= 0) & (n_vs < 2 * d.N_vs) & (n_a >= 0) & (n_a < d.N_a)
                      & (n_c >= 0) & (n_c < d.N_c))
                out.append((ok.mean(), ev[ok, 0].sum() / ev[:, 0].sum(), ok))
            same_row = None
            print("  %s: kept old %.4f %% (weight %.4f %%), new %.4f %% (weight "
                  "%.4f %%), same events %.4f %%"
                  % (os.path.basename(path), 100 * out[0][0], 100 * out[0][1],
                     100 * out[1][0], 100 * out[1][1],
                     100 * np.mean(out[0][2] == out[1][2])))
    return 0


if __name__ == "__main__":
    sys.exit(main())
