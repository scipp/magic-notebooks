"""The tilt of a peak in (angle, ln t) and the unwrapping of the frame in
peak_integration: synthetic events on a patch of voxels, no files."""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

import laue_index as li  # noqa: E402
import peak_integration as pin  # noqa: E402

SIGMA_DEG = 0.3          # per axis, as Shape.sigma_a
SIGMA_L = 0.004          # dt/t


def patch(two_theta, half=4.0, step=0.05):
    """Voxels 1 m from the sample around (gamma = two_theta, nu = 0)."""
    g = np.radians(np.arange(two_theta - half, two_theta + half, step))
    n = np.radians(np.arange(-half, half, step))
    gg, nn = np.meshgrid(g, n, indexing="ij")
    xyz = np.column_stack([(np.cos(nn)*np.sin(gg)).ravel(), np.sin(nn).ravel(),
                           (np.cos(nn)*np.cos(gg)).ravel()])
    return pin.Voxels(xyz, np.ones(len(xyz), dtype=bool)), xyz


def events(voxels, two_theta, tof, kappa, n_peak, n_back, seed=1):
    """A Gaussian peak whose ln t grows along 2theta as kappa cot(theta)/2,
    plus a flat background; times are true flight times (not wrapped)."""
    rng = np.random.default_rng(seed)
    d_tth = rng.normal(0, SIGMA_DEG, n_peak)
    d_nu = rng.normal(0, SIGMA_DEG, n_peak)
    g, n = np.radians(two_theta + d_tth), np.radians(d_nu)
    dirs = np.column_stack([np.cos(n)*np.sin(g), np.sin(n),
                            np.cos(n)*np.cos(g)])
    vox, _ = voxels.nearest(dirs)
    lt = kappa*pin.half_cot(two_theta)*np.radians(d_tth) + \
        rng.normal(0, SIGMA_L, n_peak)
    t = tof*np.exp(lt)
    vb = rng.integers(0, len(voxels.xyz), n_back)
    tb = tof*np.exp(rng.uniform(-0.15, 0.15, n_back))
    return np.concatenate([vox, vb]), np.concatenate([t, tb])


def regions_for(voxels, xyz, two_theta, tof, shape, unwrap=0.0):
    g = np.radians(two_theta)
    centre = np.array([[np.sin(g), 0.0, np.cos(g)]])
    return pin.Regions(voxels, centre, [tof], [1.0], shape, len(xyz),
                       unwrap=unwrap)


def net_of(regions, vox, t, shape):
    counts, squares = regions.accumulate([(vox, t, None)])
    return pin.net(counts, squares, regions.voxel_table, shape.n_a,
                   shape.n_t, shape.mode, shape.collar)["net"][0]


def test_tilt_is_measured_and_keeps_the_peak():
    tth, tof, kappa, n_peak = 20.0, 50000.0, 0.8, 40000
    voxels, xyz = patch(tth)
    vox, t = events(voxels, tth, tof, kappa, n_peak, 200000)
    shape = pin.Shape(SIGMA_DEG, SIGMA_L, 0.0, 4.0, 3.0)
    lost = net_of(regions_for(voxels, xyz, tth, tof, shape), vox, t, shape)
    # the ridge leaves the ellipsoid with its axes along angle and time
    assert lost < 0.8*n_peak
    for _ in range(3):
        regions = regions_for(voxels, xyz, tth, tof, shape)
        mom = regions.accumulate([(vox, t, None)], moments=True)[2]
        change, used = pin.tilt_change(np.repeat(mom, 3, axis=0),
                                       np.repeat(regions.half_cot, 3))
        assert used == 3
        shape.tilt += change
    assert abs(shape.tilt - kappa) < 0.08
    kept = net_of(regions_for(voxels, xyz, tth, tof, shape), vox, t, shape)
    assert abs(kept/n_peak - 1) < 0.03


def test_no_tilt_at_high_angle_changes_little():
    tth, tof, n_peak = 120.0, 50000.0, 20000
    voxels, xyz = patch(tth)
    vox, t = events(voxels, tth, tof, 1.0, n_peak, 50000)
    plain = pin.Shape(SIGMA_DEG, SIGMA_L, 0.0, 4.0, 3.0)
    tilted = pin.Shape(SIGMA_DEG, SIGMA_L, 0.0, 4.0, 3.0, tilt=1.0)
    a = net_of(regions_for(voxels, xyz, tth, tof, plain), vox, t, plain)
    b = net_of(regions_for(voxels, xyz, tth, tof, tilted), vox, t, tilted)
    assert abs(a/n_peak - 1) < 0.04 and abs(b/n_peak - 1) < 0.03


def test_peak_across_the_end_of_the_frame():
    """A peak at 71.3 ms: a third of it arrives after the end of the frame
    and is recorded at 0.. ms.  With unwrap the regions see one peak."""
    tth, n_peak = 90.0, 20000
    tof = li.FRAME_US - 100.0
    voxels, xyz = patch(tth)
    vox, t = events(voxels, tth, tof, 0.0, n_peak, 50000, seed=3)
    raw = np.where(t >= li.FRAME_US, t - li.FRAME_US, t)
    assert (raw < 5000).sum() > 0.2*n_peak
    shape = pin.Shape(SIGMA_DEG, SIGMA_L, 0.0, 4.0, 3.0)
    cut = net_of(regions_for(voxels, xyz, tth, tof, shape), vox, raw, shape)
    whole = net_of(regions_for(voxels, xyz, tth, tof, shape, unwrap=20000.0),
                   vox, raw, shape)
    assert cut < 0.8*n_peak
    assert abs(whole/n_peak - 1) < 0.03
    # a piece found after the end of the frame (raw 400 us) is the same peak
    piece = regions_for(voxels, xyz, tth, 400.0, shape, unwrap=20000.0)
    assert abs(piece.tof_u[0] - (400.0 + li.FRAME_US)) < 1e-6


def test_overlap_across_the_ridge():
    """Two peaks on one ridge (pieces of a reflection) overlap only when the
    tilt is taken into account."""
    tth = np.array([20.0, 20.6])
    hc = pin.half_cot(20.3)
    tof = np.array([50000.0, 50000.0*np.exp(hc*np.radians(0.6))])
    g = np.radians(tth)
    centres = np.column_stack([np.sin(g), np.zeros(2), np.cos(g)])
    lam = np.ones(2)
    plain = pin.Shape(SIGMA_DEG, SIGMA_L, 0.0, 4.0, 3.0)
    tilted = pin.Shape(SIGMA_DEG, SIGMA_L, 0.0, 4.0, 3.0, tilt=1.0)
    assert not pin.overlaps(centres, tof, plain, lam).any()
    assert pin.overlaps(centres, tof, tilted, lam).all()


def test_time_width_with_the_mosaic_term():
    """sigma_l(lambda, theta)^2 = (c0 lambda^p)^2 + (m cot theta)^2 is fitted
    back from the widths of peaks spread in lambda and 2theta."""
    rng = np.random.default_rng(4)
    lam = rng.uniform(0.6, 2.0, 120)
    tth = rng.uniform(15.0, 150.0, 120)
    true = pin.Shape(0.3, 0.004, -0.5, m=0.0012)
    sig_l = true.sigma_l(lam, tth)*np.exp(rng.normal(0, 0.03, 120))
    sig_a = np.full(120, 0.3)
    fit, used = pin.fit_shape(lam, sig_a, sig_l, pin.Shape(), tth)
    assert used == 120
    assert abs(fit.c0/0.004 - 1) < 0.1 and abs(fit.p + 0.5) < 0.15
    assert abs(fit.m/0.0012 - 1) < 0.15
    # without 2theta: the old model, no mosaic term
    old, _ = pin.fit_shape(lam, sig_a, sig_l, pin.Shape())
    assert old.m == 0.0
