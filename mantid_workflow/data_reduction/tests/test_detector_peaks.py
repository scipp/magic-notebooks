"""detector_peaks.py on synthetic data: no Mantid needed.

    python -m pytest mantid_workflow/data_reduction/tests
"""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import detector_peaks as dp  # noqa: E402


def synthetic(seed=1, n_peaks=30, shape=(120, 60, 200)):
    """A bank picture with a TOF-dependent background, a gap without voxels and
    Gaussian reflections at known positions."""
    rng = np.random.default_rng(seed)
    t = np.arange(shape[2])
    spectrum = 2.0 + 6.0*np.exp(-0.5*((t - 70)/40.0)**2)   # like a flux curve
    mean = np.broadcast_to(spectrum, shape).copy()
    covered = np.ones(shape[:2], dtype=bool)
    covered[58:62, :] = False                                # a gap
    truth = []
    while len(truth) < n_peaks:
        c = rng.uniform([5, 5, 10], [shape[0] - 5, shape[1] - 5, shape[2] - 10])
        if not covered[int(c[0]), int(c[1])] or abs(c[0] - 60) < 6:
            continue
        if any(np.linalg.norm((c - o)/[3, 3, 4]) < 3 for o in truth):
            continue
        truth.append(c)
    truth = np.array(truth)
    g, n, k = np.meshgrid(*[np.arange(s) for s in shape], indexing="ij")
    for c in truth:
        amp = rng.uniform(20, 200)
        mean += amp*np.exp(-0.5*(((g - c[0])/0.8)**2 + ((n - c[1])/0.8)**2
                                 + ((k - c[2])/1.5)**2))
    mean[~covered] = 0.0
    return rng.poisson(mean).astype(float), covered, truth


def test_finds_the_reflections_and_their_centres():
    image, covered, truth = synthetic()
    out = dp.find_peaks(image, covered, wanted=(10, 60))
    assert out["centre"].shape[1] == 3
    hits = 0
    for c in truth:
        d = np.linalg.norm((out["centre"] - c)/[1, 1, 1.5], axis=1)
        if d.min() < 0.5:
            hits += 1
    assert hits >= len(truth) - 2                    # all but very weak ones
    assert len(out["centre"]) <= len(truth) + 3      # almost no noise peaks
    assert covered[out["index"][:, 0], out["index"][:, 1]].all()   # no peak in the gap


def test_a_flat_top_is_one_peak():
    z = np.zeros((10, 10, 10))
    z[4:6, 5, 5] = 9.0                               # two equal bins
    z[1, 1, 1] = 3.0
    idx = dp.local_maxima(z, 2.0)
    assert len(idx) == 2 and tuple(idx[0]) == (4, 5, 5)


def test_background_follows_the_spectrum_and_ignores_the_gap():
    image, covered, _ = synthetic(n_peaks=0)
    level = dp.background(image, covered)
    middle = level[20:40, 20:40]
    assert middle[..., 70].mean() == pytest.approx(8.0, rel=0.05)
    assert middle[..., 190].mean() == pytest.approx(2.0, rel=0.1)
    edge = level[57, 30, 70]                         # next to the gap
    assert edge == pytest.approx(8.0, rel=0.1)


def test_pixel_map_and_projection():
    gamma = np.array([10.0, 10.1, 10.6, 11.2, np.nan])
    nu = np.array([0.0, 0.1, 0.0, -0.3, 0.0])
    flat, shape, corner = dp.pixel_map(gamma, nu, 0.5)
    assert shape[0] == 3 and flat[-1] == -1 and flat[0] == flat[1]
    counts = np.arange(10, dtype=float).reshape(5, 2)
    image = dp.project(flat, counts, shape[0]*shape[1])
    assert image.sum() == counts[:4].sum()
    assert image[flat[0]].tolist() == [2.0, 4.0]


def test_tof_edges_and_back_to_angles():
    edges = dp.tof_edges(20000.0, 90000.0, 0.004)
    assert edges[0] == 20000.0 and edges[-1] >= 90000.0
    assert np.allclose(edges[1:]/edges[:-1], 1.004)
    g, n, t = dp.to_angles([[0.0, 0.0, 0.0]], (10.0, -5.0), 0.5, edges)
    assert g[0] == 10.25 and n[0] == -4.75
    assert edges[0] < t[0] < edges[1]


def test_q_lab():
    # 90 deg in the horizontal plane, lambda = 1 A: |Q| = 2 pi sqrt(2)
    l1, l2 = 159.0, 1.0
    tof = (l1 + l2)/3.956e-3
    q, lam = dp.q_lab(np.array([90.0]), np.array([0.0]), np.array([tof]), l1,
                      np.array([l2]))
    assert lam[0] == pytest.approx(1.0)
    assert np.linalg.norm(q[0]) == pytest.approx(2*np.pi*np.sqrt(2))
    assert q[0][0] < 0 and q[0][2] > 0              # ki - kf
    q2, _ = dp.q_lab(np.array([90.0]), np.array([0.0]), np.array([tof]), l1,
                     np.array([l2]), convention="Crystallography")
    assert np.allclose(q2, -q)


def test_min_net_drops_weak_maxima():
    image, covered, truth = synthetic()
    every = dp.find_peaks(image, covered, ladder=(5.0,), wanted=(0, 10**6))
    strong = dp.find_peaks(image, covered, ladder=(5.0,), wanted=(0, 10**6),
                           min_net=150.0)
    assert len(strong["net"]) < len(every["net"])
    assert (strong["net"] >= 150.0).all()


def test_search_adds_angles():
    image, covered, _ = synthetic(n_peaks=5)
    edges = dp.tof_edges(1000.0, 1000.0*1.004**200, 0.004)
    out = dp.search(image, covered, (10.0, -5.0), 0.5, edges, wanted=(1, 50))
    assert len(out["gamma"]) == len(out["tof"]) == len(out["ig"])
    assert ((out["tof"] > 1000.0) & (out["tof"] < edges[-1])).all()
