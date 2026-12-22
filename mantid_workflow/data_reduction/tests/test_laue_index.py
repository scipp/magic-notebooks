"""laue_index.py on synthetic TOF Laue peaks with a known answer (numpy and
scipy only):  python -m pytest mantid_workflow/data_reduction/tests"""
import itertools
import os
import sys

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import laue_index as li  # noqa: E402

MONO = np.array([5.2, 7.9, 9.4, 90.0, 104.0, 90.0])


def make(cell, centring="P", omegas=(0.0, 30.0, 60.0), u=None, inst=None,
         mods=(), max_order=1, noise=(0.03, 0.0005), seed=1, n_max=400,
         lam_error=0.0):
    """Peaks a crystal gives on a detector covering gamma 15..165 deg, |nu|
    < 25 deg, lambda 0.7..3 A; the true model, instrument and hkl, m.
    The detector hit is taken from the true sample position (offset)."""
    rng = np.random.default_rng(seed)
    inst = inst or li.Instrument(159.4, 2000.0, -260.0)
    u = Rotation.random(random_state=seed).as_matrix() if u is None else u
    model = li.Model(cell, [u], centring=centring, mods=mods,
                     max_order=max_order)
    grid = np.array(list(itertools.product(range(-12, 13), repeat=3)))
    grid = grid[(np.abs(grid).sum(axis=1) > 0) & li.allowed(grid, centring)]
    rows = []
    for om in omegas:
        r = li.goniometer([om])[0]
        for m in model.offsets():
            v = grid + (m @ np.array(mods).reshape(-1, 3) if len(mods) else 0)
            ql = (2*np.pi*v @ model.ub().T) @ r.T
            qz = ql @ inst.beam
            ok = qz < 0
            k = -(ql**2).sum(axis=1)/(2*np.where(ok, qz, -1.0))
            lam = 2*np.pi/k
            d = (ql + k[:, None]*inst.beam)/k[:, None]
            g = np.degrees(np.arctan2(d[:, 0], d[:, 2]))
            nu = np.degrees(np.arcsin(np.clip(d[:, 1], -1, 1)))
            ok &= (lam > 0.7) & (lam < 3.0) & (np.abs(g) > 15) & \
                (np.abs(g) < 165) & (np.abs(nu) < 25)
            for i in np.nonzero(ok)[0]:
                rows.append((*d[i], lam[i], om, *grid[i], *m))
    rows = np.array(rows)
    rng.shuffle(rows)
    rows = rows[:n_max]
    d, lam, om = rows[:, :3], rows[:, 3], rows[:, 4]
    # the ray leaves the sample (at its offset) along d and hits a sphere of
    # about 1 m around the nominal position; the file knows only the hit
    radius = 1.0 + 0.2*np.abs(d[:, 1])
    s = inst.sample
    b = d @ s
    t = -b + np.sqrt(b*b - (s @ s - radius**2))
    hit = s + t[:, None]*d
    l2_true = t
    l2 = np.linalg.norm(hit, axis=1)
    gamma = np.degrees(np.arctan2(hit[:, 0], hit[:, 2]))
    nu = np.degrees(np.arctan2(hit[:, 1], np.hypot(hit[:, 0], hit[:, 2])))
    lam_seen = lam*(1 + lam_error*rng.uniform(-1, 1, len(lam)))
    tof = inst.t0 + lam_seen*(inst.l1 + s @ inst.beam + inst.t0_slope *
                              li.CONVERT + l2_true)/li.CONVERT
    gamma = gamma + rng.normal(0, noise[0], len(lam))
    nu = nu + rng.normal(0, noise[0], len(lam))
    tof = tof*(1 + rng.normal(0, noise[1], len(lam)))
    peaks = li.Peaks(gamma, nu, tof, l2, li.goniometer(om))
    return peaks, model, inst, rows[:, 5:8].astype(int), \
        rows[:, 8:].astype(int)


def same_lattice(ub1, ub2, tol=1e-3):
    """ub2 = ub1 T with T integer, unimodular."""
    t = np.linalg.solve(ub1, ub2)
    return np.allclose(t, np.rint(t), atol=tol) and \
        abs(abs(np.linalg.det(np.rint(t))) - 1) < 1e-9


def test_b_matrix_and_cell():
    assert np.allclose(li.b_matrix([4.0]*3 + [90.0]*3), np.eye(3)/4.0)
    u = Rotation.random(random_state=2).as_matrix()
    ub = u @ li.b_matrix(MONO)
    assert np.allclose(li.cell_of(ub), MONO)
    assert np.allclose(li.u_of(ub), u)
    assert li.guess_system(MONO) == "monoclinic"
    assert li.guess_system([3, 3, 5, 90, 90, 120]) == "hexagonal"
    assert np.allclose(li.cell_from("monoclinic", li.cell_free(
        "monoclinic", MONO)), MONO)


def test_goniometer_convention():
    # right-handed about +y, as SetGoniometer Axis0="omega,0,1,0,1"
    r = li.goniometer([90.0])[0]
    assert np.allclose(r @ [0, 0, 1], [1, 0, 0], atol=1e-12)


def test_observed_and_predicted_agree():
    peaks, model, inst, hkl, m = make(MONO, noise=(0, 0))
    q, lam = li.observed_q(peaks, inst)
    assign = dict(hkl=hkl, m=m, domain=np.zeros(len(hkl), int))
    assert np.allclose(q, li.hkl_vectors(model, assign), atol=1e-8)
    _, angle, dtt = li.residuals(peaks, model, inst, assign)
    assert np.nanmax(angle) < 1e-6 and np.nanmax(np.abs(dtt)) < 1e-9


def test_fft_finds_the_cell():
    peaks, model, inst, _, _ = make(MONO, n_max=300)
    q, _ = li.observed_q(peaks, li.Instrument(159.4, 2040.0, -260.0))
    ub, _ = li.find_ub_fft(q, d_max=20)
    assert (li.index(q, li.Model.from_ub(ub))["domain"] >= 0).sum() == 300
    best = li.possible_cells(ub)[0]
    assert (best["system"], best["centring"]) == ("monoclinic", "P")
    assert same_lattice(best["ub"], model.ub(), tol=0.02)


@pytest.mark.parametrize("cell, centring, system", [
    ([5.64]*3 + [90]*3, "F", "cubic"),
    ([3.3]*3 + [90]*3, "I", "cubic"),
    ([4.9, 4.9, 13.9, 90, 90, 120], "R", "rhombohedral"),
    ([3.2, 3.2, 5.2, 90, 90, 120], "P", "hexagonal"),
    ([2.89, 9.78, 12.6, 90, 90, 90], "C", "orthorhombic")])
def test_possible_cells(cell, centring, system):
    peaks, model, inst, _, _ = make(np.array(cell, float), centring,
                                    n_max=300)
    q, _ = li.observed_q(peaks, inst)
    ub, _ = li.find_ub_fft(q, d_max=20)
    best = li.possible_cells(ub)[0]
    assert (best["system"], best["centring"]) == (system, centring)
    assert np.allclose(sorted(best["cell"][:3]), sorted(cell[:3]), rtol=2e-3)


def test_fft_with_the_strongest_peaks_despite_junk():
    """Weak found peaks that are no reflection (as half of the peaks of a
    simulated Fe4O5 run with the Union detector): the FFT on the strongest
    ones still finds the C-centred cell; the UB then indexes every real
    peak and leaves the junk."""
    cell = [2.89, 9.80, 12.58, 90, 90, 90]
    peaks, model, inst, _, _ = make(np.array(cell, float), "C", n_max=300)
    q, _ = li.observed_q(peaks, inst)
    rng = np.random.default_rng(7)
    n_junk = 450
    d = rng.normal(size=(n_junk, 3))
    d /= np.linalg.norm(d, axis=1)[:, None]
    junk = d*rng.uniform(np.linalg.norm(q, axis=1).min(),
                         np.linalg.norm(q, axis=1).max(), n_junk)[:, None]
    q_all = np.vstack([q, junk])
    net = np.r_[rng.uniform(200, 5000, len(q)), rng.uniform(20, 80, n_junk)]
    ub, info = li.find_ub_fft(q_all, d_max=20, strength=net, n_strongest=200)
    assert info["peaks"] == 200
    best = li.possible_cells(ub)[0]
    assert (best["system"], best["centring"]) == ("orthorhombic", "C")
    assert np.allclose(sorted(best["cell"][:3]), sorted(cell[:3]), rtol=2e-3)
    found = li.index(q_all, li.Model.from_ub(best["ub"], centring="C"))
    assert (found["domain"][:len(q)] >= 0).all()


def test_possible_cells_of_triclinic_is_only_triclinic():
    peaks, *_ = make(np.array([5.1, 6.3, 7.7, 82, 77, 69.0]), n_max=300)
    q, _ = li.observed_q(peaks, li.Instrument(159.4, 2000.0, -260.0))
    ub, _ = li.find_ub_fft(q, d_max=20)
    assert [c["system"] for c in li.possible_cells(ub)] == ["triclinic"]


def test_orientation_from_the_cell_and_refinement():
    peaks, model, inst, _, _ = make(MONO)
    start = li.Instrument(159.4, 2040.0, -260.0)       # t0 off by 40 us
    q, _ = li.observed_q(peaks, start)
    u, n, _ = li.find_u(q, MONO, tol_r=0.03)
    assert n == len(q)
    fit, inst2, assign, rep = li.refine_and_index(
        peaks, li.Model(MONO, [u], "monoclinic"), start,
        dict(orientation=True, t0=True, cell=True))
    assert (assign["domain"] >= 0).all()
    assert abs(inst2.t0 - 2000.0) < 4*rep["esd"][rep["names"].index("t0")]
    assert np.allclose(fit.cell, MONO, atol=0.01)
    assert rep["rms_angle"] < 0.06 and rep["rms_tof"] < 0.001
    # the same lattice up to the 2/m symmetry of the cell
    ops = [np.diag(s) for s in ([1, 1, 1], [-1, 1, -1], [1, -1, 1],
                                [-1, -1, -1])]
    assert min(np.abs(fit.ub() @ o - model.ub()).max() for o in ops) < 1e-4


def test_u_from_beam_and_up():
    u = li.u_from_beam_up(MONO, [0, 0, 1], [0, 1, 0])
    b = li.b_matrix(MONO)
    beam, up = u @ b @ [0, 0, 1], u @ b @ [0, 1, 0]
    assert np.allclose(beam/np.linalg.norm(beam), [0, 0, 1])
    assert abs(up[0]) < 1e-12 and up[1] > 0


def test_l1_and_sample_offset():
    true = li.Instrument(159.1, 2010.0, -260.0,
                         sample=(0.002, -0.001, 0.003))
    peaks, model, _, _, _ = make(MONO, inst=true, noise=(0.005, 0.0001),
                                 seed=9)
    start = li.Instrument(159.4, 2000.0, -260.0)
    fit, inst2, assign, rep = li.refine_and_index(
        peaks, li.Model(MONO, model.domains, "monoclinic"), start,
        dict(orientation=True, t0=True, l1=True, sample=True))
    assert abs(inst2.l1 - 159.1) < 0.01
    assert np.allclose(inst2.sample, true.sample, atol=3e-4)
    with pytest.raises(ValueError, match="cannot both be refined"):
        li.refine(peaks, fit, start, assign, dict(cell=True, l1=True))


def test_radial_tolerance():
    # lambda off by up to 4 %: Mantid's test misses the high indices,
    # the nearest node by direction does not
    peaks, model, inst, hkl, _ = make(MONO, lam_error=0.04, seed=5)
    q, _ = li.observed_q(peaks, inst)
    plain = li.index(q, model, tol_r=0.0)
    by_direction = li.index(q, model, tol_r=0.05)
    assert (by_direction["domain"] >= 0).all()
    assert (by_direction["hkl"] == hkl).all()
    assert (plain["domain"] >= 0).sum() < 0.9*len(q)


def test_lambda_range_and_previous_pulse():
    peaks, model, inst, _, _ = make(MONO, n_max=50)
    peaks.tof[:5] = 1500.0               # below t0: the previous pulse
    q, lam = li.observed_q(peaks, inst)
    assert np.isnan(q[:5]).all() and np.isfinite(q[5:]).all()
    assert (li.index(q, model)["domain"][:5] == -1).all()
    inst.unwrap = 1600.0                 # one frame later: a real lambda
    assert np.isfinite(li.observed_q(peaks, inst)[0][:5]).all()


def test_twin_domain():
    u1 = Rotation.random(random_state=3).as_matrix()
    b = li.b_matrix(MONO)
    axis = u1 @ b @ [0, 0, 1.0]
    u2 = Rotation.from_rotvec(np.pi*axis/np.linalg.norm(axis)).as_matrix() \
        @ u1
    p1, *_ = make(MONO, u=u1, n_max=250, seed=4)
    p2, *_ = make(MONO, u=u2, n_max=150, seed=5)
    peaks = li.Peaks(*[np.concatenate([getattr(p1, k), getattr(p2, k)])
                       for k in ("gamma", "nu", "tof", "l2", "rotation")])
    inst = li.Instrument(159.4, 2000.0, -260.0)
    q, _ = li.observed_q(peaks, inst)
    u, _, _ = li.find_u(q, MONO)
    model = li.Model(MONO, [u], "monoclinic")
    rest = np.nonzero(li.index(q, model)["domain"] < 0)[0]
    assert len(rest) > 50
    model.domains.append(li.find_u(q[rest], MONO)[0])
    model, _, assign, _ = li.refine_and_index(peaks, model, inst,
                                              dict(orientation=True))
    assert (assign["domain"] >= 0).all()
    angle, uvw, hkl = li.twin_law(model.domains[0], model.domains[1],
                                  model.b)
    assert abs(angle - 180) < 0.05
    assert np.allclose(np.abs(hkl), [0, 0, 1], atol=1e-3)


def test_modulation():
    qm = np.array([0.0, 0.31, 0.5])
    peaks, model, inst, hkl, m = make(MONO, mods=[qm], n_max=500, seed=7)
    q, _ = li.observed_q(peaks, inst)
    plain = li.Model(MONO, model.domains, "monoclinic")
    found, n = li.find_modulation(q, plain, li.index(q, plain))
    assert np.allclose(np.abs(found), qm, atol=0.01) and n > 50
    plain.mods = [found + [0.0, 0.004, -0.003]]
    fit, _, assign, _ = li.refine_and_index(peaks, plain, inst,
                                            dict(orientation=True,
                                                 mods=True))
    assert np.allclose(np.abs(fit.mods[0]), qm, atol=2e-3)
    ok = assign["domain"] >= 0
    assert ok.mean() > 0.99
    seen = assign["hkl"] + assign["m"]*fit.mods[0][None, :]
    truth = hkl + m*qm[None, :]
    assert np.allclose(seen[ok], truth[ok], atol=0.02)
