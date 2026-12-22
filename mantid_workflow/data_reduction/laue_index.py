"""Indexing of single-crystal TOF Laue peaks found in (gamma, nu, TOF).

numpy and scipy only, shared by the NeXus window of the GUI (Index selected
peaks) and, later, magic_workflow.py.  A peak is what detector_peaks.search
gives: its direction (gamma, nu), its raw TOF and the goniometer of its run.

Conventions
-----------
* Laboratory frame of Mantid and of the GUI: z along the beam, y up, origin
  at the nominal sample position.
* Q = kf - ki (crystallography).  Mantid's default Q.convention 'Inelastic'
  has Q = ki - kf, so there the same hkl go with -UB.
* Q_sample = 2 pi U B (h + sum_j m_j q_j), Busing & Levy (1967): B upper
  triangular, in 1/A without the 2 pi, as Mantid's UB.
* Q_lab = R Q_sample, R the goniometer (rotation omega about +y, as
  magic_workflow.py's SetGoniometer Axis0="omega,0,1,0,1").
* Time of flight: t_raw (+ one frame below `unwrap`) = t0 + b lambda +
  lambda (L1 + L2)/C, i.e. lambda = C (t - t0) / (L1 + b C + L2): the t0
  slope b acts as an effective L1, as in magic_workflow.py.

What is done, and after whom
----------------------------
* GetUB without a cell: the 1D FFT search of Steller, Bolotovsky & Rossmann
  (1997), used by Mantid's FindUBUsingFFT and DIALS: real-space lattice
  vectors are the periodicities of the projections of the peaks' q on many
  directions.  The three that index the most peaks in the smallest volume
  make the basis, which is then reduced (Buerger/Niggli).
* GetUB with a cell: pairs of observed peaks matched to pairs of reciprocal
  lattice vectors by their lengths and angle, as Mantid's
  FindUBUsingLatticeParameters; each match fixes a rotation and the one that
  indexes the most peaks wins.
* Possible cells: the metric of the reduced cell tested for every Bravais
  lattice through all transformations with entries -1, 0, 1 (Le Page 1982;
  Mantid's ShowPossibleCells, NeuXtalViz).
* RefUB: least squares in what is measured - the direction and the TOF of
  every indexed peak - not in Q, so that the angular and the time errors are
  weighted for what they are (SXD2001, DIALS refine in detector space too).
  Orientation, cell (with the constraints of its crystal system), t0, L1,
  sample offset and modulation vectors can be refined; esds from the
  covariance.  The cell lengths and L1 cannot both be refined: in TOF only
  the ratio lambda = C t / L is measured, so a cell 1 % larger is the same as
  L1 + L2 1 % longer.
* Twins: more than one domain (orientation) sharing one cell; every peak is
  given to the domain that indexes it best, and flagged when more than one
  does (overlap).
* Incommensurate (e.g. magnetic) structures: up to three modulation vectors
  q_j in rlu, satellites to max_order (with or without cross terms), as
  Mantid's IndexPeaks ModVector/MaxOrder/CrossTerms; q found from the
  unindexed peaks and refined with the rest.
"""
import itertools
import time

import numpy as np
from scipy import optimize
from scipy.spatial.transform import Rotation

CONVERT = 3.9560e-3         # h/m, A m per us (magic_workflow._CONVERT)
FRAME_US = 1.0e6/14.0       # the ESS frame
TOL = 0.15                  # hkl tolerance, as Mantid's IndexPeaks
TOL_SATELLITE = 0.08
TOL_RADIAL = 0.03           # |Q| (= lambda) may be off by this, relative:
                            # in TOF Laue lambda is measured worse than the
                            # direction (pulse, t0); 0 = Mantid's test
SIGMA_ANGLE = 0.1           # deg: weight of the direction in RefUB
SIGMA_TOF = 0.003           # dt/t: weight of the time of flight

SYSTEMS = ("triclinic", "monoclinic", "orthorhombic", "tetragonal",
           "rhombohedral", "hexagonal", "cubic")
CENTRINGS = ("P", "A", "B", "C", "I", "F", "R")


# ---------------------------------------------------------------- cell --
def b_matrix(cell):
    """Busing & Levy B (1/A, no 2 pi) of a, b, c (A), alpha, beta, gamma."""
    a, b, c = cell[:3]
    al, be, ga = np.radians(cell[3:6])
    ca, cb, cg = np.cos([al, be, ga])
    sg = np.sin(ga)
    volume = a*b*c*np.sqrt(max(1 - ca*ca - cb*cb - cg*cg + 2*ca*cb*cg,
                               1e-30))
    ast = b*c*np.sin(al)/volume
    bst = a*c*np.sin(be)/volume
    cst = a*b*sg/volume
    cbs = (ca*cg - cb)/(np.sin(al)*sg)      # cos(beta*)
    cgs = (ca*cb - cg)/(np.sin(al)*np.sin(be))
    sgs = np.sqrt(max(1 - cgs*cgs, 0.0))
    sbs = np.sqrt(max(1 - cbs*cbs, 0.0))
    return np.array([[ast, bst*cgs, cst*cbs],
                     [0.0, bst*sgs, -cst*sbs*ca],
                     [0.0, 0.0, 1.0/c]])


def cell_of(ub):
    """a, b, c, alpha, beta, gamma of a UB (1/A, no 2 pi)."""
    direct = np.linalg.inv(ub)          # rows: a, b, c
    g = direct @ direct.T
    lengths = np.sqrt(np.diag(g))
    angle = lambda i, j: np.degrees(np.arccos(np.clip(  # noqa: E731
        g[i, j]/(lengths[i]*lengths[j]), -1, 1)))
    return np.array([*lengths, angle(1, 2), angle(0, 2), angle(0, 1)])


def volume_of(cell):
    ca, cb, cg = np.cos(np.radians(cell[3:6]))
    return float(np.prod(cell[:3])*np.sqrt(max(
        1 - ca*ca - cb*cb - cg*cg + 2*ca*cb*cg, 0.0)))


def u_of(ub):
    """U of a UB: UB = U B with B upper triangular, positive diagonal."""
    q, r = np.linalg.qr(ub)
    sign = np.sign(np.diag(r))
    sign[sign == 0] = 1
    return q*sign


def guess_system(cell, tol_len=0.005, tol_ang=0.2):
    """The highest crystal system the numbers of a cell already obey."""
    a, b, c, al, be, ga = cell
    eq = lambda x, y: abs(x - y) <= tol_len*max(x, y)   # noqa: E731
    ang = lambda x, y: abs(x - y) <= tol_ang            # noqa: E731
    right = ang(al, 90) and ang(be, 90) and ang(ga, 90)
    if right and eq(a, b) and eq(b, c):
        return "cubic"
    if ang(al, 90) and ang(be, 90) and ang(ga, 120) and eq(a, b):
        return "hexagonal"
    if eq(a, b) and eq(b, c) and ang(al, be) and ang(be, ga):
        return "rhombohedral"
    if right and eq(a, b):
        return "tetragonal"
    if right:
        return "orthorhombic"
    if ang(al, 90) and ang(ga, 90):
        return "monoclinic"
    return "triclinic"


def complete_cell(values, system):
    """A cell from what was typed: values = 6 numbers or None (blank);
    what the system implies fills the blanks.  None when a is missing."""
    v = list(values)
    if v[0] is None:
        return None
    a = v[0]
    if system in ("cubic", "rhombohedral"):
        v[1] = a if v[1] is None else v[1]
        v[2] = a if v[2] is None else v[2]
    if system in ("tetragonal", "hexagonal"):
        v[1] = a if v[1] is None else v[1]
    if system == "rhombohedral" and v[3] is not None:
        v[4] = v[3] if v[4] is None else v[4]
        v[5] = v[3] if v[5] is None else v[5]
    if system == "hexagonal" and v[5] is None:
        v[5] = 120.0
    if v[1] is None or v[2] is None:
        return None
    return np.array([90.0 if x is None else float(x) for x in v])


def cell_free(system, cell):
    """The independent cell parameters of a crystal system."""
    a, b, c, al, be, ga = cell
    return {"cubic": [np.mean(cell[:3])],
            "tetragonal": [0.5*(a + b), c],
            "hexagonal": [0.5*(a + b), c],
            "rhombohedral": [np.mean(cell[:3]), np.mean(cell[3:])],
            "orthorhombic": [a, b, c],
            "monoclinic": [a, b, c, be]}.get(system, list(cell))


def cell_from(system, free):
    f = list(free)
    if system == "cubic":
        return np.array([f[0]]*3 + [90.0]*3)
    if system == "tetragonal":
        return np.array([f[0], f[0], f[1], 90.0, 90.0, 90.0])
    if system == "hexagonal":
        return np.array([f[0], f[0], f[1], 90.0, 90.0, 120.0])
    if system == "rhombohedral":
        return np.array([f[0]]*3 + [f[1]]*3)
    if system == "orthorhombic":
        return np.array(f[:3] + [90.0]*3)
    if system == "monoclinic":
        return np.array(f[:3] + [90.0, f[3], 90.0])
    return np.array(f[:6], dtype=float)


def allowed(hkl, centring):
    """Reflections the centring of the lattice lets through."""
    h, k, l = np.asarray(hkl).T
    return {"P": np.ones(h.shape, bool),
            "A": (k + l) % 2 == 0, "B": (h + l) % 2 == 0,
            "C": (h + k) % 2 == 0, "I": (h + k + l) % 2 == 0,
            "F": ((h + k) % 2 == 0) & ((k + l) % 2 == 0),
            "R": (-h + k + l) % 3 == 0}.get(centring, np.ones(h.shape, bool))


# ---------------------------------------------------------- the model --
class Model:
    """What indexes the peaks: one cell, one U per domain (twins),
    modulation vectors (rlu) to max_order."""

    def __init__(self, cell, domains, system=None, centring="P", mods=(),
                 max_order=1, cross=False):
        self.cell = np.asarray(cell, dtype=float)
        self.domains = [np.asarray(u, dtype=float) for u in domains]
        self.system = system or guess_system(self.cell)
        self.centring = centring
        self.mods = [np.asarray(q, dtype=float) for q in mods]
        self.max_order = int(max_order)
        self.cross = bool(cross)

    @classmethod
    def from_ub(cls, ub, **kw):
        ub = np.asarray(ub, dtype=float)
        if np.linalg.det(ub) < 0:
            ub = -ub        # a right-handed basis (h -> -h)
        cell = cell_of(ub)
        return cls(cell, [u_of(ub)], **kw)

    def copy(self):
        return Model(self.cell.copy(), [u.copy() for u in self.domains],
                     self.system, self.centring, [q.copy() for q in self.mods],
                     self.max_order, self.cross)

    @property
    def b(self):
        return b_matrix(self.cell)

    def ub(self, domain=0):
        return self.domains[domain] @ self.b

    def offsets(self):
        """The m of every satellite (rows, one column per modulation
        vector), m = 0 first."""
        n = len(self.mods)
        if n == 0 or self.max_order < 1:
            return np.zeros((1, n), dtype=int)
        span = range(-self.max_order, self.max_order + 1)
        rows = [m for m in itertools.product(span, repeat=n)
                if any(m) and (self.cross or sum(x != 0 for x in m) == 1)]
        rows.sort(key=lambda m: (sum(abs(x) for x in m), m))
        return np.array([(0,)*n] + rows, dtype=int)

    def as_dict(self):
        return dict(cell=self.cell.tolist(), system=self.system,
                    centring=self.centring,
                    ub=[self.ub(d).tolist() for d in range(len(self.domains))],
                    u=[u.tolist() for u in self.domains],
                    mods=[q.tolist() for q in self.mods],
                    max_order=self.max_order, cross=self.cross,
                    convention="Q = kf - ki = 2 pi R U B (hkl + m q); "
                               "Mantid Q.convention=Inelastic: use -UB")

    @classmethod
    def from_dict(cls, d):
        domains = d.get("u") or [u_of(np.array(ub)) for ub in d["ub"]]
        return cls(d["cell"], domains, d.get("system"),
                   d.get("centring", "P"), d.get("mods", ()),
                   d.get("max_order", 1), d.get("cross", False))


# ---------------------------------------------------- the instrument --
class Instrument:
    """What turns (gamma, nu, raw TOF) into Q: the flight path, t0, the
    sample offset (m) from the nominal sample position and the direction of
    the incident beam (from the source to the sample; the MAGiC moderator
    sits 0.67 m above the beam axis of the sample, a 0.24 deg tilt)."""

    def __init__(self, l1, t0=0.0, t0_slope=0.0, sample=(0.0, 0.0, 0.0),
                 unwrap=0.0, beam=(0.0, 0.0, 1.0), lam_range=(0.0, np.inf)):
        self.l1 = float(l1)
        self.t0 = float(t0)
        self.t0_slope = float(t0_slope)
        self.sample = np.asarray(sample, dtype=float)
        self.unwrap = float(unwrap)
        beam = np.asarray(beam, dtype=float)
        self.beam = beam/np.linalg.norm(beam)   # source -> sample, as Mantid
        # peaks whose lambda falls outside are not used (q = NaN): a raw TOF
        # below t0 (lambda < 0) is the previous pulse, not a reflection
        self.lam_range = (float(lam_range[0]), float(lam_range[1]))

    def copy(self):
        return Instrument(self.l1, self.t0, self.t0_slope, self.sample.copy(),
                          self.unwrap, self.beam.copy(), self.lam_range)

    def as_dict(self):
        return dict(l1=self.l1, t0=self.t0, t0_slope=self.t0_slope,
                    sample=self.sample.tolist(), unwrap=self.unwrap,
                    beam=self.beam.tolist(), lam_range=list(self.lam_range))


def goniometer(omega, axis=(0.0, 1.0, 0.0)):
    """R (n, 3, 3) of a rotation by omega (deg) about axis, right-handed."""
    omega = np.atleast_1d(np.asarray(omega, dtype=float))
    rotvec = np.radians(omega)[:, None]*np.asarray(axis, float)[None, :] \
        / np.linalg.norm(axis)
    return Rotation.from_rotvec(rotvec).as_matrix()


class Peaks:
    """Observed peaks: direction (gamma, nu deg) from the nominal sample
    position, raw TOF (us), L2 (m) along that direction, goniometer R."""

    def __init__(self, gamma, nu, tof, l2, rotation, weight=None):
        self.gamma = np.asarray(gamma, dtype=float)
        self.nu = np.asarray(nu, dtype=float)
        self.tof = np.asarray(tof, dtype=float)
        self.l2 = np.broadcast_to(np.asarray(l2, dtype=float),
                                  self.tof.shape).copy()
        r = np.asarray(rotation, dtype=float)
        self.rotation = np.broadcast_to(r, self.tof.shape + (3, 3)).copy() \
            if r.ndim == 2 else r
        self.weight = np.ones(self.tof.shape) if weight is None else \
            np.asarray(weight, dtype=float)
        g, n = np.radians(self.gamma), np.radians(self.nu)
        self.direction = np.column_stack([np.cos(n)*np.sin(g), np.sin(n),
                                          np.cos(n)*np.cos(g)])
        self.position = self.l2[:, None]*self.direction

    def __len__(self):
        return len(self.tof)

    def subset(self, rows):
        rows = np.asarray(rows)
        return Peaks(self.gamma[rows], self.nu[rows], self.tof[rows],
                     self.l2[rows], self.rotation[rows], self.weight[rows])


def _geometry(peaks, inst):
    """Observed direction, L2 and the total flight path of each peak."""
    rel = peaks.position - inst.sample
    l2 = np.linalg.norm(rel, axis=1)
    path = inst.l1 + inst.sample @ inst.beam + l2 + inst.t0_slope*CONVERT
    return rel/l2[:, None], l2, path


def flight_time(peaks, inst):
    t = peaks.tof.copy()
    if inst.unwrap > 0:
        t[t < inst.unwrap] += FRAME_US
    return t


def observed_q(peaks, inst):
    """Q_sample (1/A, with 2 pi) and lambda (A) of each peak; NaN for the
    peaks whose lambda is <= 0 or outside inst.lam_range."""
    d, _, path = _geometry(peaks, inst)
    lam = CONVERT*(flight_time(peaks, inst) - inst.t0)/path
    use = (lam > 0) & (lam >= inst.lam_range[0]) & (lam <= inst.lam_range[1])
    k = np.where(use, 2.0*np.pi/np.where(use, lam, 1.0), np.nan)
    q_lab = k[:, None]*(d - inst.beam)
    return np.einsum("nji,nj->ni", peaks.rotation, q_lab), lam


def predict(peaks, inst, q_sample):
    """Direction, TOF and lambda the reflections q_sample (1/A, with 2 pi,
    one per peak) would have; valid = False where no wavelength reaches."""
    q = np.einsum("nij,nj->ni", peaks.rotation, q_sample)
    qz = q @ inst.beam                  # |k beam + Q| = k: 2 k Qz + Q^2 = 0
    valid = qz < -1e-9
    k = np.where(valid, -(q*q).sum(axis=1)/(2.0*np.where(valid, qz, -1.0)),
                 np.nan)
    kf = q + k[:, None]*inst.beam
    d = kf/k[:, None]
    lam = 2.0*np.pi/k
    _, _, path = _geometry(peaks, inst)
    tof = inst.t0 + lam*path/CONVERT
    return d, tof, lam, valid


# -------------------------------------------------------------- index --
def nearest(frac, metric, tol=TOL, tol_r=TOL_RADIAL, shift=None):
    """The lattice node each observed frac (..., 3, rlu) belongs to.

    tol_r > 0 (TOF Laue): the node nearest BY DIRECTION.  What is measured
    worst is lambda, i.e. |Q|; so frac is first scaled to the length of the
    node (metric G* = B^T B gives the lengths) and must then lie within tol
    of it in every index, while |Q| may differ by tol_r (relative).
    Candidates: the nodes nearest to frac (1 + e) for e in [-tol_r, tol_r].
    tol_r = 0: Mantid's test, every |h - round(h)| <= tol.
    shift: the satellite offset m.q (rlu) the node has on top of hkl.
    Returns hkl (..., 3) int, dev (..., the largest index deviation), the
    radial deviation (...), ok (...)."""
    frac = np.asarray(frac, dtype=float)
    shift = np.zeros(3) if shift is None else np.asarray(shift, float)
    if tol_r <= 0:
        hkl = np.rint(frac - shift)
        dev = np.abs(frac - shift - hkl).max(axis=-1)
        ok = (dev <= tol) & (np.abs(hkl).sum(axis=-1) > 0)
        return hkl.astype(int), dev, np.zeros(dev.shape), ok
    steps = max(3, 2*int(np.ceil(tol_r/0.005)) + 1)
    scale = 1.0 + np.linspace(-tol_r, tol_r, steps)
    cand = np.rint(frac[..., None, :]*scale[:, None] - shift)  # (..., s, 3)
    node = cand + shift
    length = lambda v: np.sqrt(np.einsum("...i,ij,...j->...", v, metric,  # noqa: E731
                                         v))
    ratio = length(frac)[..., None]/np.maximum(length(node), 1e-12)
    with np.errstate(invalid="ignore", divide="ignore"):
        dev = np.abs(frac[..., None, :]/ratio[..., None] - node).max(axis=-1)
    radial = np.abs(ratio - 1.0)
    ok = (dev <= tol) & (radial <= tol_r) & (np.abs(cand).sum(axis=-1) > 0)
    score = np.where(ok, dev + 0.1*radial/max(tol_r, 1e-12)*tol, np.inf)
    pick = np.argmin(score, axis=-1)
    take = lambda a: np.take_along_axis(a, pick[..., None], -1)[..., 0]  # noqa: E731
    hkl = np.take_along_axis(cand, pick[..., None, None], -2)[..., 0, :]
    return hkl.astype(int), take(dev), take(radial), take(ok)


def index(q, model, tol=TOL, tol_sat=TOL_SATELLITE, tol_r=None):
    """hkl (and m) of every q (1/A, with 2 pi) for every domain.

    A main reflection is indexed when nearest() accepts it with tol; when
    it is not, the satellites (m != 0) are tried with tol_sat.  Each peak
    goes to the domain (and m) that indexes it with the smallest deviation.
    tol_r: the relative |Q| tolerance of nearest() (None: TOL_RADIAL).
    Returns dict(hkl (n,3) int, m (n, n_mods) int, domain (n) -1 = not
    indexed, dev (n), radial (n), frac (n,3) of the chosen domain, overlap
    (n) bool)."""
    tol_r = TOL_RADIAL if tol_r is None else tol_r
    q = np.asarray(q, dtype=float).reshape(-1, 3)
    q = np.where(np.isfinite(q).all(axis=1)[:, None], q, 0.0)  # not used
    n = len(q)
    offsets = model.offsets()
    mods = np.array(model.mods).reshape(-1, 3)
    metric = model.b.T @ model.b
    best = np.full(n, np.inf)
    out = dict(hkl=np.zeros((n, 3), int), m=np.zeros((n, len(model.mods)),
                                                     int),
               domain=np.full(n, -1), dev=np.full(n, np.nan),
               radial=np.full(n, np.nan), frac=np.full((n, 3), np.nan),
               overlap=np.zeros(n, bool))
    main_hits = np.zeros(n, int)
    for dom in range(len(model.domains)):
        frac = (q/(2.0*np.pi)) @ np.linalg.inv(model.ub(dom)).T
        for row, m in enumerate(offsets):
            shift = m @ mods if len(m) else np.zeros(3)
            hkl, dev, radial, ok = nearest(frac, metric, tol if row == 0
                                           else tol_sat, tol_r, shift)
            if row == 0:
                main_hits += ok
            # a main reflection beats any satellite; then the smaller dev
            score = dev + (0.0 if row == 0 else 1.0)
            take = ok & (score < best)
            best[take] = score[take]
            out["hkl"][take] = hkl[take]
            if len(m):
                out["m"][take] = m
            out["domain"][take] = dom
            out["dev"][take] = dev[take]
            out["radial"][take] = radial[take]
            out["frac"][take] = frac[take]
    out["overlap"] = main_hits > 1
    return out


def hkl_vectors(model, assign):
    """Q_sample (with 2 pi) of the assigned (hkl, m, domain) of each peak."""
    hkl = assign["hkl"].astype(float)
    if model.mods:
        hkl = hkl + assign["m"] @ np.array(model.mods)
    out = np.zeros(hkl.shape)
    for dom in range(len(model.domains)):
        rows = assign["domain"] == dom
        out[rows] = 2.0*np.pi*hkl[rows] @ model.ub(dom).T
    return out


# ------------------------------------------------------ reduced cells --
def reduce_direct(direct):
    """A reduced (Buerger, with Niggli's signs) basis of the lattice whose
    direct basis vectors are the rows of `direct`; right-handed."""
    d = np.array(direct, dtype=float)
    for _ in range(100):            # pairwise (Gauss) reduction
        changed = False
        for i in range(3):
            for j in range(3):
                if i != j:
                    mu = np.rint(d[i] @ d[j]/(d[j] @ d[j]))
                    if mu:
                        d[i] -= mu*d[j]
                        changed = True
        if not changed:
            break
    span = np.arange(-2, 3)
    combos = np.array(list(itertools.product(span, repeat=3)))
    combos = combos[np.abs(combos).sum(axis=1) > 0]
    vectors = combos @ d
    order = np.argsort(np.round(np.linalg.norm(vectors, axis=1), 9),
                       kind="stable")
    chosen = []
    for i in order:             # successive minima
        trial = chosen + [vectors[i]]
        if len(trial) == 2 and np.linalg.norm(np.cross(*trial)) < \
                1e-6*np.linalg.norm(trial[0])*np.linalg.norm(trial[1]):
            continue
        if len(trial) == 3 and abs(np.linalg.det(np.array(trial))) < \
                1e-6*np.prod([np.linalg.norm(t) for t in trial]):
            continue
        chosen = trial
        if len(chosen) == 3:
            break
    new = np.array(chosen)
    if abs(abs(np.linalg.det(new)) - abs(np.linalg.det(d))) > \
            1e-6*abs(np.linalg.det(d)):
        new = d                 # successive minima: not a basis here
    if np.linalg.det(new) < 0:
        new = -new
    for flips in ((1, 1, 1), (-1, -1, 1), (-1, 1, -1), (1, -1, -1)):
        trial = new*np.array(flips, dtype=float)[:, None]
        a, b, c = trial
        cosines = np.array([b @ c/np.linalg.norm(b)/np.linalg.norm(c),
                            a @ c/np.linalg.norm(a)/np.linalg.norm(c),
                            a @ b/np.linalg.norm(a)/np.linalg.norm(b)])
        if (cosines > 1e-9).all() or (cosines <= 1e-9).all():
            return trial
    return new


def reduce_ub(ub):
    """The same lattice on a reduced cell; also the matrix T (h' = T h)."""
    direct = np.linalg.inv(ub)
    new = reduce_direct(direct)
    t = np.rint(new @ np.linalg.inv(direct)).astype(int)
    return np.linalg.inv(t.astype(float) @ direct), t


_RANK = {s: i for i, s in enumerate(SYSTEMS)}
_CENTRINGS_OF = {"cubic": "PIF", "hexagonal": "P", "rhombohedral": "R",
                 "tetragonal": "PI", "orthorhombic": "PABCIF",
                 "monoclinic": "PABCI", "triclinic": "P"}


def _centring(t):
    """Centring of the lattice in the cell of rows t @ basis: the lattice
    points (the old basis vectors, rows of t^-1) modulo 1."""
    inv = np.linalg.inv(t)
    det = int(round(abs(np.linalg.det(t))))
    points = set()
    for c in itertools.product(range(max(det, 1)), repeat=3):
        p = np.mod(np.array(c) @ inv, 1.0)
        p[np.isclose(p, 1.0, atol=1e-6)] = 0.0
        points.add(tuple(np.round(p, 4)))
    points.discard((0.0, 0.0, 0.0))
    half = {(0.0, 0.5, 0.5): "A", (0.5, 0.0, 0.5): "B", (0.5, 0.5, 0.0): "C",
            (0.5, 0.5, 0.5): "I"}
    if not points:
        return "P"
    if len(points) == 1 and next(iter(points)) in half:
        return half[next(iter(points))]
    if points == {(0.0, 0.5, 0.5), (0.5, 0.0, 0.5), (0.5, 0.5, 0.0)}:
        return "F"
    if points in ({(0.6667, 0.3333, 0.3333), (0.3333, 0.6667, 0.6667)},):
        return "R"
    return "?"


def _transforms(direct, n_short=120):
    """Integer matrices T (rows: new basis vectors in the reduced basis) of
    every cell of the lattice whose vectors are among its n_short shortest
    (indices up to 3, none a multiple of another) and whose volume is 1 to
    4 reduced cells (primitive to F-centred).  The conventional vectors of
    a cell are short lattice vectors, so this finds the R cell of a
    rhombohedral lattice (c = 3 r1 - 2 a1 - a2) that entries of +-1, +-2
    would miss."""
    span = np.array(list(itertools.product(range(-3, 4), repeat=3)))
    span = span[np.gcd.reduce(np.abs(span), axis=1) == 1]
    length = np.linalg.norm(span @ direct, axis=1)
    rows = span[np.argsort(length, kind="stable")[:n_short]]
    n = len(rows)
    i, j = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
    i, j = i.ravel(), j.ravel()
    cross = np.cross(rows[i], rows[j])
    keep = cross.any(axis=1)
    i, j, cross = i[keep], j[keep], cross[keep]
    det = cross @ rows.T                        # r3 . (r1 x r2)
    p, k = np.nonzero((det >= 1) & (det <= 4))
    mats = np.stack([rows[i[p]], rows[j[p]], rows[k]], axis=1)
    return mats.astype(float), det[p, k]


def possible_cells(ub, tol_len=0.02, tol_ang=1.0):
    """Every conventional cell the lattice of ub can be read as, within a
    relative length tolerance and an angle tolerance (deg): a list of
    dicts (system, centring, cell, error_len, error_ang, ub, t), the most
    symmetric first.  ub' = ub t^-1, h' = t h."""
    red_ub, t_red = reduce_ub(ub)
    direct = np.linalg.inv(red_ub)
    entries, det = _transforms(direct)
    rows = entries @ direct                       # (k, 3, 3) new a, b, c
    g = rows @ np.transpose(rows, (0, 2, 1))
    lengths = np.sqrt(np.einsum("kii->ki", g))
    cosang = np.stack([g[:, 1, 2]/(lengths[:, 1]*lengths[:, 2]),
                       g[:, 0, 2]/(lengths[:, 0]*lengths[:, 2]),
                       g[:, 0, 1]/(lengths[:, 0]*lengths[:, 1])], axis=1)
    angles = np.degrees(np.arccos(np.clip(cosang, -1, 1)))
    a, b, c = lengths.T
    al, be, ga = angles.T
    rel = lambda x, y: np.abs(x - y)/np.maximum(x, y)   # noqa: E731
    d90 = np.abs(angles - 90.0)
    tests = {
        "cubic": (np.maximum.reduce([rel(a, b), rel(b, c), rel(a, c)]),
                  d90.max(axis=1)),
        "hexagonal": (rel(a, b), np.maximum.reduce(
            [np.abs(al - 90), np.abs(be - 90), np.abs(ga - 120)])),
        "rhombohedral": (rel(a, b), np.maximum.reduce(
            [np.abs(al - 90), np.abs(be - 90), np.abs(ga - 120)])),
        "tetragonal": (rel(a, b), d90.max(axis=1)),
        "orthorhombic": (np.zeros(len(a)), d90.max(axis=1)),
        # beta of a conventional monoclinic cell lies in 90 .. 120 (a and
        # c the shortest in their plane): a larger one is the same lattice
        # on a needlessly oblique cell, and lets chance matches in
        "monoclinic": (np.zeros(len(a)), np.maximum.reduce(
            [np.abs(al - 90), np.abs(ga - 90),
             np.where(np.abs(be - 90) <= 30.5, 0.0, 99.0)])),
    }
    volume0 = abs(np.linalg.det(direct))
    found = {}
    for system, (e_len, e_ang) in tests.items():
        ok = np.nonzero((e_len <= tol_len) & (e_ang <= tol_ang))[0]
        if ok.size == 0:
            continue
        # the smallest cell first, then the best fit, then (monoclinic)
        # beta nearest 90 and above it
        extra = np.abs(be[ok] - 90.0) if system == "monoclinic" else 0.0
        score = det[ok]*1e3 + e_len[ok]*100 + e_ang[ok] + 1e-3*extra + \
            (1e-4*(be[ok] < 90) if system == "monoclinic" else 0.0)
        smallest = None
        for k in ok[np.argsort(score, kind="stable")]:
            if smallest is not None and det[k] > smallest:
                break           # a larger cell of the same system: a P
                                # lattice described as centred, not wanted
            centring = _centring(entries[k])
            if centring not in _CENTRINGS_OF[system]:
                continue
            key = (system, centring)
            if key in found:
                continue
            smallest = det[k]
            t = np.rint(entries[k]).astype(int)
            new_ub = red_ub @ np.linalg.inv(t)
            cell = cell_of(new_ub)
            found[key] = dict(system=system, centring=centring, cell=cell,
                              error_len=float(e_len[k]),
                              error_ang=float(e_ang[k]), ub=new_ub,
                              t=(t @ t_red).astype(int),
                              volume=volume_of(cell),
                              n_cells=float(volume_of(cell)/volume0))
    found[("triclinic", "P")] = dict(
        system="triclinic", centring="P", cell=cell_of(red_ub), error_len=0.0,
        error_ang=0.0, ub=red_ub, t=t_red, volume=volume0, n_cells=1.0)
    return sorted(found.values(), key=lambda f: (-_RANK[f["system"]],
                                                 f["error_ang"]
                                                 + 100*f["error_len"]))


# ----------------------------------------------------- GetUB, no cell --
def _directions(step_deg):
    """Unit vectors on a half sphere (Fibonacci), about step_deg apart."""
    n = int(2.0*np.pi/np.radians(step_deg)**2)
    i = np.arange(n) + 0.5
    z = i/n                                    # cos(theta) in (0, 1)
    phi = np.pi*(1 + 5**0.5)*i
    r = np.sqrt(1 - z*z)
    return np.column_stack([r*np.cos(phi), r*np.sin(phi), z])


def _refine_vector(q, t, tol, rounds=4):
    """A real-space vector t (A) fitted so that q.t is integer for the
    peaks it indexes; returns t and the mask of those peaks."""
    for _ in range(rounds):
        h = q @ t
        ok = np.abs(h - np.rint(h)) <= tol
        if ok.sum() < 3:
            break
        t = np.linalg.lstsq(q[ok], np.rint(h[ok]), rcond=None)[0]
    h = q @ t
    return t, np.abs(h - np.rint(h)) <= tol


FFT_STRONGEST = 200             # GetUB without a cell: peaks searched


def find_ub_fft(q, d_min=2.5, d_max=30.0, tol=TOL, step_deg=1.2,
                n_vectors=30, strength=None, n_strongest=None):
    """UB (1/A, no 2 pi) of a lattice that indexes most of q (1/A, with
    2 pi), no cell assumed; reduced.  Returns (ub, info).

    strength, n_strongest: search with the n_strongest peaks of largest
    strength (e.g. net counts) only.  CHANGED (22 Dec 2026): weak found
    peaks that are no reflection of the crystal (background at the
    threshold; with the Union detector, reflections scattered by the Al of
    the blades) were half of the 1800 peaks of a simulated Fe4O5 run and
    made the FFT find a 7x larger triclinic cell; the 50-800 strongest
    gave the right one.  Index all peaks with the UB afterwards."""
    started = time.time()
    q = np.asarray(q, dtype=float)/(2.0*np.pi)
    finite = np.isfinite(q).all(axis=1)
    if strength is not None and n_strongest and \
            finite.sum() > n_strongest:
        s = np.where(finite, np.asarray(strength, dtype=float), -np.inf)
        keep = np.zeros(len(q), bool)
        keep[np.argsort(-s, kind="stable")[:int(n_strongest)]] = True
        finite &= keep
    q = q[finite]
    if len(q) < 4:
        raise ValueError("at least 4 peaks are needed to find a lattice")
    dirs = _directions(step_deg)
    x = q @ dirs.T                              # (n, n_dirs)
    x_max = float(np.abs(x).max()) + 1e-9
    delta = 1.0/(4.0*d_max)                     # bin: Nyquist at 2 d_max
    n_bins = int(np.ceil(2*x_max/delta)) + 1
    n_fft = 1 << int(np.ceil(np.log2(4*n_bins)))
    cells = np.floor((x + x_max)/delta).astype(np.int64)
    flat = (np.arange(len(dirs))[None, :]*n_bins + cells).ravel()
    hist = np.bincount(flat, minlength=len(dirs)*n_bins).reshape(
        len(dirs), n_bins).astype(np.float32)
    mag = np.abs(np.fft.rfft(hist, n=n_fft, axis=1))
    freq = np.arange(mag.shape[1])/(n_fft*delta)    # = d, A
    band = (freq >= d_min) & (freq <= d_max)
    lo, hi = np.nonzero(band)[0][[0, -1]]
    sub = mag[:, lo:hi + 1]/len(q)
    top = sub.max(axis=1)
    local = np.zeros(sub.shape, bool)
    local[:, 1:-1] = (sub[:, 1:-1] >= sub[:, :-2]) & \
        (sub[:, 1:-1] >= sub[:, 2:])
    strong = local & (sub >= 0.7*top[:, None])
    first = np.argmax(strong, axis=1)           # the shortest strong period
    has = strong.any(axis=1)
    k = np.clip(first, 1, sub.shape[1] - 2)
    y0, y1, y2 = (sub[np.arange(len(k)), k + j] for j in (-1, 0, 1))
    shift = 0.5*(y0 - y2)/np.where(np.abs(y0 - 2*y1 + y2) > 1e-12,
                                   y0 - 2*y1 + y2, 1.0)
    length = freq[lo + k] + np.clip(shift, -0.5, 0.5)*(freq[1] - freq[0])
    order = np.argsort(-np.where(has, top, -1.0), kind="stable")
    kept = []
    for i in order[:max(400, 4*n_vectors)]:
        if not has[i] or top[i] < 0.3*top[order[0]]:
            break
        t = dirs[i]*length[i]
        if any(abs(abs(t @ s)/(np.linalg.norm(t)*np.linalg.norm(s)) - 1)
               < 1e-3 and abs(np.linalg.norm(t)/np.linalg.norm(s) - 1) < 0.05
               for s in kept):
            continue
        kept.append(t)
        if len(kept) >= 3*n_vectors:
            break
    vectors, masks = [], []
    for t in kept:
        t, ok = _refine_vector(q, t, tol)
        if ok.sum() < 3 or np.linalg.norm(t) < 0.5*d_min:
            continue
        if any(abs(abs(t @ s)/(np.linalg.norm(t)*np.linalg.norm(s)) - 1)
               < 2e-4 and abs(np.linalg.norm(t)/np.linalg.norm(s) - 1) < 0.01
               for s in vectors):
            continue
        vectors.append(t)
        masks.append(ok)
    if len(vectors) < 3:
        raise ValueError("fewer than 3 lattice vectors found (try a larger "
                         "d max, or more peaks)")
    counts = np.array([m.sum() for m in masks])
    pick = np.lexsort((np.linalg.norm(vectors, axis=1), -counts))[:n_vectors]
    vectors = np.array(vectors)[pick]
    masks = np.array(masks)[pick]
    best = None
    for i, j, k in itertools.combinations(range(len(vectors)), 3):
        basis = vectors[[i, j, k]]
        vol = abs(np.linalg.det(basis))
        if vol < 0.05*np.prod(np.linalg.norm(basis, axis=1)):
            continue
        n_ok = int((masks[i] & masks[j] & masks[k]).sum())
        key = (n_ok, -vol)
        if best is None or key > best[0]:
            best = (key, basis)
    if best is None:
        raise ValueError("no three independent lattice vectors")
    direct = best[1]
    for _ in range(4):          # the basis fitted to what it indexes
        h = q @ direct.T
        ok = (np.abs(h - np.rint(h)) <= tol).all(axis=1)
        if ok.sum() < 4:
            break
        direct = np.linalg.lstsq(q[ok], np.rint(h[ok]), rcond=None)[0].T
    ub, _ = reduce_ub(np.linalg.inv(direct))
    return ub, dict(directions=len(dirs), vectors=len(vectors),
                    peaks=len(q), seconds=time.time() - started)


# --------------------------------------------------- GetUB, with cell --
def _frames(a, b):
    """Orthonormal frames (n, 3, 3), columns: a, a x b x a, a x b."""
    e1 = a/np.linalg.norm(a, axis=-1, keepdims=True)
    e3 = np.cross(a, b)
    e3 /= np.linalg.norm(e3, axis=-1, keepdims=True)
    e2 = np.cross(e3, e1)
    return np.stack([e1, e2, e3], axis=-1)


def _score(q, b, us, tol, tol_r=TOL_RADIAL):
    """Number of q (1/A, with 2 pi) each U of us (k, 3, 3) indexes."""
    inv = np.linalg.inv(us @ b)                       # (k, 3, 3)
    frac = np.einsum("kij,nj->kni", inv, q/(2.0*np.pi))
    return nearest(frac, b.T @ b, tol, tol_r)[3].sum(axis=1)


def find_u(q, cell, centring="P", tol=TOL, len_tol=0.03, angle_tol=1.5,
           order=None, n_seed=14, max_trials=20000, enough=0.95,
           tol_r=TOL_RADIAL):
    """U for a known cell: returns (U, n_indexed, info).

    Seeds: among the 40 first peaks of `order` (strongest first), the
    n_seed with the smallest |Q|.  Every pair of seeds is matched to pairs
    of allowed reflections with the same lengths (len_tol, relative) and
    angle (angle_tol, deg); each match gives a U, scored on all peaks."""
    started = time.time()
    q = np.asarray(q, dtype=float)
    b = b_matrix(cell)
    order = np.arange(len(q)) if order is None else np.asarray(order)
    finite = np.isfinite(q).all(axis=1)
    order = order[finite[order]]
    q = np.where(finite[:, None], q, 0.0)        # zero: never indexed
    q_eval = q[order[:300]]     # candidates judged on the strongest peaks
    pool = order[:40]
    seeds = pool[np.argsort(np.linalg.norm(q[pool], axis=1))][:n_seed]
    if len(seeds) < 2:
        raise ValueError("at least 2 peaks are needed")
    q_top = np.linalg.norm(q[seeds], axis=1).max()*(1 + 2*len_tol)
    lim = np.ceil(q_top/(2*np.pi)*np.array(cell[:3])).astype(int) + 1
    grid = np.array(list(itertools.product(*[range(-m, m + 1)
                                             for m in lim])))
    grid = grid[(np.abs(grid).sum(axis=1) > 0) & allowed(grid, centring)]
    ref = 2.0*np.pi*grid @ b.T
    ref_len = np.linalg.norm(ref, axis=1)
    keep = ref_len <= q_top
    ref, ref_len = ref[keep], ref_len[keep]
    best = (-1, None)
    tried = 0
    pairs = sorted(itertools.combinations(range(len(seeds)), 2),
                   key=lambda p: p[0] + p[1])
    for i, j in pairs:
        qi, qj = q[seeds[i]], q[seeds[j]]
        li, lj = np.linalg.norm(qi), np.linalg.norm(qj)
        cos_obs = qi @ qj/(li*lj)
        if abs(cos_obs) > np.cos(np.radians(5.0)):
            continue                    # nearly parallel: no rotation
        ci = np.nonzero(np.abs(ref_len/li - 1) <= len_tol)[0]
        cj = np.nonzero(np.abs(ref_len/lj - 1) <= len_tol)[0]
        if not len(ci) or not len(cj):
            continue
        cos_ref = (ref[ci] @ ref[cj].T)/np.outer(ref_len[ci], ref_len[cj])
        ii, jj = np.nonzero(np.abs(np.degrees(np.arccos(np.clip(
            cos_ref, -1, 1))) - np.degrees(np.arccos(cos_obs))) <= angle_tol)
        if not len(ii):
            continue
        ra, rb = ref[ci[ii]], ref[cj[jj]]
        f_obs = _frames(qi[None, :], qj[None, :])[0]
        us = f_obs[None] @ np.transpose(_frames(ra, rb), (0, 2, 1))
        us = us[:max(1, max_trials - tried)]
        tried += len(us)
        for start in range(0, len(us), 500):
            chunk = us[start:start + 500]
            score = _score(q_eval, b, chunk, tol, tol_r)
            k = int(np.argmax(score))
            if score[k] > best[0]:
                best = (int(score[k]), chunk[k])
        if best[0] >= enough*len(q_eval) or tried >= max_trials:
            break
    if best[1] is None:
        raise ValueError("no pair of peaks matches the cell (check the "
                         "cell, t0 and L1, or widen the tolerances)")
    n_all = int(_score(q[finite], b, best[1][None], tol, tol_r)[0])
    return best[1], n_all, dict(trials=tried, seeds=len(seeds),
                                  reflections=len(ref),
                                  seconds=time.time() - started)


def u_from_beam_up(cell, hkl_beam, hkl_up):
    """U with the reciprocal vector hkl_beam along +z (the beam) and hkl_up
    in the y-z plane towards +y, at goniometer zero."""
    b = b_matrix(cell)
    zb = b @ np.asarray(hkl_beam, dtype=float)
    yb = b @ np.asarray(hkl_up, dtype=float)
    crystal = _frames(zb[None], yb[None])[0]        # columns: z, y', x
    lab = np.array([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]]).T
    lab[:, 2] = np.cross(lab[:, 0], lab[:, 1])
    return lab @ crystal.T


# --------------------------------------------------------- modulation --
def find_modulation(q, model, assign, tol=TOL, step=0.02, domain=0):
    """A modulation vector (rlu) from the peaks not indexed as main
    reflections: their offsets from the nearest node (and the opposite
    ones, satellites come in +-q pairs) pile up at q.  Returns (q, n)."""
    q = np.asarray(q, dtype=float)
    frac = (q/(2.0*np.pi)) @ np.linalg.inv(model.ub(domain)).T
    delta = frac - np.rint(frac)
    off = np.abs(delta).max(axis=1) > tol
    if assign is not None:
        off &= ~((assign["domain"] >= 0) & ~assign["m"].any(axis=1)
                 if assign["m"].size else assign["domain"] >= 0)
    pts = np.concatenate([delta[off], -delta[off]])
    if len(pts) < 2:
        raise ValueError("no peaks off the lattice to find q from")
    n = int(round(1.0/step))
    cell = np.clip(np.floor((pts + 0.5)/step).astype(int), 0, n - 1)
    flat = (cell[:, 0]*n + cell[:, 1])*n + cell[:, 2]
    counts = np.bincount(flat, minlength=n**3).reshape(n, n, n)
    from scipy import ndimage
    smooth = ndimage.uniform_filter(counts.astype(float), 3, mode="wrap")
    centre = (np.array(np.unravel_index(np.argmax(smooth), smooth.shape))
              + 0.5)*step - 0.5
    near = np.abs(pts - centre).max(axis=1) <= 2*step
    found = pts[near].mean(axis=0)
    if found[np.argmax(np.abs(found))] < 0:
        found = -found
    return found, int(near.sum())


# ------------------------------------------------------------- RefUB --
FLAGS = ("orientation", "cell", "t0", "l1", "sample", "mods")


def _pack(model, inst, flags):
    names, values = [], []
    if flags.get("orientation", True):
        for d in range(len(model.domains)):
            names += ["rot%d_%s" % (d + 1, a) for a in "xyz"]
            values += [0.0, 0.0, 0.0]
    if flags.get("cell"):
        free = cell_free(model.system, model.cell)
        names += ["cell%d" % i for i in range(len(free))]
        values += list(free)
    if flags.get("t0"):
        names.append("t0")
        values.append(inst.t0)
    if flags.get("l1"):
        names.append("l1")
        values.append(inst.l1)
    if flags.get("sample"):
        names += ["sample_x", "sample_y", "sample_z"]
        values += list(inst.sample)
    if flags.get("mods"):
        for j, qm in enumerate(model.mods):
            names += ["q%d_%s" % (j + 1, a) for a in "hkl"]
            values += list(qm)
    return names, np.array(values, dtype=float)


def _unpack(x, names, model, inst):
    m, i = model.copy(), inst.copy()
    values = dict(zip(names, x))
    for d in range(len(m.domains)):
        key = "rot%d_x" % (d + 1)
        if key in values:
            rv = [values["rot%d_%s" % (d + 1, a)] for a in "xyz"]
            m.domains[d] = Rotation.from_rotvec(rv).as_matrix() @ m.domains[d]
    free = [values[k] for k in names if k.startswith("cell")]
    if free:
        m.cell = cell_from(m.system, free)
    i.t0 = values.get("t0", i.t0)
    i.l1 = values.get("l1", i.l1)
    if "sample_x" in values:
        i.sample = np.array([values["sample_%s" % a] for a in "xyz"])
    for j in range(len(m.mods)):
        if "q%d_h" % (j + 1) in values:
            m.mods[j] = np.array([values["q%d_%s" % (j + 1, a)]
                                  for a in "hkl"])
    return m, i


def residuals(peaks, model, inst, assign, sigma=(SIGMA_ANGLE, SIGMA_TOF)):
    """Per indexed peak: the two components of (predicted - observed)
    direction across it (rad / sigma_angle) and (t_pred - t_obs)/t_obs /
    sigma_tof.  Returns (r (n, 3), angle deg (n), dt/t (n))."""
    d_obs, _, _ = _geometry(peaks, inst)
    t_obs = flight_time(peaks, inst)
    d, tof, _, valid = predict(peaks, inst, hkl_vectors(model, assign))
    across = np.cross(np.array([0.0, 1.0, 0.0]), d_obs)
    across /= np.maximum(np.linalg.norm(across, axis=1, keepdims=True),
                         1e-12)
    up = np.cross(d_obs, across)
    diff = d - d_obs
    r = np.column_stack([(diff*across).sum(axis=1)/np.radians(sigma[0]),
                         (diff*up).sum(axis=1)/np.radians(sigma[0]),
                         (tof - t_obs)/t_obs/sigma[1]])
    # no wavelength reaches the node: a fixed penalty (large, but not so
    # large that it decides the fit alone); NaN in the figures returned
    r[~valid] = 30.0
    angle = np.degrees(np.hypot(r[:, 0], r[:, 1])*np.radians(sigma[0]))
    angle[~valid] = np.nan
    dtt = np.where(valid, r[:, 2]*sigma[1], np.nan)
    return r, angle, dtt


def refine(peaks, model, inst, assign, flags, sigma=(SIGMA_ANGLE,
                                                     SIGMA_TOF)):
    """Least squares on the indexed peaks (assign["domain"] >= 0) in
    detector space.  flags: dict of FLAGS -> bool.  Returns (model,
    instrument, report dict: names, values, esd, rms_angle (deg), rms_tof
    (dt/t), n, chi2)."""
    if flags.get("cell") and flags.get("l1"):
        raise ValueError("the cell lengths and L1 cannot both be refined: "
                         "in TOF only lambda = C t / L is measured, so the "
                         "cell scale and the flight path are one parameter. "
                         "Fix one of them.")
    use = np.nonzero(assign["domain"] >= 0)[0]
    names, x0 = _pack(model, inst, flags)
    if len(use) < 3:
        raise ValueError("fewer than 3 indexed peaks")
    if len(use)*3 <= len(x0):
        raise ValueError("%d indexed peaks cannot fix %d parameters"
                         % (len(use), len(x0)))
    sub = peaks.subset(use)
    part = {k: v[use] for k, v in assign.items()}

    def f(x):
        m, i = _unpack(x, names, model, inst)
        r = residuals(sub, m, i, part, sigma)[0]
        return (r*np.sqrt(sub.weight)[:, None]).ravel()

    started = time.time()
    if len(x0):
        fit = optimize.least_squares(f, x0, x_scale="jac", method="lm"
                                     if len(use)*3 > len(x0) else "trf")
        x = fit.x
        jac = fit.jac
    else:
        x, jac = x0, np.zeros((len(use)*3, 0))
    m, i = _unpack(x, names, model, inst)
    r, angle, dtt = residuals(sub, m, i, part, sigma)
    dof = max(r.size - len(x), 1)
    chi2 = float((r**2).sum()/dof)
    try:
        cov = np.linalg.pinv(jac.T @ jac)*chi2
        esd = np.sqrt(np.clip(np.diag(cov), 0, None))
    except np.linalg.LinAlgError:
        esd = np.full(len(x), np.nan)
    cell_esd = np.zeros(6)
    free_esd = [e for n, e in zip(names, esd) if n.startswith("cell")]
    if free_esd:
        h = 1e-6
        free0 = cell_free(m.system, m.cell)
        for k, e in enumerate(free_esd):
            step = np.array(free0, float)
            step[k] += h
            cell_esd += (np.abs(cell_from(m.system, step) - m.cell)/h*e)**2
        cell_esd = np.sqrt(cell_esd)
    for d in range(len(m.domains)):         # keep U a pure rotation
        uu, _, vv = np.linalg.svd(m.domains[d])
        m.domains[d] = uu @ vv
    return m, i, dict(names=names, values=x, esd=esd, cell_esd=cell_esd,
                      rms_angle=float(np.sqrt(np.nanmean(angle**2))),
                      rms_tof=float(np.sqrt(np.nanmean(dtt**2))),
                      n=len(use), unreachable=int(np.isnan(angle).sum()),
                      chi2=chi2, seconds=time.time() - started)


def refine_and_index(peaks, model, inst, flags, tol=TOL,
                     tol_sat=TOL_SATELLITE, sigma=(SIGMA_ANGLE, SIGMA_TOF),
                     rounds=4, tol_r=None):
    """Index, refine, index again with what was refined, until the set of
    indexed peaks does not change.  Returns (model, instrument, assign,
    report)."""
    report = None
    previous = None
    for _ in range(rounds):
        q, _ = observed_q(peaks, inst)
        assign = index(q, model, tol, tol_sat, tol_r)
        key = (assign["domain"].tobytes(), assign["hkl"].tobytes())
        if key == previous:
            break
        previous = key
        model, inst, report = refine(peaks, model, inst, assign, flags,
                                     sigma)
    q, _ = observed_q(peaks, inst)
    assign = index(q, model, tol, tol_sat, tol_r)
    return model, inst, assign, report


def twin_law(u1, u2, b):
    """The rotation taking domain 1 to domain 2: angle (deg), axis as a
    direct-lattice direction [uvw] and as a reciprocal one (hkl)."""
    rot = Rotation.from_matrix(u2 @ u1.T)
    vec = rot.as_rotvec()
    angle = float(np.degrees(np.linalg.norm(vec)))
    if angle < 1e-6:
        return angle, np.zeros(3), np.zeros(3)
    axis = u1.T @ (vec/np.linalg.norm(vec))     # crystal Cartesian
    # direct basis vectors: the columns of B^-T, so axis = B^-T uvw;
    # reciprocal ones: the columns of B, so axis ~ B hkl
    uvw = b.T @ axis
    hkl = np.linalg.solve(b, axis)
    norm = lambda v: v/np.abs(v).max()      # noqa: E731
    return angle, norm(uvw), norm(hkl)
