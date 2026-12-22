"""Integration of single-crystal TOF Laue peaks in detector space (gamma,
nu, TOF), event by event; numpy and scipy only.  Shared by the NeXus window
of the GUI (Integrate peaks) and, later, magic_workflow.py.

The region of a peak
--------------------
A peak sits at a direction d_c (from the nominal sample position) and a raw
time of flight t_c.  An event of voxel v at time t is at the angle alpha
between v's direction and d_c, and at l = ln(t/t_c).  In units of the shape
of the peak, u_a = alpha/sigma_a and u_l = l/sigma_l(lambda):

    inside      (u_a/n_a)^2 + (u_l/n_t)^2 <= 1          (an ellipsoid)
    collar      n_a c1 < u_a <= n_a c2, |u_l| <= n_t    (default background:
                the same time window, around the peak in angle - the
                detector-space twin of the workflow's collar ACROSS Q; the
                next reflection along the same direction is a harmonic at
                t/2 or 2t, far outside)
    sidebands   u_a <= n_a, n_t c1 < |u_l| <= n_t c2    (same voxels, before
                and after in time)

Every event of a peak's neighbourhood is binned once, per peak, in (u_a,
u_l) with step U_STEP, and every voxel of it in u_a: any n_a, n_t and
background then come from the same table (as the workflow's (n_r, n_t)
grid), which is how the size is chosen (saturation) without reading the
events again.  Net = S_in - w S_bg, w = (voxels x time) inside / in the
background; var = sum w^2 of the events (weighted events) or the counts.

The tilt of a peak
------------------
A mosaic block turned by delta in the scattering plane reflects a wavelength
longer by cot(theta) delta and sends it 2 delta further in 2theta: on the
detector a peak is a ridge, ln t growing with 2theta as cot(theta)/2 per
radian (beam divergence does the same).  At low angles (cot(theta)/2 ~ 3 at
2theta 20 deg) the ridge leaves an ellipsoid whose axes are angle and time.
So l is taken across the ridge,

    l = ln(t/t_c) - tilt cot(theta_c)/2 (2theta_v - 2theta_c),

2theta_v of the voxel, theta_c of the peak; tilt (1 for a pure mosaic, less
when the size of the sample spreads the angle as well) is measured on the
strong peaks with the widths (Shape.tilt, 0 = no shear).  The shear takes
out only the part of the mosaic's wavelength spread that the angle tells:
when the size of the sample spreads the angle more than the mosaic does
(2 delta), most of it stays, and a low-angle peak is longer in time, so

    sigma_l(lambda, theta)^2 = (c0 lambda^p)^2 + (m cot theta)^2

(m in dt/t per unit cot theta; m = 0: sigma_l(lambda) alone).

Times of flight are unwrapped before ln t: a raw time below `unwrap` is one
frame (71.43 ms) later, so a peak beyond the end of the frame (its raw time
a few ms) has the width in time of its real flight time, and a peak at the
end of the frame meets its own events that wrapped to the start.

Voxels that never record anything (on MAGiC an event at the face shared by
two voxels is given to one of them, so half of the voxels of bank A stay
empty) are left out of every volume: only `live` voxels count.

Normalisation
-------------
A vanadium voxel records Phi(lambda) (incident spectrum) x eps_v(lambda)
(its efficiency, absorption of the detector in front of it included) x its
solid angle.  The bank turns about the vertical axis through the sample, so
a voxel keeps its L2, solid angle and path through the detector at every
bank angle A: all of that belongs to the voxel, not to 2theta, and a
vanadium measured at another A still applies (only vanadium's own 2theta
dependence - self-shielding, Debye-Waller, multiple scattering, ~1-2 % -
would differ).  Per voxel the vanadium is far too thin (a few events), so
it is factorised as T_v (counts of the voxel, all lambda) x s_layer(lambda)
(the normalised spectrum of its depth layer, layers = quantiles of the
horizontal distance, the depth in the vertical blades), and
a peak is divided by V = sum over its footprint of T_v s_layer(v)(lambda_p):
the vanadium counts per A those voxels would have at its wavelength.  Then
the TOF Laue Lorentz factor: I ~ |F|^2 lambda^4 / sin^2(theta).
"""
import time

import numpy as np
from scipy import spatial

import laue_index as li

U_STEP = 0.25               # bin of the (u_a, u_l) table, in sigmas
U_MAX = 11.0                # the table reaches this many sigmas
N_GRID = (2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 6.0)   # sizes tried (sigmas)
COLLAR = (1.0, 1.8)         # background: from n c1 to n c2
SATURATION = 0.99           # the smallest n holding this much of the plateau
MIN_COVERAGE = 0.6          # as magic_workflow.py's MIN_COVERAGE
SIGMA_START = (0.15, 0.006)     # deg, dt/t: the first guess of the shape
MODES = ("collar", "sidebands", "both")
TILT_RANGE = (0.0, 2.0)     # the measured tilt is kept within
MOMENT_A = 3.0              # the tilt from the events within this many
MOMENT_L = 8.0              # sigmas in angle and in time (beyond: background)


def unwrap_time(t, unwrap):
    """Raw TOF (us) -> TOF within one frame: + one frame below unwrap."""
    t = np.asarray(t, dtype=float)
    if unwrap and unwrap > 0:
        return np.where(t < unwrap, t + li.FRAME_US, t)
    return t


def half_cot(two_theta_deg):
    """cot(theta)/2: d ln t / d 2theta (per radian) of a mosaic ridge."""
    theta = np.radians(np.clip(np.asarray(two_theta_deg, dtype=float),
                               1.0, 179.0))/2.0
    return 0.5/np.tan(theta)


def unit(v):
    v = np.asarray(v, dtype=float)
    return v/np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-300)


def direction(gamma, nu):
    g, n = np.radians(gamma), np.radians(nu)
    return np.column_stack([np.cos(n)*np.sin(g), np.sin(n),
                            np.cos(n)*np.cos(g)])


# ----------------------------------------------------------------- shape --
class Shape:
    """sigma_a (deg) and sigma_l(lambda, theta) = sqrt((c0 lambda^p)^2 +
    (m cot theta)^2) (dt/t; c0 at 1 A; m: the mosaic, see the module), the
    tilt of the ridge (l across it), the ellipsoid n_a x n_t sigmas and the
    background.

    The relative width in time is not constant: what the choppers let
    through lasts about the same time at every wavelength, so dt/t grows
    as lambda falls (on the PSC 154 Hz Fe4O5 files 0.3 % at 1.6 A, 0.8 % at
    0.8 A, about lambda^-1.5)."""

    def __init__(self, sigma_a=SIGMA_START[0], c0=SIGMA_START[1], p=0.0,
                 n_a=3.0, n_t=3.0, mode="collar", collar=COLLAR, tilt=0.0,
                 m=0.0):
        self.sigma_a = float(sigma_a)
        self.tilt = float(tilt)
        self.m = float(m)
        self.c0, self.p = float(c0), float(p)
        self.n_a, self.n_t = float(n_a), float(n_t)
        self.mode = mode
        self.collar = tuple(collar)

    def sigma_l(self, lam, two_theta_deg=None):
        lam = np.maximum(np.asarray(lam, dtype=float), 1e-6)
        base = self.c0*lam**self.p
        if two_theta_deg is None or self.m <= 0:
            return base
        cot = 2.0*half_cot(two_theta_deg)
        return np.sqrt(base*base + (self.m*cot)**2)

    def outer_angle(self):
        """deg: how far from a peak its events are read."""
        n = self.n_a*(self.collar[1] if self.mode != "sidebands" else 1.0)
        return self.sigma_a*min(max(n, self.n_a), U_MAX)

    def as_dict(self):
        return dict(sigma_a=self.sigma_a, c0=self.c0, p=self.p,
                    n_a=self.n_a, n_t=self.n_t, mode=self.mode,
                    collar=list(self.collar), tilt=self.tilt, m=self.m)

    def copy(self):
        return Shape(**self.as_dict())


# ---------------------------------------------------------------- voxels --
class Voxels:
    """The live voxels of a bank at one bank angle: unit directions from
    the sample, a KD tree on them, their L2 and depth layer."""

    def __init__(self, xyz, live, n_layers=32):
        self.xyz = np.asarray(xyz, dtype=float)
        self.live = np.asarray(live, dtype=bool)
        self.index = np.nonzero(self.live)[0]           # live -> voxel
        self.l2 = np.linalg.norm(self.xyz, axis=1)
        self.dirs = unit(self.xyz[self.index])
        self.tree = spatial.cKDTree(self.dirs)
        # CHANGED (22 Dec 2026): layers by the horizontal distance (y up),
        # the depth in the vertical blades, not by L2: L2 grows as
        # 1/cos(nu) towards the top and bottom of the bank, so voxels there
        # fell into the deep layers with their harder spectrum and short-
        # lambda peaks at |nu| ~ 30 deg came out 15-25 % low (Union-detector
        # simulation of Fe4O5)
        self.depth = np.hypot(self.xyz[:, 0], self.xyz[:, 2])
        edges = np.quantile(self.depth[self.index],
                            np.linspace(0, 1, n_layers + 1))
        self.layer = np.clip(np.searchsorted(edges, self.depth, "right") - 1,
                             0, n_layers - 1)
        self.n_layers = n_layers
        # live voxels (all depths) per square degree of direction, for the
        # coverage of a peak: counted within 1 deg of 400 voxels
        rng = np.random.default_rng(0)
        probe = self.dirs[rng.choice(len(self.dirs), min(400, len(self.dirs)),
                                     replace=False)]
        chord = 2*np.sin(np.radians(1.0)/2)
        found = [len(h) for h in self.tree.query_ball_point(probe, chord)]
        self.density = float(np.median(found))/np.pi

    def near(self, centres, radius_deg):
        """Pairs (peak, voxel, alpha deg) of the live voxels within radius
        of each centre (unit vectors, one row per peak)."""
        chord = 2.0*np.sin(np.radians(np.atleast_1d(radius_deg))/2.0)
        chord = np.broadcast_to(chord, (len(centres),))
        peak, vox, alpha = [], [], []
        for p, (c, r) in enumerate(zip(centres, chord)):
            hits = self.tree.query_ball_point(c, r)
            if not hits:
                continue
            hits = np.asarray(hits)
            cosang = np.clip(self.dirs[hits] @ c, -1.0, 1.0)
            peak.append(np.full(len(hits), p))
            vox.append(self.index[hits])
            alpha.append(np.degrees(np.arccos(cosang)))
        if not peak:
            z = np.zeros(0)
            return z.astype(int), z.astype(int), z
        return np.concatenate(peak), np.concatenate(vox), \
            np.concatenate(alpha)

    def nearest(self, centres):
        """The nearest live voxel of each direction and its angle (deg)."""
        dist, k = self.tree.query(centres)
        return self.index[k], np.degrees(2*np.arcsin(np.clip(dist/2, 0, 1)))


# ---------------------------------------------------------------- tables --
class Regions:
    """The neighbourhood of every peak of one (bank, segment): its voxels
    (alpha), its time centre and its shape in sigmas.  beam: the incident
    direction (for 2theta, the tilt); unwrap: raw TOF (us) below which a time
    is one frame later (0: none)."""

    def __init__(self, voxels, centres, tof, lam, shape, n_voxels,
                 beam=(0.0, 0.0, 1.0), unwrap=0.0):
        self.centres = unit(centres)
        self.tof = np.asarray(tof, dtype=float)
        self.unwrap = float(unwrap or 0.0)
        self.tof_u = unwrap_time(self.tof, self.unwrap)
        self.lam = np.asarray(lam, dtype=float)
        self.beam = unit(np.asarray(beam, dtype=float))
        self.tth = two_theta(self.centres, self.beam)
        self.half_cot = half_cot(self.tth)
        self.sa = np.full(len(self.tof), shape.sigma_a)
        self.sl = shape.sigma_l(self.lam, self.tth)
        radius = np.minimum(self.sa*U_MAX, 30.0)
        self.peak, self.vox, alpha = voxels.near(self.centres, radius)
        self.ua = alpha/self.sa[self.peak]
        keep = self.ua < U_MAX
        self.peak, self.vox, self.ua = self.peak[keep], self.vox[keep], \
            self.ua[keep]
        order = np.argsort(self.vox, kind="stable")
        self.peak, self.vox, self.ua = self.peak[order], self.vox[order], \
            self.ua[order]
        # 2theta of the voxel - 2theta of the peak (rad) and the shift of
        # ln t along the ridge
        tth_v = two_theta(voxels.xyz[self.vox], self.beam)
        self.dtt = np.radians(tth_v - self.tth[self.peak])
        self.shift = shape.tilt*self.half_cot[self.peak]*self.dtt
        self.count = np.bincount(self.vox, minlength=n_voxels)
        self.start = np.concatenate([[0], np.cumsum(self.count)[:-1]])
        self.n_a = int(round(U_MAX/U_STEP))
        self.n_l = 2*self.n_a
        ia = np.minimum((self.ua/U_STEP).astype(int), self.n_a - 1)
        self.ia = ia
        self.voxel_table = np.bincount(
            self.peak*self.n_a + ia, minlength=len(self.tof)*self.n_a
        ).reshape(len(self.tof), self.n_a).astype(float)

    def accumulate(self, events, moments=False):
        """Bin events (iterable of (voxel, t us, weight or None) blocks) in
        (u_a, u_l) per peak.  Returns counts and sum of w^2 (k, n_a, n_l);
        moments=True: also the sums (k, 2, 5) of w, w x, w y, w x^2, w x y
        (x = 2theta offset in rad, y = l) of the events within MOMENT_A in
        angle, [0] within MOMENT_L in time, [1] beyond it (background), for
        the tilt (tilt_change)."""
        k = len(self.tof)
        size = k*self.n_a*self.n_l
        counts = np.zeros(size)
        squares = np.zeros(size)
        mom = np.zeros((k, 2, 5))
        log_tof = np.log(self.tof_u)
        for vox, t, w in events:
            n = self.count[vox]
            use = n > 0
            if not use.any():
                continue
            vox, t, n = vox[use], t[use], n[use]
            w = w[use] if w is not None else None
            # every (event, pair of its voxel)
            event = np.repeat(np.arange(len(vox)), n)
            first = np.repeat(self.start[vox], n)
            offset = np.arange(len(event)) - np.repeat(np.cumsum(n) - n, n)
            pair = first + offset
            peak = self.peak[pair]
            y = np.log(unwrap_time(t[event], self.unwrap)) - log_tof[peak] \
                - self.shift[pair]
            ul = y/self.sl[peak]
            inside = np.abs(ul) < U_MAX
            if not inside.any():
                continue
            pair, peak, ul, event, y = pair[inside], peak[inside], \
                ul[inside], event[inside], y[inside]
            if moments:
                near = self.ua[pair] <= MOMENT_A
                x = self.dtt[pair][near]
                ww = np.ones(near.sum()) if w is None else w[event][near]
                band = (np.abs(ul[near]) > MOMENT_L).astype(int)
                at = peak[near]*2 + band
                yy = y[near]
                for c, v in enumerate((ww, ww*x, ww*yy, ww*x*x, ww*x*yy)):
                    mom.reshape(-1, 5)[:, c] += np.bincount(
                        at, weights=v, minlength=2*k)
            il = np.minimum(((ul + U_MAX)/U_STEP).astype(int), self.n_l - 1)
            flat = (peak*self.n_a + self.ia[pair])*self.n_l + il
            if w is None:
                hits = np.bincount(flat, minlength=size)
                counts += hits
                squares += hits
            else:
                ww = w[event]
                counts += np.bincount(flat, weights=ww, minlength=size)
                squares += np.bincount(flat, weights=ww*ww, minlength=size)
        shape = (k, self.n_a, self.n_l)
        if moments:
            return counts.reshape(shape), squares.reshape(shape), mom
        return counts.reshape(shape), squares.reshape(shape)


def tilt_change(mom, half_cot_p):
    """The change of Shape.tilt that the moments of strong peaks ask for:
    per peak the slope of l on the 2theta offset, background (the events
    beyond MOMENT_L in time, same voxels) subtracted, over cot(theta)/2; the
    median weighted by the leverage (cot(theta)/2)^2 var(x).  Returns
    (change, number of peaks used); (0, 0) when nothing tells."""
    side = MOMENT_L/(U_MAX - MOMENT_L)       # time lengths: inside / beyond
    s = mom[:, 0] - side*mom[:, 1]
    sw, sx, sy, sxx, sxy = s.T
    with np.errstate(invalid="ignore", divide="ignore"):
        mx, my = sx/sw, sy/sw
        vx = sxx/sw - mx*mx
        b = (sxy/sw - mx*my)/vx
        kappa = b/half_cot_p
        lev = half_cot_p**2*vx
    ok = (sw > 0) & (vx > 0) & np.isfinite(kappa) & np.isfinite(lev)
    if ok.sum() < 3:
        return 0.0, int(ok.sum())
    kappa, lev = kappa[ok], lev[ok]
    order = np.argsort(kappa)
    cum = np.cumsum(lev[order])
    return float(kappa[order][np.searchsorted(cum, 0.5*cum[-1])]), \
        int(ok.sum())


def _centres():
    ua = (np.arange(int(round(U_MAX/U_STEP))) + 0.5)*U_STEP
    ul = -U_MAX + (np.arange(2*int(round(U_MAX/U_STEP))) + 0.5)*U_STEP
    return ua, ul


def masks(n_a, n_t, mode="collar", collar=COLLAR):
    """Boolean (n_a cells, n_l cells) masks: inside and background."""
    ua, ul = _centres()
    a, l = np.meshgrid(ua, ul, indexing="ij")
    inside = (a/n_a)**2 + (l/n_t)**2 <= 1.0
    ring = (a > n_a*collar[0]) & (a <= n_a*collar[1]) & (np.abs(l) <= n_t)
    side = (a <= n_a) & (np.abs(l) > n_t*collar[0]) & \
        (np.abs(l) <= n_t*collar[1])
    back = {"collar": ring, "sidebands": side, "both": ring | side}[mode]
    return inside, back


def net(counts, squares, voxel_table, n_a, n_t, mode="collar",
        collar=COLLAR, clip=3.0, rounds=3):
    """Net, variance, gross, background (scaled) and the live voxels inside
    (angular footprint) of each peak.

    The background is the mean density (counts per voxel and time cell) of
    the background region with its outliers clipped: a cell holding more
    than clip sigmas above the current mean is left out, so a neighbouring
    reflection in the collar (dense lattices, long cells) does not raise
    the background of this one.  clip = 0: the plain mean."""
    inside, back = masks(n_a, n_t, mode, collar)
    vol_in = voxel_table @ inside.sum(axis=1).astype(float)
    s_in = np.einsum("kal,al->k", counts, inside)
    q_in = np.einsum("kal,al->k", squares, inside)
    vox = np.broadcast_to(voxel_table[:, :, None], counts.shape)
    use = np.broadcast_to(back, counts.shape) & (vox > 0)
    for _ in range(rounds if clip > 0 else 1):
        n_bg = np.where(use, counts, 0.0).sum(axis=(1, 2))
        v_bg = np.where(use, vox, 0.0).sum(axis=(1, 2))
        level = n_bg/np.maximum(v_bg, 1e-12)
        if clip <= 0:
            break
        expect = level[:, None, None]*vox
        keep = counts <= expect + clip*np.sqrt(expect) + 1.0
        new = np.broadcast_to(back, counts.shape) & (vox > 0) & keep
        if (new == use).all():
            break
        use = new
    q_bg = np.where(use, squares, 0.0).sum(axis=(1, 2))
    w = np.where(v_bg > 0, vol_in/np.maximum(v_bg, 1e-12), np.nan)
    background = w*n_bg
    var = q_in + w*w*q_bg
    footprint = voxel_table @ (_centres()[0] <= n_a).astype(float)
    return dict(net=s_in - background, var=var, gross=s_in,
                background=background, footprint=footprint, w=w)


def saturation(counts, squares, voxel_table, strong, mode="collar",
               collar=COLLAR, grid=N_GRID, keep=SATURATION):
    """The smallest n_a and n_t holding `keep` of the plateau of the strong
    peaks (median over them; the other n at its largest): as the workflow's
    choose_peak_sigmas.  Returns n_a, n_t and the two curves."""
    top = max(grid)
    curves = []
    for axis in (0, 1):
        values = []
        for n in grid:
            pair = (n, top) if axis == 0 else (top, n)
            values.append(net(counts[strong], squares[strong],
                              voxel_table[strong], *pair, mode, collar)["net"])
        values = np.array(values)                   # (grid, strong)
        plateau = values[-1]
        good = plateau > 0
        ratio = np.median(values[:, good]/plateau[good], axis=1) \
            if good.any() else np.ones(len(grid))
        curves.append(ratio)
    choose = []
    for ratio in curves:
        ok = np.nonzero(ratio >= keep)[0]
        choose.append(grid[ok[0]] if len(ok) else top)
    return choose[0], choose[1], curves


def widths(counts, voxel_table, sigma_a, sigma_l):
    """Second moments of the background-subtracted profile of each peak
    from a table built with sigma_a (deg) and sigma_l (dt/t): returns the
    measured sigma_a and sigma_l per peak (NaN where it cannot be told)."""
    ua, ul = _centres()
    k = len(counts)
    # background: the density per voxel and time cell beyond 6 sigmas
    far_a = ua > 6.0
    far_l = np.abs(ul) > 6.0
    density = counts/np.maximum(voxel_table[:, :, None], 1e-12)
    out_a = np.full(k, np.nan)
    out_l = np.full(k, np.nan)
    for p in range(k):
        vt = voxel_table[p]
        if vt[far_a].sum() <= 0:
            continue
        level = counts[p][far_a][:, ~far_l].sum() / \
            max(vt[far_a].sum()*(~far_l).sum(), 1e-12)
        core = (ua <= 5.0)[:, None] & (np.abs(ul) <= 5.0)[None, :]
        excess = np.clip(density[p] - level, 0, None)*vt[:, None]*core
        total = excess.sum()
        if total <= 0:
            continue
        # angle: a 2D Gaussian has <alpha^2> = 2 sigma^2
        prof_a = excess.sum(axis=1)
        prof_l = excess.sum(axis=0)
        m2a = (prof_a*ua**2).sum()/total
        mean_l = (prof_l*ul).sum()/total
        m2l = (prof_l*(ul - mean_l)**2).sum()/total
        out_a[p] = np.sqrt(m2a/2.0)*sigma_a[p]
        out_l[p] = np.sqrt(m2l)*sigma_l[p]
    return out_a, out_l


def fit_shape(lam, sig_a, sig_l, start, two_theta_deg=None):
    """A Shape from the widths of the strong peaks: sigma_a = median,
    ln sigma_l = ln c0 + p ln lambda fitted (p kept within -3 .. 1, and 0
    when the peaks span too little lambda to tell); with two_theta_deg also
    the mosaic term m of sigma_l (robust least squares on ln sigma_l), when
    the peaks span enough cot theta."""
    shape = start.copy()
    lam = np.asarray(lam, dtype=float)
    ok = np.isfinite(sig_a) & np.isfinite(sig_l) & (sig_a > 0) & \
        (sig_l > 0) & (lam > 0)
    if ok.sum() < 3:
        return shape, int(ok.sum())
    if two_theta_deg is not None:
        cot = 2.0*half_cot(np.asarray(two_theta_deg, dtype=float)[ok])
        if ok.sum() >= 12 and np.ptp(np.log(cot)) > 0.5:
            return _fit_with_mosaic(lam[ok], sig_a[ok], sig_l[ok], cot,
                                    shape), int(ok.sum())
    shape.m = 0.0
    shape.sigma_a = float(np.median(sig_a[ok]))
    x, y = np.log(lam[ok]), np.log(sig_l[ok])
    if np.ptp(x) > 0.2 and ok.sum() >= 8:
        # a robust line: least squares, then again without the worst 10 %
        p, c = np.polyfit(x, y, 1)
        resid = np.abs(y - (c + p*x))
        keep = resid <= np.quantile(resid, 0.9)
        p, c = np.polyfit(x[keep], y[keep], 1)
        shape.p = float(np.clip(p, -3.0, 1.0))
        shape.c0 = float(np.exp(np.median(y - shape.p*x)))
    else:
        shape.p, shape.c0 = 0.0, float(np.exp(np.median(y)))
    return shape, int(ok.sum())


def _fit_with_mosaic(lam, sig_a, sig_l, cot, shape):
    from scipy import optimize
    shape.sigma_a = float(np.median(sig_a))
    x, y = np.log(lam), np.log(sig_l)

    def resid(v):
        c0, p, m = v
        return 0.5*np.log((c0*lam**p)**2 + (m*cot)**2) - y
    start = (float(np.exp(np.median(y))), 0.0, 0.0005)
    fit = optimize.least_squares(resid, start, loss="soft_l1", f_scale=0.1,
                                 bounds=([1e-5, -3.0, 0.0], [1.0, 1.0, 0.05]))
    shape.c0, shape.p, shape.m = (float(v) for v in fit.x)
    return shape


def coverage(footprint, shape, density):
    """Share of the angular footprint of a peak that the bank covers."""
    expected = density*np.pi*(shape.n_a*shape.sigma_a)**2
    return np.clip(footprint/max(expected, 1e-12), 0.0, 1.0)


# --------------------------------------------------------- normalisation --
class Vanadium:
    """T_v (counts per voxel, all lambda) and s_layer(lambda) (per A, per
    unit T of the layer), from a vanadium (minus empty) per bank angle."""

    def __init__(self, total, layer_hist, layer, lam_edges, smooth=1,
                 total_var=None, layer_var=None):
        """total_var, layer_var: the variances of total and layer_hist.
        Without them total and layer_hist are taken as raw counts (variance
        = value).  CHANGED (20 Dec 2026): they are needed as soon as the
        vanadium is divided by its monitor (build_vanadium): the Poisson
        error of counts per monitor (~1e-3 each) came out as sqrt(2)."""
        self.total = np.clip(np.asarray(total, dtype=float), 0, None)
        self.total_var = self.total if total_var is None else np.clip(
            np.asarray(total_var, dtype=float), 0, None)
        self.layer = np.asarray(layer)
        self.lam_edges = np.asarray(lam_edges, dtype=float)
        hist = np.clip(np.asarray(layer_hist, dtype=float), 0, None)
        if smooth > 1:
            kernel = np.ones(smooth)/smooth
            hist = np.array([np.convolve(h, kernel, mode="same")
                             for h in hist])
        self.raw = hist
        per_layer = np.bincount(self.layer, weights=self.total,
                                minlength=len(hist))
        width = np.diff(self.lam_edges)
        self.spectrum = hist/np.maximum(per_layer[:, None], 1e-12) / \
            width[None, :]
        self.layer_counts = hist.sum(axis=1)
        # effective counts of a layer: (sum)^2 / variance (= the counts when
        # these are raw counts)
        var = self.layer_counts if layer_var is None else np.clip(
            np.asarray(layer_var, dtype=float), 0, None).sum(axis=1)
        self.layer_effective = self.layer_counts**2/np.maximum(var, 1e-300)

    def expected(self, peak, vox, lam):
        """V (vanadium counts per A) of each peak's footprint (pairs peak
        -> voxel) at its wavelength, and its relative error."""
        k = len(lam)
        lam = np.asarray(lam, dtype=float)
        centres = 0.5*(self.lam_edges[1:] + self.lam_edges[:-1])
        layer = self.layer[vox]
        x = lam[peak]
        j = np.clip(np.searchsorted(centres, x) - 1, 0, len(centres) - 2)
        f = (x - centres[j])/(centres[j + 1] - centres[j])
        s = (1 - f)*self.spectrum[layer, j] + f*self.spectrum[layer, j + 1]
        s[(x < centres[0]) | (x > centres[-1]) | ~np.isfinite(x)] = np.nan
        contrib = self.total[vox]*s
        value = np.bincount(peak, weights=np.nan_to_num(contrib), minlength=k)
        summed = np.bincount(peak, weights=self.total[vox], minlength=k)
        summed_var = np.bincount(peak, weights=self.total_var[vox],
                                 minlength=k)
        # effective counts of the footprint, (sum)^2 / variance
        counted = summed**2/np.maximum(summed_var, 1e-300)
        bad = np.bincount(peak, weights=np.isnan(s).astype(float),
                          minlength=k) > 0
        value[bad] = np.nan
        # the error: Poisson of the footprint and of the spectrum bins
        bin_counts = self.layer_effective.mean()/max(len(centres), 1)
        rel = np.sqrt(1.0/np.maximum(counted, 1.0) + 1.0/max(bin_counts, 1.0))
        return value, rel


def lorentz(lam, two_theta_deg):
    """TOF Laue: I ~ |F|^2 lambda^4 / sin^2(theta); the factor to MULTIPLY
    the intensity by."""
    theta = np.radians(np.asarray(two_theta_deg, dtype=float))/2.0
    return np.sin(theta)**2/np.asarray(lam, dtype=float)**4


def two_theta(directions, beam=(0.0, 0.0, 1.0)):
    return np.degrees(np.arccos(np.clip(unit(directions) @ np.asarray(beam),
                                        -1, 1)))


# ------------------------------------------------------------- predict --
def predict_reflections(model, inst, rotation, lam_range, d_min=0.0):
    """Every reflection of the model (all domains, satellites) at goniometer
    R that has a wavelength in lam_range: hkl, m, domain, direction (unit,
    lab), lambda, |Q|.  The detector decides later which of them it sees."""
    lam_lo, lam_hi = lam_range
    q_max = 4.0*np.pi/lam_lo
    if d_min > 0:
        q_max = min(q_max, 2*np.pi/d_min)
    out = dict(hkl=[], m=[], domain=[], d=[], lam=[], q=[])
    offsets = model.offsets()
    mods = np.array(model.mods).reshape(-1, 3)
    for dom in range(len(model.domains)):
        ub = model.ub(dom)
        direct = np.linalg.norm(np.linalg.inv(ub), axis=1)
        lim = np.ceil(q_max/(2*np.pi)*direct).astype(int) + 1
        grid = np.stack(np.meshgrid(*[np.arange(-m, m + 1) for m in lim],
                                    indexing="ij"), -1).reshape(-1, 3)
        grid = grid[li.allowed(grid, model.centring)]
        for m in offsets:
            v = grid + (m @ mods if len(m) else 0.0)
            keep = np.abs(v).sum(axis=1) > 1e-9
            vv, hkl = v[keep], grid[keep]
            q_s = 2*np.pi*vv @ ub.T
            size = np.linalg.norm(q_s, axis=1)
            keep = size <= q_max
            q_s, hkl, size = q_s[keep], hkl[keep], size[keep]
            q_lab = q_s @ rotation.T
            qz = q_lab @ inst.beam
            ok = qz < -1e-9
            k = -(size**2)/(2*np.where(ok, qz, -1.0))
            lam = 2*np.pi/k
            ok &= (lam >= lam_lo) & (lam <= lam_hi)
            d = (q_lab + k[:, None]*inst.beam)/k[:, None]
            out["hkl"].append(hkl[ok])
            out["m"].append(np.repeat(np.asarray(m)[None, :], ok.sum(), 0))
            out["domain"].append(np.full(ok.sum(), dom))
            out["d"].append(d[ok])
            out["lam"].append(lam[ok])
            out["q"].append(size[ok])
    return {key: (np.concatenate(v) if v else np.zeros((0,)))
            for key, v in out.items()}


def flight_tof(inst, lam, l2):
    """Raw TOF (us) of wavelength lam at L2 (from the nominal sample)."""
    return inst.t0 + np.asarray(lam)*(inst.l1 + inst.sample @ inst.beam +
                                      np.asarray(l2) + inst.t0_slope *
                                      li.CONVERT)/li.CONVERT


def overlaps(centres, tof, shape, lam, beam=(0.0, 0.0, 1.0), unwrap=0.0):
    """True where the ellipsoid of another peak (same bank and segment)
    meets this one's: (d_alpha/(2 n_a sigma_a))^2 +
    (d_l/(n_t (sigma_l,i + sigma_l,j)))^2 < 1, d_l across the ridge (tilt)
    and between unwrapped times."""
    k = len(tof)
    out = np.zeros(k, dtype=bool)
    if k < 2:
        return out
    dirs = unit(centres)
    tree = spatial.cKDTree(dirs)
    reach = 2*shape.n_a*shape.sigma_a
    tth = two_theta(dirs, beam)
    sl = shape.sigma_l(lam, tth)
    pairs = tree.query_pairs(2*np.sin(np.radians(reach)/2), output_type="ndarray")
    if not len(pairs):
        return out
    i, j = pairs[:, 0], pairs[:, 1]
    angle = np.degrees(np.arccos(np.clip((dirs[i]*dirs[j]).sum(axis=1), -1,
                                         1)))
    t = unwrap_time(tof, unwrap)
    hc = 0.5*(half_cot(tth[i]) + half_cot(tth[j]))
    dl = np.abs(np.log(t[i]/t[j])
                - shape.tilt*hc*np.radians(tth[i] - tth[j]))
    hit = (angle/reach)**2 + (dl/(shape.n_t*(sl[i] + sl[j])))**2 < 1.0
    out[i[hit]] = True
    out[j[hit]] = True
    return out


def timer():
    started = time.time()
    return lambda: time.time() - started
