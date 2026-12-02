"""Peak search in detector space: (gamma, nu, TOF), one run at a time.

The alternative to FindPeaksMD in step 4 of magic_workflow.py (--peak-space
detector).  In Q a MAGiC reflection is a streak along Q - the wavelength
uncertainty goes there - and it grows with |Q|, so one merge radius and one
centroid radius do not fit all of them.  In (gamma, nu, TOF) the shape is
almost separable: the angular size is the mosaic, the divergence and the sample;
the width in TOF is the pulse the choppers cut.  The angles do not depend on
t0 or L1, and what is found can be checked by eye on the detector view.

Only numpy and scipy here (no Mantid), so the search can be tested on its own:

    pixel_map    the picture pixel of every voxel, in gamma and nu
    project      voxel x TOF counts -> picture pixel x TOF (a sparse product)
    find_peaks   background, significance, local maxima, centroids
    q_lab        (gamma, nu, TOF) -> Q in the laboratory frame

Bins: gamma and nu in PIXEL_DEG, TOF logarithmic (dt/t = TOF_STEP), because
in a Laue experiment the width of a reflection in TOF grows with TOF.
"""
import numpy as np
from scipy import ndimage, sparse

PIXEL_DEG = 0.5             # picture pixel in gamma and nu, deg
TOF_STEP = 0.004            # logarithmic TOF bin, dt/t
BOX = (3, 3, 3)             # the sum that is tested against the background
SEARCH = (5, 5, 5)          # two maxima closer than this are one peak
BACKGROUND = (15, 15, 15)   # the window of the local background
CENTROID = (2, 2, 3)        # half-window of the centroid, in bins
Z_LADDER = (5.0, 7.0, 10.0, 14.0, 20.0, 30.0, 50.0)   # significance ladder
TOF_START = 1000.0          # us: the first TOF bin edge.  The bins are the
                            # same for every caller (reduction and NeXus
                            # window), on the RAW time of flight: the search
                            # does not depend on t0
FRAME_US = 1.0e6/14.0       # the ESS frame


def angles(x, y, z):
    """gamma = atan2(x, z) and nu = atan2(y, sqrt(x^2 + z^2)), deg (as the
    detector view of the GUI)."""
    rho = np.hypot(x, z)
    return np.degrees(np.arctan2(x, z)), np.degrees(np.arctan2(y, rho))


def pixel_map(gamma, nu, pixel=PIXEL_DEG):
    """Flat picture pixel of every voxel, the picture shape (n_gamma, n_nu)
    and the corner (gamma0, nu0).  NaN angles (voxels not used) get -1."""
    gamma, nu = np.asarray(gamma, float), np.asarray(nu, float)
    ok = np.isfinite(gamma) & np.isfinite(nu)
    g0 = gamma[ok].min() - 0.5*pixel
    n0 = nu[ok].min() - 0.5*pixel
    ng = int(np.floor((gamma[ok].max() - g0)/pixel)) + 1
    nn = int(np.floor((nu[ok].max() - n0)/pixel)) + 1
    flat = np.full(gamma.shape, -1, dtype=np.int64)
    ig = np.floor((gamma[ok] - g0)/pixel).astype(np.int64)
    inu = np.floor((nu[ok] - n0)/pixel).astype(np.int64)
    flat[ok] = ig*nn + inu
    return flat, (ng, nn), (g0, n0)


def tof_edges(lo, hi, step=TOF_STEP):
    """Logarithmic TOF bin edges, as Mantid's Rebin 'lo,-step,hi' makes them."""
    n = int(np.ceil(np.log(hi/lo)/np.log1p(step)))
    return lo*(1.0 + step)**np.arange(n + 1)


def project(flat, counts, n_pixels):
    """Sum the voxels' TOF spectra into picture pixels.

    flat: the picture pixel of each row of counts (-1 = left out);
    counts: (rows, n_tof).  Returns (n_pixels, n_tof).
    """
    flat = np.asarray(flat)
    use = np.nonzero(flat >= 0)[0]
    matrix = sparse.csr_matrix((np.ones(use.size), (flat[use], use)),
                               shape=(n_pixels, len(flat)))
    return np.asarray(matrix @ np.asarray(counts, dtype=float))


def _mean(values, weight, size):
    """Mean of values over a box, counting only where weight > 0."""
    num = ndimage.uniform_filter(values*weight, size=size, mode="constant")
    den = ndimage.uniform_filter(weight, size=size, mode="constant")
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(den > 1e-9, num/np.maximum(den, 1e-12), 0.0)


def background(image, covered, size=BACKGROUND, rounds=2):
    """Local background per (gamma, nu, TOF) bin.

    A box mean over the covered pixels only (gaps and edges of the bank do not
    pull it down), recomputed with the peaks clipped at 3 sigma above the
    previous estimate, so that a strong reflection does not raise its own
    background.  The incident spectrum and the detector efficiency change with
    TOF, so the background is local in TOF too, never one level for the run.
    """
    weight = np.broadcast_to(covered[..., None], image.shape).astype(float)
    level = _mean(image, weight, size)
    for _ in range(rounds):
        clipped = np.minimum(image, level + 3.0*np.sqrt(level + 1.0))
        level = _mean(clipped, weight, size)
    return level


def significance(image, level, covered, box=BOX):
    """(sum - background)/sqrt(background) over a box around each bin."""
    volume = float(np.prod(box))
    signal = ndimage.uniform_filter(image, size=box, mode="constant")*volume
    back = ndimage.uniform_filter(level, size=box, mode="constant")*volume
    z = (signal - back)/np.sqrt(back + 1.0)
    z[~covered] = 0.0
    return z


def local_maxima(z, z_min, size=SEARCH):
    """Indices (i_gamma, i_nu, i_tof) of the local maxima above z_min, the
    strongest first."""
    top = ndimage.maximum_filter(z, size=size, mode="constant", cval=-np.inf)
    idx = np.argwhere((z >= top) & (z >= z_min))
    order = np.argsort(-z[tuple(idx.T)], kind="stable")
    # a flat top (two neighbouring bins with the same value) gives two maxima:
    # keep the first, drop any later one inside its search window
    taken = np.zeros(z.shape, dtype=bool)
    half = [s//2 for s in size]
    keep = []
    for n in order:
        window = tuple(slice(max(int(c) - h, 0), int(c) + h + 1)
                       for c, h in zip(idx[n], half))
        if not taken[window].any():
            taken[tuple(idx[n])] = True
            keep.append(n)
    return idx[np.array(keep, dtype=int)]


def centroids(image, level, idx, half=CENTROID):
    """Fractional (i_gamma, i_nu, i_tof), net counts and peak counts of each
    maximum: the first moment of (counts - background) in a window."""
    out = np.zeros((len(idx), 3))
    net = np.zeros(len(idx))
    gross = np.zeros(len(idx))
    shape = image.shape
    for n, centre in enumerate(idx):
        lo = [max(int(c) - h, 0) for c, h in zip(centre, half)]
        hi = [min(int(c) + h + 1, s) for c, h, s in zip(centre, half, shape)]
        window = tuple(slice(a, b) for a, b in zip(lo, hi))
        w = np.clip(image[window] - level[window], 0.0, None)
        total = w.sum()
        gross[n] = image[window].sum()
        net[n] = total
        if total <= 0.0:
            out[n] = centre
            continue
        for axis in range(3):
            coord = np.arange(lo[axis], hi[axis], dtype=float)
            other = tuple(a for a in range(3) if a != axis)
            out[n, axis] = (w.sum(axis=other)*coord).sum()/total
    return out, net, gross


def find_peaks(image, covered, ladder=Z_LADDER, wanted=(150, 800),
               min_net=0.0):
    """Search one run.  image: (n_gamma, n_nu, n_tof) counts; covered:
    (n_gamma, n_nu), True where the bank has a voxel.

    Every threshold of the ladder is tried on the same significance map (that
    is cheap: the map is computed once), and the loosest one whose number of
    peaks lies in wanted is taken - as the density ladder of FindPeaksMD.

    min_net: a peak needs at least this many counts above the background in
    its centroid window.  On a background near zero (simulations) z is large
    for a handful of events, so z alone does not separate weak peaks from
    noise; the net count does.

    Returns dict(index, centre, net, gross, z, z_min, found), where found maps
    each threshold to its number of peaks (those with net >= min_net).
    """
    image = np.asarray(image, dtype=float)
    covered = np.asarray(covered, dtype=bool)
    level = background(image, covered)
    z = significance(image, level, covered)
    every = local_maxima(z, min(ladder))
    values = z[tuple(every.T)] if len(every) else np.zeros(0)
    centre, net, gross = centroids(image, level, every)
    strong = net >= min_net
    every, values = every[strong], values[strong]
    centre, net, gross = centre[strong], net[strong], gross[strong]
    found = {t: int((values >= t).sum()) for t in ladder}
    usable = [t for t in sorted(ladder) if wanted[0] <= found[t] <= wanted[1]]
    if usable:
        z_min = usable[0]
    else:
        z_min = min(ladder, key=lambda t: abs(found[t] - wanted[1]))
    keep = values >= z_min
    return dict(index=every[keep], centre=centre[keep], net=net[keep],
                gross=gross[keep], z=values[keep], z_min=z_min, found=found,
                level=level)


def search(image, covered, corner, pixel, edges, ladder=Z_LADDER,
           wanted=(150, 800), min_net=0.0):
    """find_peaks + to_angles: the one search the reduction and the NeXus
    window both call.  edges: the TOF bin edges of image (raw TOF, us).
    Adds gamma, nu, tof (us) and the integer picture pixel (ig, inu) of each
    peak to the result of find_peaks."""
    out = find_peaks(image, covered, ladder, wanted, min_net)
    out["gamma"], out["nu"], out["tof"] = to_angles(out["centre"], corner,
                                                    pixel, edges)
    shape = np.asarray(image).shape
    out["ig"] = np.clip(np.rint(out["centre"][:, 0]).astype(int), 0,
                        shape[0] - 1)
    out["inu"] = np.clip(np.rint(out["centre"][:, 1]).astype(int), 0,
                         shape[1] - 1)
    return out


def to_angles(centre, corner, pixel, edges):
    """Fractional bin indices -> gamma, nu (deg) and TOF (us)."""
    centre = np.asarray(centre, dtype=float).reshape(-1, 3)
    gamma = corner[0] + (centre[:, 0] + 0.5)*pixel
    nu = corner[1] + (centre[:, 1] + 0.5)*pixel
    step = edges[1]/edges[0]
    tof = edges[0]*step**(centre[:, 2] + 0.5)
    return gamma, nu, tof


def q_lab(gamma, nu, tof, l1, l2, convert=3.956e-3, convention="Inelastic"):
    """Q in the laboratory frame, A-1, of a neutron scattered elastically in
    the direction (gamma, nu) with this TOF (from the moderator, us) and flight
    path L1 + L2 (m).  Mantid's convention: Q = ki - kf ('Inelastic', the
    default) or kf - ki ('Crystallography')."""
    g, n = np.radians(gamma), np.radians(nu)
    direction = np.column_stack([np.cos(n)*np.sin(g), np.sin(n),
                                 np.cos(n)*np.cos(g)])
    lam = convert*np.asarray(tof, float)/(l1 + np.asarray(l2, float))
    k = 2.0*np.pi/lam
    q = k[:, None]*(np.array([0.0, 0.0, 1.0]) - direction)
    if str(convention).lower().startswith("cryst"):
        q = -q
    return q, lam
