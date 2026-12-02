"""t0(lambda) of a run from its two pulse-shaping choppers (numpy and h5py
only), shared by magic_workflow.py and the NeXus window of the GUI.

The time a neutron left the moderator is not recorded; what the choppers let
through fixes it: t0(lambda) = mean emission time (+ the moderator lag) of
the neutrons of wavelength lambda that pass both disks.  A straight line
a + b lambda is fitted, the form magic_workflow.py applies (t0 = a, and b as
an effective L1 = L1 + b h/m).
"""
import numpy as np

MODERATOR_LAG = (667.0, -261.0)  # lag = A + B lambda, us (magic_workflow.py
                                 # --moderator-lag; 14 Hz diamond calibration)
T0_FALLBACK = (2095.8, -260.9)   # diamond calibration, when a file has no
                                 # usable pulse-shaping choppers
_PULSE_US = 2857.0          # ESS pulse length
_US_PER_M_A = 1.0e6/3956.034   # flight time per metre per Angstrom, us
_CHOPPER_LAMBDA = (0.3, 3.0, 0.005)   # grid of chopper_t0, A


def _read_disk(handle, name):
    """One NXdisk_chopper of the file as a dict, or (None, why)."""
    path = None
    for entry in handle:
        if "instrument" in handle[entry] and \
                name in handle[entry]["instrument"]:
            path = "%s/instrument/%s" % (entry, name)
            break
    if path is None:
        return None, "no %s in the file" % name
    group = handle[path]

    def log(key):
        if key not in group:
            return None
        node = group[key]
        node = node["value"] if hasattr(node, "keys") and "value" in node \
            else node
        values = np.atleast_1d(np.asarray(node[()], dtype=float))
        values = values[np.isfinite(values)]
        return values if values.size else None
    speed = log("rotation_speed")
    if speed is None:
        speed = log("rotation_speed_setpoint")
    delay = log("delay")
    edges = log("slit_edges")
    distance = log("transformations/distance")
    missing = [k for k, v in (("rotation_speed", speed), ("delay", delay),
                              ("slit_edges", edges),
                              ("transformations/distance", distance))
               if v is None]
    if missing:
        return None, "%s has no %s" % (name, ", ".join(missing))
    nu = abs(float(np.mean(speed)))
    slits = [(0.5*(edges[i] + edges[i + 1]), edges[i + 1] - edges[i])
             for i in range(0, edges.size - 1, 2)]
    return dict(name=name, nu=nu, speed=float(np.mean(speed)),
                delay_us=float(delay[-1])*1e-3, slits=slits,
                distance=float(distance[0])), None


def chopper_t0(path, band=None, moderator_lag=MODERATOR_LAG):
    """t0(lambda) of one run from its two pulse-shaping choppers.

    Emission time s uniform over the ESS pulse [0, 2857 us], plus the
    moderator lag A + B lambda (--moderator-lag).  A neutron of wavelength
    lambda passes disk i at s + lag + L_i lambda 252.778 us and gets through
    if, at BOTH disks, that time lies in one of the slit windows: slit j is
    centred on the beam at delay + c_j/(360 |nu|) (c_j = the centre of its
    slit_edges, the converter's convention), half-width w_j/(2 360 |nu|),
    periodic in 1/|nu|.  t0(lambda) = mean of s + lag over what gets
    through.  A straight line a + b lambda is fitted over the band (given,
    else where anything gets through), weighted by the transmitted fraction.
    Returns a dict, or (None, why) for a fallback.
    """
    try:
        import h5py
    except ImportError:
        return None, "h5py is not available"
    disks = []
    try:
        with h5py.File(path, "r") as handle:
            for name in ("pulse_shape_chopper_1", "pulse_shape_chopper_2"):
                disk, why = _read_disk(handle, name)
                if disk is None:
                    return None, why
                disks.append(disk)
    except (OSError, KeyError, ValueError) as trouble:
        return None, "the file could not be read (%s)" % trouble
    parked = [d["name"] for d in disks if d["nu"] < 0.5]
    if parked:
        return None, "%s parked (speed %s Hz)" % (
            " and ".join(parked),
            ", ".join("%.2f" % d["speed"] for d in disks))
    lo, hi, step = _CHOPPER_LAMBDA
    lam = np.arange(lo, hi + 0.5*step, step)
    s = np.linspace(0.0, _PULSE_US, 2858)
    lag = moderator_lag[0] + moderator_lag[1]*lam
    emitted = s[None, :] + lag[:, None]                       # (lambda, s)
    through = np.ones(emitted.shape, dtype=bool)
    for disk in disks:
        period = 1.0e6/disk["nu"]
        t = emitted + disk["distance"]*lam[:, None]*_US_PER_M_A
        open_ = np.zeros(emitted.shape, dtype=bool)
        for centre, width in disk["slits"]:
            middle = disk["delay_us"] + centre/(360.0*disk["nu"])*1e6
            half = width/(2.0*360.0*disk["nu"])*1e6
            off = (t - middle + 0.5*period) % period - 0.5*period
            open_ |= np.abs(off) <= half
        through &= open_
    fraction = through.mean(axis=1)
    count = through.sum(axis=1)
    t0 = np.where(count > 0, (emitted*through).sum(axis=1)/np.maximum(count, 1),
                  np.nan)
    passing = fraction > 0
    if not passing.any():
        return None, "the two disks have no common opening for 0.3 .. 3 A"
    use = passing.copy()
    if band is not None:
        use &= (lam >= band[0]) & (lam <= band[1])
    if use.sum() < 2:
        return None, "nothing gets through in the band %.3f .. %.3f A" % band
    weight = fraction[use]
    b, a = np.polyfit(lam[use], t0[use], 1, w=np.sqrt(weight))
    residual = t0[use] - (a + b*lam[use])
    return dict(a=float(a), b=float(b), disks=disks,
                residual=float(np.abs(residual).max()),
                passing=(float(lam[passing].min()), float(lam[passing].max())),
                fit=(float(lam[use].min()), float(lam[use].max())),
                lam=lam, t0=t0, fraction=fraction)
