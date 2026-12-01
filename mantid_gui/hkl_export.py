"""Reflection files in and out: no physics, only formats.

Out:
  * SHELX HKLF 2   h k l F^2 sigma batch lambda, FORMAT(3I4,2F8.2,I4,F8.4),
                   ended by a 0 0 0 line.  F8.2 holds at most 99999.99, so the
                   intensities are multiplied by one common factor when they
                   would not fit (the factor is reported; it does not change
                   anything a refinement program fits, which has its own scale).
  * columns        h k l F^2 sigma lambda run, free format, full precision.

In (the reference to compare with):
  * cif2hkl output (the one used so far): h k l ... with |F|^2 in column 6
  * SHELX HKLF 4 / HKLF 2: F^2 in columns 4 (3I4,F8.2 fixed format read as
    fixed columns, so negative indices glued together are read right)
"""
import numpy as np


def _scale_to_fit(intensity, sigma, limit=99999.0):
    top = max(float(np.nanmax(np.abs(intensity))) if len(intensity) else 0.0,
              float(np.nanmax(sigma)) if len(sigma) else 0.0)
    return 1.0 if top <= limit else limit/top


def write_shelx_hklf2(path, hkl, intensity, sigma, wavelength, batch,
                      scale=None):
    """Write HKLF 2; returns the factor the intensities were multiplied by."""
    intensity = np.asarray(intensity, dtype=float)
    sigma = np.asarray(sigma, dtype=float)
    if scale is None:
        scale = _scale_to_fit(intensity, sigma)
    with open(path, "w") as handle:
        for (h, k, l), i, s, b, lam in zip(np.asarray(hkl, dtype=int),
                                           intensity*scale, sigma*scale,
                                           np.asarray(batch, dtype=int),
                                           np.asarray(wavelength, dtype=float)):
            handle.write("%4d%4d%4d%8.2f%8.2f%4d%8.4f\n"
                         % (h, k, l, i, s, b, lam))
        handle.write("%4d%4d%4d%8.2f%8.2f%4d%8.4f\n" % (0, 0, 0, 0, 0, 0, 0))
    return scale


def write_columns(path, hkl, intensity, sigma, wavelength, runs):
    with open(path, "w") as handle:
        handle.write("#    h    k    l          F2       sigma   lambda  run\n")
        for (h, k, l), i, s, lam, run in zip(np.asarray(hkl, dtype=int),
                                             intensity, sigma, wavelength,
                                             runs):
            handle.write("%5d%5d%5d %12.4f %11.4f %8.5f  %s\n"
                         % (h, k, l, i, s, lam, run))


def read_reference(path):
    """{(h, k, l): F^2} from cif2hkl output or a SHELX hkl file."""
    lines = [ln for ln in open(path) if ln.strip()
             and not ln.lstrip().startswith(("#", "!"))]
    table = {}
    if not lines:
        return table
    first = lines[0].split()
    cif2hkl = len(first) >= 6 and all("." not in v for v in first[:3])
    for line in lines:
        try:
            if cif2hkl:
                parts = line.split()
                h, k, l = (int(v) for v in parts[:3])
                value = float(parts[5])
            else:
                h, k, l = (int(line[i:i + 4]) for i in (0, 4, 8))
                value = float(line[12:20])
        except (ValueError, IndexError):
            continue
        if h == k == l == 0:
            if cif2hkl:
                continue
            break               # the end of a SHELX file
        table[(h, k, l)] = value
    return table


def lookup(reference, hkl):
    """F^2 of each (h, k, l): the same index if it is there, else |h| |k| |l|
    (the mmm rule check_intensities.py uses); NaN where neither is."""
    out = np.full(len(hkl), np.nan)
    absolute = {}
    for (h, k, l), v in reference.items():
        absolute.setdefault((abs(h), abs(k), abs(l)), v)
    for n, (h, k, l) in enumerate(np.asarray(hkl, dtype=int)):
        key = (int(h), int(k), int(l))
        if key in reference:
            out[n] = reference[key]
        else:
            out[n] = absolute.get((abs(key[0]), abs(key[1]), abs(key[2])),
                                  np.nan)
    return out


def agreement(intensity, f2):
    """check_intensities.py's numbers: robust k (median I/F^2 of
    the stronger half), R(F^2) with that k, and the correlation."""
    i = np.asarray(intensity, dtype=float)
    f = np.asarray(f2, dtype=float)
    ok = np.isfinite(f) & (f > 0) & np.isfinite(i)
    i, f = i[ok], f[ok]
    if len(i) < 3:
        return None
    upper = f >= np.median(f)
    k = float(np.median(i[upper]/f[upper]))
    r = float(np.sum(np.abs(i/k - f))/np.sum(f))
    corr = float(np.corrcoef(i, f)[0, 1])
    return dict(n=len(i), k=k, r=r, corr=corr)
