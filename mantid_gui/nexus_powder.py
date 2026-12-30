"""Powder reduction of the Detectors tab, read from NeXus files with h5py
(no Qt, no Mantid); the events, wavelengths, scales and the vanadium's
inelastic factor come from nexus_geometry and nexus_integration.

Every event goes to d = lambda / (2 sin theta) with the 2theta and L2 of its
voxel in its segment (each segment at its own bank angle), into groups of
2theta.  The vanadium of the same voxels, histogrammed with the same 2theta
(its counts belong to the voxel: efficiency, solid angle and spectrum; all
its bank angles summed, each per its own scale, each count divided by its
1 - A sin^2 theta), divides it bin by bin:

    I_g(d) = sum_seg S_seg,g(d) / scale_seg  /  sum_seg V_g(d; seg)

(empty container subtracted from both, per scale, when given).  The result
is a pattern per group against the focused TOF t = Dtt1 d, Dtt1 = 2 x
252.78 us/(A m) x L x sin(theta) of the group (L = L1 + L2, theta: their
vanadium-weighted means): what cryspy reads as a TOF experiment
(_tof_parameters_zero 0, _tof_parameters_dtt1, _tof_parameters_2theta_bank,
_tof_meas_time / _intensity / _intensity_sigma).  cryspy applies the TOF
Lorentz factor d^4 sin(theta) itself and needs no incident spectrum: the
vanadium has divided it out.

    focus        the patterns of one bank
    write_cryspy one data block per group (.rcif)
    write_csv    the same as a table
"""
import numpy as np

import nexus_geometry as geo
import nexus_integration as ni

import peak_integration as pin  # mantid_workflow/data_reduction, on sys.path

TWO_NEUTRON = 2*geo.NEUTRON     # us per (A m): t = 2 x 252.78 x L sin(theta) d
D_STEP = 0.001                  # bin width dd/d (logarithmic bins)
TTH_WIDTH = 10.0                # deg, width of a 2theta group
V_MIN = 0.02                    # bins with less vanadium than this x the
                                # median of their group are left out


def groups_of(tth, edges):
    """Group index of each 2theta (-1 outside the edges)."""
    g = np.searchsorted(edges, tth, side="right") - 1
    return np.where((g >= 0) & (g < len(edges) - 1), g, -1)


def tth_edges(handle, bank_path, segs, beam, live, width=TTH_WIDTH,
              lo=None, hi=None):
    """Groups of `width` deg covering the 2theta of the live voxels in all
    segments (or lo..hi)."""
    tths = [pin.two_theta(geo.bank_positions(handle, bank_path,
                                             geo.pick_for(s))[0], beam)[live]
            for s in segs]
    a = np.floor(min(t.min() for t in tths)/width)*width if lo is None else lo
    b = np.ceil(max(t.max() for t in tths)/width)*width if hi is None else hi
    return np.arange(a, b + 0.5*width, width)


def d_edges(d_min, d_max, step=D_STEP):
    n = int(np.ceil(np.log(d_max/d_min)/np.log1p(step)))
    return d_min*(1 + step)**np.arange(n + 1)


def _histogram(handle, path, seg, tth, l2, group, inst, edges, n_groups,
               lam_band, weight_of=None):
    """Counts and sums of squared weights (n_groups, n_d) of the events of
    one segment, each at the 2theta, L2 and group of its voxel given here;
    and the counts per voxel.  weight_of: a factor per voxel."""
    n_d = len(edges) - 1
    hist = np.zeros(n_groups*n_d)
    squares = np.zeros(n_groups*n_d)
    per_voxel = np.zeros(len(tth))
    half = np.sin(np.radians(tth)/2.0)
    for vox, t, w in geo._events(handle, path, seg):
        if weight_of is not None:
            w = weight_of[vox] if w is None else w*weight_of[vox]
        per_voxel += np.bincount(vox, weights=w, minlength=len(tth))
        lam = ni._lambda(inst, t, l2[vox])
        g = group[vox]
        ok = (g >= 0) & (lam >= lam_band[0]) & (lam < lam_band[1])
        d = lam[ok]/(2.0*half[vox[ok]])
        k = np.searchsorted(edges, d, side="right") - 1
        good = (k >= 0) & (k < n_d)
        cell = g[ok][good]*n_d + k[good]
        ww = np.ones(len(cell)) if w is None else w[ok][good]
        hist += np.bincount(cell, weights=ww, minlength=hist.size)
        squares += np.bincount(cell, weights=ww*ww, minlength=hist.size)
    return (hist.reshape(n_groups, n_d), squares.reshape(n_groups, n_d),
            per_voxel)


def _scaled_sum(handle, path, segs, tth, l2, group, inst, edges, n_groups,
                lam_band, how, sign=1.0, weights=None, divide=1.0):
    """sign x sum over segs of the histograms per their scale (and the
    squares per scale^2); weights(seg): a factor per voxel or None."""
    hist = squares = per_voxel = 0.0
    for s in segs:
        scale = ni.segment_scale(handle, path, s, how)[0]*divide
        h, q, v = _histogram(handle, path, s, tth, l2, group, inst, edges,
                             n_groups, lam_band,
                             weights(s) if weights else None)
        hist = hist + sign*h/scale
        squares = squares + q/scale**2
        per_voxel = per_voxel + sign*v/scale
    return hist, squares, per_voxel


def focus(handle, bank_path, segs, v_handle, inst, edges_tth,
          d_step=D_STEP, lam_band=(0.3, 20.0), how="monitor", e_handle=None,
          placzek_a=0.0, live=None, v_min=V_MIN, notes=None):
    """The patterns of one bank: a list of dicts per group with tth, l2,
    dtt1, d, tof, I, sigma (bins with enough vanadium), and counts (sample
    counts per bin, per scale)."""
    notes = notes if notes is not None else []
    segs = list(segs) or [None]
    xyz0, _ = geo.bank_positions(handle, bank_path, geo.pick_for(segs[0]))
    l2 = np.linalg.norm(xyz0, axis=1)          # the same at any bank angle
    live = np.ones(len(l2), bool) if live is None else np.asarray(live, bool)
    n_g = len(edges_tth) - 1
    s_lo = np.sin(np.radians(max(edges_tth[0], 1.0))/2)
    s_hi = np.sin(np.radians(min(edges_tth[-1], 179.0))/2)
    edges = d_edges(lam_band[0]/(2*s_hi), lam_band[1]/(2*s_lo), d_step)
    v_path = ni.bank_path_in(v_handle, bank_path)
    if v_path is None:
        raise ValueError("the vanadium file has no bank %s"
                         % bank_path.split("/")[-1])
    v_segs = geo.segments(v_handle, v_path) or [None]
    e_path = ni.bank_path_in(e_handle, bank_path) if e_handle else None
    e_segs = (geo.segments(e_handle, e_path) or [None]) if e_path else []
    if e_handle is not None and e_path is None:
        notes.append("the empty file has no bank %s: not subtracted"
                     % bank_path.split("/")[-1])

    def v_weights(s):
        if not placzek_a:
            return None
        return 1.0/(1.0 - placzek_a*ni.sin2_theta(v_handle, v_path, s,
                                                  inst.beam))

    shape = (n_g, len(edges) - 1)
    sample, sample_sq = np.zeros(shape), np.zeros(shape)
    van, van_sq = np.zeros(shape), np.zeros(shape)
    w_tth, w_l2, w_sum = np.zeros(n_g), np.zeros(n_g), np.zeros(n_g)
    v_cache = {}
    for seg in segs:
        xyz, _ = geo.bank_positions(handle, bank_path, geo.pick_for(seg))
        tth = pin.two_theta(xyz, inst.beam)
        group = np.where(live, groups_of(tth, edges_tth), -1)
        args = (tth, l2, group, inst, edges, n_g, lam_band, how)
        h, q, _ = _scaled_sum(handle, bank_path, [seg], *args)
        sample += h
        sample_sq += q
        if e_segs:
            use = ni.matching(e_segs, seg, need_omega=True) or \
                ni.matching(e_segs, seg) or e_segs
            h, q, _ = _scaled_sum(e_handle, e_path, use, *args, sign=-1.0,
                                  divide=len(use))
            sample += h
            sample_sq += q
        key = None if seg is None else (seg.get("a"), seg.get("b"))
        if key not in v_cache:
            h, q, per_voxel = _scaled_sum(v_handle, v_path, v_segs, *args,
                                          weights=v_weights)
            if e_segs:
                he, qe, pe = _scaled_sum(e_handle, e_path, e_segs, *args,
                                         sign=-1.0, weights=v_weights)
                h, q, per_voxel = h + he, q + qe, per_voxel + pe
            v_cache[key] = (h, q, per_voxel)
        h, q, per_voxel = v_cache[key]
        van += h
        van_sq += q
        on = group >= 0
        w_tth += np.bincount(group[on], weights=per_voxel[on]*tth[on],
                             minlength=n_g)
        w_l2 += np.bincount(group[on], weights=per_voxel[on]*l2[on],
                            minlength=n_g)
        w_sum += np.bincount(group[on], weights=per_voxel[on], minlength=n_g)
    notes.append("vanadium: %d segment(s), each per its scale, summed%s"
                 % (len(v_segs), "; empty subtracted" if e_segs else ""))
    d = np.sqrt(edges[:-1]*edges[1:])
    # an empty bin still has the error of one event of the typical weight
    one = sample_sq.sum()/max(sample.sum(), 1e-300)
    out = []
    for g in range(n_g):
        if w_sum[g] <= 0:
            continue
        v = van[g]
        positive = v > 0
        if not positive.any():
            continue
        keep = positive & (v >= v_min*np.median(v[positive]))
        theta = np.radians(w_tth[g]/w_sum[g])/2.0
        length = inst.l1 + inst.sample @ inst.beam + w_l2[g]/w_sum[g]
        dtt1 = TWO_NEUTRON*length*np.sin(theta)
        s, vk = sample[g][keep], v[keep]
        i = s/vk
        var_s = np.maximum(sample_sq[g][keep], one**2)
        sigma = np.sqrt(var_s/vk**2 + i**2*van_sq[g][keep]/vk**2)
        out.append(dict(group=g, tth=float(np.degrees(2*theta)),
                        tth_range=(float(edges_tth[g]),
                                   float(edges_tth[g + 1])),
                        l2=float(w_l2[g]/w_sum[g]), dtt1=float(dtt1),
                        d=d[keep], tof=dtt1*d[keep], I=i, sigma=sigma,
                        counts=sample[g][keep]))
    return out


def write_cryspy(name, patterns, header=()):
    """One cryspy TOF data block per group: parameters (zero 0, dtt1,
    2theta_bank) and the measured points.  The phase, profile and background
    blocks are cryspy's to add (see the comment at the top)."""
    with open(name, "w") as f:
        f.write("# MAGiC powder reduction (mantid_gui/nexus_powder.py)\n")
        for line in header:
            f.write("# %s\n" % line)
        f.write("# intensity: sample / vanadium per bin (same voxels, same "
                "d), against the focused TOF\n# t = dtt1 d (zero 0, dtt2 0); "
                "add _phase, _tof_profile and _tof_background to fit\n")
        for p in patterns:
            lo, hi = p["tth_range"]
            f.write("\ndata_magic_tth_%03.0f_%03.0f\n\n" % (lo, hi))
            f.write("# 2theta %.1f..%.1f deg, L2 %.4f m\n" % (lo, hi, p["l2"]))
            f.write("_tof_parameters_zero 0.0\n")
            f.write("_tof_parameters_dtt1 %.4f\n" % p["dtt1"])
            f.write("_tof_parameters_dtt2 0.0\n")
            f.write("_tof_parameters_2theta_bank %.4f\n\n" % p["tth"])
            f.write("loop_\n_tof_meas_time\n_tof_meas_intensity\n"
                    "_tof_meas_intensity_sigma\n")
            for t, i, s in zip(p["tof"], p["I"], p["sigma"]):
                f.write("%.3f %.6g %.6g\n" % (t, i, s))


def write_csv(name, patterns):
    with open(name, "w") as f:
        f.write("tth_from,tth_to,tth,l2,dtt1,tof,d,intensity,sigma,counts\n")
        for p in patterns:
            lo, hi = p["tth_range"]
            for t, d, i, s, c in zip(p["tof"], p["d"], p["I"], p["sigma"],
                                     p["counts"]):
                f.write("%g,%g,%.4f,%.5f,%.4f,%.3f,%.6f,%.6g,%.6g,%.6g\n"
                        % (lo, hi, p["tth"], p["l2"], p["dtt1"], t, d, i, s,
                           c))
