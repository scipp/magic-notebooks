"""Integration of the peaks of the Detectors tab, read from NeXus files with
h5py (no Qt, no Mantid): the events and geometry come from nexus_geometry,
the arithmetic from peak_integration.py (next to the reduction).

    live_voxels        voxels that ever record anything
    segment_scale      monitor (or number of pulses) of a segment
    build_vanadium     T_v and s_layer(lambda) of vanadium - empty, per A
    fit_placzek        the vanadium's inelastic (Placzek) factor 1 - A sin^2
                       theta, from its bank angles
    measure_shape      sigma_a, sigma_l(lambda), the tilt and n_a, n_t from
                       strong peaks
    predict            every reflection the UB puts on a bank in a segment
    integrate          net, sigma, normalised intensity of a list of peaks
"""
import numpy as np

import nexus_geometry as geo

import laue_index as li         # mantid_workflow/data_reduction, on sys.path
import peak_integration as pin

N_LAMBDA = 80                   # wavelength bins of the vanadium spectra
# CHANGED (30 Dec 2026): the vanadium counts of a voxel fell with the bank
# angle (0.979 at 60 deg, 0.956 at 110 deg against 10 deg in the Dec 2026
# Union runs).  McStas truth: elastic counts with the Debye-Waller factor
# undone are the same at every angle (0.3 %); all counts / those = 1 - A
# sin^2(theta), A = 0.06, the same at every wavelength (0.5 %): the
# vanadium's inelastic scattering (Placzek), which TOF cannot separate (with
# L1 >> L2 an inelastic neutron arrives at almost its incident lambda).  So
# the vanadium is divided by that factor; A is fitted from its bank angles
# (fit_placzek), PLACZEK_V when it has only one.
PLACZEK_V = 0.06                # about 3 m_n / M_V


# ------------------------------------------------------------ helpers --
def bank_path_in(handle, path):
    """The same bank (by name) in another file."""
    name = path.split("/")[-1]
    return geo.banks(handle).get(name)


def live_voxels(handles, bank_path):
    """Voxels with at least one event in any of the files."""
    live = None
    for h in handles:
        if h is None:
            continue
        path = bank_path_in(h, bank_path)
        if path is None:
            continue
        counts, _, _ = geo.bank_counts(h, path)
        live = counts > 0 if live is None else live | (counts > 0)
    return live


def pulses(handle, bank_path, seg):
    ev = geo.event_group(handle, bank_path)
    if ev is None or "event_time_zero" not in ev:
        return 0
    zero = np.asarray(ev["event_time_zero"][()], dtype=float)
    if seg is None:
        return len(zero)
    return int(((zero >= seg["start"]) & (zero < seg["stop"])).sum())


def segment_scale(handle, bank_path, seg, how="monitor"):
    """(value, what): the monitor counts in the segment (the first monitor
    holding anything, a cave monitor first), else the number of pulses."""
    if how == "monitor":
        mons = sorted(geo.monitors(handle).items(),
                      key=lambda kv: "cave" not in kv[0].lower())
        for name, path in mons:
            data = geo.monitor_data(handle, path)
            if "note" in data or data.get("per_frame") is None:
                continue
            frames = np.asarray(data["frame_times"], dtype=float)
            per = np.asarray(data["per_frame"], dtype=float)
            if seg is not None:
                use = (frames >= seg["start"]) & (frames < seg["stop"])
            else:
                use = np.ones(len(per), bool)
            total = float(per[use].sum())
            if total > 0:
                return total, "monitor %s" % name
    n = pulses(handle, bank_path, seg)
    return float(max(n, 1)), "pulses"


def matching(segs, seg, need_omega=False, tol=0.01):
    """Segments of another file at the bank angle(s) of seg (and its omega
    when asked)."""
    if seg is None:
        return list(segs) or [None]
    out = []
    for s in segs:
        if any(k in seg and k in s and abs(seg[k] - s[k]) > tol
               for k in ("a", "b")):
            continue
        if need_omega and "omega" in seg and "omega" in s and \
                abs(seg["omega"] - s["omega"]) > tol:
            continue
        out.append(s)
    return out


def _lambda(inst, t, l2):
    path = inst.l1 + inst.sample @ inst.beam + l2 + inst.t0_slope*li.CONVERT
    t = np.where((inst.unwrap > 0) & (t < inst.unwrap), t + li.FRAME_US, t)
    return li.CONVERT*(t - inst.t0)/path


# ----------------------------------------------------------- vanadium --
def sin2_theta(handle, bank_path, seg, beam=(0.0, 0.0, 1.0)):
    """sin^2(theta) of every voxel of the bank in segment seg."""
    xyz, _ = geo.bank_positions(handle, bank_path, geo.pick_for(seg))
    return np.sin(np.radians(pin.two_theta(xyz, beam))/2.0)**2


def build_vanadium(v_handle, e_handle, bank_path, seg, inst, voxels,
                   lam_range, how="monitor", notes=None, max_empty=0.7,
                   placzek_a=0.0):
    """pin.Vanadium of the vanadium (minus the empty, both per its scale)
    at the bank angle of seg (all its segments when none matches).  An
    empty holding more than max_empty of the vanadium's counts is not
    subtracted (a warning goes to notes): what is left would be noise.
    Each count is divided by the vanadium's 1 - placzek_a sin^2(theta) of
    its voxel in its segment (fit_placzek)."""
    notes = notes if notes is not None else []
    path_v = bank_path_in(v_handle, bank_path)
    if path_v is None:
        raise ValueError("the vanadium file has no bank %s"
                         % bank_path.split("/")[-1])
    edges = np.linspace(lam_range[0], lam_range[1], N_LAMBDA + 1)
    n_vox = len(voxels.xyz)
    n_layers = voxels.n_layers

    def collect(handle, path, sign, label):
        segs = geo.segments(handle, path)
        use = matching(segs, seg)
        if not use:
            use = segs or [None]
            notes.append("%s: no segment at A of this one; all %d summed"
                         % (label, len(use)))
        total = np.zeros(n_vox)
        hist = np.zeros(n_layers*N_LAMBDA)
        # CHANGED (20 Dec 2026): the variances too (sum of w^2 / scale^2);
        # the counts are per scale, so they are no longer Poisson counts
        t_var = np.zeros(n_vox)
        h_var = np.zeros(n_layers*N_LAMBDA)
        for s in use:
            scale, what = segment_scale(handle, path, s, how)
            t_sum = np.zeros(n_vox)
            h_sum = np.zeros(n_layers*N_LAMBDA)
            t_sq = np.zeros(n_vox)
            h_sq = np.zeros(n_layers*N_LAMBDA)
            corr = 1.0/(1.0 - placzek_a*sin2_theta(handle, path, s,
                                                   inst.beam)) \
                if placzek_a else None
            for vox, t, w in geo._events(handle, path, s):
                if corr is not None:
                    w = corr[vox] if w is None else w*corr[vox]
                t_sum += np.bincount(vox, weights=w, minlength=n_vox)
                w2 = None if w is None else w*w
                t_sq += np.bincount(vox, weights=w2, minlength=n_vox)
                lam = _lambda(inst, t, voxels.l2[vox])
                k = np.floor((lam - edges[0])/(edges[1] - edges[0])).astype(
                    int)
                ok = (k >= 0) & (k < N_LAMBDA)
                cell = voxels.layer[vox[ok]]*N_LAMBDA + k[ok]
                h_sum += np.bincount(cell,
                                     weights=None if w is None else w[ok],
                                     minlength=n_layers*N_LAMBDA)
                h_sq += np.bincount(cell,
                                    weights=None if w2 is None else w2[ok],
                                    minlength=n_layers*N_LAMBDA)
            total += sign*t_sum/scale
            hist += sign*h_sum/scale
            t_var += t_sq/scale**2
            h_var += h_sq/scale**2
        return total, hist, len(use), t_var, h_var

    total, hist, n_v, t_var, h_var = collect(v_handle, path_v, 1.0,
                                             "vanadium")
    notes.append("vanadium: %d segment(s) at this A" % n_v)
    if e_handle is not None:
        path_e = bank_path_in(e_handle, bank_path)
        if path_e is not None:
            t_e, h_e, n_e, tv_e, hv_e = collect(e_handle, path_e, -1.0,
                                                "empty")
            ratio = -t_e.sum()/max(total.sum(), 1e-300)
            if ratio > max_empty:
                notes.append(
                    "WARNING: the empty holds %.0f %% of the vanadium's "
                    "counts (per monitor): vanadium - empty would be mostly "
                    "noise, so the empty is NOT subtracted from the vanadium."
                    "  Is the empty file really an empty container?"
                    % (100*ratio))
            else:
                total, hist = total + t_e, hist + h_e
                t_var, h_var = t_var + tv_e, h_var + hv_e
                notes.append("empty subtracted from the vanadium (%d "
                             "segment(s), %.0f %% of its counts)"
                             % (n_e, 100*ratio))
    return pin.Vanadium(total, hist.reshape(n_layers, N_LAMBDA),
                        voxels.layer, edges, total_var=t_var,
                        layer_var=h_var.reshape(n_layers, N_LAMBDA))


def empty_ratio(v_handle, e_handle, bank_path, how="monitor"):
    """Counts per scale of the empty over those of the vanadium, whole
    files: well below 1 for a real empty container."""
    def per_scale(handle):
        path = bank_path_in(handle, bank_path)
        if path is None:
            return np.nan
        total = 0.0
        for s in geo.segments(handle, path) or [None]:
            counts, _, _ = geo.bank_counts(handle, path, s)
            total += counts.sum()/segment_scale(handle, path, s, how)[0]
        return total
    return per_scale(e_handle)/per_scale(v_handle)


def vanadium_segments(v_handle, bank_path, how="monitor",
                      beam=(0.0, 0.0, 1.0)):
    """(segments, counts per voxel of each, its scale, sin^2 theta of each
    voxel in it) of a vanadium bank, None with fewer than two segments."""
    path = bank_path_in(v_handle, bank_path)
    segs = geo.segments(v_handle, path)
    if len(segs) < 2:
        return None
    rows, scales, sin2 = [], [], []
    for s in segs:
        counts, _, _ = geo.bank_counts(v_handle, path, s)
        rows.append(counts)
        scales.append(segment_scale(v_handle, path, s, how)[0])
        sin2.append(sin2_theta(v_handle, path, s, beam))
    return segs, np.array(rows), np.array(scales), np.array(sin2)


def _angle_ratios(data, a):
    """Counts per scale of each segment / the first's, per group of 4096
    voxels, each count divided by 1 - a sin^2 theta of its voxel."""
    segs, rows, scales, sin2 = data
    groups = np.arange(rows.shape[1])//4096
    good = (np.array([np.bincount(groups, weights=r) for r in rows]) >
            400).all(axis=0)
    summed = np.array([np.bincount(groups, weights=r)
                       for r in rows/(1.0 - a*sin2)])
    return (summed[:, good]/scales[:, None])/(summed[0, good]/scales[0])


def vanadium_check(v_handle, bank_path, how="monitor", beam=(0.0, 0.0, 1.0),
                   a=0.0, data=None):
    """Counts per scale of each vanadium segment, by group of voxels: the
    ratio between bank angles should be 1 (the efficiency belongs to the
    voxel), once the counts are divided by 1 - a sin^2 theta.  Returns
    (labels, median ratio to the first, spread) or None (one segment)."""
    data = data or vanadium_segments(v_handle, bank_path, how, beam)
    if data is None:
        return None
    ratio = _angle_ratios(data, a)
    return ([geo.segment_label(s) for s in data[0]],
            np.median(ratio, axis=1), np.std(ratio, axis=1))


def fit_placzek(v_handle, bank_path, how="monitor", beam=(0.0, 0.0, 1.0),
                data=None):
    """A of the vanadium's 1 - A sin^2 theta for which the counts of each
    group of voxels are the same at every bank angle; None with one bank
    angle (or when the angles do not differ enough to tell)."""
    from scipy.optimize import minimize_scalar
    data = data or vanadium_segments(v_handle, bank_path, how, beam)
    if data is None:
        return None

    def cost(a):
        r = _angle_ratios(data, a)[1:]
        return float(np.sum(np.log(r)**2))
    best = minimize_scalar(cost, bounds=(-0.2, 0.4), method="bounded")
    flat = abs(cost(best.x + 0.01) - best.fun) < 1e-12
    return None if flat else float(best.x)


def resolve_placzek(v_handle, bank_path, how="monitor", beam=(0.0, 0.0, 1.0),
                    text="auto"):
    """A of the vanadium's 1 - A sin^2 theta from a field's text: auto
    (fitted from its bank angles, PLACZEK_V with one), or a number.
    Returns dict(a, source, check) - check: (labels, ratio before, spread,
    ratio after, spread) of vanadium_check, None with one bank angle."""
    text = (text or "").strip().lower()
    try:
        a = None if text in ("", "auto") else float(text)
    except ValueError:
        a = None
    path = bank_path_in(v_handle, bank_path)
    data = vanadium_segments(v_handle, path, how, beam) if path else None
    source = "given"
    if a is None:
        a = fit_placzek(v_handle, path, how, beam, data) if data else None
        source = "fitted from its bank angles"
        if a is None:
            a, source = PLACZEK_V, "default (one bank angle)"
    check = None
    if data is not None:
        before = vanadium_check(v_handle, path, how, beam, 0.0, data)
        after = vanadium_check(v_handle, path, how, beam, a, data)
        check = (before[0], before[1], before[2], after[1], after[2])
    return dict(a=a, source=source, check=check)


def say_placzek(say, bank_path, res):
    """The lines the windows print for resolve_placzek's result."""
    name = bank_path.split("/")[-1]
    say("  vanadium %s: counts divided by 1 - A sin²θ, A %.4f (%s)"
        % (name, res["a"], res["source"]))
    if res["check"] is None:
        return
    say("  vanadium %s, counts per scale against the first bank angle "
        "(median over voxel groups ± spread), as measured -> divided by "
        "1 - A sin²θ:" % name)
    for lab, r0, s0, r1, s1 in zip(*res["check"]):
        say("    %s: %.4f ± %.4f -> %.4f ± %.4f" % (lab, r0, s0, r1, s1))


# ------------------------------------------------------------- shape --
def _regions(handle, bank_path, seg, rows, shape, live, inst=None):
    xyz, _ = geo.bank_positions(handle, bank_path, geo.pick_for(seg))
    voxels = pin.Voxels(xyz, live)
    centres = pin.direction([r["gamma"] for r in rows],
                            [r["nu"] for r in rows])
    beam = (0.0, 0.0, 1.0) if inst is None else inst.beam
    unwrap = 0.0 if inst is None else inst.unwrap
    regions = pin.Regions(voxels, centres, [r["tof"] for r in rows],
                          [r["lam"] for r in rows], shape, len(xyz),
                          beam, unwrap)
    return voxels, regions


def measure_shape(handle, groups, start, live_of, mode="collar",
                  collar=pin.COLLAR, inst=None, rounds=3, tilt=True,
                  mosaic=True):
    """The shape from strong peaks.  groups: {(bank_path, seg index):
    (seg, rows)}, rows with gamma, nu, tof, lam.  Rounds of second moments
    (widths, and the tilt of the ridge in angle and time unless tilt=False,
    the cot theta term of sigma_l unless mosaic=False),
    then the saturation of n_a and n_t.  Returns (shape, info); info: peaks,
    tilt_peaks, p_at_limit (the lambda power of sigma_l stuck at a bound of
    fit_shape), curves."""
    shape = start.copy()
    shape.mode, shape.collar = mode, tuple(collar)
    info = {"tilt_peaks": 0}
    for round_ in range(rounds):
        lam_all, sa_all, sl_all = [], [], []
        tables, moms, hcs, tths = [], [], [], []
        for (path, _), (seg, rows) in groups.items():
            voxels, regions = _regions(handle, path, seg, rows, shape,
                                       live_of[path], inst)
            counts, squares, mom = regions.accumulate(
                geo._events(handle, path, seg), moments=True)
            sa, sl = pin.widths(counts, regions.voxel_table, regions.sa,
                                regions.sl)
            lam_all.append(regions.lam)
            sa_all.append(sa)
            sl_all.append(sl)
            tables.append((counts, squares, regions.voxel_table))
            moms.append(mom)
            hcs.append(regions.half_cot)
            tths.append(regions.tth)
        lam = np.concatenate(lam_all)
        tilt_now = shape.tilt
        shape, used = pin.fit_shape(lam, np.concatenate(sa_all),
                                    np.concatenate(sl_all), shape,
                                    np.concatenate(tths) if mosaic else None)
        info["peaks"] = used
        if tilt:
            change, n_tilt = pin.tilt_change(np.concatenate(moms),
                                             np.concatenate(hcs))
            shape.tilt = float(np.clip(tilt_now + change, *pin.TILT_RANGE))
            info["tilt_peaks"] = n_tilt
    info["p_at_limit"] = shape.p <= -3.0 + 1e-9 or shape.p >= 1.0 - 1e-9
    counts = np.concatenate([t[0] for t in tables])
    squares = np.concatenate([t[1] for t in tables])
    vt = np.concatenate([t[2] for t in tables])
    strong = np.arange(len(counts))
    n_a, n_t, curves = pin.saturation(counts, squares, vt, strong, mode,
                                      collar)
    shape.n_a, shape.n_t = n_a, n_t
    info["curves"] = curves
    return shape, info


# ----------------------------------------------------------- predict --
def predict(handle, bank_path, seg, model, inst, lam_range, live, shape,
            d_min=0.0, frame=(1000.0, li.FRAME_US)):
    """Peak rows (as the tab's) of every reflection that lands on a live
    voxel of the bank in this segment, with a time inside the frame."""
    omega = 0.0 if seg is None else float(seg.get("omega", 0.0))
    rot = li.goniometer([omega])[0]
    pred = pin.predict_reflections(model, inst, rot, lam_range, d_min)
    if not len(pred["lam"]):
        return []
    xyz, _ = geo.bank_positions(handle, bank_path, geo.pick_for(seg))
    voxels = pin.Voxels(xyz, live)
    # most reflections miss the bank: a box in (gamma, nu) first, the
    # nearest live voxel only for what falls in it
    margin = 2.0
    g_v = np.degrees(np.arctan2(voxels.dirs[:, 0], voxels.dirs[:, 2]))
    n_v = np.degrees(np.arcsin(np.clip(voxels.dirs[:, 1], -1, 1)))
    g_p = np.degrees(np.arctan2(pred["d"][:, 0], pred["d"][:, 2]))
    n_p = np.degrees(np.arcsin(np.clip(pred["d"][:, 1], -1, 1)))
    box = (g_p >= g_v.min() - margin) & (g_p <= g_v.max() + margin) & \
        (n_p >= n_v.min() - margin) & (n_p <= n_v.max() + margin)
    angle = np.full(len(g_p), np.inf)
    if box.any():
        angle[box] = voxels.nearest(pred["d"][box])[1]
    on = angle <= max(0.5, 2*shape.sigma_a)
    rows = []
    chord = 2*np.sin(np.radians(0.5)/2)
    idx = np.nonzero(on)[0]
    near = voxels.tree.query_ball_point(pred["d"][idx], chord)
    for i, hits in zip(idx, near):
        if not hits:
            continue
        pos = voxels.xyz[voxels.index[hits]].mean(axis=0)
        l2 = float(np.linalg.norm(pos))
        tof = float(pin.flight_tof(inst, pred["lam"][i], l2))
        if inst.unwrap > 0 and tof >= li.FRAME_US:
            tof -= li.FRAME_US
        if not frame[0] <= tof < frame[1]:
            continue
        d = pred["d"][i]
        rows.append(dict(
            bank=bank_path.split("/")[-1], path=bank_path,
            segment=None if seg is None else seg["index"], omega=omega,
            a=np.nan if seg is None else seg.get("a", np.nan),
            b=np.nan if seg is None else seg.get("b", np.nan),
            flip=np.nan if seg is None else seg.get("flip", np.nan),
            gamma=float(np.degrees(np.arctan2(d[0], d[2]))),
            nu=float(np.degrees(np.arctan2(d[1], np.hypot(d[0], d[2])))),
            tof=tof, net=np.nan, z=np.nan, xyz=pos, step=0.004,
            predicted=True,
            index=dict(hkl=tuple(int(v) for v in pred["hkl"][i]),
                       m=tuple(int(v) for v in pred["m"][i]),
                       domain=int(pred["domain"][i]) + 1, dev=np.nan,
                       lam=float(pred["lam"][i]),
                       d=float(2*np.pi/pred["q"][i]), dangle=np.nan,
                       dtof=np.nan)))
    return rows


# --------------------------------------------------------- integrate --
def integrate(handle, bank_path, seg, rows, shape, inst, live,
              empty=None, vanadium=None, how="monitor", use_lorentz=True,
              notes=None):
    """Integrate rows (dicts with gamma, nu, tof, lam) of one bank and
    segment.  empty: an h5py handle (its segment(s) at the same A and omega,
    else the same A, are integrated in the same regions and subtracted,
    per their scale).  vanadium: a pin.Vanadium for this A.  Returns one
    dict per row: I, sigma, i_norm, s_norm (before the common scale),
    coverage, overlap, two_theta, lam, scale."""
    notes = notes if notes is not None else []
    voxels, regions = _regions(handle, bank_path, seg, rows, shape, live,
                               inst)
    counts, squares = regions.accumulate(geo._events(handle, bank_path, seg))
    res = pin.net(counts, squares, regions.voxel_table, shape.n_a,
                  shape.n_t, shape.mode, shape.collar)
    scale, what = segment_scale(handle, bank_path, seg, how)
    value, var = res["net"], res["var"]
    if empty is not None:
        path_e = bank_path_in(empty, bank_path)
        segs_e = geo.segments(empty, path_e) if path_e else []
        use = matching(segs_e, seg, need_omega=True) or matching(segs_e, seg)
        if use:
            for s in use:
                c_e, q_e = regions.accumulate(geo._events(empty, path_e, s))
                r_e = pin.net(c_e, q_e, regions.voxel_table, shape.n_a,
                              shape.n_t, shape.mode, shape.collar)
                f = scale/segment_scale(empty, path_e, s, how)[0]/len(use)
                value = value - f*r_e["net"]
                var = var + f*f*r_e["var"]
        else:
            notes.append("segment %s: no empty segment at its bank angle - "
                         "not subtracted" % (seg["index"] if seg else "-"))
    lam = regions.lam
    tth = pin.two_theta(regions.centres, inst.beam)
    factor = pin.lorentz(lam, tth) if use_lorentz else np.ones(len(lam))
    norm = np.ones(len(lam))
    rel_v = np.zeros(len(lam))
    if vanadium is not None:
        fp = regions.ua <= shape.n_a
        v_value, rel_v = vanadium.expected(regions.peak[fp], regions.vox[fp],
                                           lam)
        norm = v_value
    cover = pin.coverage(res["footprint"], shape, voxels.density)
    over = pin.overlaps(regions.centres, regions.tof, shape, lam, inst.beam,
                        inst.unwrap)
    out = []
    for k in range(len(rows)):
        sig = float(np.sqrt(max(var[k], 0.0)))
        ok = np.isfinite(norm[k]) and norm[k] > 0
        i_norm = value[k]*factor[k]/(norm[k]*scale) if ok else np.nan
        s_norm = (np.hypot(sig/abs(value[k]) if value[k] else 0.0,
                           rel_v[k])*abs(i_norm) if value[k] else
                  sig*factor[k]/(norm[k]*scale)) if ok else np.nan
        out.append(dict(I=float(value[k]), sigma=sig, i_norm=float(i_norm),
                        s_norm=float(s_norm), coverage=float(cover[k]),
                        overlap=bool(over[k]), two_theta=float(tth[k]),
                        lam=float(lam[k]), scale=scale, scale_by=what,
                        background=float(res["background"][k])))
    return out
