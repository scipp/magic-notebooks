"""What the viewer's Instrument, Detectors and Monitors views read from a
NeXus file (h5py only, no Mantid, nothing written).

* positions of components from their NXtransformations chains
  (depends_on -> translation / rotation -> ... -> "."); the origin is where the
  chains end, which in the MAGiC/CODA files is the sample;
* time segments of constant settings (sample rotation, bank angles, spin
  flipper), the same cut as magic_workflow.py's merged-file support, read here
  again so that the GUI does not import the workflow;
* events per voxel and their positions for a segment, a bank and a TOF window;
* monitor spectra (NXevent_data or the CODA NXdata histogram per frame).

Convention (magic_workflow.py section 101): a bank angle is a right-handed
rotation about +y of the bank's geometry, which the files carry at 0 deg.
The NXpositioner the bank's chain points at (detector_a_rotation/value) has
no transformation_type, so a rotation about +y is assumed for it.
"""
import numpy as np

try:
    import h5py
except ImportError:
    h5py = None

NEUTRON = 252.7784      # µs per (Å · m): t = 252.78 · λ · L


def _text(value):
    if isinstance(value, bytes):
        return value.decode("utf-8", "replace")
    if isinstance(value, np.ndarray) and value.size == 1:
        return _text(value.reshape(-1)[0])
    if isinstance(value, np.generic):
        return str(value.item())
    return str(value)


def nx_class(obj):
    return _text(obj.attrs.get("NX_class", b""))


def entry_of(handle):
    for k in handle:
        if nx_class(handle[k]) == "NXentry":
            return handle[k]
    return handle[list(handle)[0]]


# ------------------------------------------------------- transformations --
def _rotation(axis, degrees):
    axis = np.asarray(axis, dtype=float)
    axis = axis/max(np.linalg.norm(axis), 1e-12)
    a = np.radians(degrees)
    x, y, z = axis
    c, s, C = np.cos(a), np.sin(a), 1 - np.cos(a)
    return np.array([[c + x*x*C, x*y*C - z*s, x*z*C + y*s],
                     [y*x*C + z*s, c + y*y*C, y*z*C - x*s],
                     [z*x*C - y*s, z*y*C + x*s, c + z*z*C]])


def _value(obj, pick):
    """The number a transformation stands for: a dataset's (first) value,
    or an NXlog/NXpositioner's value chosen by `pick` (a function of the
    array of values and their times, None = the first)."""
    if isinstance(obj, h5py.Group):
        for key in ("value", "average_value"):
            if key in obj:
                inner = obj[key]
                if isinstance(inner, h5py.Group):
                    return _value(inner, pick)
                values = np.asarray(inner[()], dtype=float).ravel()
                times = np.asarray(obj["time"][()], dtype=float).ravel() \
                    if "time" in obj else None
                if values.size == 0:
                    return 0.0
                return float(pick(values, times)) if pick else \
                    float(values[0])
        return 0.0
    values = np.asarray(obj[()], dtype=float).ravel()
    return float(values[0]) if values.size else 0.0


def chain(handle, start, pick=None, limit=64):
    """The 4x4 matrix of a depends_on chain starting at path `start`,
    and the list of its steps (for the tooltip)."""
    matrix = np.eye(4)
    steps = []
    path = start
    while path and path != "." and limit:
        limit -= 1
        try:
            obj = handle[path]
        except KeyError:
            steps.append("missing %s" % path)
            break
        kind = _text(obj.attrs.get("transformation_type", b""))
        vector = np.asarray(obj.attrs.get("vector", [0, 0, 1]), dtype=float)
        offset = np.asarray(obj.attrs.get("offset", [0, 0, 0]), dtype=float)
        units = _text(obj.attrs.get("units", b""))
        value = _value(obj, pick)
        if not kind:
            # an NXpositioner value without attributes: the bank rotations
            if isinstance(obj, h5py.Group) and "rotation" in path.lower():
                kind, vector, units = "rotation", np.array([0., 1., 0.]), "deg"
            else:
                kind = "translation"
                value = 0.0
        step = np.eye(4)
        if kind == "rotation":
            degrees = np.degrees(value) if units.startswith("rad") else value
            step[:3, :3] = _rotation(vector, degrees)
            steps.append("%s: rotate %.4g deg about %s" % (path, degrees,
                                                           np.round(vector, 3)))
        else:
            scale = {"mm": 1e-3, "cm": 1e-2}.get(units, 1.0)
            norm = np.linalg.norm(vector)
            unit = vector/norm if norm > 0 else vector
            step[:3, 3] = unit*value*scale
            steps.append("%s: move %.5g m along %s" % (path, value*scale,
                                                       np.round(unit, 3)))
        step[:3, 3] += offset
        # this step acts on what was built so far (the object's own frame)
        matrix = step @ matrix
        nxt = obj.attrs.get("depends_on", None)
        if nxt is None and isinstance(obj, h5py.Group) and "depends_on" in obj:
            nxt = obj["depends_on"][()]
        path = _text(nxt) if nxt is not None else "."
        if path and not path.startswith("/") and path != ".":
            parent = obj.parent.name
            path = parent.rstrip("/") + "/" + path
    return matrix, steps


def component_matrix(handle, group, pick=None):
    if "depends_on" not in group:
        return None, []
    start = _text(group["depends_on"][()])
    if start in (".", ""):
        return np.eye(4), ["at the origin"]
    if not start.startswith("/"):
        start = group.name.rstrip("/") + "/" + start
    return chain(handle, start, pick)


def components(handle, pick=None):
    """Every group of the instrument (and the sample, the monitors) with a
    depends_on: name, NX class, position (m), steps of its chain."""
    e = entry_of(handle)
    out = []
    places = []
    if "instrument" in e:
        places += [e["instrument"][k] for k in e["instrument"]
                   if isinstance(e["instrument"][k], h5py.Group)]
    for k in e:
        if isinstance(e[k], h5py.Group) and nx_class(e[k]) in (
                "NXsample", "NXmonitor", "NXsource"):
            places.append(e[k])
    for g in places:
        try:
            matrix, steps = component_matrix(handle, g, pick)
        except Exception as trouble:
            matrix, steps = None, [str(trouble)]
        if matrix is None:
            continue
        out.append(dict(name=g.name.split("/")[-1], path=g.name,
                        cls=nx_class(g), pos=matrix[:3, 3].copy(),
                        matrix=matrix, steps=steps))
    return out


# ---------------------------------------------------------------- banks --
def banks(handle):
    """NXdetector groups that have pixel offsets: name -> group path."""
    out = {}

    def visit(name, obj):
        if isinstance(obj, h5py.Group) and nx_class(obj) == "NXdetector" \
                and "x_pixel_offset" in obj:
            out[name.split("/")[-1]] = obj.name
    handle.visititems(visit)
    return out


def bank_pixels(handle, path):
    """Offsets (n x 3, in the bank's frame) and detector numbers."""
    g = handle[path]
    xyz = np.stack([np.asarray(g[k + "_pixel_offset"][()], dtype=float)
                    .ravel() for k in "xyz"], axis=1) \
        if "z_pixel_offset" in g else np.column_stack([
            np.asarray(g["x_pixel_offset"][()], dtype=float).ravel(),
            np.asarray(g["y_pixel_offset"][()], dtype=float).ravel(),
            np.zeros(g["x_pixel_offset"].shape[0])])
    numbers = np.asarray(g["detector_number"][()]).ravel() \
        if "detector_number" in g else np.arange(1, len(xyz) + 1)
    return xyz, numbers


def bank_positions(handle, path, pick=None):
    xyz, numbers = bank_pixels(handle, path)
    matrix, _ = component_matrix(handle, handle[path], pick)
    if matrix is None:
        matrix = np.eye(4)
    return xyz @ matrix[:3, :3].T + matrix[:3, 3], numbers


def event_group(handle, bank_path):
    g = handle[bank_path]
    for k in g:
        if isinstance(g[k], h5py.Group) and nx_class(g[k]) == "NXevent_data":
            return g[k]
    return None


FRAME_US = 1.0e6/14.0       # the ESS frame


def tof_gap(handle, frame_us=FRAME_US, bin_us=100.0, sample=3_000_000,
            min_gap_us=300.0):
    """Where to unwrap the frame: the middle (µs) of the longest empty TOF
    gap in the first half of the frame that has events below it (slow
    neutrons of the previous pulse, e.g. the McStas converter's
    --tof-window 22,92 puts them at 0..20.6 ms and leaves 20.6..22 ms
    empty), or 0 if there is none (TOF already one frame, or no clear gap).
    Up to `sample` events of every bank are read.  Returns (unwrap, note).
    CHANGED (22 Dec 2026): GetUB without a cell found a 3x too large cell
    with unwrap 0 on such a file: the wrapped slow neutrons got a wrong λ."""
    n_bins = int(np.ceil(frame_us/bin_us))
    hist = np.zeros(n_bins)
    for path in banks(handle).values():
        ev = event_group(handle, path)
        if ev is None or "event_time_offset" not in ev:
            continue
        ds = ev["event_time_offset"]
        n = min(ds.shape[0], sample)
        if n == 0:
            continue
        unit = _text(ds.attrs.get("units", b"ns"))
        scale = {"ns": 1e-3, "us": 1.0, "µs": 1.0, "ms": 1e3,
                 "s": 1e6}.get(unit, 1e-3)
        t = np.asarray(ds[:n], dtype=float)*scale
        k = np.floor(t/bin_us).astype(np.int64)
        k = k[(k >= 0) & (k < n_bins)]
        hist += np.bincount(k, minlength=n_bins)
    total = hist.sum()
    if total < 1e4:
        return 0.0, "unwrap 0: too few events to look for a TOF gap"
    empty = hist == 0
    best = None
    k = 0
    while k < n_bins//2:
        if empty[k]:
            j = k
            while j < n_bins and empty[j]:
                j += 1
            below = hist[:k].sum()
            if (j - k)*bin_us >= min_gap_us and below > 1e-4*total and \
                    (best is None or j - k > best[1] - best[0]):
                best = (k, j)
            k = j
        else:
            k += 1
    if best is None:
        return 0.0, "unwrap 0: no empty TOF gap with events below it"
    lo, hi = best[0]*bin_us, best[1]*bin_us
    return 0.5*(lo + hi), ("unwrap below %.0f µs: empty TOF %.1f..%.1f ms "
                           "in the events, %.1f %% of them below it"
                           % (0.5*(lo + hi), lo/1e3, hi/1e3,
                              100*hist[:best[0]].sum()/total))


# ------------------------------------------------------------- segments --
SETTINGS = (("omega", "sample_stick_rotation"),
            ("a", "detector_a_rotation"),
            ("b", "detector_b_rotation"),
            ("flip", "spin_flipper"))


def _setting_logs(handle):
    """name -> (times ns, values) of the settings that define a segment."""
    e = entry_of(handle)
    found = {}

    def visit(name, obj):
        if not isinstance(obj, h5py.Group):
            return
        low = name.lower()
        for key, word in SETTINGS:
            if key in found or word not in low:
                continue
            if "idle_flag" in low or "target_value" in low:
                continue
            target = obj["rf_power"] if word == "spin_flipper" and \
                "rf_power" in obj else obj
            if isinstance(target, h5py.Group) and "value" in target and \
                    isinstance(target["value"], h5py.Dataset) and \
                    "time" in target:
                v = np.asarray(target["value"][()], dtype=float).ravel()
                t = np.asarray(target["time"][()], dtype=float).ravel()
                if v.size and t.size:
                    found[key] = (t[:len(v)], v[:len(t)])
    e.visititems(visit)
    return found


def segments(handle, bank_path=None):
    """Segments of constant settings: list of dicts with start/stop (ns,
    pulse times) and the settings.  One segment when nothing changes."""
    logs = _setting_logs(handle)
    times = []
    lo = hi = None
    if bank_path is not None:
        ev = event_group(handle, bank_path)
        if ev is not None and "event_time_zero" in ev and \
                ev["event_time_zero"].shape[0]:
            pulses = ev["event_time_zero"]
            lo, hi = float(pulses[0]), float(pulses[-1]) + 1
    for t, v in logs.values():
        change = np.nonzero(np.diff(v) != 0)[0] + 1
        times += list(t[change])
    edges = sorted(set(times))
    lo = lo if lo is not None else (min([t[0] for t, _ in logs.values()])
                                     if logs else 0.0)
    hi = hi if hi is not None else float("inf")
    bounds = [lo] + [x for x in edges if lo < x < hi] + [hi]
    out = []
    for k in range(len(bounds) - 1):
        start, stop = bounds[k], bounds[k + 1]
        values = {}
        for key, (t, v) in logs.items():
            i = np.searchsorted(t, start, side="right") - 1
            values[key] = float(v[max(i, 0)])
        out.append(dict(index=k, start=start, stop=stop, **values))
    return out


def segment_label(seg):
    parts = ["%d" % seg["index"]]
    for key, word in (("omega", "ω"), ("a", "A"), ("b", "B"),
                      ("flip", "flip")):
        if key in seg:
            parts.append("%s %g" % (word, seg[key]))
    return "  ".join(parts)


def pick_for(seg):
    """A `pick` for chain(): the log value valid at the segment's start."""
    if seg is None:
        return None

    def pick(values, times):
        if times is None or len(times) != len(values):
            return values[0]
        i = np.searchsorted(times, seg["start"], side="right") - 1
        return values[max(i, 0)]
    return pick


# --------------------------------------------------------------- events --
def _events(handle, bank_path, seg=None, block=20_000_000):
    """The events of a bank within a segment, in blocks: (pixel index into
    bank_pixels, TOF in µs, weight or None).  Events whose id is not a pixel
    of the bank are left out."""
    _, numbers = bank_pixels(handle, bank_path)
    ev = event_group(handle, bank_path)
    if ev is None or "event_id" not in ev or ev["event_id"].shape[0] == 0:
        return
    first, last = 0, ev["event_id"].shape[0]
    if seg is not None and "event_index" in ev and "event_time_zero" in ev:
        zero = np.asarray(ev["event_time_zero"][()], dtype=float)
        index = np.asarray(ev["event_index"][()], dtype=np.int64)
        p0 = np.searchsorted(zero, seg["start"], side="left")
        p1 = np.searchsorted(zero, seg["stop"], side="left")
        first = int(index[p0]) if p0 < len(index) else last
        last = int(index[p1]) if p1 < len(index) else last
    order = np.argsort(numbers)
    sorted_numbers = numbers[order]
    unit = _text(ev["event_time_offset"].attrs.get("units", b"ns"))
    scale = {"ns": 1e-3, "us": 1.0, "µs": 1.0, "ms": 1e3, "s": 1e6}.get(
        unit, 1e-3)
    weighted = "event_weight" in ev
    for a in range(first, last, block):
        b = min(last, a + block)
        ids = np.asarray(ev["event_id"][a:b])
        t = np.asarray(ev["event_time_offset"][a:b], dtype=float)*scale
        w = np.asarray(ev["event_weight"][a:b], dtype=float) if weighted \
            else None
        pos = np.searchsorted(sorted_numbers, ids)
        pos = np.clip(pos, 0, len(sorted_numbers) - 1)
        good = sorted_numbers[pos] == ids
        yield order[pos[good]], t[good], (w[good] if w is not None else None)


def bank_counts(handle, bank_path, seg=None, tof=None, block=20_000_000):
    """Events per pixel of a bank (weighted if the file has weights) within
    a segment and a TOF window (µs), plus the TOF histogram of them."""
    _, numbers = bank_pixels(handle, bank_path)
    counts = np.zeros(len(numbers))
    hist_edges = np.linspace(0, 71_500, 287)
    hist = np.zeros(len(hist_edges) - 1)
    for pixel, t, w in _events(handle, bank_path, seg, block):
        hist += np.histogram(t, bins=hist_edges, weights=w)[0]
        if tof is not None:
            keep = (t >= tof[0]) & (t < tof[1])
            pixel, w = pixel[keep], (w[keep] if w is not None else None)
        counts += np.bincount(pixel, weights=w, minlength=len(numbers))
    return counts, hist_edges, hist


def bank_picture(handle, bank_path, seg, flat, edges, block=20_000_000):
    """Events of a bank within a segment, histogrammed into picture pixels x
    TOF bins: flat[pixel] is the picture pixel of each pixel of the bank (-1
    = left out), edges the TOF bin edges (µs).  Returns (n_pictures, n_tof).
    """
    flat = np.asarray(flat, dtype=np.int64)
    n_pictures = int(flat.max()) + 1 if flat.size and flat.max() >= 0 else 0
    n_tof = len(edges) - 1
    image = np.zeros(n_pictures*n_tof)
    for pixel, t, w in _events(handle, bank_path, seg, block):
        cell = flat[pixel]
        k = np.searchsorted(edges, t, side="right") - 1
        keep = (cell >= 0) & (k >= 0) & (k < n_tof)
        image += np.bincount(cell[keep]*n_tof + k[keep],
                             weights=None if w is None else w[keep],
                             minlength=image.size)
    return image.reshape(n_pictures, n_tof)


# ------------------------------------------------------------- monitors --
def monitors(handle):
    """NXmonitor groups anywhere in the file: name -> path."""
    out = {}

    def visit(name, obj):
        if isinstance(obj, h5py.Group) and nx_class(obj) == "NXmonitor":
            out[name.split("/")[-1]] = obj.name
    handle.visititems(visit)
    return out


def monitor_data(handle, path):
    """dict(kind, tof_edges µs, spectrum, frame_times ns, per_frame) or a
    dict with 'note' when the monitor holds nothing."""
    g = handle[path]
    data = g.get("data")
    if data is None:
        for k in g:
            if isinstance(g[k], h5py.Group) and nx_class(g[k]) in (
                    "NXevent_data", "NXdata"):
                data = g[k]
                break
    if data is None:
        return dict(note="no data group")
    if nx_class(data) == "NXevent_data" or "event_time_offset" in data:
        n = data["event_time_offset"].shape[0]
        if not n:
            return dict(note="no events")
        unit = _text(data["event_time_offset"].attrs.get("units", b"ns"))
        t = np.asarray(data["event_time_offset"][()], dtype=float)*(
            1e-3 if unit == "ns" else 1.0)
        w = np.asarray(data["event_weight"][()], dtype=float) \
            if "event_weight" in data else None
        edges = np.linspace(0, max(71_500, t.max()), 501)
        spectrum = np.histogram(t, bins=edges, weights=w)[0]
        frames = per = None
        if "event_time_zero" in data and "event_index" in data:
            frames = np.asarray(data["event_time_zero"][()], dtype=float)
            index = np.asarray(data["event_index"][()], dtype=np.int64)
            per = np.diff(np.append(index, n)).astype(float)
        return dict(kind="events", tof_edges=edges, spectrum=spectrum,
                    frame_times=frames, per_frame=per, total=float(
                        w.sum() if w is not None else n))
    if "signal" in data and data["signal"].shape and \
            len(data["signal"].shape) == 2 and data["signal"].shape[0]:
        signal = np.asarray(data["signal"][()], dtype=float)
        edges = np.asarray(data["frame_time"][()], dtype=float).ravel()
        unit = _text(data["frame_time"].attrs.get("units", b"ns"))
        edges = edges*(1e-3 if unit == "ns" else 1.0)
        if len(edges) == signal.shape[1]:
            edges = np.append(edges, 2*edges[-1] - edges[-2])
        frames = np.asarray(data["time"][()], dtype=float).ravel() \
            if "time" in data else np.arange(signal.shape[0], dtype=float)
        return dict(kind="histogram", tof_edges=edges,
                    spectrum=signal.sum(axis=0), frame_times=frames,
                    per_frame=signal.sum(axis=1), signal=signal,
                    total=float(signal.sum()))
    return dict(note="empty (no events, no histogram)")


def source_distance(handle, path, comps=None):
    """Flight path moderator -> component (m), from the chains, or None."""
    comps = comps if comps is not None else components(handle)
    where = {c["path"]: c["pos"] for c in comps}
    moderator = next((c["pos"] for c in comps
                      if c["cls"] in ("NXmoderator", "NXsource")
                      and c["name"] in ("moderator", "source")), None)
    if moderator is None or path not in where:
        return None
    return float(np.linalg.norm(where[path] - moderator))
