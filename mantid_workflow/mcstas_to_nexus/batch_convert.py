#!/usr/bin/env python3
"""
batch_convert.py - McStas MAGiC runs -> CODA-format NeXus files, one or many.

THE converter of this project.  mcstas_to_nexus.py, _v2 and _v3 did the
single-file part and are archived (archive/converters/); their code lives here
now, so there is one script and no second copy to drift apart.

    python3 batch_convert.py --mcstas 'mysample_*.h5' \
        --template coda_magic_999999_00028891.hdf --tof-window 22,92

    --template is the CODA file whose NeXus layout the output copies; it is
    always given, because the same chain is run against different CODA files
    (section 122).  The helper modules are looked for in dependencies/ next to
    this script (or next to it directly).  The instrument definition is
    built from voxelization.py - the model that assigns the detector IDs - for
    every batch (section 120), written to MAGiC_Definition_vox.xml in --outdir
    and embedded in every file; --idf FILE embeds a given one instead.

    --tof-window is in TRUE flight time.  A window that reaches beyond the
    71.43 ms frame (e.g. 22,92: lambda 0.54..2.26 A, as an ideal bandwidth
    chopper one frame wide) writes the slow neutrons into the next pulse, as
    the detector records them; magic_workflow.py --unwrap auto undoes it.

    --dry-run reads and prints every angle and converts nothing.

    --merge OUT.nxs (23 Nov 2026): instead of one file per McStas run, ALL the
    given runs go into ONE file, one after the other on one continuous pulse
    timeline, as if the instrument had measured them in one go and moved the
    motors in between.  What may differ between the runs is the sample
    rotation, the bank angles (da_gamma, db_gamma), the spin flipper (isFlip)
    and the number of pulses; they are written into the CODA NXlogs
    (sample_stick_rotation, detector_a/b_rotation, spin_flipper/rf_power) as
    a table: time of each change (ns since the epoch) and the value.  The
    sample, the choppers and every other instrument parameter must be the
    same, else the merge is refused and the differences are printed
    (--merge-allow NAME accepts one).  With --dry-run only the check and the
    timeline are printed.  Without --merge nothing changes.

    --detector-model auto|abslogger|analytical (Nov 2026): the McStas detector
    model.  abslogger = Union blades, banks A + B and the cave monitor;
    analytical = the fast analytic absorption (A_analytical + Monitor_nD),
    bank A only.  auto reads it from each file; a given one is checked.

What goes into each file
------------------------
* events of bank A (and B, if McStas has them) and of the cave monitor, drawn
  from the McStas weights; every event keeps the pulse McStas gave it
  (event column U0, the pulse emission time), the run has the simulation's
  n_pulses pulses at 14 Hz;
* only events inside the real (trapezoidal) segments: read_h5.py cuts every
  McStas event against voxelization.py, the reference geometry, and prints how
  many survive (plan sections 96-97);
* with --geometry, every event on the voxel nearest to where McStas recorded
  it.  The mesh in mccode_v2_geometry.npz comes from the CODA detector_faces,
  which is OUTDATED (Iurii, 28 Sep 2026); the number of events further from
  their voxel centre than half a voxel diagonal is printed as the check that
  must go to ~0 once the new mesh is in;
* the goniometer angle, in entry/instrument/sample_stick_rotation/value, the
  NXlog where a CODA file carries it.  McStas stores omega as an expression,
  so it is taken from the sample's rotation matrix: log = sense*angle + offset,
  defaults -1 and -90, which reproduce the orientations measured
  independently from the Fe4O5 runs (plan section 87).  Mantid does not read
  logs from an NXpositioner; magic_workflow.py reads it with h5py;
* detector_a_rotation / detector_b_rotation, the bank angles;
* L1 from McStas (the template's source position is not this instrument's);
* each run its own run number and its own start time, the pulses moved with it,
  spaced by the run duration plus one second;
* the instrument definition, built from voxelization.py and embedded (--idf
  FILE embeds a given one; --build-idf the old mesh-based one).

What does NOT go in: t0.  No MAGiC_Parameters.xml is written (the old default
wrote t0 = 3000 us there, and Mantid picking it up or not is what broke the
t0 bookkeeping - plan section 85).  t0 belongs to the reduction.
"""
import argparse
import glob
import os
import shutil
import sys
import traceback

import h5py as h5
import numpy as np
import scipp as sc

# section 120: helper modules and the CODA template live in dependencies/
HERE = os.path.dirname(os.path.abspath(__file__))
DEPENDENCIES = os.path.join(HERE, "dependencies")
if os.path.isdir(DEPENDENCIES):
    sys.path.insert(0, DEPENDENCIES)
import read_h5                                                 # noqa: E402


PULSE_FREQUENCY_HZ = 14.0
# bank B tilt of the abslogger model (Nov 2026); used for the IDF when a
# McStas model without bank B (analytical) is converted
DEFAULT_B_CASETTE_OMEGA = 10.0


# ---------------------------------------------------------------------------
# sampling
# ---------------------------------------------------------------------------
def sample_event_indices(event_probability, number_event, rng=None, poisson=False):
    """Pick `number_event` event indices distributed according to the weights.

    CHANGED 4: the input array is never modified, the sampler is seeded, and
    the default path is an inverse-CDF draw, which is O(N + n log N) instead of
    the O(N log N) of np.random.choice and does not build an extra probability
    table for 1e8 events.
    """
    rng = np.random.default_rng() if rng is None else rng
    weights = np.asarray(event_probability, dtype=float)
    if np.any(weights < 0):
        raise ValueError("negative McStas weights")
    total = weights.sum()
    if total <= 0:
        raise ValueError("all McStas weights are zero")

    if poisson:
        # each simulated neutron is used at most as often as it deserves; no
        # duplicate-free guarantee, but the events stay statistically independent
        counts = rng.poisson(weights * (number_event / total))
        return np.repeat(np.arange(weights.size), counts)

    cdf = np.cumsum(weights)
    draws = rng.random(number_event) * cdf[-1]
    # CHANGED 16: search the draws in sorted order (cache friendly, 12 -> ~2 s
    # for 1e7 events) and put the result back in draw order: identical result
    order = np.argsort(draws)
    out = np.empty(number_event, dtype=np.int64)
    out[order] = np.searchsorted(cdf, draws[order], side="right")
    return out


# ---------------------------------------------------------------------------
# HDF5 helpers
# ---------------------------------------------------------------------------
def replace_dataset(entry, name, values, dtype=None):
    """Replace a dataset, keeping attributes AND the original dtype.

    CHANGED 1: the old version took the dtype of whatever numpy array was
    passed in, so int32/uint64 fields silently became float64.
    """
    old = entry[name]
    attrs = dict(old.attrs)
    target = old.dtype if dtype is None else np.dtype(dtype)
    values = np.asarray(values)
    if target.kind in "iu" and values.dtype.kind == "f":
        rounded = np.rint(values)
        if values.size and np.abs(values - rounded).max() > 1.e-6:
            print("      note: rounding %s to %s" % (name, target))
        values = rounded
    del entry[name]
    dset = entry.create_dataset(name, data=values.astype(target, copy=False))
    dset.attrs.update(attrs)
    return dset


def decode(value):
    if isinstance(value, bytes):
        return value.decode("utf-8", "replace")
    if isinstance(value, np.ndarray) and value.dtype.kind in "SUO" and value.size == 1:
        return decode(value.flat[0])
    return value


def set_string(group, name, text):
    """Write a fixed length string, replacing whatever was there."""
    attrs = dict(group[name].attrs) if name in group else {}
    if name in group:
        del group[name]
    dset = group.create_dataset(name, data=np.bytes_(str(text).encode("utf-8")))
    dset.attrs.update(attrs)
    return dset


def template_start_time(path):
    """Run start of the template as (nanoseconds since epoch, ISO string).

    Plain integers on purpose: sc.datetime() takes its unit from the number of
    digits in the string ("...48.433" is milliseconds), which is what produced
    "Cannot add ns and ms".
    """
    text = "2026-01-01T12:00:00"
    with h5.File(path, "r") as f:
        if "entry/start_time" in f:
            text = str(decode(f["entry/start_time"][()]))
    stamp = np.datetime64(text.replace("Z", "").split("+")[0], "ns")
    return int(stamp.astype("int64")), str(stamp)


# ---------------------------------------------------------------------------
# conversion
# ---------------------------------------------------------------------------
def apply_tof_window(toa_ns, event_id, weights, window_ms):
    """CHANGED 14: keep only the events inside a time-of-flight window.

    The simulation has no bandwidth chopper: at L = 160.7 m its 0.52..2.37 A band
    is 21..96 ms of flight time, but the frame is 71.4 ms. Everything slower than
    1.76 A therefore wraps into the next frame, comes back as an apparently fast
    neutron below 0.61 A, and dilutes the Bragg peaks into background. The real
    instrument cuts the band with choppers; --tof-window does the same here.
    """
    if not window_ms:
        return toa_ns, event_id, weights
    lo, hi = [float(v) * 1.0e6 for v in window_ms]
    keep = (toa_ns >= lo) & (toa_ns <= hi)
    print("      TOF window %.1f..%.1f ms: %d of %d events kept (%.1f %%)"
          % (lo * 1e-6, hi * 1e-6, int(keep.sum()), keep.size,
             100.0 * keep.mean()))
    # Section 98: the window is in TRUE flight time, as an ideal bandwidth
    # chopper would pass it; build_event_arrays() then folds every time into
    # the 71.43 ms frame, so an event of the window beyond the frame edge is
    # written into the NEXT pulse at t - 71.43 ms, as the detector records it.
    # magic_workflow.py --unwrap takes it back.  A window longer than one
    # frame makes the two pulses overlap in the recorded frame.
    period = 1.0e9 / PULSE_FREQUENCY_HZ
    folded = keep & (toa_ns >= period)
    if folded.any():
        print("      %d kept events (%.1f %%) lie beyond the %.2f ms frame edge"
              " and are written into the next pulse at t - %.2f ms (previous-"
              "pulse neutrons; magic_workflow.py --unwrap)"
              % (int(folded.sum()), 100.0 * folded.sum() / max(keep.sum(), 1),
                 period * 1e-6, period * 1e-6))
        print("      recorded frame: %.2f..%.2f ms from the previous pulse, "
              "empty %.2f..%.2f ms, %.2f..%.2f ms from this pulse"
              % (0.0, (hi - period) * 1e-6, (hi - period) * 1e-6, lo * 1e-6,
                 lo * 1e-6, period * 1e-6))
    if hi - lo >= period:
        print("      WARNING: the window is %.2f ms long, the frame %.2f ms: "
              "the two pulses overlap in the recorded frame and no split "
              "can separate them" % ((hi - lo) * 1e-6, period * 1e-6))
    if not np.any(keep):
        raise ValueError("the TOF window keeps no events at all")
    return toa_ns[keep], np.asarray(event_id)[keep], \
        (None if weights is None else np.asarray(weights)[keep])


def simulation_pulses(mcstas_file):
    """Number of pulses the McStas run simulated, or None.

    The parameter n_pulses if the file has it; otherwise (the fast analytic-
    detector runs of 11 Nov 2026 do not write it) the last pulse found in the
    event column U0 (pulse emission time, k / 14 Hz) plus one.
    """
    try:
        value = read_h5.simulation_params_to_dict(mcstas_file).get("n_pulses")
        if value is not None:
            return int(float(value))
    except Exception:
        pass
    return pulses_from_u0(mcstas_file)


def flight_path_from_mcstas(mcstas_file):
    """Moderator-to-sample distance of the McStas instrument, m, or None.

    The moderator is arm_origin (0, 0, 0); the sample is sampleMantid (else
    arm_sample_pos).  The old model (Sep 2026) had its sample 154.4988 m from
    the origin (section 110); the model of Nov 2026 has it at 159.397 m
    (TP_pos + TP_length + exp_cave_dist + sample_pos), so the distance is read
    from each batch instead of being fixed (11 Nov 2026: with 154.4988 the
    diamond rings of the new model come out +3 % in d, with the McStas
    distance within 0.5 %).
    """
    try:
        with h5.File(mcstas_file, "r") as f:
            comps = f["entry1/instrument/components"]
            short = {"_".join(k.split("_")[1:]): k for k in comps}
            origin = (np.asarray(comps[short["arm_origin"]]["Position"][()],
                                 dtype=float) if "arm_origin" in short
                      else np.zeros(3))
            for name in ("sampleMantid", "arm_sample_pos"):
                if name in short:
                    sample = np.asarray(comps[short[name]]["Position"][()],
                                        dtype=float)
                    return float(np.linalg.norm(sample - origin))
    except Exception:
        return None
    return None


def pulses_from_u0(mcstas_file):
    """1 + the highest pulse index in the U0 column of the event lists, or None."""
    last = None
    try:
        with h5.File(mcstas_file, "r") as f:
            data = f["entry1/data"]
            for key in data:
                if "_dat_list_" not in key or "events" not in data[key]:
                    continue
                columns = key.split("_dat_list_")[1].split("_")
                if "U0" not in columns:
                    continue
                events = data[key]["events"]
                if events.shape[0] == 0:
                    continue
                u0 = events[:, columns.index("U0")]
                k = int(np.rint(float(np.max(u0)) * PULSE_FREQUENCY_HZ))
                last = k if last is None else max(last, k)
    except Exception:
        return None
    return None if last is None else last + 1


def build_event_arrays(toa_ns, event_id, start_ns, pulse_index, n_pulses,
                       frequency=PULSE_FREQUENCY_HZ):
    """Turn absolute arrival times into the four CODA event datasets.

    CHANGED 11 (9 Nov 2026): the pulse of every event comes from McStas
    (column U0 = emission time of its pulse); nothing is drawn at random.

    toa_ns       time of flight of each event from its own pulse, ns
    event_id     detector ID of each event
    start_ns     time of pulse 0, nanoseconds since the epoch
    pulse_index  pulse in which each event was emitted (0 .. n_pulses-1)
    n_pulses     pulses of the run (the simulation's n_pulses)

    Each event keeps its time of flight: it is recorded in pulse
    pulse_index + floor(toa / period), so slow neutrons still arrive in a later
    frame than they were emitted in.
    Every pulse of the run appears in event_time_zero, including the empty ones,
    exactly as in a real CODA file.
    """
    period_ns = 1.0e9 / float(frequency)

    toa_ns = np.asarray(toa_ns, dtype=float)
    event_id = np.asarray(event_id)
    frame = np.floor(toa_ns / period_ns).astype(np.int64)
    offset = toa_ns - frame * period_ns                 # time of flight in the frame

    n_pulses = max(1, int(n_pulses))
    pulse = frame + np.asarray(pulse_index, dtype=np.int64)

    # NeXus wants pulse-major order.  CHANGED 16: two stable argsorts (time,
    # then pulse) give exactly np.lexsort((offset, pulse)), ~10x faster
    order = np.argsort(offset, kind="stable")
    order = order[np.argsort(pulse[order], kind="stable")]
    pulse, offset, event_id = pulse[order], offset[order], event_id[order]

    total_pulses = int(pulse.max()) + 1 if pulse.size else n_pulses
    total_pulses = max(total_pulses, n_pulses)
    counts = np.bincount(pulse, minlength=total_pulses)
    event_index = np.concatenate([[0], np.cumsum(counts)[:-1]]).astype(np.int64)
    event_time_zero = start_ns + np.rint(
        np.arange(total_pulses) * period_ns).astype(np.int64)

    return {"event_id": event_id,
            "event_time_offset": offset,
            "event_time_zero": event_time_zero,
            "event_index": event_index,
            "n_pulses": total_pulses,
            "duration_s": total_pulses / float(frequency)}


def apply_delta_t(toa_ns, delta_t_ms):
    """Shift the arrival times by the long-pulse correction delta_t (ms).

    delta_t belongs to the time origin (the emission time inside the 3 ms ESS
    pulse), so shifting toa is the same as shifting every time of flight.
    OFF BY DEFAULT: delta_t and delta_L are refinable, so the file keeps the raw
    times and the correction lives in MAGiC_Parameters.xml (--write-parameters).
    """
    if not delta_t_ms:
        return toa_ns
    return toa_ns - float(delta_t_ms) * 1.0e6


def ids_from_position(detector_data, event_ind, geometry, label, gamma):
    """CHANGED 15: give every event the voxel it really hit, by position.

    Why this exists. The detector_number McStas writes comes from the analytic
    model in voxelization.py, while MAGiC_Definition.xml is built from the
    detector_faces mesh of the CODA template, and the two describe segments with
    different parameters:

      * vertical binning. The analytic model divides a segment evenly in HEIGHT
        (constant step 7.686 mm, polar angle step varying by 38 %); the mesh
        divides it close to evenly in SCATTERING ANGLE (polar step varying by
        11 %, height step by 38 %). They agree at both ends of the segment and
        part company in the middle, by up to 39 mm at anode 88.
      * segment tilt and length. The mesh segment is 0.5368 m long and tilted
        17.65 deg from the radial direction; voxelization.py has r_vs = 0.530 m
        and omega_vs = -9.101 deg. The azimuths agree at the front face
        (0.03 deg) and drift to 1.31 deg at full depth; fitting omega_vs to the
        mesh would give about -5.7 deg.

    Together: a median transverse error of 1.54 deg. A powder only sees that as
    a per-cent shift in d - which is what the Ge lines showed, and why they
    could be made to agree. A single crystal sees a rotation of Q: 0.10 to
    0.27 A^-1 depending on wavelength, against the 0.060 A^-1 that IndexPeaks
    allows for Fe4O5. No orientation matrix survives it, and
    FindUBUsingLatticeParameters answers with a distorted cell rather than an
    honest failure.

    What is NOT wrong, though it looks it at first: `calc_xyz_by_id` returns one
    position for each PAIR of voxels, and a round trip id -> position -> id
    cannot return the original id for more than half of them. That is the
    physics. Neutrons are captured on a boron layer with a voxel on either side,
    so both voxels of a pair report the same place - the boron plane - and a
    position can never say which of the two fired. Checked against the mesh, the
    analytic planes sit on the midpoints of the mesh pairs to 0.033 deg with no
    scatter.

    Assigning by position takes the analytic model, and with it the id map, out
    of the chain: events are placed on the same mesh Mantid reads, so the two
    agree by construction. Which description is the real detector A stays an
    open question for the instrument team, but it no longer blocks the
    reduction.

    One residual is left on purpose. The event was captured on a boron plane,
    and Mantid will place it at the centre of whichever voxel it is assigned to,
    0.240 deg away - the same either way, since the plane is equidistant from
    both. That is 0.015 A^-1 at 1.75 A and 0.042 A^-1 at 0.62 A, i.e. 0.25 to
    0.71 of the indexing budget: tolerable. An IDF that placed both voxels of a
    pair on their shared boron plane would remove it, and would describe the
    detector as it actually works.
    """
    try:
        from scipy.spatial import cKDTree
    except ImportError:
        raise SystemExit("--assign-by-position needs scipy (conda install scipy)")
    key = "magic_detector_%s" % label
    if key + "_pos" not in geometry:
        raise SystemExit("%s not in the geometry file" % key)
    centres = np.asarray(geometry[key + "_pos"], dtype=float)
    voxel_ids = np.asarray(geometry[key + "_ids"], dtype=np.int64)
    local = detector_data.bins.coords["event_position_local_mcstas"] \
        .bins.concat().value[event_ind].values
    cos, sin = np.cos(gamma), np.sin(gamma)
    rotation = np.array([[cos, 0.0, sin], [0.0, 1.0, 0.0], [-sin, 0.0, cos]])
    lab = np.asarray(local, dtype=float) @ rotation.T
    distance, index = cKDTree(centres).query(lab, k=1, workers=-1)
    print("      assigned by position: %d events, distance to the voxel centre "
          "median %.4f m, 90 %% below %.4f m"
          % (lab.shape[0], float(np.median(distance)),
             float(np.quantile(distance, 0.9))))
    print("      distinct voxels hit: %d" % np.unique(index).size)
    # Every event here is inside a voxelization.py segment (read_h5.py cut the
    # rest).  If the mesh described the same detector, each would lie inside
    # its nearest voxel, i.e. within half a voxel diagonal of its centre.
    size = geometry.get(key + "_size") if hasattr(geometry, "get") else None
    if size is None and key + "_size" in geometry:
        size = geometry[key + "_size"]
    if size is not None:
        reach = 0.5*float(np.linalg.norm(np.asarray(size, dtype=float)))
        far = distance > reach
        print("      mesh vs voxelization.py: %d events (%.3f %%) lie further "
              "than half a voxel diagonal (%.4f m) from their mesh voxel -"
              " %s" % (int(far.sum()), 100.0*far.mean(), reach,
                       "the mesh and voxelization.py agree" if far.mean() < 1e-3
                       else "the mesh does not describe the detector of "
                       "voxelization.py (CODA detector_faces is outdated)"))
    # If McStas had already snapped its positions to the analytic voxel grid,
    # assigning by position would buy nothing - say so rather than assume.
    distinct = np.unique(np.round(lab, 6), axis=0).shape[0]
    print("      distinct event positions: %d of %d events (%s)"
          % (distinct, lab.shape[0],
             "continuous, as required" if distinct > 0.5 * lab.shape[0] else
             "SNAPPED to a grid - the McStas positions are quantised, so this "
             "mode cannot help"))
    return voxel_ids[index]


def detector_to_coda_format(da_detector, det_numbers, events_per_weight,
                            start_ns, rng=None, poisson=False, delta_t_ms=0.0,
                            n_pulses=None, tof_window=None,
                            position_geometry=None, label=None):
    """McStas detector events -> arrays in CODA layout."""
    toa_ns, ids, pulse_index, n_pulses = detector_events(
        da_detector, det_numbers, events_per_weight, rng, poisson, delta_t_ms,
        n_pulses, tof_window, position_geometry, label)
    result = build_event_arrays(toa_ns, ids, start_ns, pulse_index, n_pulses)
    result["detector_rotation_value"] = da_detector.coords["gamma"]
    return result


def detector_events(da_detector, det_numbers, events_per_weight, rng=None,
                    poisson=False, delta_t_ms=0.0, n_pulses=None,
                    tof_window=None, position_geometry=None, label=None):
    """McStas detector events -> (toa_ns, ids, pulse_index, n_pulses).

    The events drawn from the McStas weights, inside the TOF window, each
    with the pulse McStas gave it, before they are put on the pulse timeline
    (build_event_arrays).  Split out of detector_to_coda_format (23 Nov 2026)
    so that --merge can put several runs on one timeline.
    """
    # CHANGED 16: no second scipp group over the template's 491520 ids (18 s);
    # the events of da_detector are already grouped by detector_number in
    # ascending order (read_h5), so the flat event buffer is in the order the
    # regrouping gave; events whose id is not in the template are dropped
    parts = da_detector.bins.constituents
    buffer = parts["data"]
    begin = np.asarray(parts["begin"].values, dtype=np.int64)
    end = np.asarray(parts["end"].values, dtype=np.int64)
    bin_ids = np.asarray(da_detector.coords["detector_number"].values)
    sizes = end - begin
    before = int(sizes.sum())
    if np.any(np.diff(bin_ids) <= 0) or np.any(begin[1:] != end[:-1]) \
            or (begin.size and begin[0] != 0):
        raise ValueError("unexpected layout of the grouped McStas events")
    keep_bin = np.isin(bin_ids, np.asarray(det_numbers))
    keep = np.repeat(keep_bin, sizes)
    after = int(keep.sum())
    # CHANGED 6: grouping silently drops events whose detector_number is not in
    # the template; say so instead of losing them quietly.
    print("      events in the McStas data : %d" % before)
    print("      events matching detector_number: %d (%.2f %% lost)"
          % (after, 100.0 * (before - after) / max(before, 1)))
    if after == 0:
        raise ValueError("no McStas event matches the detector_number list of the "
                         "template - is the ID numbering 0-based vs 1-based?")

    event_probability = np.asarray(buffer.values)[keep]
    # CHANGED 15 (9 Nov 2026, plan section 123): the number of events is the
    # McStas weight times one constant, the same for every run and bank, so
    # the runs keep their relative scale (a fixed count per run lost it).
    weight = float(event_probability.sum())
    number_event = max(1, int(round(events_per_weight * weight)))
    print("      McStas weight %.4g x %g events per weight = %d events "
          "(%d McStas events, each drawn %.2f x on average)"
          % (weight, events_per_weight, number_event, event_probability.size,
             number_event / max(event_probability.size, 1)))
    if number_event > 3 * event_probability.size:
        print("      WARNING: more than 3 draws per McStas event - lower "
              "--events-per-weight or simulate more neutrons")
    event_ind = sample_event_indices(event_probability, number_event, rng, poisson)

    toa_ns = buffer.coords["toa"].to(unit="ns").values[keep][event_ind]
    if position_geometry is not None:
        hh = sc.array(values=det_numbers, dims=("detector_number",))
        detector_data = da_detector.group(hh)
        ids = ids_from_position(detector_data, event_ind, position_geometry,
                                label, float(da_detector.coords["gamma"].value))
    else:
        ids = np.repeat(bin_ids, sizes)[keep][event_ind]

    if "pulse_time" not in buffer.coords:
        raise ValueError("the McStas events have no pulse time (event column "
                         "U0): the pulses are taken from the simulation, "
                         "nothing is made up")
    pulse_s = buffer.coords["pulse_time"].to(unit="s").values[keep][event_ind]
    pulse_index = np.rint(pulse_s * PULSE_FREQUENCY_HZ).astype(np.int64)
    if n_pulses is None:
        n_pulses = int(pulse_index.max()) + 1
    carrying = np.unique(pulse_index).size
    print("      pulses from McStas: %d of %d carry events" % (carrying, n_pulses))
    if n_pulses > 1 and carrying == 1:
        print("      WARNING: every event has the same U0 although the simulation"
              " says n_pulses = %d - the U0 column was not filled (all in one"
              " pulse); check the McStas run" % n_pulses)
    toa_ns, ids, pulse_index = apply_tof_window(
        apply_delta_t(toa_ns, delta_t_ms), ids, pulse_index, tof_window)
    return toa_ns, ids, pulse_index, n_pulses


def cave_monitor_to_coda_format(da_cave_monitor, number_event, start_ns,
                                rng=None, poisson=False, monitor_id=0,
                                delta_t_ms=0.0, n_pulses=1, tof_window=None):
    """The cave monitor is a TOF histogram, not an event list: draw events from it.

    CHANGED: the sampled times are spread uniformly inside their bin instead of
    all sitting exactly on the bin centre, and event_id is an integer array.
    """
    rng = np.random.default_rng() if rng is None else rng
    event_ind = sample_event_indices(da_cave_monitor.values, number_event,
                                     rng, poisson)

    toa_all = da_cave_monitor.coords["toa"].to(unit="ns").values
    toa_ns = np.asarray(toa_all, dtype=float)[event_ind]
    edges = np.sort(np.unique(toa_all))
    if edges.size > 1:                       # spread inside the histogram bin
        width = float(np.median(np.diff(edges)))
        toa_ns = toa_ns + (rng.random(toa_ns.size) - 0.5) * width

    ids = np.full(toa_ns.size, int(monitor_id), dtype=np.int32)
    # the cave monitor is a histogram summed over the run: it has no pulse
    # information, so its events are spread evenly over the run's pulses
    pulse_index = rng.integers(0, max(1, int(n_pulses)), size=toa_ns.size)
    toa_ns, ids, pulse_index = apply_tof_window(
        apply_delta_t(toa_ns, delta_t_ms), ids, pulse_index, tof_window)
    return build_event_arrays(toa_ns, ids, start_ns, pulse_index, n_pulses)


# ---------------------------------------------------------------------------
# writing
# ---------------------------------------------------------------------------
def load_id_map(path):
    """CHANGED 13: table that turns a McStas detector_number into the CODA one.

    build_id_map.py derives it from the two geometry descriptions: for bank A the
    angular index runs the other way (column = 2*N_vs - 1 - n_vs), bank B is the
    identity. Without it the events of bank A land on voxels half a metre away and
    the powder pattern flattens into featureless background.
    """
    if not path:
        return {}
    data = np.load(path)
    maps = {}
    for label in ("magic_detector_a", "magic_detector_b"):
        if label in data:
            maps[label[-1]] = (np.asarray(data[label], dtype=np.int64),
                               int(data[label + "_id0"][0]))
            print("  id map for detector_%s: %d entries, id0 = %d"
                  % (label[-1], maps[label[-1]][0].size, maps[label[-1]][1]))
    return maps


def apply_id_map(event_id, table, id0):
    ids = np.asarray(event_id, dtype=np.int64) - id0
    bad = (ids < 0) | (ids >= table.size)
    if np.any(bad):
        print("      WARNING: %d event(s) outside the id map - left unchanged"
              % int(bad.sum()))
        ids = np.clip(ids, 0, table.size - 1)
    mapped = table[ids]
    mapped[bad] = np.asarray(event_id)[bad]
    changed = np.mean(mapped != np.asarray(event_id))
    print("      id map applied: %.1f %% of the events changed voxel"
          % (100.0 * changed))
    return mapped


def get_det_numbers(f_nexus, label_detector="a"):
    with h5.File(f_nexus, "r") as f:
        return f["entry/instrument/magic_detector_%s/detector_number" % label_detector][()]


def _write_event_group(det_event_data, data):
    replace_dataset(det_event_data, "event_id", data["event_id"])
    replace_dataset(det_event_data, "event_time_offset", data["event_time_offset"])
    dset = replace_dataset(det_event_data, "event_time_zero", data["event_time_zero"])
    # CHANGED 2: Mantid reads 'offset', the CODA files only carry 'start'
    if "offset" not in dset.attrs:
        dset.attrs["offset"] = np.bytes_(
            str(decode(dset.attrs.get("start", b"1970-01-01T00:00:00Z"))).encode())
    replace_dataset(det_event_data, "event_index", data["event_index"])
    filled = int(np.count_nonzero(np.diff(np.append(
        data["event_index"], data["event_id"].size))))
    print("      wrote %d events in %d pulse(s), %d of them non-empty (%.3f s run)"
          % (data["event_id"].size, data["n_pulses"], filled, data["duration_s"]))


def event_group_path(f, label_detector="a"):
    """CHANGED 15: path of the NXevent_data group of a bank, found by class.

    00016485 / 00028891 keep the events in
    magic_detector_X/magic_detector_X_event_data, 00029329 (Nov 2026) in
    magic_detector_X/data.  The child with NX_class NXevent_data is taken,
    whatever its name; None if the bank or its event group is absent.
    """
    path = "entry/instrument/magic_detector_%s" % label_detector
    if path not in f:
        return None
    det_group = f[path]
    for name in ("magic_detector_%s_event_data" % label_detector, "data"):
        if name in det_group and decode(det_group[name].attrs.get(
                "NX_class", "")) == "NXevent_data":
            return path + "/" + name
    for name in det_group:
        obj = det_group[name]
        if isinstance(obj, h5.Group) and \
                decode(obj.attrs.get("NX_class", "")) == "NXevent_data":
            return path + "/" + name
    return None


def replace_detector_event(f_nexus, data_detector, label_detector="a"):
    with h5.File(f_nexus, "r+") as f:
        path = event_group_path(f, label_detector)
        if path is None:
            raise KeyError("no NXevent_data group in entry/instrument/"
                           "magic_detector_%s of the template" % label_detector)
        _write_event_group(f[path], data_detector)

        rotation = f["entry/instrument/detector_%s_rotation" % label_detector]["value"]
        angle = data_detector["detector_rotation_value"].to(unit="deg").value
        replace_dataset(rotation, "value", np.array([angle], dtype=float))
        replace_dataset(rotation, "time", np.array([0]))
        # the NXlog summaries too, so no reader finds the template's 0 there
        for name in ("average_value", "minimum_value", "maximum_value"):
            if name in rotation:
                replace_dataset(rotation, name, np.array(angle, dtype=float))
        target = f["entry/instrument/detector_%s_rotation" % label_detector]
        if "target_value" in target and "value" in target["target_value"]:
            replace_dataset(target["target_value"], "value",
                            np.array([angle], dtype=float))
        print("      detector_%s_rotation = %.4f deg" % (label_detector, angle))


def clear_event_group(f_nexus, group_path):
    """Empty an NXevent_data group.

    CHANGED 9: if a detector is not present in the McStas file, the copy of the
    template still holds the template's real events (23 M of them for bank b).
    Leaving them there silently mixes measured data into a simulated file, so
    the group is emptied instead.
    """
    with h5.File(f_nexus, "r+") as f:
        if group_path not in f:
            return False
        group = f[group_path]
        before = group["event_id"].shape[0] if "event_id" in group else 0
        for name in ("event_id", "event_time_offset"):
            if name in group:
                replace_dataset(group, name, np.zeros(0))
        for name in ("event_time_zero", "event_index"):
            if name in group:
                replace_dataset(group, name, np.zeros(0))
        print("      emptied %s (%d template events dropped)" % (group_path, before))
    return True


MONITOR_PATH = "entry/instrument/beam_monitor_1"


def monitor_path(f_nexus):
    """CHANGED 15: the monitor group the simulated monitor is written into.

    00016485 / 00028891: entry/instrument/beam_monitor_1.  00029329 has no
    beam_monitor_1; it has bunker_beam_monitor (6.8 m from the moderator,
    da00, no rows) and the cave monitor (157.9 m, da00, written by the file
    writer as MISSING_ESSCONFIG_cave_beam_monitor).  The McStas monitor
    (tof_egs2_1 or monitor_at_sample, both in the cave) goes into the NXmonitor
    whose name ends with cave_beam_monitor; the bunker monitor stays empty.
    """
    with h5.File(f_nexus, "r") as f:
        if MONITOR_PATH in f:
            return MONITOR_PATH
        inst = f["entry/instrument"]
        names = sorted(name for name in inst
                       if name.endswith("cave_beam_monitor")
                       and decode(inst[name].attrs.get("NX_class", "")) == "NXmonitor")
        if names:
            return "entry/instrument/" + names[0]
    raise KeyError("the template has neither beam_monitor_1 nor a "
                   "*cave_beam_monitor NXmonitor")


def tidy_template_monitors(f_nexus):
    """CHANGED 15: monitor groups of a 00029329-type template.

    * the cave monitor's depends_on names /entry/instrument/cave_beam_monitor/...,
      but the group is called MISSING_ESSCONFIG_cave_beam_monitor: the link is
      pointed at the group that exists (same transformation, 157.903 m), so no
      reader meets a dangling depends_on;
    * entry/.ESS_monitor/* holds a second copy of measured monitor histograms
      (bunker_beam_monitor/monitor_events, 332 rows): emptied, so the file
      does not mix measured and simulated data (as CHANGED 9 for the banks).
    """
    with h5.File(f_nexus, "r+") as f:
        inst = f["entry/instrument"]
        for name in list(inst):
            obj = inst[name]
            if not isinstance(obj, h5.Group) or \
                    decode(obj.attrs.get("NX_class", "")) != "NXmonitor" or \
                    "depends_on" not in obj:
                continue
            target = str(decode(obj["depends_on"][()]))
            if target in (".", "") or not target.startswith("/") or target in f:
                continue
            tail = target.split("/transformations/", 1)
            fixed = "/entry/instrument/%s/transformations/%s" % (name, tail[-1])
            if len(tail) == 2 and fixed in f:
                set_string(obj, "depends_on", fixed)
                print("      %s/depends_on: %s (missing) -> %s"
                      % (name, target, fixed))
            else:
                print("      WARNING: %s/depends_on points to %s, which is not "
                      "in the file" % (name, target))
        if ".ESS_monitor" in f["entry"]:
            for name, mon in f["entry/.ESS_monitor"].items():
                if not isinstance(mon, h5.Group):
                    continue
                for gname, group in mon.items():
                    if not isinstance(group, h5.Group) or "signal" not in group:
                        continue
                    rows = group["signal"].shape[0]
                    for key in ("signal", "time", "frame_total", "reference_time"):
                        if key in group:
                            shape = (0,) + group[key].shape[1:]
                            replace_dataset(group, key, np.zeros(shape))
                    print("      emptied entry/.ESS_monitor/%s/%s (%d measured rows)"
                          % (name, gname, rows))


def monitor_layout(f_nexus):
    """'da00' if the template writes the monitor as a histogram, else 'events'.

    CHANGED 13: older CODA files (00016485) carry beam_monitor_1_events; newer
    ones (00028891, Nov 2026) write the monitor as a da00 histogram,
    beam_monitor_1/data: signal[time, frame_time], one row per ~1 s of pulses,
    744 bins of 96 us over the 71.43 ms frame.  That is how the real
    instrument will write it, so the simulation is put into the same layout.
    """
    path = monitor_path(f_nexus)
    with h5.File(f_nexus, "r") as f:
        monitor = f[path]
        if "data" in monitor and "signal" in monitor["data"]:
            return "da00"
    return "events"


def cave_monitor_to_da00(da_cave_monitor, frame_edges_ns, events_per_weight,
                         start_ns, n_pulses, rng, tof_window=None,
                         row_seconds=1.0):
    """McStas TOF histogram -> da00 monitor histogram in the CODA layout.

    The counts are events_per_weight x McStas weight, the same constant as
    for the detectors, so monitor and detectors keep their physical ratio.
    Inside a McStas bin the time is taken as uniform; the TOF window is
    applied in true flight time, the part beyond the 71.43 ms frame edge is
    folded into the frame (as the detectors are), and the result is put on
    the template's frame_time bins.  The McStas histogram has no pulse
    information, so every row gets its share of the pulses; counts are
    Poisson-drawn per bin.
    """
    centres = da_cave_monitor.coords["toa"].to(unit="ns").values.astype(float)
    weight = np.asarray(da_cave_monitor.values, dtype=float)
    width = float(np.median(np.diff(np.sort(centres))))
    lo, hi = centres - 0.5 * width, centres + 0.5 * width
    period = 1.0e9 / PULSE_FREQUENCY_HZ
    w_lo, w_hi = ([float(v) * 1.0e6 for v in tof_window] if tof_window
                  else (-np.inf, np.inf))
    edges = np.asarray(frame_edges_ns, dtype=float)
    profile = np.zeros(edges.size - 1)
    kept = 0.0
    # pieces of every McStas bin: inside the window, then split at each frame
    # edge and shifted into [0, period)
    for shift in range(0, 4):
        a = np.maximum(np.maximum(lo, w_lo), shift * period)
        b = np.minimum(np.minimum(hi, w_hi), (shift + 1) * period)
        ok = b > a
        if not ok.any():
            continue
        frac = np.where(ok, (b - a) / width, 0.0)
        part = weight * frac
        kept += part.sum()
        a, b = a - shift * period, b - shift * period
        # overlap of [a, b) with every frame_time bin, uniform density
        cum = lambda t: np.interp(t, edges, np.arange(edges.size))   # noqa: E731
        for ai, bi, wi in zip(a[ok], b[ok], part[ok]):
            ia, ib = cum(ai), cum(bi)
            if ib <= ia:
                continue
            grid = np.arange(int(np.floor(ia)), int(np.ceil(ib)))
            over = np.minimum(grid + 1, ib) - np.maximum(grid, ia)
            profile[grid] += wi * over / (ib - ia)
    total = weight.sum()
    print("      McStas monitor weight %.4g, %.1f %% inside the TOF window"
          % (total, 100.0 * kept / max(total, 1e-300)))
    if width > 2 * float(np.median(np.diff(edges))):
        print("      note: McStas bins %.3f ms, CODA bins %.3f ms - the shape "
              "inside a McStas bin is flat" % (width * 1e-6,
                                               np.median(np.diff(edges)) * 1e-6))
    expected = events_per_weight * profile            # counts over all pulses
    per_row = int(round(row_seconds * PULSE_FREQUENCY_HZ))
    n_rows = max(1, int(np.ceil(n_pulses / per_row)))
    pulses = np.full(n_rows, per_row)
    pulses[-1] = n_pulses - per_row * (n_rows - 1)
    signal = rng.poisson(np.outer(pulses / float(n_pulses), expected))
    time = (int(start_ns) + np.arange(n_rows, dtype=np.int64)
            * int(round(per_row * period))).astype(np.uint64)
    print("      %d rows x %d bins, %d counts (%.3g per pulse)"
          % (n_rows, expected.size, int(signal.sum()),
             signal.sum() / max(n_pulses, 1)))
    return {"signal": signal, "time": time,
            "duration_s": n_pulses / PULSE_FREQUENCY_HZ}


def replace_monitor_da00(f_nexus, data):
    path = monitor_path(f_nexus)
    print("      monitor written to %s" % path)
    with h5.File(f_nexus, "r+") as f:
        group = f[path + "/data"]
        replace_dataset(group, "signal", data["signal"])
        replace_dataset(group, "time", data["time"])
        for name in ("cue_index", "cue_timestamp_zero"):
            if name in group:
                replace_dataset(group, name, np.zeros(0))


def monitor_frame_edges(f_nexus):
    path = monitor_path(f_nexus)
    with h5.File(f_nexus, "r") as f:
        return f[path + "/data/frame_time"][()]


def replace_monitor_event(f_nexus, data_monitor):
    with h5.File(f_nexus, "r+") as f:
        _write_event_group(f[monitor_path(f_nexus) + "/beam_monitor_1_events"],
                           data_monitor)


OMEGA_COMPONENTS = ("sampleMantid", "arm_sample_rot_1")


def omega_from_mcstas(mcstas_file, sense=-1.0, offset=-90.0):
    """The goniometer angle of this run, from the sample's rotation matrix.

    McStas stores component parameters as the expressions that produced them,
    so the omega of a run cannot be read as a number - but every component's
    Rotation matrix IS stored as numbers.  For a rotation about the vertical,
    R = [[c, 0, s], [0, 1, 0], [-s, 0, c]] and the McStas angle is
    atan2(R02, R00).  The matrix is rebuilt from that angle and the residual
    reported, so a chi or phi rotation cannot pass silently.

    The log value is  sense*angle + offset.  sense = -1 and offset = -90 are
    measured, not assumed: with them the orientations found independently from
    the three Fe4O5 runs are related by exactly the logged differences
    (+90.0 and +126.9 deg about +y, i.e. -90 and -53 modulo the 2-fold about b),
    and run 1 sits at 0 (plan sections 17.1 and 87).  Mantid then takes it with
    SetGoniometer(Axis0="sample_stick_rotation,0,1,0,1").
    Returns (log value, McStas angle, residual, component) or None.
    """
    try:
        with h5.File(mcstas_file, "r") as handle:
            components = handle["entry1/instrument/components"]
            for wanted in OMEGA_COMPONENTS:
                for key in components:
                    if wanted not in key:
                        continue
                    group = components[key]
                    if "Rotation" in group:
                        raw = np.asarray(group["Rotation"][()], dtype=float)
                    else:
                        raw = np.asarray(group.attrs.get("Rotation", []),
                                         dtype=float)
                    raw = raw.ravel()
                    if raw.size != 9:
                        continue
                    rot = raw.reshape(3, 3)
                    angle = float(np.degrees(np.arctan2(rot[0, 2], rot[0, 0])))
                    c, s_ = np.cos(np.radians(angle)), np.sin(np.radians(angle))
                    ideal = np.array([[c, 0, s_], [0, 1, 0], [-s_, 0, c]])
                    residual = float(np.abs(rot - ideal).max())
                    return sense*angle + offset, angle, residual, key
    except (KeyError, OSError) as trouble:
        print("      omega: could not read the McStas components (%s)" % trouble)
    return None


def replace_sample_information(f_nexus, dg_sample, title=None, sample_name=None,
                               formula=None, omega_deg=None, start_ns=0):
    with h5.File(f_nexus, "r+") as f:
        if omega_deg is not None:
            # entry/instrument/sample_stick_rotation is an NXpositioner; the
            # angle read back from the motor is its NXlog `value`.  One entry,
            # at the run start (time is absolute ns, 'start' = the epoch).
            # The template says 'mm' - wrong for a rotation - so the units
            # are set to 'deg'.
            group = f["entry/instrument/sample_stick_rotation/value"]
            replace_dataset(group, "value", np.array([omega_deg], dtype=float))
            replace_dataset(group, "time", np.array([int(start_ns)]))
            group["value"].attrs["units"] = np.bytes_("deg")
            for name in ("average_value", "minimum_value", "maximum_value"):
                if name in group:
                    replace_dataset(group, name, np.array(omega_deg, dtype=float))
                    group[name].attrs["units"] = np.bytes_("deg")
            print("      sample_stick_rotation = %.4f deg" % omega_deg)
        elif dg_sample is not None and "omega" in dg_sample:
            omega = dg_sample["omega"].to(unit="deg").value
            group = f["entry/instrument/sample_stick_rotation/value"]
            replace_dataset(group, "value", np.array([omega], dtype=float))
            replace_dataset(group, "time", np.array([0]))
            print("      sample_stick_rotation = %.4f deg" % omega)
            for name in ("chi", "phi"):
                if name in dg_sample:
                    value = dg_sample[name].to(unit="deg").value
                    if abs(value) > 1.e-9:
                        print("      NOTE: sample %s = %.4f deg is NOT written - no "
                              "positioner assigned yet" % (name, value))
        # CHANGED 8
        if title is not None:
            set_string(f["entry"], "title", title)
        if sample_name is not None and "name" in f["entry/sample"]:
            set_string(f["entry/sample"], "name", sample_name)
        if formula is not None and "formula" in f["entry/sample"]:
            set_string(f["entry/sample"], "formula", formula)


def set_source_position(f_nexus, dg_magic):
    """Put the McStas flight path into the file.

    CHANGED 12: the CODA template says the source sits at z = -76.55 m, which is
    not this instrument's flight path. McStas has source and sample positions, and
    their distance (159.397 m for these runs) is what every time of flight refers
    to. Mantid puts the sample at the origin, so the source goes to z = -L1.
    """
    source = dg_magic.get("source_position", None)
    sample = dg_magic.get("sample", None)
    if source is None or sample is None or "position" not in sample:
        print("      no source/sample position in the McStas file - keeping the "
              "template value")
        return None
    src = np.asarray(source.value, dtype=float)
    smp = np.asarray(sample["position"].value, dtype=float)
    l1 = float(np.linalg.norm(smp - src))

    with h5.File(f_nexus, "r+") as f:
        path = "entry/instrument/source/transformations/translation"
        if path not in f:
            print("      %s not in the file - source position unchanged" % path)
            return None
        node = f[path]
        vector = np.asarray(node.attrs.get("vector", [0., 0., 1.]), dtype=float)
        old_value = float(np.atleast_1d(node[()]).flat[0])
        # the translation is value * vector; along +z that means value = -L1
        along_z = vector[2] if abs(vector[2]) > 1.e-9 else 1.0
        replace_dataset(f["entry/instrument/source/transformations"], "translation",
                        np.array(-l1 / along_z, dtype=float))
    print("      source position: %.4f m -> %.4f m (L1 from McStas)"
          % (old_value, -l1 / along_z))
    return l1


# ---------------------------------------------------------------------------
# choppers (13 Nov 2026)
# ---------------------------------------------------------------------------
# CODA NXdisk_chopper group -> the McStas DiskChopper component(s) of the same
# disk.  A pulse-shaping disk has two slits; McStas models it as two
# components in one GROUP: _a = the narrow slit (8.6 deg), _b = the wide one
# (105 deg).  The selection and bandwidth choppers have one slit each.
CHOPPERS = (("pulse_shape_chopper_1", ("psc1_diskchopper_a", "psc1_diskchopper_b")),
            ("pulse_shape_chopper_2", ("psc2_diskchopper_a", "psc2_diskchopper_b")),
            ("selection_chopper", ("sc_diskchopper",)),
            ("bandwidth_chopper", ("bc_diskchopper",)))


def _mcstas_components(handle):
    """{short name: group} of the McStas components that carry choppers.

    The chopper settings are in entry1/beam_part/instrument/components (the
    beam part of the split McStas run); entry1/instrument/components is the
    fallback.  Both use the 'NNNN_name' keys.
    """
    found = {}
    for path in ("entry1/instrument/components",
                 "entry1/beam_part/instrument/components"):
        if path in handle:
            for key, group in handle[path].items():
                found["_".join(key.split("_")[1:])] = group
    return found


def _runtime(group, name):
    """A DiskChopper parameter as a float, or None."""
    try:
        return float(decode(group["parameters"][name].attrs["runtime_value"]))
    except (KeyError, TypeError, ValueError):
        return None


def _slits(edges):
    """slit_edges (deg, pairs of open/close) -> [(centre, width), ...]."""
    edges = np.asarray(edges, dtype=float).ravel()
    return [(0.5*(edges[i] + edges[i + 1]), edges[i + 1] - edges[i])
            for i in range(0, edges.size - 1, 2)]


def _set_log(group, scalar):
    """Fill an NXlog (value + average/minimum/maximum_value), keep its time."""
    replace_dataset(group, "value", np.full(group["value"].shape, scalar,
                                            dtype=float))
    for name in ("average_value", "minimum_value", "maximum_value"):
        if name in group:
            replace_dataset(group, name, np.array(scalar, dtype=float))


def write_choppers(f_nexus, mcstas_file):
    """Copy the McStas DiskChopper settings into the CODA chopper groups.

    Convention (the one the reduction reads back): for each disk, delay =
    the time (ns, after the pulse) at which disk angle 0 is on the beam; the
    slit j, centre c_j = mean of its two slit_edges (deg), is centred on the
    beam at delay + c_j/(360 |nu|), modulo 1/|nu|.  McStas gives, per slit
    component, the time its slit centre is on the beam ('delay', s), so
    delay_disk = delay(McStas, narrow slit) - c_narrow/(360 nu); the wide
    slit then has to come out at the McStas delay of _b, and the mismatch is
    printed.  rotation_speed and rotation_speed_setpoint keep the template's
    sign and time axis, distance = |Position - arm_origin| of the disk.
    slit_edges and beam_position stay as the template has them.
    """
    print("  choppers ...")
    with h5.File(mcstas_file, "r") as f:
        comps = _mcstas_components(f)
        if not any(names[0] in comps for _, names in CHOPPERS):
            print("      WARNING: no DiskChopper components in the McStas file "
                  "- the template's chopper settings are kept")
            return
        origin = (np.asarray(comps["arm_origin"]["Position"][()], dtype=float)
                  if "arm_origin" in comps else np.zeros(3))
        settings = {}
        for group_name, names in CHOPPERS:
            if not all(n in comps for n in names):
                settings[group_name] = None
                continue
            settings[group_name] = [
                dict(name=n,
                     nu=_runtime(comps[n], "nu"),
                     delay=_runtime(comps[n], "delay"),
                     theta=_runtime(comps[n], "theta_0"),
                     position=np.asarray(comps[n]["Position"][()], dtype=float))
                for n in names]
    with h5.File(f_nexus, "r+") as f:
        instrument = f["entry/instrument"]
        for group_name, names in CHOPPERS:
            parts = settings[group_name]
            if group_name not in instrument:
                print("      WARNING: %s is not in the template - skipped"
                      % group_name)
                continue
            if parts is None or any(p["nu"] is None or p["delay"] is None
                                    for p in parts):
                print("      WARNING: %-22s no McStas %s (or no nu/delay) - the "
                      "template's values are kept" % (group_name, "/".join(names)))
                continue
            group = instrument[group_name]
            slits = _slits(group["slit_edges"][()])
            nu = abs(parts[0]["nu"])
            if nu <= 0:
                print("      WARNING: %-22s McStas nu = 0 - the template's "
                      "values are kept" % group_name)
                continue
            if any(abs(abs(p["nu"]) - nu) > 1e-9 for p in parts):
                print("      WARNING: %s: the McStas components of one disk "
                      "turn at different speeds (%s)" % (group_name,
                      ", ".join("%g" % p["nu"] for p in parts)))
            period_us = 1e6/nu
            if len(parts) == 2 and len(slits) == 2:
                order = np.argsort([w for _, w in slits])   # narrow first
                matched = [slits[order[0]], slits[order[1]]]
            else:
                matched = slits[:len(parts)]
            if len(matched) != len(parts):
                print("      WARNING: %s has %d slit(s) in the template, McStas "
                      "%d component(s) - the template's values are kept"
                      % (group_name, len(slits), len(parts)))
                continue
            for part, (centre, width) in zip(parts, matched):
                if part["theta"] is not None and \
                        abs(np.degrees(part["theta"]) - width) > 0.1:
                    print("      WARNING: %s slit at %.2f deg is %.2f deg wide in "
                          "the template, McStas %s theta_0 = %.2f deg"
                          % (group_name, centre, width, part["name"],
                             np.degrees(part["theta"])))
            centre0 = matched[0][0]
            delay_us = (parts[0]["delay"]*1e6 - centre0/(360.0*nu)*1e6) % period_us
            mismatch = []
            for part, (centre, _) in zip(parts[1:], matched[1:]):
                predicted = delay_us + centre/(360.0*nu)*1e6
                diff = (predicted - part["delay"]*1e6 + 0.5*period_us) \
                    % period_us - 0.5*period_us
                mismatch.append(diff)
            sign = -1.0 if np.all(np.asarray(group["rotation_speed"]["value"][()])
                                  <= 0) else 1.0
            for log in ("rotation_speed", "rotation_speed_setpoint"):
                if log in group:
                    _set_log(group[log], sign*nu)
            if "delay" in group:
                _set_log(group["delay"], delay_us*1e3)
            distance = float(np.linalg.norm(parts[0]["position"] - origin))
            if "transformations/distance" in group:
                old = float(group["transformations/distance"][()])
                replace_dataset(group["transformations"], "distance",
                                np.array(distance, dtype=float))
            else:
                old = float("nan")
            print("      %-22s nu %+7.2f Hz  delay %10.3f us (period %.1f us)  "
                  "distance %.6f m (template %.6f)  slits %s%s"
                  % (group_name, sign*nu, delay_us, period_us, distance, old,
                     " ".join("%.1f/%.1f" % s for s in slits),
                     "  wide-slit check %+.3f us" % mismatch[0] if mismatch else ""))


def update_run_times(f_nexus, start_ns, duration_seconds):
    """CHANGED 3: make /entry/start_time and /entry/end_time match the pulses."""
    end_ns = int(start_ns) + int(duration_seconds * 1e9)
    to_iso = lambda ns: str(np.datetime64(int(ns), "ns")) + "Z"      # noqa: E731
    with h5.File(f_nexus, "r+") as f:
        set_string(f["entry"], "start_time", to_iso(start_ns))
        if "end_time" in f["entry"]:
            set_string(f["entry"], "end_time", to_iso(end_ns))
    print("      run time: %s .. %s" % (to_iso(start_ns), to_iso(end_ns)))


def write_run_number(f_nexus, run_number):
    """Mantid keys peaks by run number, so every file of a scan needs its own."""
    with h5.File(f_nexus, "r+") as f:
        for name in ("run_number", "entry_identifier"):
            if name in f["entry"]:
                del f["entry"][name]
            f["entry"].create_dataset(name, data=np.bytes_(str(run_number)))
    print("      run number %d" % run_number)


def remove_user_info(f_nexus):
    """CHANGED 5: collect first, delete after."""
    with h5.File(f_nexus, "r+") as f:
        names = [name for name in f["entry"]
                 if decode(f["entry"][name].attrs.get("NX_class", "")) == "NXuser"]
        for name in names:
            del f["entry"][name]
    if names:
        print("      removed %d NXuser group(s)" % len(names))


def write_parameters_xml(path, delta_t_ms, delta_l_m, instrument="MAGiC"):
    """Store the refinable corrections as Mantid instrument parameters.

    delta_t (long pulse) and delta_L (flight path) are fitted quantities, so they
    do not belong in the event data. Mantid reads this file next to the IDF and
    the values can be changed without rebuilding anything:

        t0     = ws.getInstrument().getNumberParameter("t0")[0]      # microseconds
        dL     = ws.getInstrument().getNumberParameter("delta_L")[0] # metres
        ws     = ChangeBinOffset(ws, Offset=-t0)
        MoveInstrumentComponent(ws, ComponentName="moderator", Z=-dL,
                                RelativePosition=True)
    """
    xml = """<?xml version="1.0" encoding="UTF-8"?>
<!-- Refinable corrections for %(inst)s, written by mcstas_to_nexus_v2.py.
     Copy next to the IDF or into ~/.mantid/instrument/ -->
<parameter-file instrument="%(inst)s" valid-from="2020-01-01 00:00:00">
  <component-link name="%(inst)s">
    <parameter name="t0"><value val="%(t0).4f"/></parameter>
    <parameter name="delta_L"><value val="%(dl).6f"/></parameter>
  </component-link>
</parameter-file>
""" % {"inst": instrument, "t0": float(delta_t_ms) * 1000.0, "dl": float(delta_l_m)}
    with open(path, "w", encoding="utf-8") as handle:
        handle.write(xml)
    print("  parameters written: %s (t0 = %.1f us, delta_L = %.4f m)"
          % (path, float(delta_t_ms) * 1000.0, float(delta_l_m)))
    return path


# ---------------------------------------------------------------------------
def mcstas_to_coda(mcstas_data_file, template_coda_file, outfile,
                   events_per_weight=0.4,
                   number_event_cave_monitor=10000, seed=None, poisson=False,
                   mantid_friendly=False, idf=None, title=None,
                   sample_name=None, formula=None, delta_t_ms=3.0,
                   delta_l_m=0.0, apply_delta_t_to_events=False,
                   parameters_xml=None, clear_unfilled=True,
                   source_from_mcstas=True, build_idf=None, id_map=None,
                   tof_window=None, assign_by_position=None,
                   omega=None, omega_sense=-1.0, omega_offset=-90.0,
                   pair_planes=True, start_offset_s=0.0, run_number=None,
                   detector_model="auto"):
    found_model = read_h5.detector_model(mcstas_data_file)
    if detector_model == "auto":
        if found_model is None:
            raise ValueError("cannot tell the McStas detector model of %s (no "
                             "A_analytical component, no Union abs_logger): give "
                             "--detector-model abslogger or analytical"
                             % mcstas_data_file)
        detector_model = found_model
    elif found_model is not None and found_model != detector_model:
        raise ValueError("--detector-model %s, but %s was written by the %s "
                         "detector model" % (detector_model, mcstas_data_file,
                                             found_model))
    print("Writing %s" % outfile)
    print("  McStas detector model: %s%s" % (detector_model,
          " (read from the file)" if found_model else " (as given)"))
    rng = np.random.default_rng(seed)
    shutil.copyfile(template_coda_file, outfile)
    tidy_template_monitors(outfile)
    start_ns, start_iso = template_start_time(template_coda_file)
    # every run of a scan gets its own time: the pulses, start_time and
    # end_time all move together, so a file is consistent in itself
    start_ns += int(round(float(start_offset_s)*1e9))
    start_iso = str(np.datetime64(start_ns, "ns"))
    print("  pulse time origin: %s (%d ns)" % (start_iso, start_ns))
    n_pulses = simulation_pulses(mcstas_data_file)
    print("  pulses of the simulation: %s"
          % ("%d (%.3f s at %.1f Hz)%s" % (n_pulses, n_pulses / PULSE_FREQUENCY_HZ,
                                          PULSE_FREQUENCY_HZ,
                                          "" if "n_pulses" in
                                          read_h5.simulation_params_to_dict(
                                              mcstas_data_file)
                                          else ", from the U0 column (no "
                                               "n_pulses parameter)")
             if n_pulses else "not given, taken from the events"))

    id_maps = load_id_map(id_map)
    position_geometry = None
    if assign_by_position:
        position_geometry = np.load(assign_by_position)
        print("  events will be placed on the mesh of %s, by position"
              % assign_by_position)
        if id_maps:
            print("  --id-map is ignored: the analytic detector_number is not "
                  "used at all in this mode")
            id_maps = {}

    print("Reading McStas file %s ..." % mcstas_data_file)
    dg_magic = read_h5.read_magic_from_nexus(mcstas_data_file)
    da_detector_a = dg_magic.get("detector_a", None)
    da_detector_b = dg_magic.get("detector_b", None)
    da_cave_monitor = dg_magic.get("cave_monitor", None)
    dg_sample = dg_magic.get("sample", None)

    span = 0.0
    empty_banks = []
    run_pulses = n_pulses or 0
    for label, da in (("a", da_detector_a), ("b", da_detector_b)):
        if da is None:
            print("  detector_%s: NOT in the McStas file%s"
                  % (label, " (the analytical model has bank A only)"
                     if detector_model == "analytical" and label == "b" else ""))
            if clear_unfilled and n_pulses:
                empty_banks.append(label)     # filled once the run's pulses
                continue                      # are known (below)
            if clear_unfilled:
                print("      -> removing the template events so the file does not "
                      "mix measured and simulated data")
                with h5.File(outfile, "r") as f:
                    path = event_group_path(f, label)
                if path:
                    clear_event_group(outfile, path)
            else:
                print("      WARNING: the template events of bank %s are kept" % label)
            continue
        print("  converting detector_%s ..." % label)
        data = detector_to_coda_format(
            da, get_det_numbers(outfile, label), events_per_weight, start_ns,
            rng, poisson,
            delta_t_ms=delta_t_ms if apply_delta_t_to_events else 0.0,
            n_pulses=n_pulses, tof_window=tof_window,
            position_geometry=position_geometry, label=label)
        if label in id_maps:
            table, id0 = id_maps[label]
            data["event_id"] = apply_id_map(data["event_id"], table, id0)
        replace_detector_event(outfile, data, label)
        span = max(span, data["duration_s"])
        run_pulses = max(run_pulses, data["n_pulses"])

    for label in empty_banks:
        # as the instrument writes a bank that counted nothing: no events, but
        # every pulse of the run in event_time_zero (and no template events
        # left, so the file does not mix measured and simulated data)
        print("  detector_%s: no events, the %d pulses of the run written"
              % (label, run_pulses))
        with h5.File(outfile, "r+") as f:
            path = event_group_path(f, label)
            if path is not None:
                _write_event_group(f[path], build_event_arrays(
                    np.zeros(0), np.zeros(0, dtype=np.int32), start_ns,
                    np.zeros(0, dtype=np.int64), run_pulses))

    if da_cave_monitor is None and clear_unfilled:
        print("  cave monitor: NOT in the McStas file")
        if monitor_layout(outfile) == "da00":
            with h5.File(outfile, "r+") as f:
                group = f[monitor_path(outfile) + "/data"]
                width = group["signal"].shape[1]
                replace_dataset(group, "signal", np.zeros((0, width)))
                replace_dataset(group, "time", np.zeros(0))
            print("      emptied the da00 monitor histogram")
        else:
            clear_event_group(outfile,
                              monitor_path(outfile) + "/beam_monitor_1_events")
    if da_cave_monitor is not None:
        print("  converting the beam monitor (McStas %s) ..."
              % dg_magic.get("cave_monitor_name", "tof_egs2_1"))
        monitor_pulses = n_pulses or max(1, int(round(span * PULSE_FREQUENCY_HZ)))
        if monitor_layout(outfile) == "da00":
            data = cave_monitor_to_da00(
                da_cave_monitor, monitor_frame_edges(outfile), events_per_weight,
                start_ns, monitor_pulses, rng, tof_window=tof_window)
            replace_monitor_da00(outfile, data)
        else:
            data = cave_monitor_to_coda_format(
                da_cave_monitor, number_event_cave_monitor, start_ns, rng,
                poisson,
                delta_t_ms=delta_t_ms if apply_delta_t_to_events else 0.0,
                n_pulses=monitor_pulses, tof_window=tof_window)
            replace_monitor_event(outfile, data)
        span = max(span, data["duration_s"])

    print("  sample information ...")
    omega_deg = omega
    if omega_deg is None:
        found = omega_from_mcstas(mcstas_data_file, omega_sense, omega_offset)
        if found is None:
            print("      omega: no sample rotation found in the McStas file - "
                  "the log stays empty")
        else:
            omega_deg, raw_angle, residual, component = found
            print("      omega from %s: McStas angle %.4f deg, log value "
                  "%.4f deg (= %+g x angle %+g), residual %.1e%s"
                  % (component, raw_angle, omega_deg, omega_sense,
                     omega_offset, residual,
                     "" if residual < 1e-6 else
                     "  - NOT a pure rotation about the vertical: chi or phi "
                     "is not zero, and one angle does not describe it"))
    else:
        print("      omega given on the command line: %.4f deg" % omega_deg)
    replace_sample_information(outfile, dg_sample, title, sample_name, formula,
                               omega_deg=omega_deg, start_ns=start_ns)
    flip = is_flip(mcstas_data_file)
    if flip is not None:                     # 23 Nov 2026: McStas isFlip
        write_spin_flipper(outfile, [start_ns], [flip])
    update_run_times(outfile, start_ns, span)
    if run_number is not None:
        write_run_number(outfile, run_number)
    remove_user_info(outfile)
    write_choppers(outfile, mcstas_data_file)

    if source_from_mcstas:
        print("  source position ...")
        l1 = set_source_position(outfile, dg_magic)
        if l1 and build_idf:
            print("  rebuilding the IDF from the corrected file ...")
            import MAGIC
            if pair_planes:
                # both voxels of a boron layer report the plane between them,
                # which is where the neutron was captured
                MAGIC.PAIR_PLANES = True
                print("      voxel pairs will be put on their boron plane")
            with h5.File(outfile, "r") as f:
                entry = MAGIC.find_entry(f)
                inst = MAGIC.find_instrument(entry)
                banks = [MAGIC.read_bank(f, name, det)
                         for name, det in MAGIC.children(inst, "NXdetector")]
                monitors = MAGIC.collect_monitors(f, entry, inst)
                source_z = MAGIC.source_position(f, inst)
            MAGIC.write_idf(build_idf, banks, monitors, source_z)
            idf = build_idf

    if mantid_friendly:
        print("  making the file Mantid friendly ...")
        try:
            import make_mantid_file
        except ImportError:
            print("      make_mantid_file.py not found next to this script - skipped")
        else:
            with h5.File(outfile, "r+") as f:
                stats = make_mantid_file.sanitize(f)
            print("      fixed-length strings: %d, event_id: %d, offsets: %d"
                  % (stats["strings"], stats["event_id"], stats["offset"]))
            if idf:
                import MAGIC
                MAGIC.embed_idf(outfile, idf)

    if parameters_xml:
        write_parameters_xml(parameters_xml, delta_t_ms, delta_l_m)
    if apply_delta_t_to_events:
        print("  NOTE: delta_t = %.3f ms was baked into the event times" % delta_t_ms)

    compact_file(outfile)
    print("\nSuccessfully wrote %s (%.0f MB, McStas detector model %s)"
          % (outfile, os.path.getsize(outfile) / 1.e6, detector_model))
    return outfile


# ---------------------------------------------------------------------------
# spin flipper (23 Nov 2026)
# ---------------------------------------------------------------------------
SPIN_FLIPPER_LOG = "entry/instrument/spin_flipper/rf_power"


def write_nxlog(group, times_ns, values, units=None, end_ns=None):
    """Fill a CODA NXlog: one row per change, time in ns since the epoch.

    Consecutive equal values are written once (a log records a change, not
    a sample per run).  average_value is weighted with the time each value
    held (up to end_ns), minimum/maximum over all of them.  The dtype of the
    template's `value` is kept (rf_power is int64, the angles float64).
    """
    times = np.asarray(times_ns, dtype=np.int64)
    vals = np.asarray(values, dtype=float)
    keep = np.ones(vals.size, dtype=bool)
    keep[1:] = vals[1:] != vals[:-1]
    t_kept, v_kept = times[keep], vals[keep]
    dtype = group["value"].dtype if "value" in group else np.float64
    value_units = units
    if value_units is None and "value" in group:
        value_units = group["value"].attrs.get("units")
    time_attrs = dict(group["time"].attrs) if "time" in group else {}
    replace_dataset(group, "value", v_kept.astype(dtype))
    replace_dataset(group, "time", t_kept.astype(np.uint64))
    for key, item in time_attrs.items():
        group["time"].attrs[key] = item
    if "start" not in group["time"].attrs:
        group["time"].attrs["start"] = np.bytes_("1970-01-01T00:00:00Z")
        group["time"].attrs["units"] = np.bytes_("ns")
    if value_units is not None:
        group["value"].attrs["units"] = np.bytes_(decode(value_units))
    if end_ns is None or end_ns <= times[0]:
        mean = float(vals.mean())
    else:
        held = np.diff(np.append(times, int(end_ns))).astype(float)
        mean = float(np.sum(held*vals)/max(held.sum(), 1.0))
    for name, number in (("average_value", mean), ("minimum_value", vals.min()),
                         ("maximum_value", vals.max())):
        if name in group:
            replace_dataset(group, name, np.array(number, dtype=float))
            if value_units is not None:
                group[name].attrs["units"] = np.bytes_(decode(value_units))
    return t_kept, v_kept


def write_spin_flipper(f_nexus, times_ns, states, end_ns=None):
    """isFlip of McStas (0 no flip, 1 flip) -> spin_flipper/rf_power.

    The CODA file has an NXflipper spin_flipper whose NXlog rf_power is the
    RF power readback (PV ...:Spin-Flipper-001:RFPwr-R, int64): 0 = off = no
    flip, 1 = on = flip.  The template carries 0.
    """
    with h5.File(f_nexus, "r+") as f:
        if SPIN_FLIPPER_LOG not in f:
            print("      WARNING: %s is not in the template - the spin flipper "
                  "state is not written" % SPIN_FLIPPER_LOG)
            return
        t, v = write_nxlog(f[SPIN_FLIPPER_LOG], times_ns, states, end_ns=end_ns)
    print("      spin_flipper/rf_power: %s" % ", ".join(
        "%d (%s)" % (int(x), "flip" if x else "no flip") for x in v))


def is_flip(mcstas_file):
    """isFlip of the McStas run (0/1), or None if the parameter is absent."""
    value = read_h5.simulation_params_to_dict(mcstas_file).get("isFlip")
    return None if value is None else int(round(float(value)))


# ---------------------------------------------------------------------------
# --merge: several McStas runs -> one NeXus file (23 Nov 2026)
# ---------------------------------------------------------------------------
# What may differ between the McStas runs merged into one file: the sample
# rotation, the bank angles, the spin flipper - each goes into its NXlog,
# with the time it changed - and the length of the run.  Everything else
# (sample, choppers, detector geometry, slits, source ...) has to be the same.
MERGE_VARIABLES = {
    "sample_omega": "sample_stick_rotation",
    "da_gamma": "detector_a_rotation",
    "db_gamma": "detector_b_rotation",
    "isFlip": "spin_flipper/rf_power",
    "n_pulses": "length of the run",
}


def _param_text(dataset):
    value = dataset[()]
    if isinstance(value, np.ndarray):
        value = value.ravel()[0] if value.size else ""
    return str(decode(value))


def _same(a, b):
    try:
        x, y = float(a), float(b)
        return abs(x - y) <= 1e-9*max(1.0, abs(x), abs(y))
    except (TypeError, ValueError):
        return str(a) == str(b)


def merge_signature(mcstas_file):
    """{key: value} of everything that must agree between merged runs.

    * every instrument parameter (entry1/simulation/Param) except
      MERGE_VARIABLES;
    * the sample component sampleMantid: its type and the runtime value of
      every parameter (reflection file, lattice, mosaic, radius, NCrystal
      cfg ...); its rotation is the omega that may differ;
    * every DiskChopper: runtime value of every parameter and its position;
    * the McStas detector model and the flight path L1.
    """
    sig = {}
    with h5.File(mcstas_file, "r") as f:
        params = f["entry1/simulation/Param"]
        for key in params:
            if key not in MERGE_VARIABLES:
                sig["parameter %s" % key] = _param_text(params[key])
        comps = _mcstas_components(f)
        for name in sorted(comps):
            group = comps[name]
            kind = (_param_text(group["Component_type"])
                    if "Component_type" in group else "")
            if name == "sampleMantid":
                prefix = "sample"
            elif kind == "DiskChopper":
                prefix = "chopper %s" % name
                if "Position" in group:
                    sig[prefix + " Position"] = " ".join(
                        "%.9g" % v for v in np.ravel(group["Position"][()]))
            else:
                continue
            sig[prefix + " type"] = kind
            if "parameters" in group:
                for p, node in group["parameters"].items():
                    if "runtime_value" in node.attrs:
                        sig["%s %s" % (prefix, p)] = str(
                            decode(node.attrs["runtime_value"]))
    sig["detector model"] = str(read_h5.detector_model(mcstas_file))
    l1 = flight_path_from_mcstas(mcstas_file)
    sig["flight path L1"] = "None" if l1 is None else "%.6f" % l1
    return sig


def check_mergeable(files, allow=()):
    """Print what differs between the runs; return the list of refusals.

    A difference in a key that contains one of `allow` (--merge-allow) is
    printed as a warning and accepted.
    """
    sigs = [merge_signature(p) for p in files]
    keys = sorted(set().union(*sigs))
    refused, accepted = [], []
    for key in keys:
        values = [s.get(key, "<missing>") for s in sigs]
        if all(_same(values[0], v) for v in values[1:]):
            continue
        line = "  %-40s %s" % (key, " | ".join(values))
        if any(a and a in key for a in allow):
            accepted.append(line)
        else:
            refused.append(line)
    if accepted:
        print("\nWARNING: these settings differ but are accepted (--merge-allow):")
        print("\n".join(accepted))
    if refused:
        print("\nthe runs can NOT be merged - these settings differ "
              "(values in the order of the files):")
        print("\n".join(refused))
        print("only %s may differ between merged runs; --merge-allow NAME "
              "accepts a difference on your responsibility"
              % ", ".join(MERGE_VARIABLES))
    return refused


def run_settings(mcstas_file, omega_sense=-1.0, omega_offset=-90.0):
    """The values that go into the NXlogs of one run of a merged file."""
    params = read_h5.simulation_params_to_dict(mcstas_file)
    found = omega_from_mcstas(mcstas_file, omega_sense, omega_offset)
    return {"omega": None if found is None else found[0],
            "omega_residual": None if found is None else found[2],
            "da_gamma": params.get("da_gamma"),
            "db_gamma": params.get("db_gamma"),
            "flip": is_flip(mcstas_file),
            "n_pulses": simulation_pulses(mcstas_file)}


def print_merge_plan(files, settings):
    """The timeline of the merged file: one line per McStas run."""
    print("\nmerged timeline (pulses at %.0f Hz, one after the other):"
          % PULSE_FREQUENCY_HZ)
    print("  %-3s %-44s %8s %8s %8s %6s %7s %s"
          % ("#", "McStas file", "omega", "da_gam", "db_gam", "flip",
             "pulses", "from .. to (s after start)"))
    t = 0.0
    for k, (path, s) in enumerate(zip(files, settings)):
        n = s["n_pulses"] or 0
        fmt = lambda v, f="%8.3f": "%8s" % "-" if v is None else f % v  # noqa
        print("  %-3d %-44s %s %s %s %6s %7d %.3f .. %.3f"
              % (k, os.path.basename(path), fmt(s["omega"]), fmt(s["da_gamma"]),
                 fmt(s["db_gamma"]), "-" if s["flip"] is None else s["flip"],
                 n, t, t + n/PULSE_FREQUENCY_HZ))
        t += n/PULSE_FREQUENCY_HZ
    print("  total %.3f s" % t)


def merge_to_coda(files, template_coda_file, outfile, settings,
                  events_per_weight=0.4, seed=None, poisson=False, idf=None,
                  title=None, sample_name=None, formula=None, tof_window=None,
                  assign_by_position=None, run_number=None,
                  detector_model="auto"):
    """Several McStas runs -> ONE NeXus file on one continuous pulse timeline.

    Run k starts at pulse P_k = n_pulses(0) + ... + n_pulses(k-1); its events
    keep their McStas pulse, moved by P_k, so the file looks like one
    measurement in which the motors (omega, bank angles) and the spin flipper
    were switched between runs.  The switch is instantaneous: the slow
    neutrons of the last pulse of a run arrive in the first frame of the next
    one, as they would on the instrument.  The settings go into the NXlogs of
    the CODA file with the time of each change (time = ns since the epoch,
    the first pulse of the run that changed it).  Everything else is done as
    for one file (mcstas_to_coda): same events per weight for every run, so
    the runs keep their relative scale, the same TOF window, the chopper
    settings and L1 of the first run (check_mergeable made sure they agree).
    """
    print("Writing %s (merged from %d McStas runs)" % (outfile, len(files)))
    rng = np.random.default_rng(seed)
    shutil.copyfile(template_coda_file, outfile)
    tidy_template_monitors(outfile)
    start_ns, start_iso = template_start_time(template_coda_file)
    period = 1.0e9/PULSE_FREQUENCY_HZ
    print("  pulse time origin: %s (%d ns)" % (start_iso, start_ns))
    position_geometry = (np.load(assign_by_position) if assign_by_position
                         else None)
    has_monitor_da00 = monitor_layout(outfile) == "da00"
    det_numbers = {label: get_det_numbers(outfile, label) for label in "ab"}

    banks = {"a": [], "b": []}             # (toa, ids, pulse) of every run
    gammas = {"a": [], "b": []}
    present = {"a": [], "b": []}
    monitor_rows, run_starts, first_magic = [], [], None
    offset = 0
    for k, path in enumerate(files):
        found = read_h5.detector_model(path)
        if detector_model not in ("auto", None) and found is not None \
                and found != detector_model:
            raise ValueError("--detector-model %s, but %s was written by the "
                             "%s detector model" % (detector_model, path, found))
        print("\n  [%d/%d] %s, from pulse %d (%.3f s)"
              % (k + 1, len(files), os.path.basename(path), offset,
                 offset/PULSE_FREQUENCY_HZ))
        run_starts.append(start_ns + int(round(offset*period)))
        dg_magic = read_h5.read_magic_from_nexus(path)
        if first_magic is None:
            first_magic = {key: dg_magic[key] for key in
                           ("source_position", "sample") if key in dg_magic}
        n_run = settings[k]["n_pulses"]
        for label in "ab":
            da = dg_magic.get("detector_%s" % label, None)
            present[label].append(da is not None)
            if da is None:
                print("    detector_%s: not in the McStas file" % label)
                continue
            print("    detector_%s ..." % label)
            toa, ids, pulse, n = detector_events(
                da, det_numbers[label], events_per_weight, rng, poisson, 0.0,
                n_run, tof_window, position_geometry, label)
            n_run = n_run or n
            banks[label].append((toa, ids, pulse + offset))
            gammas[label].append(float(da.coords["gamma"].to(unit="deg").value))
        if not n_run:
            raise ValueError("%s: the number of pulses is unknown (no "
                             "n_pulses, no U0, no detector events)" % path)
        da_mon = dg_magic.get("cave_monitor", None)
        if da_mon is not None and has_monitor_da00:
            print("    beam monitor (McStas %s) ..."
                  % dg_magic.get("cave_monitor_name", "tof_egs2_1"))
            monitor_rows.append(cave_monitor_to_da00(
                da_mon, monitor_frame_edges(outfile), events_per_weight,
                run_starts[-1], n_run, rng, tof_window=tof_window))
        elif da_mon is not None:
            raise ValueError("--merge writes the monitor only into a da00 "
                             "histogram (CODA 00028891 and later); this "
                             "template stores it as events")
        offset += n_run
        settings[k]["n_pulses"] = n_run
        del dg_magic
    total_pulses = offset
    end_ns = start_ns + int(round(total_pulses*period))

    print("\n  writing the merged events (%d pulses, %.3f s)"
          % (total_pulses, total_pulses/PULSE_FREQUENCY_HZ))
    span = total_pulses/PULSE_FREQUENCY_HZ
    for label in "ab":
        if any(present[label]) and not all(present[label]):
            raise ValueError("bank %s is in some of the McStas runs only"
                             % label.upper())
        with h5.File(outfile, "r+") as f:
            path = event_group_path(f, label)
            if path is None:
                if any(present[label]):
                    raise KeyError("no NXevent_data group for bank %s in the "
                                   "template" % label)
                continue
            if banks[label]:
                toa = np.concatenate([b[0] for b in banks[label]])
                ids = np.concatenate([b[1] for b in banks[label]])
                pulse = np.concatenate([b[2] for b in banks[label]])
            else:
                print("    detector_%s: no events in any run, the %d pulses "
                      "written" % (label, total_pulses))
                toa, ids, pulse = (np.zeros(0), np.zeros(0, dtype=np.int32),
                                   np.zeros(0, dtype=np.int64))
            banks[label] = None
            data = build_event_arrays(toa, ids, start_ns, pulse, total_pulses)
            print("    detector_%s (%s):" % (label, path))
            _write_event_group(f[path], data)
            span = max(span, data["duration_s"])
            if gammas[label]:
                group = f["entry/instrument/detector_%s_rotation" % label]
                t, v = write_nxlog(group["value"], run_starts, gammas[label],
                                   units="deg", end_ns=end_ns)
                if "target_value" in group:
                    write_nxlog(group["target_value"], run_starts,
                                gammas[label], units="deg", end_ns=end_ns)
                print("      detector_%s_rotation: %s deg"
                      % (label, ", ".join("%.3f" % x for x in v)))

    if monitor_rows:
        with h5.File(outfile, "r+") as f:
            group = f[monitor_path(outfile) + "/data"]
            replace_dataset(group, "signal",
                            np.concatenate([m["signal"] for m in monitor_rows]))
            replace_dataset(group, "time",
                            np.concatenate([m["time"] for m in monitor_rows]))
            for name in ("cue_index", "cue_timestamp_zero"):
                if name in group:
                    replace_dataset(group, name, np.zeros(0))
        print("    monitor: %d rows written to %s"
              % (sum(m["signal"].shape[0] for m in monitor_rows),
                 monitor_path(outfile)))
    else:
        with h5.File(outfile, "r+") as f:
            if has_monitor_da00:
                group = f[monitor_path(outfile) + "/data"]
                width = group["signal"].shape[1]
                replace_dataset(group, "signal", np.zeros((0, width)))
                replace_dataset(group, "time", np.zeros(0))
        print("    monitor: not in the McStas files, emptied")

    print("  logs ...")
    omegas = [s["omega"] for s in settings]
    if all(o is not None for o in omegas):
        with h5.File(outfile, "r+") as f:
            group = f["entry/instrument/sample_stick_rotation"]
            t, v = write_nxlog(group["value"], run_starts, omegas, units="deg",
                               end_ns=end_ns)
            if "target_value" in group:
                write_nxlog(group["target_value"], run_starts, omegas,
                            units="deg", end_ns=end_ns)
        print("      sample_stick_rotation: %s deg"
              % ", ".join("%.3f" % x for x in v))
    else:
        print("      WARNING: no sample rotation in some McStas runs - "
              "sample_stick_rotation keeps the template value")
    flips = [s["flip"] for s in settings]
    if all(x is not None for x in flips):
        write_spin_flipper(outfile, run_starts, flips, end_ns=end_ns)
    else:
        print("      no isFlip in some McStas runs - spin_flipper keeps the "
              "template value")

    replace_sample_information(outfile, None, title, sample_name, formula)
    update_run_times(outfile, start_ns, span)
    if run_number is not None:
        write_run_number(outfile, run_number)
    remove_user_info(outfile)
    write_choppers(outfile, files[0])
    print("  source position ...")
    set_source_position(outfile, first_magic or {})

    print("  making the file Mantid friendly ...")
    import make_mantid_file
    with h5.File(outfile, "r+") as f:
        stats = make_mantid_file.sanitize(f)
    print("      fixed-length strings: %d, event_id: %d, offsets: %d"
          % (stats["strings"], stats["event_id"], stats["offset"]))
    if idf:
        import MAGIC
        MAGIC.embed_idf(outfile, idf)
    compact_file(outfile)
    print("\nSuccessfully wrote %s (%.0f MB, %d McStas runs merged, %.3f s)"
          % (outfile, os.path.getsize(outfile)/1.e6, len(files), span))
    return outfile


def compact_file(f_nexus):
    """CHANGED 14: drop the space of the template's replaced datasets.

    HDF5 does not give back the space of a deleted dataset, so a copy of a
    786 MB CODA file keeps its ~60 M measured events as dead bytes even after
    they were replaced.  Copying every object into a fresh file (what h5repack
    does) keeps the content and loses the dead space.
    """
    before = os.path.getsize(f_nexus)
    tmp = f_nexus + ".compact"
    with h5.File(f_nexus, "r") as src, h5.File(tmp, "w") as dst:
        for key, value in src.attrs.items():
            dst.attrs[key] = value
        for name in src:
            src.copy(src[name], dst, name=name)
    os.replace(tmp, f_nexus)
    print("  compacted: %.0f MB -> %.0f MB"
          % (before / 1.e6, os.path.getsize(f_nexus) / 1.e6))


def main(argv=None):
    # line-buffered even through a pipe ("| tee log"), or nothing shows until
    # the end and a 10-minute conversion looks hung
    try:
        sys.stdout.reconfigure(line_buffering=True)
    except AttributeError:
        pass
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mcstas", required=True, nargs="+",
                        help="McStas file(s) or glob(s), e.g. 'fe4o5_*.h5' "
                             "(quote a glob); several may be given, they form "
                             "one batch")
    parser.add_argument("--template", required=True,
                        help="CODA file whose NeXus layout is copied")
    parser.add_argument("--outdir", default=".", help="where the .nxs files go")
    parser.add_argument("--suffix", default=".nxs",
                        help="output name = McStas stem + this")
    parser.add_argument("--geometry", default=None, metavar="NPZ",
                        help="voxel mesh for placing events by position")
    parser.add_argument("--idf", default=None,
                        help="IDF to embed in every file (default: built from "
                             "voxelization.py for this batch)")
    parser.add_argument("--build-idf", default=None, metavar="FILE",
                        help="instead: regenerate the IDF from the first file, "
                             "write it here, embed it in all")
    parser.add_argument("--no-pair-planes", dest="pair_planes",
                        action="store_false",
                        help="with --build-idf: voxel centres, not boron planes")
    parser.add_argument("--events-per-weight", type=float, default=0.4,
                        help="events written per unit of McStas weight, the "
                             "same for every run and bank (keeps the scale "
                             "between runs); 0.4 gives about one event per "
                             "McStas event for the Nov 2026 simulations")
    parser.add_argument("--events-monitor", type=int, default=10000,
                        help="monitor events, only for templates that store the "
                             "monitor as events (00016485); a da00 monitor "
                             "(00028891) gets --events-per-weight x weight")
    parser.add_argument("--seed", type=int, default=1,
                        help="seed of the first run; the next ones add 1")
    parser.add_argument("--poisson", action="store_true")
    parser.add_argument("--tof-window", default=None, metavar="LO,HI",
                        help="ms, e.g. 21,71: one 14 Hz frame")
    parser.add_argument("--omega", type=float, default=None,
                        help="write this angle instead of reading it (one run)")
    parser.add_argument("--omega-sense", type=float, default=-1.0)
    parser.add_argument("--omega-offset", type=float, default=-90.0)
    parser.add_argument("--first-run", type=int, default=1,
                        help="run number of the first file; the rest follow")
    parser.add_argument("--title", default=None)
    parser.add_argument("--sample-name", default=None)
    parser.add_argument("--formula", default=None)
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--detector-model", default="auto",
                        choices=("auto",) + read_h5.DETECTOR_MODELS,
                        help="McStas detector model: abslogger (Union blades, "
                             "banks A+B) or analytical (fast analytic "
                             "absorption, bank A only); auto reads it from "
                             "each file, a given one is checked against it")
    parser.add_argument("--l1", type=float, default=None, metavar="M",
                        help="moderator-to-sample distance written into the "
                             "IDF (default: from the McStas file, arm_origin "
                             "to the sample; 159.397 m for the Nov 2026 model)")
    parser.add_argument("--dry-run", action="store_true",
                        help="read and print the angles, convert nothing")
    parser.add_argument("--merge", default=None, metavar="OUT.nxs",
                        help="write ALL the given McStas runs into this ONE "
                             "file (in --outdir), one after the other on one "
                             "pulse timeline; sample rotation, bank angles "
                             "and spin flipper go into their NXlogs with the "
                             "time of each change. The runs must have the "
                             "same sample, choppers and instrument, else the "
                             "merge is refused. Without --merge: one .nxs "
                             "per McStas file (default)")
    parser.add_argument("--merge-allow", default="", metavar="NAME[,NAME]",
                        help="with --merge: accept a difference in these "
                             "settings (a parameter name or part of the "
                             "printed key), on your responsibility")
    args = parser.parse_args(argv)

    files = sorted(set(path for pattern in args.mcstas
                       for path in glob.glob(pattern)))
    if not files:
        print("no McStas file matches %s" % " ".join(args.mcstas))
        return 1
    print("%d McStas file(s) match %s" % (len(files), " ".join(args.mcstas)))

    print("\nsample rotation, read from each McStas file "
          "(log = %+g x angle %+g):" % (args.omega_sense, args.omega_offset))
    print("  %-26s %-11s %-12s %-10s %-10s %s"
          % ("file", "detector", "McStas", "log", "residual", "note"))
    angles = {}
    models = {}
    for path in files:
        models[path] = read_h5.detector_model(path)
        model_text = models[path] or "unknown"
        found = omega_from_mcstas(path, args.omega_sense, args.omega_offset)
        if found is None:
            print("  %-26s %-11s no sample rotation found"
                  % (os.path.basename(path), model_text))
            continue
        value, raw, residual, component = found
        angles[path] = value
        print("  %-26s %-11s %-12.3f %-10.3f %-10.1e %s"
              % (os.path.basename(path), model_text, raw, value, residual,
                 "about the vertical" if residual < 1e-6 else
                 "NOT a pure omega - chi or phi are non-zero"))
    kinds = sorted(set(m or "unknown" for m in models.values()))
    if len(kinds) > 1:
        print("\nWARNING: this batch mixes McStas detector models (%s). Runs and "
              "their vanadium should come from the same model; convert each "
              "model into its own --outdir to compare them." % ", ".join(kinds))
    if args.detector_model != "auto":
        wrong = [os.path.basename(p) for p, m in models.items()
                 if m is not None and m != args.detector_model]
        if wrong:
            print("\nWARNING: --detector-model %s, but %s %s written by another "
                  "model - %s will fail" % (args.detector_model, ", ".join(wrong),
                  "was" if len(wrong) == 1 else "were",
                  "it" if len(wrong) == 1 else "they"))
    merge_settings = None
    if args.merge:
        if args.omega is not None:
            print("\n--omega gives one angle for every run; it cannot be used "
                  "with --merge (each run's angle is read from its file)")
            return 1
        if args.build_idf:
            print("\n--build-idf (the old mesh-based IDF) is not supported with "
                  "--merge; leave it out (the IDF is built from voxelization.py)")
            return 1
        if len(files) < 2:
            print("\nWARNING: --merge with one McStas file: the result is the "
                  "same as without --merge, under the name %s" % args.merge)
        allow = [a.strip() for a in args.merge_allow.split(",") if a.strip()]
        refused = check_mergeable(files, allow)
        merge_settings = [run_settings(p, args.omega_sense, args.omega_offset)
                          for p in files]
        print_merge_plan(files, merge_settings)
        if refused:
            print("\nmerge refused: nothing converted")
            return 1
        print("\nthe %d runs have the same sample, choppers and instrument: "
              "they can be merged into %s" % (len(files), args.merge))
    if args.dry_run:
        print("\ndry run: nothing converted")
        return 0

    if not os.path.isdir(args.outdir):
        os.makedirs(args.outdir)
    window = ([float(v) for v in args.tof_window.split(",")]
              if args.tof_window else None)
    if not os.path.exists(args.template):
        print("the CODA template %s is not here" % args.template)
        return 1
    print("\nCODA template: %s" % args.template)
    idf = None if args.build_idf else args.idf
    if idf is None and not args.build_idf:
        # section 120: the geometry Mantid uses comes from the same model that
        # gives every event its detector ID, with this batch's segment tilt
        import make_idf_voxelization
        idf = os.path.join(args.outdir, "MAGiC_Definition_vox.xml")
        print("instrument definition from voxelization.py -> %s" % idf)
        idf_args = ["--mcstas", files[0], "--template", args.template,
                    "--out", idf]
        if args.l1 is not None:
            l1 = args.l1
            print("flight path L1 = %.4f m (--l1)" % l1)
        else:
            paths = {p: flight_path_from_mcstas(p) for p in files}
            l1 = paths[files[0]]
            if l1 is None:
                l1 = 154.4988
                print("WARNING: no arm_origin / sample position in %s - L1 = "
                      "%.4f m (the old model, section 110); give --l1"
                      % (os.path.basename(files[0]), l1))
            else:
                print("flight path L1 = %.4f m, moderator (arm_origin) to "
                      "sample of the McStas instrument" % l1)
            spread = [v for v in paths.values() if v is not None]
            if spread and max(spread) - min(spread) > 1e-3:
                print("WARNING: the files of this batch have different flight "
                      "paths (%.4f .. %.4f m); the IDF uses the first"
                      % (min(spread), max(spread)))
        idf_args += ["--source-z", "%.6f" % -l1]
        if "B" not in make_idf_voxelization.casette_omegas(files[0]):
            # the analytical model has no bank B, but the CODA layout has it:
            # keep it in the IDF (no events go there) so both models give
            # files with the same instrument.  Its tilt from another file of
            # the batch, else the value of the abslogger model (10 deg).
            omega_b = next((o["B"] for o in map(
                make_idf_voxelization.casette_omegas, files) if "B" in o),
                DEFAULT_B_CASETTE_OMEGA)
            print("no B_casette_omega in %s (no bank B in this McStas model): "
                  "bank B of the IDF at %.3f deg, it gets no events"
                  % (os.path.basename(files[0]), omega_b))
            idf_args += ["--omega-b", str(omega_b)]
        if make_idf_voxelization.main(idf_args):
            print("building the instrument definition failed")
            return 1
    if idf and not os.path.exists(idf):
        print("the IDF %s is not here" % idf)
        return 1

    if args.merge:
        out = os.path.join(args.outdir, os.path.basename(args.merge))
        if not out.endswith((".nxs", ".hdf", ".h5", ".nx5")):
            out += args.suffix
        if args.skip_existing and os.path.exists(out):
            print("\n%s already there, skipped" % out)
            return 0
        print("\n" + "=" * 70)
        try:
            merge_to_coda(
                files, args.template, out, merge_settings,
                events_per_weight=args.events_per_weight, seed=args.seed,
                poisson=args.poisson, idf=idf, title=args.title,
                sample_name=args.sample_name, formula=args.formula,
                tof_window=window, assign_by_position=args.geometry,
                run_number=args.first_run, detector_model=args.detector_model)
        except Exception as exc:
            print("   FAILED: %s" % exc)
            traceback.print_exc(limit=3)
            return 1
        return 0

    results = []
    start_offset = 0.0
    for number, path in enumerate(files):
        stem = os.path.splitext(os.path.basename(path))[0]
        out = os.path.join(args.outdir, stem + args.suffix)
        run_number = args.first_run + number
        print("\n" + "=" * 70)
        print("[%d/%d] %s -> %s  (run %d)" % (number + 1, len(files),
              os.path.basename(path), os.path.basename(out), run_number))
        if args.skip_existing and os.path.exists(out):
            print("   already there, skipped")
            results.append((out, angles.get(path), "skipped"))
            continue
        try:
            mcstas_to_coda(
                path, args.template, out,
                events_per_weight=args.events_per_weight,
                number_event_cave_monitor=args.events_monitor,
                seed=args.seed + number, poisson=args.poisson,
                mantid_friendly=True, idf=idf,
                title=args.title, sample_name=args.sample_name,
                formula=args.formula, parameters_xml=None,
                tof_window=window,
                assign_by_position=args.geometry,
                build_idf=args.build_idf if idf is None else None,
                pair_planes=args.pair_planes,
                omega=args.omega, omega_sense=args.omega_sense,
                omega_offset=args.omega_offset,
                start_offset_s=start_offset,
                run_number=run_number,
                detector_model=args.detector_model)
            if idf is None:                 # built from the first file
                idf = args.build_idf
            start_offset += (simulation_pulses(path) or 0) / PULSE_FREQUENCY_HZ + 1.0
            results.append((out, args.omega if args.omega is not None
                            else angles.get(path), "ok"))
        except Exception as exc:                  # one bad run must not
            print("   FAILED: %s" % exc)          # cost the other thirty
            traceback.print_exc(limit=3)
            results.append((out, angles.get(path), "failed"))

    print("\n" + "=" * 70)
    print("summary")
    print("  %-34s %-11s %-10s %s" % ("file", "detector", "omega", "state"))
    for (out, omega, state), path in zip(results, files):
        print("  %-34s %-11s %-10s %s" % (os.path.basename(out),
              models.get(path) or args.detector_model,
              "-" if omega is None else "%.3f" % omega, state))
    good = sum(1 for _, _, s in results if s in ("ok", "skipped"))
    print("  %d of %d usable" % (good, len(results)))
    return 0 if good == len(results) else 1


if __name__ == "__main__":
    sys.exit(main())
