# mantid_gui: the MAGiC single-crystal reduction, step by step

A PyQt window around `mantid_workflow/data_reduction/magic_workflow.py`.
Each button runs one of the workflow's own steps with the workflow's own options.
After each step, the window shows what that step produced.

The GUI adds no calculations of its own. The only Mantid calls it makes are for display:
- `Rebin` of the raw events into TOF slices, for the detector view.
- `BinMD` of the kept MD workspace, for the Q view.

The dependency goes one way. `magic_workflow.py` does not know this folder exists, so the reduction can change freely. The GUI only relies on these:
- the step names;
- the per-run state keys it reads (`raw`, `q`, `counts`, `md`, `box`, `basis`/`ub`, `hkl`, `good`, `index_ratio`, `rows`, `banks`);
- `SHARED["norm"]` and `SHARED["cell"]`.

## Start

Run it with the Python that has Mantid (the same one you use for `magic_workflow.py`):

```bash
cd /path/to/magic-notebooks
python3 mantid_gui/mantid_gui.py
# another copy of the workflow:
python3 mantid_gui/mantid_gui.py --workflow path/to/magic_workflow.py
# no Mantid at all, invented data, just to try the window:
python3 mantid_gui/mantid_gui.py --demo
```

It needs PyQt5 (or qtpy) and matplotlib. A Mantid Workbench environment has both. If yours does not, install them:

```bash
conda install -c conda-forge pyqt qtpy matplotlib
```

## Main window: NeXus files (26 Nov 2026)

`python3 mantid_gui/mantid_gui.py` (or `python3 mantid_gui/nexus_window.py`) now
opens a NeXus file viewer as the main window. The reduction window described
below opens from **Windows → Data reduction…** (Ctrl+R).
`python3 mantid_gui/mantid_gui.py --reduction-only` starts the reduction window
alone, as before; `--demo` and `--workflow` work as before (the reduction
window is built when it is first opened).

- **Right: the file list.** **Add NeXus files…** or drag NeXus files/folders
  onto it. Under each name a line read from the file:
  sample name, `merged` when a setting changes during the file, ω, bank A/B
  angles, spin flipper, pulse-shaping chopper speed, number of events, size.
  The tooltip has the rest (start/end time, banks with events, every value).
- **Tags** by right click → **Tag as**: vanadium (V), sample (S), background (B),
  calibration (C), bad (✕) or **other…** (any word, purple icon). The icon
  appears in front of the name, the tag in its own column. One vanadium at a
  time. A file with "vanad" in its name is tagged vanadium when added. Tags
  and the list are remembered (QSettings "MAGiC/nexus_window").
- **Left: three tabs** for the selected file (26 Nov 2026, second version):
  **NeXus Viewer** (tree on the left, item tabs on its right), **Detectors**
  (the events on the banks in 3D: bank, segment of a merged file or all of
  them each at its own bank angle, TOF window, log colour, empty voxels; TOF
  spectrum below), **Monitors** (spectrum of every NXmonitor against TOF, or λ
  with a t0, per segment if wanted; counts per frame in time with the segment
  boundaries). Detectors and Monitors read the file when they are shown.
  On Detectors: banks and segments are lists (several with Ctrl/Shift), the
  TOF window is dragged on the spectrum, colour map, log scale, min/max and a
  colour bar; **opacity** (slider, or Shift/Ctrl/Cmd + mouse wheel over the
  3D view; the plain wheel zooms) sets the alpha of the weakest voxels, rising
  to 1 for the strongest, which are drawn last; **see through** switches the
  depth test off, so strong peaks deep in the detector show through.
  **view** (Dec 2026) switches the 3D picture:
  - *detector (x, y, z)*: the events on the voxels where they are;
  - *γ, ν, TOF*: the events binned as the peak search bins them (**pixel**
    and **TOF dt/t** of the peak search, log TOF). Each segment is at its
    own bank angle. γ runs across, ν up, TOF in depth, each axis scaled to
    one box, with the real values on the ticks.
    - The found peaks (cyan), the predicted reflections (magenta) and the
      selected one (red) sit where they were found or predicted.
    - Without a **min**, only bins above 10 × the median are drawn (the
      peaks, not the background that would hide them).
    - Both views use OpenGL (pyqtgraph + PyOpenGL), or matplotlib without
      it.
  **Peaks in (γ, ν, TOF)** (Dec 2026): **Find peaks** searches the selected
  banks and segments (none selected = all), each segment on its own at its
  bank angle, with the search of the reduction (`detector_peaks.py`, the same
  as `magic_workflow.py --peak-space detector`). Parameters:
  - **pixel**: γ/ν bin; the depth is summed;
  - **TOF dt/t**: logarithmic bins of the *raw* TOF from 1 ms to the end of
    the frame, without t0 or unwrapping;
  - **threshold z**: empty = the ladder 5…50;
  - **min net**: counts above the background a peak needs.

  The peaks are drawn in 3D (cyan; the one selected in the table red;
  **show peaks**) and listed in the **Peaks** tab below the 3D view: bank,
  segment, ω, A, γ, ν, TOF, net, z. The table sorts by any column. A click
  on a row shows that segment with a TOF window around the peak.
  **Export…** writes the list as CSV (with hkl once indexed).
  On the same file the reduction finds the same peaks, apart from those
  outside its time window (`tests/test_same_peaks.py`).

  **Indexing** (Dec 2026): select peaks in the table (Ctrl/Shift), right
  click → **Index selected peaks…** (or **Index all peaks…**). The window
  (`index_dialog.py`; the work is `laue_index.py`, numpy and scipy, next to
  `detector_peaks.py`) takes (γ, ν, raw TOF), L2 of the peak's voxels and ω
  of its segment. It needs no Mantid.
  - **Unit cell**, optional. A blank b, c or angle is filled from the
    system: a alone is cubic, a and c are tetragonal (hexagonal with γ 120).
    **centring** limits the reflections GetUB matches.
  - **Orientation**, optional: hkl along the beam and hkl up at ω = 0, or a
    UB typed in or loaded (**Load…/Save…**, JSON).
  - **GetUB**:
    - no cell: the 1D FFT search (Steller et al. 1997, as Mantid's
      FindUBUsingFFT and DIALS) over the real-space edges *cell edge
      from … to*, then the reduced cell. **Possible cells…** lists every
      Bravais lattice that fits (Le Page; as ShowPossibleCells) and switches
      to the chosen one;
    - a cell: pairs of peaks matched to pairs of reflections by length and
      angle, as FindUBUsingLatticeParameters;
    - a cell and hkl beam/up: that orientation.
  - **RefUB**: least squares in what is measured, the direction (σ angle)
    and the TOF (σ TOF) of each indexed peak, not in Q. The orientation is
    always refined. On request also the cell (with the constraints of its
    system), t0, L1, the sample offset and the q vectors. Each comes with
    an esd. L1 and the cell lengths cannot both be refined: in TOF only
    λ = C t / L is measured, so they are one parameter. The t0 slope (from
    the choppers) acts as an effective L1 and is refined through it.
  - Indexing goes by direction. In TOF Laue λ is measured worse than the
    angle (pulse, t0), so a peak belongs to the node it points at:
    - after scaling |Q| to the node, every index must lie within the **hkl
      tolerance** (0.15);
    - |Q| may differ by the **|Q| tolerance** (3 %);
    - 0 gives Mantid's IndexPeaks test.
  - **use λ from … to** (0.3–20 Å): peaks outside are not used. A raw TOF
    below t0 (λ < 0) is the previous pulse; **unwrap below** moves such
    times one frame on.
  - The beam runs along +z at the sample by default. **beam from the source
    position** uses source → sample instead, as Mantid does (0.24° off z on
    MAGiC). On the McStas files, +z fits better.
  - **Twins**: **Add domain** looks for a second orientation of the same
    cell among the peaks not indexed. Each peak goes to the domain that
    indexes it best (the table gets a *domain* column). The log gives the
    twin law (angle, axis [uvw]).
  - **Modulation** (incommensurate, e.g. magnetic): up to three q (rlu),
    **max order**, **cross terms**, as Mantid's IndexPeaks. **Find q** takes
    the offsets of the peaks off the lattice; the satellites have their own
    tolerance. The table gets m1…m3.
  - **Apply to these peaks / to all peaks** writes hkl (m, domain), Δhkl,
    Δangle, ΔTOF/TOF, λ and d into the table. The table also offers **Clear
    hkl**.

  UB convention: Q = kf − ki = 2π R U B (hkl + m q), B of Busing & Levy (as
  Mantid's UB), R = rotation ω about +y. With Mantid's default
  `Q.convention = Inelastic` the same hkl go with −UB.
  Checked on the simulated files:
  - Fe4O5 (12 segments): GetUB without a cell on one segment → C-centred
    orthorhombic 2.89 × 9.80 × 12.59 Å in 0.7 s. With that UB, 833 of the
    853 peaks with λ in range index over all segments (rms 0.14°, ΔTOF/TOF
    0.4 %).
  - NaCl: F-centred cubic. There every reflection is split by the choppers
    into sub-peaks up to ±5 % apart in λ; with a |Q| tolerance of 6 % all
    are indexed.

  **Integration** (Dec 2026). Right click on the table:
  - **Integrate selected peaks…** integrates the selected rows;
  - **Predict and integrate all reflections…** needs an Apply in the Index
    window. It first adds every reflection the UB puts on the banks (rows
    marked *predicted*), then integrates them together with the indexed
    found peaks.
  - **Export hkl (SHELX HKLF 2)…** writes the normalised intensities
    (batch = segment + 1, with λ) and the same in free columns (`.int`).

  The window is `integrate_dialog.py`. The work is done in
  `nexus_integration.py` (events and files, h5py) and `peak_integration.py`
  (the arithmetic, numpy and scipy, next to the reduction). No Mantid.
  - **Region of a peak.** In (angle from the centre, ln TOF): an ellipsoid
    n_a σ_a × n_t σ_t.
  - **Background**, three choices:
    - *collar* (default): in angle, in the same time window. This is the
      detector-space twin of the workflow's collar across Q; a harmonic sits
      at t/2, far away.
    - *sidebands*: the same voxels, before and after in time.
    - *both*.

    Background cells above 3σ (neighbouring reflections of a dense lattice)
    are clipped. Voxels that never count are left out of every volume.
  - **Shape.** Measured on the 150 strongest found peaks (second moments):
    σ_a in angle and σ_t(λ) = c0 λ^p in time. dt/t is not constant: the
    choppers let through about the same time at every λ (Fe4O5 PSC 154 Hz:
    0.3 % at 1.6 Å, 0.8 % at 0.8 Å). n_a and n_t are the smallest sizes at
    which the strong peaks keep 99 % of their plateau (the workflow's
    saturation). All of it can be typed in instead.
  - **Vanadium.** Per voxel it gives the spectrum × the efficiency × the
    solid angle. The bank turns about the sample, so these belong to the
    voxel, not to 2θ, and the vanadium holds at every bank angle. The
    segment with the same A is used when there is one. A vanadium voxel
    holds only a few events, so the vanadium is factorised into
    T_v (counts of the voxel) × s_layer(λ) (the spectrum of its depth layer,
    quantiles of L2). A peak is divided by the vanadium counts per Å that
    its own voxels would have at its λ, then by the Lorentz factor
    λ⁴/sin²θ.
  - **Vanadium inelastic factor** (30 Dec 2026). The counts of a voxel fall
    with 2θ: 0.979 at a bank angle of 60° and 0.956 at 110°, relative to
    10°, in the Union simulations. McStas truth: the elastic counts with the
    Debye–Waller factor undone are the same at every angle. All counts
    divided by those give 1 − A sin²θ, with A = 0.06 at every λ. This is the
    vanadium's inelastic (Placzek) scattering. TOF cannot separate it: with
    L1 ≫ L2 an inelastic neutron arrives at almost its incident λ. The
    vanadium is therefore divided by that factor, voxel by voxel, at its own
    bank angle. The field **vanadium 1 − A sin²θ, A** = auto fits A so that
    every voxel counts the same at every bank angle of the vanadium. On the
    Union vanadium the fit gives 0.066, and the ratios become 1.001. With a
    single bank angle A = 0.06 is used.
  - **Empty container.** Subtracted per monitor from the peaks (same
    regions, same ω and A) and from the vanadium. If the "empty" holds more
    than 70 % of the vanadium's counts, it is not an empty container and is
    subtracted from nothing (a warning).
  - **Scale of a segment.** The monitor counts in it, or the number of
    pulses.
  - **Table columns:** I, σ(I), I/σ, I norm and σ(I norm) (one common
    scale), coverage of the bank (below 0.6: left out of the export), and
    overlap (another ellipsoid meets this one).

  Checked on the simulated Fe4O5 merged file (12 segments, vanadium,
  PSC 154 Hz), all in about 35 s: 2141 reflections were predicted besides
  the found ones, and 2973 integrated.

  | against NCrystal \|F\|² (with Debye–Waller) | R(F²) | corr |
  |---|---|---|
  | 500 strongest, vanadium + Lorentz | 0.14 | 0.98 |
  | 500 strongest, Lorentz only | 0.27 | 0.92 |
  | all 2507 with I/σ > 3 | 0.31 | 0.97 |

  R_int over mmm equivalents (500 strongest) is 0.10. The workflow on the
  same file gives 0.25 / 0.96 on its 57 reflections with I/σ > 3.
  Compared with the cif2hkl file (no Debye–Waller), the agreement drops to
  R 0.49 with a trend in d: that file is not what the simulation used.

  Known problems of these simulated files:
  - `merged_empty_PSC154.nxs` is a vanadium (the older McStas model put
    vanadium in place of the empty container), so the window refuses it.
  - The converter draws the monitor events from a fixed number
    (`--events-monitor`), not in proportion to the McStas weight. The cave
    monitor therefore has the right shape but not the right total; it reads
    1.44·10⁹ in every segment of every file. Here it is the same as the
    number of pulses.
  - Each McStas ray is copied about 15 times, so the errors are
    underestimated by about √15.

  Simulated files: when the converter drew more events than McStas had
  rays (`--events-per-weight` too high; it warns "more than 3 draws per
  McStas event"), each ray is copied many times. A few rays then look like a
  peak and z is far too high. Raise **min net**, or convert with fewer events
  per weight.
- **Powder…** (Detectors tab, Dec 2026): powder reduction of the selected
  banks and segments (none selected = all). The window is `powder_dialog.py`;
  the work is done in `nexus_powder.py`.
  - Every event goes to d = λ/(2 sin θ), using the 2θ and L2 of its voxel in
    its own segment. Events are binned by group of 2θ (default width 10°)
    in logarithmic d bins (default Δd/d 0.001).
  - Each bin is divided by the vanadium of the same voxels at the same d.
    The vanadium uses all its bank angles, each per its own monitor, with
    its 1 − A sin²θ factor as above. An empty container, if given, is
    subtracted from both. Bins with less than 2 % of the group's median
    vanadium are left out.
  - The result is one pattern per group against the focused TOF
    t = dtt1·d, with dtt1 = 2 × 252.78 µs/(Å·m) × L × sin θ (L = L1 + L2,
    both vanadium-weighted means over the group).
  - **Export for cryspy…** writes one TOF data block per group to a `.rcif`
    file (`_tof_parameters_zero` 0, `_dtt1`, `_2theta_bank`, and the points
    `_tof_meas_time` / `_intensity` / `_intensity_sigma`), plus the same as
    CSV. Before fitting, add the phase, `_tof_profile` and `_tof_background`.
  - cryspy applies the TOF Lorentz factor d⁴ sin θ itself and needs no
    incident spectrum, because the vanadium has divided it out. In a
    white-beam powder a detector element records
    Φ(λ) ε ΔΩ m|F|² d⁴ sin θ, and the vanadium per d bin is
    Φ ε ΔΩ 2 sin θ Δd. The area of a peak in d is therefore proportional to
    m|F|² d⁴; in t it is proportional to m|F|² d⁴ sin θ, the same up to L,
    so one scale fits every group.
  - Checked on the Union simulation of Fe4O5 powder (2 K, three bank
    angles). Peak areas against m|F|² d⁴ from the NCrystal structure factors
    agree to R 0.057 for d > 0.8 Å, with the same scale in every group from
    2θ 20° to 170°. At smaller d the reflections overlap, so the check
    windows include the smooth inelastic background.
- **3D** (tab next to Values/Plot/Attributes, opened when NXinstrument is
  selected): the components from their NXtransformations chains (origin =
  sample, z along the beam), the beam line through them, and the banks at the
  angles of the chosen segment (a bank rotation without transformation_type is
  a rotation about +y, as in `magic_workflow.py`). `view3d.py` draws with
  OpenGL through pyqtgraph + PyOpenGL when they are installed, otherwise with
  matplotlib 3D (at most 40 000 points). Geometry, segments, event counts and
  monitors are read by `nexus_geometry.py` (h5py only).
- **The viewer** of the selected file: the HDF5 tree (groups with their
  NX_class, datasets with dtype and shape, filled as they are opened),
  **Find** opens the tree down to every item whose name contains the text,
  and the item selected is shown in three tabs: **Values** (contents, or for a
  group the list of its members with small values), **Plot** (a 1D dataset, an
  NXlog as value against time, a 2D dataset as image, an NXevent_data as TOF
  and event_id histograms), **Attributes**.
- The reduction window gets the list when it is first opened, and again with
  **Windows → Send the files to the reduction window**: the file tagged
  vanadium is ticked V; files tagged background, calibration or bad are left out.
- The viewer only reads (h5py, read-only); it imports neither Mantid nor
  `magic_workflow.py`. The old version is in `archive/magic_gui_before_nexus_viewer_2026-11-26/`.

## Where the NeXus files come from

The McStas → NeXus converter is no longer part of this GUI (1 Dec 2026):
preparing the files belongs to the simulation. It is in the McStas
repository `magic`: `extra/mcstas_to_nexus/batch_convert.py`, in its Qt GUI
the tab **Export to NeXus**. For this reduction tick **Adapt for Mantid**
(`--mantid`), which embeds the instrument definition Mantid needs; without
it the file is a plain CODA file for scipp.

## Use

1. **Add…** the NeXus files. Tick **V** on the vanadium: that one file becomes `--norm`, and all the others are sample runs. A file whose name contains "vanad" is ticked automatically.
2. Set the options. Input NeXus files can stay in their raw-data directory;
   they are read in place and are not moved. Select **File → Set Working
   Directory…** for reduction results (the choice is remembered between
   sessions). Workflow CSV, INT and log files are written there; **Export
   hkl…** opens there by default. The other options are the workflow's
   command-line options:
   - cell, centring, t0, λ band, 2θ min, unwrap, norm model, IDF and output stem;
     cell, t0, λ band and 2θ min start empty, so the workflow decides
     (1 Dec 2026): t0(λ) from the pulse-shaping choppers of each file
     (`--t0 chopper`), λ band and 2θ cut proposed by step 2 from the data
     (the proposed values then show greyed in the empty fields), cell searched
     for. Type a value only to override it;
   - **peak search** (`--peak-space`): *Q space* (FindPeaksMD, the default) or
     *detector (γ, ν, TOF)*, where the found peaks are also drawn on the
     Detector tab;
   - **keep MD**;
   - **extra** for any other option, e.g. `--ub-per-run`, `--peak-sigmas 3,4` or `--gamma 60`.

   **Apply options** loads a fresh copy of the workflow with exactly that command line, which is printed in the log. It also deletes the `wf_*` workspaces of the previous set-up.
3. Press the steps in order, or **▶ Run all steps**. A step pressed alone runs any missing earlier step first; that is the workflow's own `need`. The log shows the workflow's text, and ✓ marks the finished steps.
4. Choose the run to look at with the **run** box.

| Tab | Filled by | Shows |
|---|---|---|
| Detector events (TOF) | 1 Load | The Laue pattern of bank A or B in detector angles: γ = atan2(x, z), the horizontal angle from the beam (the same angle as the bank angle), and ν = atan2(y, √(x²+z²)), the elevation. The depth is lost in (γ, ν), so it has its own slider. On bank A it steps through the 32 depth levels of the voxel numbering; on bank B through 32 shells in distance from the vertical axis. "all depths" sums them. The TOF slider moves a window of the chosen width from TOF min to TOF max. There are also a log-scale switch and a pixel size, and the TOF spectrum with the window is shown below. **found peaks** (after 4 Find peaks with peak search = detector): white + on the peaks whose TOF is in the window. |
| Q space | 4 Find peaks, 6 Index, 7 Cell | A 2D slice of Q_sample perpendicular to a normal. The normal can be Qx, Qy or Qz, a reciprocal-lattice direction [h k l] of the run's UB (e.g. [0 0 1] for the plane perpendicular to c*), or any vector in Q_sample. The slider moves the slice along the normal from −box to +box, with a chosen thickness. **Display found peaks** draws the FindPeaksMD/CentroidPeaksMD peaks as circles (red = indexed, orange = not). **Display predicted peaks** draws the nodes of the UB (centring applied, only where the detector reaches) as dashed magenta circles, optionally with hkl labels. A circle is the cut of a sphere of radius r around the peak by the slab. It is largest when the slice goes through the peak's centre. While the slider moves, the picture is a coarse 3D binning; when it is released, that slab alone is binned finely (BinMD with one bin along the normal). Events need keep MD. |
| Normalisation | 8 Normalisation | The vanadium depth model: Φ(λ), the transmission in front of a voxel against depth, and the voxel efficiency. |
| Intensities | 9 Integrate | Any column against any other (d, λ, 2θ, coverage, I, σ, I/σ), coloured by run, with σ error bars on I and on I/(kF²). |
| Cells & completeness | 6 Index, 10 Write | The workflow's own two tables (23 Nov 2026, after NeuXtalViz). **Possible cells**: every conventional cell Mantid's ShowPossibleCells reads the lattice of the best-indexed run as, scalar error ≤ `--cell-error` (0.2), most symmetric first; a `--cell` given by hand should be among them, marked. **Use this cell** (or a double click) puts that cell and its centring into the options; then Apply options and run again. **Completeness**: unique reflections, completeness and redundancy of the kept reflections of all runs, in 5 shells of equal width in 1/d², for the Laue class of the cell (or `--point-group`). |

**Detector view, after NeuXtalViz (23 Nov 2026):**
- The line under the picture follows the cursor: γ, ν, the λ of the TOF window's centre at that point (with the run's t0 and L1, and the mean L2 of the voxels in that pixel), and, once the run has a UB (step 6), hkl and d there.
- A click (with no zoom or pan tool active) sums the voxels within **± ROI** of that point, depth selection included, into I(λ): the raw events of those voxels, t0 subtracted, converted to λ by Mantid as step 3 does. It is drawn bottom right, with the λ band shaded and the predicted reflections inside the box as red lines.
- **predicted hkl** draws the reflections of the run's UB whose TOF falls in the window as red circles, labelled when there are 40 or fewer. Their TOF uses the mean L2 of the pixel they land on, so with all depths shown it is the average over the depth.

**Load reference hkl…** compares the intensities with a reference:
- It reads cif2hkl output (|F|² in column 6) or a SHELX file.
- The lookup is (h,k,l), and (|h|,|k|,|l|) as in `check_intensities.py`.
- One k per run, as in `check_intensities.py`'s R_med: the median I/F² of the stronger half of the I/σ>3 reflections.
- You get I/k against F² and I/(kF²) against any column, with R(F²) and the correlation per run.

**Export hkl…** writes the integrated reflections. Both formats can keep only the reflections with coverage at or above the workflow's minimum, or with a minimum I/σ.
- **SHELX HKLF 2**: `3I4,2F8.2,I4,F8.4` = h k l F² σ batch λ, ended by a 0 0 0 line. Batch is the run number, and the log lists which run each batch is. If the intensities would overflow F8.2, they are multiplied by one common factor, and the log reports it.
- **columns**: h k l F² σ λ run, at full precision.

The workflow's own files (`<stem>_<run>.csv`, `.int`, `_all.csv`) are written by step 10 as usual, into the chosen folder.

## Files

- `nexus_window.py`: the main window: NeXus file list with tags and metadata, HDF5 viewer.
- `nexus_tabs.py`: the 3D instrument view, the Detectors and Monitors tabs.
- `nexus_geometry.py`: transformation chains, segments, events per voxel, monitors (h5py).
- `view3d.py`: the 3D scene (pyqtgraph OpenGL, or matplotlib).
- `mantid_gui.py`: the reduction window: file list, options, step buttons, tabs, log, export.
- `engine.py`: imports the workflow and runs its steps, then reads what they left for the views.
- `views.py`: the tabs (matplotlib inside Qt).
- `hkl_export.py`: writes HKLF 2 and columns, reads the reference, computes R/corr.
- `fake_engine.py`: invented data for `--demo`.
- `qt_compat.py`: PyQt5 directly, or through qtpy.

## Limits

- A step cannot be stopped halfway; Mantid algorithms have no cancel from here.
- Mantid's own C++ log goes to the terminal, not to the window.
- The detector view rebins the raw workspace into 120 TOF bins once per run, in blocks of 65536 spectra. That is about 0.3 GB (float32) for a full MAGiC run, both banks. It is cached until Load is run again.
- With keep MD, every run's MD workspace stays in memory.
- The I(λ) profile reads the raw events again (ExtractSpectra of the ROI's voxels); a large ROI on a full run takes a few seconds.
