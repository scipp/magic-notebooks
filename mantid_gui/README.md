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
below opens from **Windows → Data reduction…** (Ctrl+R), the converter from
**Windows → McStas → NeXus converter…** (Ctrl+M). Both behave as before.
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

## McStas → NeXus window (stage 1)

**McStas → NeXus converter…** (top of the left panel) opens a separate window for
`mantid_workflow/mcstas_to_nexus/batch_convert.py`. It can also be started on
its own, without Mantid:

```bash
python3 mantid_gui/convert_window.py
```

It is independent of the reduction. `convert_window.py` imports neither the
converter nor `magic_workflow.py`; it builds the converter's command line and
runs it as a separate process. The only link to the reduction is the NeXus
files it writes. The reduction window and the converter window can run at the
same time.

- **McStas files**: **Add files…** or **Add folder…** (all `*.h5` in it). All
  of them are one batch: one instrument definition, run numbers in the order
  of the sorted names. Convert each McStas detector model into its own output
  folder, and do not mix a run of one model with the vanadium of the other.
- **Options** are the converter's own: CODA template (the newest
  `raw_data/coda/*.hdf` by default), output folder (`processed/nexus`), TOF
  window (`22,92`), events per weight (`0.4`), detector model
  (`auto|abslogger|analytical`), L1 (empty = the converter's default), first
  run number, seed, skip files already converted, and **extra** for any other
  option (`--poisson`, `--sample-name …`, `--omega …`).
- **Python (scipp)**: the converter needs scipp, h5py and scipy, not Mantid. The
  window can run in the Mantid environment and start the converter with the
  scipp environment. **Find** tries this Python, then the conda/mamba
  environments next to it (names with "scipp" first), and takes the first one
  that imports all three. **…** picks one by hand.
- **merge all files into one NeXus** (23 Nov 2026) adds `--merge NAME`: all
  the McStas files of the list go into ONE file in the output folder, one
  after the other on one pulse timeline; sample rotation, bank angles and spin
  flipper go into their NXlogs with the time of each change. The runs must
  have the same sample, choppers and instrument, else the converter refuses
  and prints what differs. **merge: also allow** = `--merge-allow`. Preview
  then shows the check and the timeline. See
  `mantid_workflow/mcstas_to_nexus/README.md`.
- **Preview (dry run)** runs `--dry-run`: the table of files, their detector
  model and sample rotation. Nothing is written.
- **▶ Convert** runs the conversion. The log streams the converter's output,
  and the bar counts the files. **Stop** kills the process; the file being
  written then is incomplete, and the log names it.
- **Copy command line** puts the exact command on the clipboard, to run it in
  a terminal instead.
- The table at the bottom lists the `*.nxs` in the output folder.

The fields are remembered between sessions (QSettings "MAGiC/convert_window").

## Use

1. **Add…** the NeXus files. Tick **V** on the vanadium: that one file becomes `--norm`, and all the others are sample runs. A file whose name contains "vanad" is ticked automatically.
2. Set the options. Input NeXus files can stay in their raw-data directory;
   they are read in place and are not moved. Select **File → Set Working
   Directory…** for reduction results (the choice is remembered between
   sessions). Workflow CSV, INT and log files are written there; **Export
   hkl…** opens there by default. The other options are the workflow's
   command-line options:
   - cell, centring, t0, λ band, 2θ min, unwrap, norm model, IDF and output stem;
   - **keep MD**;
   - **extra** for any other option, e.g. `--ub-per-run`, `--peak-sigmas 3,4` or `--gamma 60`.

   **Apply options** loads a fresh copy of the workflow with exactly that command line, which is printed in the log. It also deletes the `wf_*` workspaces of the previous set-up.
3. Press the steps in order, or **▶ Run all steps**. A step pressed alone runs any missing earlier step first; that is the workflow's own `need`. The log shows the workflow's text, and ✓ marks the finished steps.
4. Choose the run to look at with the **run** box.

| Tab | Filled by | Shows |
|---|---|---|
| Detector events (TOF) | 1 Load | The Laue pattern of bank A or B in detector angles: γ = atan2(x, z), the horizontal angle from the beam (the same angle as the bank angle), and ν = atan2(y, √(x²+z²)), the elevation. The depth is lost in (γ, ν), so it has its own slider. On bank A it steps through the 32 depth levels of the voxel numbering; on bank B through 32 shells in distance from the vertical axis. "all depths" sums them. The TOF slider moves a window of the chosen width from TOF min to TOF max. There are also a log-scale switch and a pixel size, and the TOF spectrum with the window is shown below. |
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
- `convert_window.py`: the McStas → NeXus window; runs `batch_convert.py` as a process.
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
