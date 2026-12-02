# MAGiC single-crystal data reduction (Mantid)

Takes ESS NeXus event files of MAGiC - converted from McStas with
`magic/extra/mcstas_to_nexus/batch_convert.py --mantid` or, later,
from the instrument - and gives integrated intensities (h k l, I, sigma). It
imports nothing from the conversion block; it needs only the NeXus files (the
instrument definition is embedded in them) and a vanadium run.

```
magic_workflow.py           NeXus -> *.csv, *.int (run with Mantid's Python)
tools/check_intensities.py  optional: compare with the F^2 of a reflection file
```

## 1. Software

Mantid 6.16 (tested with 6.16.1), run with Mantid's own Python (the Mantid
conda environment, `mantidpython`, or the Workbench script editor); numpy,
scipy and h5py come with it.

**Do not put a `MAGiC_Parameters.xml` into Mantid's instrument directory**
(`~/.mantid/instrument`). An old version carries t0 = 3000 µs and makes Mantid
shift the time of flight of every file after the first one. t0 comes from the
choppers in each file (default, `--t0 chopper`) or from the command line
(`--t0 X --t0-slope C`).

Next to `magic_workflow.py` are modules that need only numpy, scipy and
h5py. The NeXus window of the GUI uses them too:
- `detector_peaks.py`: the peak search in (γ, ν, TOF);
- `chopper_t0.py`: t0(λ) from the pulse-shaping choppers;
- `laue_index.py`: GetUB (FFT or a given cell), possible cells, and RefUB
  in detector space with twins and modulation vectors. See
  `mantid_gui/README.md`, Indexing. The workflow does not call it yet;
- `peak_integration.py`: integration in (γ, ν, TOF) event by event, with
  the shape measured and sized by saturation, a clipped background,
  vanadium normalisation per voxel × depth-layer spectrum, and the Lorentz
  factor. See `mantid_gui/README.md`, Integration.

Tests without Mantid: `python -m pytest tests`.

## 2. Usage

```bash
python3 magic_workflow.py mysample_1.nxs mysample_2.nxs mysample_3.nxs \
    --cell A,B,C[,ALPHA,BETA,GAMMA] --centring LETTER \
    --unwrap auto --lambda 0.65,2.25 --two-theta-min 20 \
    --norm vanadium.nxs --out mysample 2>&1 | tee mysample.log
```

t0 is taken per run from the pulse-shaping choppers in each NeXus file
(default since 13 Nov 2026); add `--t0 2095.8 --t0-slope -260.9` to use the
diamond calibration instead.

| Option | Meaning |
|---|---|
| `--cell A,B,C[,AL,BE,GA]` | the cell given to McStas (Å, degrees). Three numbers: angles 90°; one number: cubic. Only each run's orientation is then searched and the cell refined; its equalities (a = b, 90°, 120°) are kept. Without `--cell` a free lattice search is tried, which is not reliable on these data. |
| `--centring P/A/B/C/I/F/Robv/Rrev` or `--space-group NAME` | which reflections can exist (of a space group only the centring letter is used) |
| `--t0 chopper` (default) | **since 13 Nov 2026.** For every run (and the vanadium) separately, `entry/instrument/pulse_shape_chopper_1/2` are read from the NeXus file (`rotation_speed`, `delay` ns, `slit_edges` deg, `transformations/distance` m; convention in `mcstas_to_nexus/README.md`). On a λ grid 0.3–3 Å, emission times s uniform over the 2857 µs pulse (+ moderator lag) are let through if, at both disks, s + lag + L_i·λ·252.778 µs falls in a slit window (centre `delay + c_j/(360|nu|)`, half-width `w_j/(2·360|nu|)`, periodic in 1/|nu|). t0(λ) = mean emission time of what gets through; a line a + b·λ is fitted over the band (weighted by the transmitted fraction) and used exactly like `--t0 a --t0-slope b`. Without `--lambda` the load fit uses every λ that gets through and the propose step fits again over the band it chooses (`... refit` lines). Printed: the chopper values, `t0 from chopper: t0 = a + b us/A x lambda (fit over ..., max residual ...; transmission > 0 for ...)`. No chopper groups, no common opening, or a disk parked (speed < 0.5 Hz): falls back to 2095.8 − 260.9·λ with a message. HighResolution (PSC 154 Hz): 3645.3 − 1576.5·λ; 14 Hz: 2095.5 − 261.0·λ (with the default lag) |
| `--moderator-lag A,B` | chopper mode: moderator lag A + B·λ (µs) added to the emission time. **Default 667,−261**: the 14 Hz diamond calibration (2095.8 − 260.9·λ) minus the pulse centre (1428.5 µs). It is a property of the moderator, not of the chopper setting, and was taken from the simulation: **re-measure it on real data**. With it the chopper mode gives 2095.5 − 261.0·λ at 14 Hz (= the diamond calibration); at 154 Hz the narrow PSC window fixes the time and the lag drops out (3645.3 − 1576.5·λ with the lag, 3645.3 − 1576.6·λ without). `0,0` = the bare pulse |
| `--t0 2095.8` | a number = emission-time offset in µs, the override (diamond calibration of the analytical model, L1 = 159.397 m: `--t0 2095.8 --t0-slope -260.9`). The old constant value was 1715 (Ge and diamond, Sep 2026); the best constant for the Nov 2026 model is 1724.3 |
| `--t0-slope C` | with a numeric `--t0`: emission time t0 + C·λ (µs/Å, default 0; ignored in chopper mode). Diamond calibration of the Nov 2026 model at L1 = 159.397 m: `--t0 2095.8 --t0-slope -260.9`; a constant t0 (1724.3 µs) leaves −0.2…+0.8 % in d, going with λ (`processed/diagnostics/diamond_t0_L1.md`). Applied as an effective L1 + C·h/m (exactly the same conversion), so every step sees it |
| `--unwrap auto` | moves the previous pulse's neutrons back to t + 71.43 ms |
| `--lambda 0.65,2.25` | wavelength band; below 0.65 Å the thermal spectrum is a thin tail |
| `--two-theta-min 20` | masks the direct-beam edge of the bank for the peak search |
| `--peak-space detector` | step 4 finds the peaks in (γ, ν, TOF) of each run instead of FindPeaksMD in Q (`q`, the default); `detector_peaks.py`, numpy and scipy, the same search as the Detectors tab of the NeXus window. The events are histogrammed in γ and ν (`--det-pixel`, 0.5°, depth summed) and in log *raw* TOF (`--det-tof-step`, dt/t = 0.004, from 1 ms; t0 is put back on for the binning, so the search does not depend on t0, and it is used only to convert to Q). A local background per TOF slice is taken over the covered pixels only. The local maxima of (sum − background)/√background are found over a ladder of thresholds (z 5…50, the loosest with 150–800 peaks); `--det-min-net N` also asks N counts above the background. They are centroided and converted to Q_sample with the run's L1, the mean L2 of the pixel and the goniometer. The peak table is the same LeanElasticPeak table, so steps 5–10 are unchanged; the MD is still built for the peak shapes of step 5. Why: in Q a reflection is a streak along Q (the λ uncertainty); in (γ, ν, TOF) the λ uncertainty stays on the TOF axis and the angles do not depend on t0 or L1. Simulated NaCl, one run, given cell: 78 of 97 peaks indexed (54 × chance) against 71 of 416 (4 ×) in Q; about 8 s for the histogram. Tests: `python -m pytest tests` (synthetic, no Mantid); `MAGIC_TEST_NXS=run.nxs` adds the comparison with the NeXus window (needs Mantid) |
| `--norm vanadium.nxs` | normalisation from the vanadium: spectrum × transmission of the detector depth × voxel efficiency |
| `--out STEM` | stem of the output files |

`--steps load,propose` stops after loading and prints what the data show
(band, angular range, peaks) – a cheap first look. `--help` lists every
option; the most useful others are `--d-range LO,HI` (limit the predicted
reflections) and `--peak-sigmas R,T` (fix the integration ellipsoid by hand).

The log explains each step as it runs: load and unfold the events → peak
search in Q → resolution function from the strongest peaks → indexing with the
given cell, one orientation per run → UB refinement per run → normalisation →
every reflection the lattice predicts in the band and on the bank is
integrated in its own ellipsoid, whose size along and across Q is measured
(the smallest size holding ≥ 99 % of the strong peaks' intensity in every |Q|
band) → output. Three runs take about 3 minutes and 3–4 GB of memory; Mantid
warnings beyond the first 20 go to `STEM_messages.log`.

### Output

| File | Content |
|---|---|
| `STEM_<run>.csv` | h, k, l, intensity, sigma, d, λ, 2θ, coverage, kept, detector id, raw counts, normalisation factors |
| `STEM_all.csv` | all runs in one table, with a run column |
| `STEM_<run>.int` | Fullprof format, for refinement programs |
| `STEM_segments.csv` | only for merged files: the segments (runs) with their omega, bank angles and spin flipper state |
| `STEM_<run>_shape.npz` | net intensity for every ellipsoid size (diagnostics) |
| `STEM.log`, `STEM_messages.log` | the log and the suppressed Mantid messages |

Intensities are corrected for the Lorentz factor (sin²θ/λ⁴) and normalised by
the vanadium; the absolute scale is arbitrary. `kept = 0` marks reflections cut
by the bank edge or the band (coverage < 0.6); leave them out.

From the project folder `AI`:

```bash
mkdir -p processed/reduction/fe4o5 && cd processed/reduction/fe4o5
python3 ../../../mantid_workflow/data_reduction/magic_workflow.py \
    ../../nexus/fe4o5_1.nxs ../../nexus/fe4o5_2.nxs ../../nexus/fe4o5_3.nxs \
    --cell 2.89060,9.80240,12.58040 --centring C --unwrap auto \
    --lambda 0.65,2.25 --two-theta-min 20 --norm ../../nexus/vanadium.nxs --out fe4o5 2>&1 | tee fe4o5.log
python3 ../../../mantid_workflow/data_reduction/tools/check_intensities.py fe4o5_all.csv ../../../raw_data/reference/fe4o5.hkl
```

### Merged files (23 Nov 2026)

A file written by `batch_convert.py --merge` holds several McStas runs one
after the other; the NXlogs `sample_stick_rotation`, `detector_a/b_rotation`
and `spin_flipper/rf_power` say, as a table (time, value), when each setting
changed. Give it like any other file:

```bash
python3 ../../../mantid_workflow/data_reduction/magic_workflow.py ../../nexus/merged/fe4o5_omega_scan.nxs \
    --cell 2.89060,9.80240,12.58040 --centring C --unwrap auto --lambda 0.65,2.25 \
    --two-theta-min 20 --norm ../../nexus/vanadium.nxs --out fe4o5_scan
```

* At the start the file is cut into **segments** of constant settings: every
  event has the time of its pulse, and the log value valid at that time is
  the setting it was measured with. Each segment becomes a run of its own,
  named `<stem>_sNN` (`STEM_<stem>_sNN.csv`, a `run` value in `STEM_all.csv`),
  with its omega and bank angles taken from the logs. The rest of the chain
  is unchanged; several merged and ordinary files can be mixed.
* The first pulse after each change is left out: its slow neutrons left the
  moderator before the change (≈ 0.1 % of a 1000-pulse run).
* The spin flipper changes no geometry, so it is not used by the reduction;
  `STEM_segments.csv` (run, file, segment, start/stop time, omega, bank A,
  bank B, flip) tells which run had which flipper state, to compare I(flip 0)
  and I(flip 1) reflection by reflection.
* A file whose logs never change is reduced as before.

## 3. Troubleshooting

* **Few or no peaks indexed:** check the cell and the centring, run
  `--steps load,propose`, and check the angle table of the converter.
* **Time of flight shifted by 3 ms between files:** a `MAGiC_Parameters.xml`
  in Mantid's instrument directory (section 1).

## 4. Validation: simulated Fe4O5

Cmcm, a = 2.8906, b = 9.8024, c = 12.5804 Å, three crystal orientations,
McStas 3.7.14 (older simulations, compared as (k,h,l) because of the since
fixed McStas a/b swap),
reduced with `--cell 2.89060,9.80240,12.58040 --centring C` and the options of
section 2 (Mantid 6.16.1, 29 Sep 2026):

* indexed peaks 86 / 75 / 39; ellipsoid 3.5 σ along Q × 5.5 σ across;
* against the |F|² of the reflection file, reflections with I/σ > 3, one scale
  per run: correlation 0.96, R(F²) 0.19; symmetry-equivalent reflections agree
  to R_int 0.016;
* merged to unique reflections: R(F²) 0.14 (all d), 0.12 (d ≥ 0.7 Å),
  correlation of the logarithms 0.99.

## 5. Known limitations

* Reflections with d < 0.7 Å (|Q| 9–11 Å⁻¹, λ 0.66–0.75 Å) come out 20–40 %
  too strong; not understood yet. `--d-range 0.7,20` leaves them out.
* Runs keep a common scale only if they were converted with the same
  `--events-per-weight` (magic/extra/mcstas_to_nexus/README.md); files converted
  before 9 Nov 2026 used a fixed event count and need one robust scale.
* The refined cell is ~0.8 % too large (weak high-|Q| peaks pull it); the
  given cell is the better value.
* The normalisation uses the efficiency of the voxel a peak is assigned to (the
  front level), while its counts come from all 3 depth levels of the jalousie
  detector.
* Calibrated for the thermal spectrum only. t0 and the flight path cannot be
  separated with any powder in this band; the flight path is taken from the
  McStas geometry.
* Only bank A is reduced (bank B is masked).
