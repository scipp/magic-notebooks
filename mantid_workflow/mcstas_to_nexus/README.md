# MAGiC: McStas simulation -> ESS NeXus event file

Self-contained block: turns McStas output of MAGiC (`*.h5`) into NeXus event
files laid out like the files the instrument writes (layout copied from a CODA
file). It does not need Mantid and does not depend on `../data_reduction/`;
it can be moved to its own repository as it is.

```
batch_convert.py            McStas *.h5 + CODA template -> *.nxs
dependencies/               modules used by batch_convert.py, not run directly
    read_h5.py                     reads the McStas detector events
    voxelization.py                the detector voxel model: assigns the detector IDs
    make_idf_voxelization.py       builds the Mantid instrument definition from voxelization.py
    MAGIC.py, make_mantid_file.py  write the instrument definition, make the file loadable by Mantid
```

Keep `dependencies/` next to `batch_convert.py`.

## 1. Software

Python 3 with `scipp`, `h5py`, `numpy`, `scipy` (no Mantid), e.g.
`conda create -n scipp -c conda-forge scipp h5py scipy`.

The CODA file is an input, not part of this block (`--template`).

**Since 12 Nov 2026 the reference is `coda_magic_999999_00029329.hdf`; the
simulation follows the CODA file, not the other way round, and older templates
need not be supported.** What changed for it:

* events of a bank are found by class (the NXevent_data child of
  `magic_detector_X`: `data` in 00029329, `magic_detector_X_event_data` before);
* there is no `beam_monitor_1`: the McStas monitor goes into the cave monitor
  (da00, 157.9 m), which the file writer names `MISSING_ESSCONFIG_cave_beam_monitor`
  and whose `depends_on` points to the non-existing `cave_beam_monitor`; the
  converter repoints it to the group that exists (the IDF builder does the same),
  `bunker_beam_monitor` (6.8 m) stays empty, and the measured copy under
  `entry/.ESS_monitor` is emptied;
* Mantid: `make_mantid_file.sanitize` hard-links each bank's `data` group at the
  top level of the entry as `magic_detector_X_event_data` (two groups called
  `data` would otherwise collide and bank B would not load);
* **bank A voxel map = the CODA one** (`voxelization.py`, `coda_layout=True`,
  `voxelization.bank_a`): the ID's segment index runs the other way
  (n_vs(ID) = 119 - n_vs), the voxel position is the CODA voxel centre (box
  between the blade and a face w(s) = 8.4501 mm + s sin(0.525 deg) away; the
  old model put both voxels of a pair on the blade), and the anode rows are at
  equal angle (rule in the docstring) instead of equal y. Agreement with the
  CODA pixel positions: median 0.015 mm, max 0.042 mm; the CODA position -> id
  round trip gives the CODA id for 100 % of the voxels
  (`tools/check_voxel_map.py`). Which McStas events are inside the segments is
  unchanged (the rows still span a_t..a_b of MAGiC_instr.instr).
  `tools/check_peak_positions.py --placement plane` gives the old blade-plane
  position for comparison.
* **Open: bank B** is still the old model (r_d 1.000 m, r_vs 0.530 m). The CODA
  file has r_d = 1.015 m, r_vs = 0.525 m (9..16 mm further out), same ID
  numbering, rows exact. Left as it is until the McStas bank B model is updated;
  bank B is not reduced now. The chain
was validated with `coda_magic_999999_00016485.hdf` and, since 9 Nov 2026, with
`coda_magic_999999_00028891.hdf`. Giving a newer CODA file is how the converter
is tested against new versions of the instrument's file layout. Differences
handled so far: the newer file writes the beam monitor as a da00 histogram
(`beam_monitor_1/data`, signal[time, frame_time]) with no event group, so the
simulated monitor is written into that histogram, as the real instrument
writes it; it has no
`source/transformations`, so the source distance comes only from the embedded
IDF: L1 = 159.397 m by default (the Nov 2026 McStas model; the old model had
154.4988 m). `--l1 M` sets another value, `--l1 mcstas` reads arm_origin ->
sample from the McStas file (159.3987 m for the Nov 2026 runs). The output is compacted at the end (the template's
replaced events would otherwise stay as dead space: 823 -> 264 MB).

## 2. What the simulation has to provide

* **Instrument:** `MAGiC_instr.instr` (McStas 3.7.x), thermal spectrum
  (`isCold=0`). The reduction calibration (t0 = 1715 µs, flight path from the
  McStas geometry, band 0.65–2.25 Å) was made for this setting.
* **One file per crystal orientation.** The sample component must be called
  `sampleMantid`, as in the instrument file: the converter reads the crystal
  rotation from its rotation matrix. Only rotations about the vertical are
  supported; a chi/phi rotation is flagged in the converter's table. The bank
  angle `da_gamma` can be anything; it is read from each file.
* **A vanadium run** with the same instrument settings, for the normalisation:
  `NCrystal_sample(cfg = "V_sg229.ncmat;temp=300", radius = 0.001*sample_radius)`
  in place of the crystal. One vanadium file serves every run made with the
  same settings.
* **Crystal lattice in `Single_crystal` given as vectors** (`ax, ay, az, bx,
  ... cz`), as in the current instrument file.

### Two McStas detector models

Since 11 Nov 2026 two variants of the instrument are simulated, and both are
kept, to check one against the other:

| model | what McStas does | banks | cave monitor | speed |
|---|---|---|---|---|
| `abslogger` | Union geometry of the blades, events written by `Union_abs_logger` | A and B | `tof_egs2_1` | slow |
| `analytical` | Arm `A_analytical` computes the absorption in the B4C layers analytically (straight rays, planar trapezoidal blades); a `Monitor_nD` (`A_abs_logger`, list mode) writes the events | A only | `monitor_at_sample` (TOF, 1 ms bins, 3 mm before the sample) | fast |

Both write the event list under the same name
(`A_abs_logger_dat_list_p_x_y_z_vx_vy_vz_t_U0`, in the frame of `arm_da`), so
the rest of the chain is the same. The converter tells the model from the
components of each file (`--detector-model auto`, the default) and prints it
in the table and in the log. `--detector-model abslogger|analytical` forces it
and refuses a file of the other model. For the analytical model:

* bank B gets no events but every pulse of the run (as a bank that counted
  nothing); it stays in the instrument definition, at the abslogger tilt
  (10 deg) when no file of the batch gives `B_casette_omega`, so files of both
  models have the same instrument;
* the beam monitor is taken from `monitor_at_sample` when there is no
  `tof_egs2_1` (its 1 ms bins are coarser than the CODA 96 us bins, so the
  shape inside one is flat);
* `n_pulses` is not a parameter of the file; the pulses are taken from the
  `U0` column (1000 pulses in the 11 Nov runs).

Convert each model into its own `--outdir` (the file names are the same) and
never mix a run of one model with the vanadium of the other.

## 3. Usage

```bash
python3 batch_convert.py --mcstas 'mysample_*.h5' --template CODA_FILE.hdf --tof-window 22,92
python3 batch_convert.py --mcstas vanadium.h5 --template CODA_FILE.hdf --tof-window 22,92
```

`--mcstas` takes one or more files or quoted globs; together they are one
batch (13 Nov 2026; before, one glob only). `mysample_1.h5` becomes
`mysample_1.nxs` (`--outdir` puts them elsewhere).

The same options are in a window: `python3 mantid_gui/convert_window.py`, or the
button **McStas → NeXus converter…** in `mantid_gui`. It only runs this script
as a separate process (see `mantid_gui/README.md`); the converter does not know
the window exists.
For every batch the converter

* takes the NeXus layout of the CODA file and fills it with the simulated
  events;
* builds the Mantid instrument definition from `voxelization.py` and the
  segment tilt of the McStas file, writes it as `MAGiC_Definition_vox.xml` and
  embeds it in every output file, so the reduction needs no separate geometry
  file;
* keeps the McStas events inside the voxel model (this assigns the detector
  IDs) and draws events from the McStas weights, their number being the
  bank's McStas weight times `--events-per-weight` (default 0.4, the same for
  every run and bank, so runs keep their relative scale); every event keeps the pulse McStas gave it (event column
  `U0`), and the run has the simulation's `n_pulses` pulses at 14 Hz. McStas
  files without `U0` are refused;
* reads the crystal rotation and the bank angles from the McStas file and
  writes them where the instrument will write them;
* folds the time of flight into the 71.43 ms frame (`--tof-window 22,92`): the
  slow neutrons of the previous pulse appear at the start of the frame, as on
  the real instrument; the reduction unfolds them (`--unwrap auto`).
* writes the chopper settings of the simulation into the CODA chopper groups
  (13 Nov 2026, see below).

### Choppers (13 Nov 2026)

The McStas `DiskChopper` components (in
`entry1/beam_part/instrument/components/NNNN_<name>/parameters/<p>.attrs['runtime_value']`:
`nu` Hz, `delay` s = the time the slit centre is on the beam, `theta_0` rad =
slit width, and `Position`) go into the CODA `NXdisk_chopper` groups:

| CODA group | McStas components | slits (template `slit_edges`, deg) |
|---|---|---|
| `pulse_shape_chopper_1` | `psc1_diskchopper_a` (narrow), `_b` (wide) — one disk, two slits | 0–105, 138.2–146.8 |
| `pulse_shape_chopper_2` | `psc2_diskchopper_a`, `_b` | 0–105, 318.2–326.8 |
| `selection_chopper` | `sc_diskchopper` | 0–20.6 |
| `bandwidth_chopper` | `bc_diskchopper` | 0–180 |

Convention (the one `magic_workflow.py --t0 chopper` reads back): for each disk
`delay` = the time (ns after the pulse) at which disk angle 0 is on the beam;
slit j, centre c_j = the mean of its two `slit_edges`, is centred on the beam at
`delay + c_j/(360 |nu|)`, modulo `1/|nu|`. So the converter writes
`delay = delay_McStas(narrow slit) - c_narrow/(360 nu)` (mod period, positive;
for SC/BC the one slit) and checks that the wide slit then reproduces the McStas
delay of `_b`; the mismatch is printed (`wide-slit check`, 0.000 us for all
files so far). It also writes:

* `rotation_speed` and `rotation_speed_setpoint` (NXlog): the template's time
  axis and sign (the template turns at −14 Hz), every value = sign · |nu|;
  `average/minimum/maximum_value` likewise;
* `delay` (NXlog, ns);
* `transformations/distance` = |Position − arm_origin| of the disk;
* `slit_edges` and `beam_position` stay as in the template; a warning is
  printed if a template slit width differs from McStas `theta_0` by > 0.1 deg.

One line per chopper is printed, e.g. (HighResolution, 154 Hz):

```
pulse_shape_chopper_1  nu -154.00 Hz  delay 1073.984 us (period 6493.5 us)  distance 6.229360 m (template 6.229267)  slits 52.5/105.0 142.5/8.6  wide-slit check +0.000 us
```

A McStas file without these components keeps the template's chopper values,
with a warning. These are instrument settings, not McStas truth: the
reduction may read them, as it would on the real instrument.

It prints a table of the files and their rotation angles; check that they are
the ones you simulated. A few minutes per file. `--dry-run` only prints the
table; `--help` lists the options.

From the project folder `AI`:

```bash
python3 mantid_workflow/mcstas_to_nexus/batch_convert.py --mcstas 'raw_data/mcstas/fe4o5_[123].h5' \
    --template raw_data/coda/CODA_FILE.hdf --tof-window 22,92 --outdir processed/nexus
python3 mantid_workflow/mcstas_to_nexus/batch_convert.py --mcstas raw_data/mcstas/vanadium.h5 \
    --template raw_data/coda/CODA_FILE.hdf --tof-window 22,92 --outdir processed/nexus
```

### Several McStas runs in one NeXus file: `--merge` (23 Nov 2026)

By default every McStas file becomes its own `.nxs` (nothing changed there).
With `--merge OUT.nxs` all the given McStas files become ONE file, as if the
instrument had measured them one after the other in one go and moved the
motors / switched the flipper in between:

```bash
python3 mantid_workflow/mcstas_to_nexus/batch_convert.py \
    --mcstas 'raw_data/mcstas/HighResolution/sim_SC_fe4o5_sample_omega_*_union.h5' \
    --template raw_data/coda/coda_magic_999999_00029329.hdf --tof-window 22,92 \
    --merge fe4o5_omega_scan.nxs --outdir processed/nexus/merged
```

* **What may differ** between the runs, and where it goes (CODA NXlogs,
  `time` = ns since the epoch, `value` = the setting from that time on; a
  value is written once per change, not once per run):

  | McStas | NeXus log |
  |---|---|
  | sample rotation (`sampleMantid` matrix, as in single-file mode: log = −angle − 90) | `instrument/sample_stick_rotation/value` and `/target_value` |
  | `da_gamma` | `instrument/detector_a_rotation/value` and `/target_value` |
  | `db_gamma` (only when the McStas files have bank B) | `instrument/detector_b_rotation/value` and `/target_value` |
  | `isFlip` (0 no flip, 1 flip) | `instrument/spin_flipper/rf_power` (RF power of the flipper, 0 off / 1 on) |
  | `n_pulses` | length of each run |

  `average_value` is the time-weighted mean, `minimum/maximum_value` over the
  whole file.
* **Everything else must be the same**, otherwise the merge is refused and the
  differing settings are printed with their values: every McStas instrument
  parameter, the sample component (type, reflection file, lattice, mosaic,
  radius, NCrystal cfg, ...), every `DiskChopper` (all parameters and the
  position), the detector model and L1. `--merge-allow NAME[,NAME]` accepts a
  difference on your responsibility (NAME is a parameter name or a part of
  the printed key). `--omega` and `--build-idf` cannot be used with `--merge`.
* **Timeline:** run k starts at the pulse where run k−1 ended (no gap); every
  event keeps its McStas pulse (U0), moved by that offset, so the switch is
  instantaneous and the slow neutrons of the last pulse of a run arrive in the
  first frame of the next one, as on the instrument. The same
  `--events-per-weight` for all runs keeps their relative scale. The beam
  monitor (da00) gets the rows of every run one after the other; templates
  that store the monitor as events are not supported with `--merge`.
* `--dry-run --merge OUT.nxs` prints only the check and the timeline (file,
  omega, da_gamma, db_gamma, flip, pulses, from .. to in seconds).
* One run number (`--first-run`) and one start/end time for the whole file.

Since the same date the spin flipper state (`isFlip`) is also written in the
single-file mode (`spin_flipper/rf_power`, one row at the run start); the
template had 0 there whatever McStas simulated.

**Reduction:** `magic_workflow.py` takes a merged file as it is: it cuts it
into segments of constant settings by the log times and reduces each segment
as a run of its own (see `../data_reduction/README.md`, "Merged files").

## 4. Known limitations

* The number of events is proportional to the McStas weight, not a real
  counting time: `--events-per-weight` sets the statistics. Keep it the same
  for all runs that are to be merged. With a CODA file that stores the
  monitor as a da00 histogram (00028891) the McStas monitor is written into
  that histogram (counts = the same constant x its weight, one row per second,
  the template's 96 us bins; McStas bins are coarser, so the shape inside one
  is flat). Only the older event layout uses a fixed `--events-monitor`.
* When bank B is absent from the McStas file only bank A is written; the
  template's bank B events are removed (the bank keeps the run's pulses).
