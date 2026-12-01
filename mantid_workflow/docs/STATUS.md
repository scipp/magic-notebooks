# MAGiC single-crystal reduction: status

Updated 13 Nov 2026 (see the first two boxes); before that 29 Sep 2026. **Read this file first in a new session.** Keep it under two pages. The long history is in `plan_single_crystal.md` (§0–84, about 190 KB). Don't read that file whole: grep for the section you need.

> **9 Nov 2026: the folder was reorganised.** Inputs are in `raw_data/` (mcstas/, coda/, reference/), the algorithm in `mantid_workflow/` = `mcstas_to_nexus/` (conversion, self-contained) + `data_reduction/` (Mantid); this file is in mantid_workflow/docs/, everything written by runs and tests in `processed/` (nexus/, reduction/, logs/, diagnostics/), old scripts incl. sx_magic.py in `archive/research_scripts/`. File names in the table below are the old flat names; see `mantid_workflow/README.md` and the README.md in `mcstas_to_nexus/` and `data_reduction/` (two independent blocks). Detector A is a jalousie detector with 3 depth levels (Iurii), not 32 - the "32 depths" in the code and in this file need checking.

> **13 Nov 2026: t0 from the choppers (default), HighResolution data.**
> * Converter: writes the McStas DiskChopper settings into the CODA groups `pulse_shape_chopper_1/2`,
>   `selection_chopper`, `bandwidth_chopper` (speed, delay ns, distance; `slit_edges` from the template).
>   Convention: delay = time disk angle 0 is on the beam, slit j centred at delay + c_j/(360|nu|).
>   The wide-slit check against McStas is 0.000 us for all files. `mcstas_to_nexus/README.md`.
> * Workflow: **`--t0 chopper` is the default**: per run (and vanadium) t0(lambda) = mean emission time
>   the two PSC disks let through, + moderator lag, fitted a + b lambda over the band.
>   `--t0 2095.8 --t0-slope -260.9` (diamond) stays as an override; no usable choppers -> that fallback.
> * **Default `--moderator-lag 667,-261`** (us) = 14 Hz diamond calibration minus the pulse centre
>   1428.5 us. Taken from the simulation, **re-measure on real data**. 14 Hz files: chopper t0 =
>   2095.5 - 261.0 lambda (= diamond; 1428.5 flat without the lag). HighResolution (PSC 154 Hz):
>   3645.3 - 1576.6 lambda over 0.662..1.469 A, the lag drops out (3645.3 - 1576.5 with it).
> * HighResolution Fe4O5 (`processed/reduction/fe4o5_highres_chopper`, nexus `highres_chopper`): cell
>   2.8919 9.8102 12.5843 (+0.043 +0.080 +0.031 % vs given; fe4o5_highres_psc with --t0 3640/-1572.9:
>   2.8917 9.8102 12.5836), indexed 45/59/56/51. check_intensities all runs (I/s>3): R(F2) 0.229,
>   corr 0.979, R_int 0.070; d>=0.7, lambda<=1.4: 0.257 / 0.978 / 0.081; extinction_r Zachariasen R_w 0.098.
>   14 Hz order1 (`fe4o5_union_order1_chopper`, up to the cell step): +0.312 +0.131 +0.205 %, indexed
>   82/113/103/93 (same as with the diamond t0). Logs `processed/logs/*chopper*.log`.

> **12 Nov 2026: CODA 00029329 and the new calibration (current state, read this first).**
> * Reference CODA file: `raw_data/coda/coda_magic_999999_00029329.hdf`. The simulation follows CODA. Bank A
>   in `voxelization.py` = the CODA voxel map: reversed n_vs in the ID, voxel centres, equal-angle rows
>   (0.015 / 0.042 mm median / max from the CODA pixels). The converter writes events to
>   `magic_detector_X/data` and the monitor to the cave monitor. Older templates are not supported.
>   Details: `processed/diagnostics/coda_00029329_check.md`, `mcstas_to_nexus/README.md`.
> * **Open:** bank B (CODA r_d 1.015 m, r_vs 0.525 m vs 1.000 / 0.530 in the model). It stays as it is
>   until the McStas bank B model changes; bank B is not reduced now.
> * **Recommended t0 (diamond, 12 Nov 2026, analytical model, L1 = 159.397 m; since 13 Nov the override, the default is `--t0 chopper`):
>   `--t0 2095.8 --t0-slope -260.9`**: emission time t0 + C lambda, C in us/A. A constant t0 (best 1724.3 us)
>   leaves -0.2 .. +0.8 % in d, going with lambda. With t0 + C lambda the diamond rings are at rms 0.10 %, and
>   the Fe4O5 peak-position offset goes from -0.77 % to -0.11 %. `processed/diagnostics/diamond_t0_L1.md`.
>   The same option is in `check_peak_positions.py`.
> * The diamond .laz of the simulation has no all-even rings (220, 422, ...), and its lattice is
>   a = 3.5599 A, not 3.5668 A.
> * Speed: the converter takes ~15 s per file, check_peak_positions ~12 s per file (same results as before).

## Working files (folder `AI`)

| File | What it is |
|---|---|
| `magic_workflow.py` | Main pipeline, NeXus → integrated reflections. Steps: load, propose, prepare, peaks, resolution, index, cell, normalise, integrate, save, tidy. Run it with Mantid's python. `--help` lists the options. |
| `README_magic_workflow.md`, `make_release.sh` | Release for colleagues (§120–122): `batch_convert.py`, `magic_workflow.py`, README + `dependencies/` (read_h5, voxelization, make_idf_voxelization, MAGIC, make_mantid_file), ~0.3 MB. No data, no IDF (built from voxelization.py per batch and embedded), no CODA file (`--template` required: the chain is also used to test CODA files). Tested in a clean folder (§121). `./make_release.sh` → magic_workflow_release/ + .tar. |
| `batch_convert.py` | The only McStas → NeXus converter (one file or a whole scan). |
| `make_idf_voxelization.py` | Writes the IDF from `voxelization.py` (the model that assigns the IDs), bank at reference angle 0, `--pairs plane` (chosen). |
| `MAGiC_Definition_vox.xml` | Current IDF (§100–101, L1 = 154.4988 m §110). The run supplies the bank angle (`detector_a_rotation`); the turn is **+(γ − γ_file)**. Mesh-based IDFs are in `archive/mesh_chain/`. |
| `fe4o5_1/2.csv`, `.int`, `fe4o5_all.csv` | Latest output (27 Sep, 09:30). |
| `fe4o5_fe4o5_{1,2,3}.csv/.int` | Earlier output (27 Sep, 08:11, older workflow version). **Run 3 still produced reflections in that run.** |
| `sx_magic.py` (~350 KB) | Old research script with the stage-based diagnostics. Superseded by `magic_workflow.py` and kept for reference. |
| `archive/` | Old copies: `sx_magic_r*.py` and `magic_workflow_v1…v7.py`. Don't read them. |

Data: `fe4o5_{1,2,3}.nxs` (~740 MB each), `vanadium.h5` (1.9 GB), `powder_Ge.nxs`, `sc_c60.h5`.

## Key finding, 28 Sep (plan §85)
Every validated result (§83–84) was made with an **effective t0 = 0**, not 3000. Mantid used to find a parameter file with t0 = 0; now it finds `MAGiC_Parameters.xml` with 3000, and that alone gives a −5.3 % cell and breaks run 3. `sx_magic.py` now takes t0 only from `T0_US = 0` (the old version is in `archive/sx_magic_before_t0_fix.py`). The t0 of these files is probably about 450 µs absolute (§84). The Ge validation "t0 = 3000" has to be rechecked.

## magic_workflow indexing fixed offline, 28 Sep (plan §86)
Three causes: FindPeaksMD without PeakDistanceThreshold (now 0.25, like sx_magic); orientation scored over all peaks instead of the 80 brightest; radial resolution with a free constant (now proportional to |Q|). Checked on sx_magic's own peak lists: 74/66/35 indexed (sx_magic gets 84/66/37). The free lattice search (no --cell) does not work on these data. Use --cell. Not yet checked in Mantid.

## 28 Sep, later (plan §87)
- The workflow indexes 83/73/37 (sx_magic 84/66/37), with --cell and t0 0. The relative orientations match omega (90.0°, 126.9° about y, taken modulo lattice symmetry).
- Omega: the converter now takes it from the sample's rotation matrix in McStas and writes it into `entry/instrument/sample_stick_rotation` (log = −angle − 90 → 0, −90, −53). The fe4o5 files need reconverting.
- The converter writes MAGiC_Parameters.xml with t0 = 3000 by default. When reconverting, pass `--write-parameters ""`.

## Converter (plan §89)
**`batch_convert.py` is the only converter.** mcstas_to_nexus*.py are in archive/converters. It writes omega into `sample_stick_rotation/value` (NXlog), gives every run its own time and run number, embeds the given IDF and does not write MAGiC_Parameters.xml. Mantid does not read NXpositioner logs, so the workflow reads omega itself (h5py) and turns it into the log `omega_nexus`.

## +3000 µs TOF (plan §90)
MAGiC_Parameters.xml (t0 = 3000) made Mantid shift the TOF of every file after the first one loaded in a session. The file has been moved to archive/. **Do not put it back.** t0 is set only in the reduction.

## Goniometer (plan §91)
Omega from the files works: all three runs have the same orientation in the sample frame to 0.066°. Fixed: spin_of at 180°, and PredictPeaks now runs from the MD workspace (it carries the goniometer).

## Current reference run (plan §101)
Convert (scipp env), no `--geometry`: `python3 batch_convert.py --mcstas 'fe4o5_[123].h5' --template coda_magic_999999_00016485.hdf --idf MAGiC_Definition_vox.xml --events-a 10000000 --pulses 1100 --tof-window 22,92 --suffix _vx.nxs` (same for vanadium.h5). *Old options; since 9 Nov (§124–125): `--template raw_data/coda/coda_magic_999999_00028891.hdf --tof-window 22,92` (pulses from U0, events = 0.4 × Σp).*
```
python3 magic_workflow.py fe4o5_1_vx.nxs fe4o5_2_vx.nxs fe4o5_3_vx.nxs --unwrap auto --cell 2.89060,9.80240,12.58040 --centring C --t0 1715 --two-theta-min 20 --lambda 0.65,2.25 --norm vanadium_vx.nxs --idf MAGiC_Definition_vox.xml --out fe4o5_vx
```
Result (§102): 93/82/40 indexed, cell +2.2–2.3 %, check_intensities corr 0.82/0.62/0.70, R_int 0.19/0.24. sx_magic on the same files: 96/67/34, R(F²) 0.31. `_om`/`_uw` files carry mesh ids and work only with `archive/mesh_chain/` IDFs.

## sx_magic on the new files (plan §99) — IN PROGRESS
`sx_magic.py` takes `sample= suffix= unwrap= lambda= idf= idf_gamma=` next to the stage names. omega comes only from the NeXus file (omega.json removed, §100), so old fe4o5_{1,2,3}.nxs no longer work for integration — use `_om`/`_uw`/`_vx`. A/B test old files vs `_uw` for Fe4O5 (vanadium peaks index integrate compare), Ge (powder), C60 (peaks ubfft). Logs `sx99_*_{A,B}.log`.

## Residual of the intensities (plan §111–112)
The printed "−0.19 vs λ" was corr(log I, log λ), not a residual. The real outliers are peaks on the edges of bank A (outermost 2 segments: 0.34–0.81 of |F|²; outermost 2 rows: 0.61). Cutting them (near_bank_edge, EDGE_SEGMENTS = EDGE_ROWS = 2, in sx_magic and the workflow): R(F²) 0.189 → 0.121, corr 0.981. Left: a gentle λ trend (1.08 → 0.92 across the band).

## Workflow integration (plan §93–95, §113–118) — DONE 29 Sep
Workflow matches sx_magic. §116 sx_magic's vanadium model (`--norm-model depth`, default) + one scale for all runs; §117–118 ellipsoid measured along and across Q separately (smallest n holding ≥ 99 % of the plateau in every |Q| band); each run writes `<out>_<run>_shape.npz` for offline trials. fe4o5_final07 (`--d-range 0.7,6.3`): R(F²) 0.117, corr(log) 0.993 (sx_magic 0.122 / 0.991); all d (fe4o5_final): R 0.142, R_int 0.013/0.019. Open: reflections at d < 0.7 Å (|Q| 9–11, λ 0.66–0.75) come out 1.2–1.4 × F²; peak detector ids are front-layer voxels while counts come from all 32 depths (column efficiency, §116).

## Diamond calibrant (plan §119) — DONE 29 Sep
sx_magic powder lines now obey Fd-3m (the §110 Ge fit had used the absent (200) line). L held at 154.4988 m: diamond t0 = 1744 ± 50 µs, Ge (corrected) 1771 ± 55 µs → t0 = 1715 µs confirmed (d medians +0.02 / −0.00 %, worst band 0.6 %). Free fit: corr −0.96 for both — no powder in the 0.65–2.25 Å band separates t0 from L (TOF range is set by the band); for real data L must come from a survey. Diamond shows a weak d trend with 2θ (+0.4 → −0.3 %), within scatter.

## Settled

- Fe4O5 is a single crystal, C-centred orthorhombic, a ≈ 2.89, b ≈ 9.80, c ≈ 12.58 Å.
- Cell shape is right. The +0.7 to +1.2 % scale error comes from the t0/L calibration.
- t0 and L can't be separated using the single crystal (§84, correlation −0.97) or the Ge powder (§72). The pair has to come from a calibrant measured over the same λ range, DIFC/ZERO style. Diamond (a = 3.567 Å) is proposed because Ge has only 3 resolvable lines.
- Bank A: about half the voxels never receive an event, alternating along each row (pair structure, §80–81). The dead-voxel mask doesn't change peak finding (§83) but matters for integration.
- Normalisation table: Φ(λ) × detector depth transmission × solid angle (§82).
- The 5° angle issue came from the detector itself: the bank angle belongs in the run, not in the IDF (§67). This is why the zero IDF exists.

## Open
1. (closed §117–118: one resolution function for indexing and integration; the ellipsoid size along and across Q is measured by saturation per |Q| band.)
2. (closed §109: McStas Single_crystal swaps a and b in its "lengths and angles" mode; reported upstream by Iurii. Existing Fe4O5 files: reference (k,h,l) — `sx_magic` per-sample `hkl_transpose`, `transpose=0|1`; New simulations (9 Nov) give the lattice as vectors, so no swap; `--straight` was removed, check_intensities now reads (h,k,l) as is (§124).)
3. (done §110: L1 = 154.4988 m from the McStas geometry — the old 159.397 was a virtual source absorbing the pulse time at ~1 Å — and t0 = 1715 µs from Ge with L held. Ge median −0.03 %, worst band 0.95 %; Fe4O5 cell scale +0.05/+0.25/−0.03 %. Now the defaults: MAGiC_Definition_vox.xml, sx_magic T0_US, workflow --t0 1715. C60 −0.64 % unjudged: its true input cell unknown. After rebuilding vanadium: sx_magic R(F²) 0.192, λ residual still −0.19 (not a calibration effect). Workflow cell +0.8–0.9 %: its estimator uses all peaks, sx_magic the brightest 15 %.)
4. (done §100–107: IDF from voxelization.py, pairs on the plane, turn = +(γ − γ_file); C60 670/729. Band 0.65–2.25 Å with unwrap: sx_magic R(F²) 0.184, corr 0.975, R(int) 0.051 — best so far. Below 0.65 Å the flux is a tail and spoils run 3; per-run cells drifting > 3 % are rejected.) Left: residual vs λ −0.20 (normalisation/Lorentz).
5. (done §98: fold in converter via `--tof-window 22,92`, `--unwrap auto` in the workflow. On real data check that the gap is wider than the L2 spread of a chopper λ band.)
6. (settled §97: voxelization.py is the reference; see item 4)
7. **Merging / run scales** (§123, 9 Nov): explained offline. batch_convert.py draws a fixed 10 M events per run, so per-event weight differs (bank-A weight 368.6k / 400.6k / 359.8k, same incident flux): run 2 is 8.7 % low. Plus the weighted per-run k is set by 2-3 strong reflections. Re-weighted, median k 188 / 184 / 188 (2 %). FIXED §124: events now proportional to sum(p) (`--events-per-weight`, default 0.4); re-run needed. Strong reflections ~4 % low: weak extinction?
10. **d < 0.7 Å** reflections 1.2–1.4 × F² (§118); **column efficiency**: normalise by all 32 depths, not the front voxel (§116).
8. Minor: IntegratePeaksMD → MaskBTP doesn't know MAGiC (1 error per call).
9. Later / instrument team: polarisation description, choppers/frame overlap, sample-environment logs (§11.2–4); DMSC report (§61.6).

Closed: b-axis anomaly (§69, scale not shape). Since 27 Sep: fe4o5_3 regression (sign in make_zero_idf, §87–92: run 3 indexes 37); t0 = 0 vs 3000 (§85, §90); vanadium.nxs exists.

## Changes, 27 Sep

- `magic_workflow.py`: added `--max-warnings N` / `--max-errors N` (warnings default 20, errors default 100, −1 = no limit). Mantid/numpy Warning and Error lines beyond the limit are suppressed with one notice, and all of them go to `<out>_messages.log`. The workflow's own `say()` text is never suppressed. From a terminal this also filters Mantid's C++ log. In Workbench it filters only the script output, because the Messages panel is out of the script's reach.
- 73 old revisions moved to `archive/`.
- t0: without `--t0`, the value comes from the instrument parameter `t0` (3000 us). Before this it was 0.
- `--bank a|b` (default a): only one bank goes into Q space and the other is masked in prepare. A and B are different detectors (B will sit behind an analyser). Load prints voxels, events and 2θ for each bank separately; propose and the d range use only the chosen bank.
- normalise: an unreadable file no longer crashes the run. It prints a message and continues without normalisation.

## Working rules (to avoid "Prompt is too long")

- One session per milestone. At the end, update this file and start a new session.
- Never read big files (`sx_magic.py`, `plan_single_crystal.md`, IDF XML) in full. Use grep or sed on line ranges.
- Send long Mantid output to a log and read only its tail or the lines that matter.
- New plan sections go at the end of `plan_single_crystal.md`. Only the short conclusion goes here.
- Don't make revision copies (`_rNN`, `_vN`). If a copy is needed, put it in `archive/`.
