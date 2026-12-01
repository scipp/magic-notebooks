# MAGiC single-crystal reduction plan

Modelled on the ORNL single-crystal guide
(https://single-crystal.ornl.gov/guide/mantid/index.html and
https://single-crystal.ornl.gov/software/reduction/index.html), adapted to what
MAGiC and the McStas simulation actually provide.

Status of the chain so far: geometry, detector IDs, flight path and time origin
are verified against the Ge powder lines (see plan.md sections 8-13). What follows
assumes that baseline.

---

## 0. What data is needed (read this first)

**Correction, 24 Sep 2026.** The first version of this section claimed that a
single orientation cannot give a UB. That is wrong, and the distinction matters
for how the Fe4O5 runs are used. A TOF Laue measurement records three-dimensional
Q for every event, so even one goniometer setting populates a volume of
reciprocal space and `FindUBUsingFFT` can work from it. What a scan buys is
**coverage and reliable intensities**, not the orientation matrix:

* one run gives a UB, and the peaks it finds are enough to confirm the cell;
* the fraction of reciprocal space a single run reaches is small, so most
  reflections, and most symmetry equivalents, are simply missing;
* without equivalents there is no R(int), and therefore no real test of the data;
* peaks near the edge of the band or the detector are poorly integrated, and a
  second setting is what moves them into a better place.

So two runs are enough to get started - and, as section 13 explains, two runs
are in fact *better* than one for the purpose at hand, because the rotation
between their two orientation matrices measures the goniometer convention.
A full data set still needs the scan below.

**A powder gives rings, not reflections.** Whether the current `mccode.h5` holds
a powder or a single crystal has to be checked - see the test in stage 1.

So the request to the McStas side is:

| what | why | suggestion |
|---|---|---|
| single crystal Ge sample, known orientation | UB determination | mosaicity ~0.3-1 deg |
| omega scan | fill reciprocal space | 0..180 deg, step 3-5 deg, i.e. 36-60 runs |
| one file per omega | matches how CODA writes runs | `mccode_omega_000.h5`, ... |
| vanadium run (incoherent scatterer, same geometry) | flux + solid angle normalisation | same band, same detectors |
| empty-can / background run | background subtraction | optional but cheap |

Each simulation run is converted with `mcstas_to_nexus_v2.py` as now; the omega
value travels into `/entry/instrument/sample_stick_rotation` and Mantid reads it
as a log.

---

## 1. Check what the current file contains

Before asking for new simulations, settle whether the existing one is a powder.

```python
ws = LoadEventNexus(NXS, LoadMonitors=False)
counts = np.array([ws.getSpectrum(i).getNumberEvents()
                   for i in range(ws.getNumberHistograms())])
print("voxels with counts: %d, max in one voxel: %d, mean: %.2f"
      % ((counts > 0).sum(), counts.max(), counts.mean()))
```

* powder: counts spread over whole rings, `max` only a few times the mean;
* single crystal: a few hundred voxels carry most of the intensity, `max` is
  orders of magnitude above the mean.

The Instrument View shows the same thing directly: continuous arcs versus spots.

---

## 2. Load and prepare each run

```python
ws = LoadEventNexus(Filename=run, OutputWorkspace=name, LoadMonitors=False)
t0 = ws.getInstrument().getNumberParameter("t0")[0]        # 3000 us, measured
ws = ChangeBinOffset(ws, Offset=-t0, OutputWorkspace=name)
wl = ConvertUnits(ws, Target="Wavelength")
wl = CropWorkspace(wl, XMin=0.62, XMax=1.75)               # drop the wrapped frame
ws = ConvertUnits(wl, Target="TOF", OutputWorkspace=name)
SetGoniometer(ws, Axis0="sample_stick_rotation,0,1,0,1")   # sign to be determined
```

MAGiC specifics that do not appear in the ORNL guide:

* **the frame wraps**: the simulated band is wider than one 71.4 ms frame, so the
  wavelength crop above (or `--tof-window` in the converter) is mandatory;
* **t0 = 3000 us** is the ESS long-pulse correction `delta_t`, measured from the
  Ge lines;
* **delta_L** stays in `MAGiC_Parameters.xml`; apply it with
  `MoveInstrumentComponent(ComponentName="moderator", Z=-dL, RelativePosition=True)`
  if it is ever non-zero.

**Goniometer sign.** Run stage 4 with `Axis0="...,0,1,0,1"` and with `-1`; the
sense that indexes more peaks is the right one. Do this once, then hard-code it.

---

## 3. Convert to Q

```python
PreprocessDetectorsToMD(InputWorkspace=ws, OutputWorkspace="detectors")   # once
md = ConvertToMD(ws, QDimensions="Q3D", dEAnalysisMode="Elastic",
                 Q3DFrames="Q_sample", LorentzCorrection=True,
                 PreprocDetectorsWS="detectors",
                 MinValues=..., MaxValues=...)
```

`MinValues`/`MaxValues` come from `ConvertToMDMinMaxGlobal`. The reachable |Q| is
set by the shortest wavelength and the largest 2theta: with 0.62 A and 129.5 deg,
|Q|max = 4*pi*sin(theta)/lambda ~ 18 A^-1 - ample for Ge.

Accumulate the runs of the scan into one MD workspace (`ConvertToMD` with
`OverwriteExisting=False`), or keep them separate and merge with `MergeMD`.

---

## 4. Find peaks and get a UB

```python
peaks = FindPeaksMD(md, MaxPeaks=200,
                    PeakDistanceThreshold=0.25,     # ~ 2*pi/d_max
                    DensityThresholdFactor=200)     # 100..1000
FindUBUsingLatticeParameters(peaks, a=5.6575, b=5.6575, c=5.6575,
                             alpha=90, beta=90, gamma=90, NumInitial=20,
                             Tolerance=0.12)
IndexPeaks(peaks, Tolerance=0.12, RoundHKLs=True)
```

Ge is cubic F (diamond structure), a = 5.6575 A, so the known-cell route is the
right one; `FindUBUsingFFT` is the fallback when the cell is unknown.
`ShowPossibleCells` + `SelectCellWithForm` convert the Niggli cell to the
conventional one if FFT was used.

Acceptance: more than ~80 % of the found peaks indexed, and the refined cell
within a few tenths of a percent of 5.6575 A.

---

## 5. Refine

```python
PredictPeaks(peaks, WavelengthMin=0.62, WavelengthMax=1.75,
             MinDSpacing=0.5, ReflectionCondition="All-face centred",
             OutputWorkspace="predicted")
CentroidPeaksMD(md, PeaksWorkspace="predicted", PeakRadius=0.12,
                OutputWorkspace="predicted")
FindUBUsingIndexedPeaks("predicted")          # or
OptimizeLatticeForCellType("predicted", CellType="Cubic", Apply=True)
```

`ReflectionCondition="All-face centred"` is what makes the diamond-structure
absences come out right.

---

## 6. Integrate

Two routes, both in the guide:

```python
# ellipsoids, on the event workspace in TOF units
IntegrateEllipsoids(InputWorkspace=ws, PeaksWorkspace="predicted",
                    RegionRadius=0.35, SpecifySize=True,
                    PeakSize=0.18, BackgroundInnerSize=0.18,
                    BackgroundOuterSize=0.23,
                    OutputWorkspace="integrated")

# or spheres in MD space
IntegratePeaksMD(md, PeaksWorkspace="predicted", PeakRadius=0.12,
                 BackgroundInnerRadius=0.12, BackgroundOuterRadius=0.15,
                 OutputWorkspace="integrated")
```

The voxel size sets the floor on the peak radius: 17 x 13 x 19 mm at 1-1.9 m is
0.5-1 deg, so peaks cannot be narrower than that in Q.

Then `FilterPeaks(FilterVariable="Signal/Noise", FilterValue=3, Operator=">")`.

---

## 7. Normalise

This is the step that needs data we do not have yet.

* **flux**: the cave monitor is already in the file (`beam_monitor_1`), so the
  incident spectrum can be taken from it;
* **solid angle + detector efficiency**: needs a vanadium run;
* `MDNorm` combines the two, as in the ORNL workflow, and produces HKL or
  Q-sample histograms with proper statistics. Lorentz correction must then NOT be
  applied in `ConvertToMD` (it is only for the peak-finding pass).

Until a vanadium simulation exists, integrated intensities are relative.

---

## 8. Corrections

* **Lorentz**: `LorentzCorrection=True` in `ConvertToMD`, or `AnvredCorrection`;
* **absorption**: `SetSample` + `SphericalAbsorption` / `AnvredCorrection`, with
  the 4 mm radius Ge sphere from the simulation parameters;
* **extinction**: not needed for simulated data.

---

## 9. Save

```python
SaveHKL("integrated", Filename="magic.hkl", DirectionCosines=True)      # SHELX
SaveReflections("integrated", Filename="magic.int", Format="Fullprof")
SaveIsawUB("integrated", Filename="magic.mat")
SaveIsawPeaks("integrated", Filename="magic.peaks")
```

`DirectionCosines=True` is what lets a later absorption correction (anvred/
lauenorm style) work.

---

## 10. Validation at every stage

| stage | check |
|---|---|
| load | events = what the converter wrote, L1 = 159.397 m |
| units | Ge powder lines within 0.2 % in d (already achieved) |
| goniometer | the sign that indexes more peaks wins |
| UB | refined a within 0.5 % of 5.6575 A, >80 % of peaks indexed |
| prediction | predicted peaks land on observed intensity (Slice Viewer) |
| integration | I/sigma distribution sensible, no negative intensities after background |
| symmetry | equivalent reflections agree: `StatisticsOfPeaksWorkspace` R(int) |

The last one is the real test of the whole chain: for a cubic crystal, R(int)
over the m-3m equivalents collapses every geometry and timing error into one
number. If R(int) comes out at a few percent, the instrument file is right.

---

## 11. What is still open on the MAGiC side

1. **Two geometry descriptions disagree**: `voxelization.py` (analytic) versus the
   `detector_faces` mesh in the CODA file, 0.03-1.4 deg in 2theta, worth 1-2 % in
   d. Which one is the reference? This limits the accuracy of everything above.
2. **Polarisation**: MAGiC is a polarised instrument with a solid-state analyser
   (~12000 channels). Nothing in the current files describes the polarisation
   state, and Mantid's polarised-diffraction algorithms will need it. A separate
   question for the instrument team.
3. **Frame overlap**: the simulation has no bandwidth chopper. Either simulate the
   choppers or keep using `--tof-window`.
4. **Sample environment**: magnetic field / temperature logs exist in the CODA
   template but are not filled by the converter.

---

## 12. Order of work

1. run the check in stage 1 on the current file (10 minutes);
2. ask for a single-crystal McStas run with an omega scan, plus vanadium;
3. extend `mcstas_to_nexus_v2.py` to batch-convert a scan (one file per angle);
4. build stages 2-4 as one script, settle the goniometer sign, get a UB;
5. stages 5-6, integration and filtering;
6. stage 10 validation, R(int);
7. normalisation once vanadium exists.

---

## 13. The two Fe4O5 runs in hand (24 Sep 2026)

`fe4o5_1.nxs` and `fe4o5_2.nxs`, two omega settings, bank A only, converted with
`mcstas_to_nexus_v2.py`. Vanadium is still being simulated. Two scripts do the
first pass; run them in this order.

### 13.1 `inspect_sx.py` - what is actually in the files

    conda run -n py python inspect_sx.py fe4o5_1 fe4o5_2

Prints, for each run: events per `NXevent_data` and whether the group is linked
at the top level (Mantid loads only those - this is the trap from plan.md
section 11), source and sample positions, every `NXlog`/`NXpositioner`, and the
McStas instrument parameters. The last one answers the question that decides the
next step: **is the omega of each run recorded anywhere?**

* if yes, `SetGoniometer` can read it as a log;
* if no, the angle has to be supplied by hand, and section 13.4 measures it from
  the data anyway.

The parameter list also names the crystal file McStas used, which fixes the
lattice constants. The values in `sx_magic.py` (a = 2.8892, b = 9.7930,
c = 12.5840 A, Cmcm) are the published Fe4O5 cell and need confirming against
that file.

### 13.2 `sx_magic.py check` - crystal or not, and where the intensity sits

Reports the share of all events carried by the 500 busiest voxels. For a single
crystal that share is large; for a powder the intensity is spread along rings.
Also confirms that bank B is empty, as expected for this simulation.

### 13.3 `sx_magic.py peaks` - Q conversion and peak search

Per run, in its own laboratory frame (**goniometer deliberately left as
identity**): t0 = 3000 us, wavelength cropped to 0.62-1.75 A, bank A only,
`ConvertToMD` to `Q_sample`, `FindPeaksMD` with
`PeakDistanceThreshold = 0.25 A^-1`. That threshold is set by the cell: the
smallest reciprocal spacing is 2*pi/c = 0.50 A^-1, so anything above ~0.25 would
merge neighbouring reflections. The peak list is written to `sx_peaks/`, so the
later stages never reload the events.

### 13.4 `sx_magic.py ub` and `axis` - the cell, and the goniometer from the data

`ub` tries both routes on each run and reports which indexes better:
`FindUBUsingLatticeParameters` with the Fe4O5 cell, and `FindUBUsingFFT` with no
assumption. Acceptance: most peaks indexed, and a, b, c within a few tenths of a
percent.

`axis` is the part that is specific to having exactly two runs. Each run has its
own orientation matrix U in its own laboratory frame, so

    R = U2 . U1^T

is the rotation the crystal underwent between them. The script extracts its axis
and angle. Because mmm leaves four proper settings of the same orthorhombic
lattice, all four candidates are printed; the physical one has its axis along the
goniometer. This gives three things at once:

* the **axis direction** - vertical, as an omega goniometer should be;
* the **sign convention** for `SetGoniometer`, without trial and error;
* an independent **check of the instrument file** - if the geometry or the time
  origin were wrong, the two UBs would not be related by a pure rotation about a
  single fixed axis, and no candidate would come out clean.

### 13.5 After that

1. fix the goniometer convention in `sx_magic.py` from the result of `axis`;
2. reload both runs with `SetGoniometer`, merge the MD workspaces, one common UB,
   `IndexPeaks` across both;
3. `PredictPeaks` with `ReflectionCondition="C-face centred"` - Fe4O5 is Cmcm,
   not the all-face-centred setting used for Ge;
4. `IntegrateEllipsoids`, `FilterPeaks` on Signal/Noise;
5. intensities stay relative until the vanadium run arrives (section 7).

### 13.6 What two runs still cannot do

No R(int): with so little of reciprocal space covered there are almost no
symmetry equivalents, and R(int) is the only check that folds every geometry and
timing error into one number (section 10). That is the argument for the omega
scan, and it is worth making to the simulation side now rather than after the
integration is written.

### 13.7 What inspect_sx.py actually found (24 Sep 2026)

| item | fe4o5_1 | fe4o5_2 |
|---|---|---|
| events, bank A, top-level link | 85 105 | 82 617 |
| events, bank B | 0 | 0 |
| monitor events | 8 490 | 8 510 |
| pulses | 1 100 | 1 100 |
| detector id range | 4 .. 491 482 | 2 .. 491 456 |

Three things follow.

**The goniometer angle is not in the files.** `sample_stick_rotation` exists as an
`NXpositioner` but is empty, and so is every other axis. The converter does not
fill it, and McStas does not put it anywhere the NeXus side can see. This is not
a blocker - stage `axis` measures the rotation instead - but the converter should
eventually write the angle into that log, because real CODA files will have it
and `SetGoniometer` reads it from there.

**The cell is known exactly.** The header of `fe4o5.hkl`, the file the simulation
used, gives

    CELL   2.89060  9.80240  12.58040  90  90  90
    SPCGRP C m c m  [number 63]

from `Fe4O5_ambient_Ovsyannikov.cif` via `cif2hkl`. These are now the values in
`sx_magic.py`, replacing the published ones used in the first draft. The same
file also lists 47 434 reflections with d-spacing and |F|^2, which stage `peaks`
uses as an independent check: every peak found should sit within 1 % of an
allowed reflection, and that test runs **before** any UB is attempted.

**The runs are weak.** 85 000 events spread over a Laue pattern is not much, and
after the 0.62-1.75 A band cut it will be less. `FindPeaksMD` is therefore run
with a scan over `DensityThresholdFactor` (500 down to 10) rather than one fixed
value, and the first setting that yields between 25 and 400 peaks is kept. If
even the lowest threshold finds nothing, the answer is more statistics in the
simulation, not a different algorithm.

Also worth recording: the chopper logs (`bandwidth_chopper`,
`pulse_shape_chopper_1/2`, `overlap_chopper`) are all present but zero. The
simulation has no choppers, which is consistent with the frame wrapping and is
why the band cut is mandatory.

### 13.8 Three traps in the peak search, and what they cost

Worth recording, because two of them will come back on real MAGiC data.

**1. Peak creation ray-traces the instrument.** `FindPeaksMD` with the default
`OutputType` builds full `Peak` objects, and each one has to find its detector by
ray-tracing. The MAGiC IDF is a four-level hierarchy - bank, segment, row, voxel -
over 491 520 voxels, with no `RectangularDetector` anywhere, so that trace is slow;
several hundred of them made the algorithm look hung.

`OutputType="LeanElasticPeak"` stores only Q, and derives d-spacing, wavelength
and 2theta from it. Nothing the UB needs is lost, and the search runs in seconds.
Full `Peak` objects are needed for integration - that is the right moment to pay
the cost, once, for a few hundred predicted reflections rather than for every
candidate the search rejects.

**2. The density threshold runs the other way round.** A *higher*
`DensityThresholdFactor` is *stricter*. The first scan went from 500 downwards,
which is from strict to ever looser, and saturated on the first step.

**3. The d-spacing check does not transfer from Ge to Fe4O5.** For Ge, eight
powder lines made an unambiguous test. Fe4O5 has 47 434 reflections in the .hkl
file; even keeping only those above 1 % of the strongest leaves 32 474, spanning
0.25 to 2.71 A. At that density any number at all lands within 1 % of an allowed
reflection, so the test says nothing. It is now reported with the chance baseline
beside it - random d values in the same range, tested the same way - and it no
longer selects anything. **`IndexPeaks` is the real verdict**: a hkl triple within
0.12 of an integer, in three dimensions at once, is a demanding test that noise
does not pass.

The general lesson, worth carrying into the course material: a check that was
decisive for a small cubic cell can be vacuous for a large low-symmetry one, and
the way to notice is to always compute what chance alone would give.

---

## 14. Why the Fe4O5 runs would not index (24 Sep 2026)

Stage `ub` returned a refined cell of 3.86 / 10.32 / 12.92 A with angles
86 / 82 / 72, indexing 13 peaks out of 376; `FindUBUsingFFT` reported
"could not find any a,b,c vectors to index Qs" on both runs. The files were
converted **with** `--id-map`, so that was not the cause. The cause is open
issue 1 of section 11, now measured rather than suspected.

### 14.1 First, what is NOT wrong

`calc_xyz_by_id` in voxelization.py returns one position for each PAIR of
voxels, and a round trip id -> position -> id returns the original id for only
half of them. That looks like a broken inverse. It is not.

Neutrons are captured on a boron layer, and a voxel sits on each side of it.
Both voxels of a pair therefore report the same place - the plane of the boron -
and a position can never say which of the two fired. The `delta_gamma_vs * 0.5`
term in the forward map is exactly what centres that plane between the two bins.
Checked against the mesh, the analytic boron planes sit on the midpoints of the
mesh pairs to **0.033 deg with no scatter**: pairs separated by the small step
(0.4827 deg), with 0.5673 deg between pairs, 1.05 deg per boron layer. The two
descriptions agree completely here.

Any comparison must therefore be made against the pair midpoint, not against a
single voxel centre. `geom_error_in_q.py` does this and prints both, so the size
of the artefact is visible.

### 14.2 What is wrong: two parameter-level disagreements

**Vertical (anode) binning.** The analytic model divides a segment evenly in
HEIGHT; the mesh divides it close to evenly in SCATTERING ANGLE.

| | step in height | step in polar angle |
|---|---|---|
| voxelization.py | 7.686 mm, constant | varies by 38 % |
| detector_faces mesh | varies by 38 % | varies by 11 % |

They agree at both ends of the segment (0.03 mm at anode 0, 1.2 mm at anode 127)
and part company in the middle: **39 mm at anode 88**.

**Segment tilt and length.** The mesh segment is 0.5368 m long and tilted
17.65 deg from the radial direction, the same for every column. voxelization.py
has `r_vs` = 0.530 m and `omega_vs` = -9.101 deg. The azimuths agree at the front
face (0.033 deg) and drift steadily with depth to **1.31 deg** at the back;
the horizontal radius drifts by 3 mm over the same span. Fitting `omega_vs` to
reproduce the mesh azimuth at full depth gives about **-5.73 deg**.

Together: a median transverse error of **1.542 deg**, 90 % below 2.251 deg.

### 14.3 Why it is fatal for a crystal and not for a powder

A transverse displacement rotates the scattering vector, so `dQ = |k| * angle`:

| lambda | k | median dQ | vs the indexing budget |
|---|---|---|---|
| 1.75 A | 3.59 A^-1 | 0.0966 A^-1 | 1.6 x |
| 1.20 A | 5.24 A^-1 | 0.1409 A^-1 | 2.4 x |
| 0.62 A | 10.13 A^-1 | 0.2727 A^-1 | 4.5 x |

The budget is `IndexPeaks` tolerance 0.12 times the smallest reciprocal spacing,
c* = 0.4994 A^-1, i.e. 0.0599 A^-1. The error exceeds it everywhere.

A powder measures only |Q|, and 1.5 deg there is a per-cent shift in d - which is
what the Ge lines showed, and why they could be made to agree. **The Ge test
never checked direction at all.** That is the general lesson, and it belongs in
the course material: validating a diffractometer on a powder leaves the entire
angular part of the geometry untested.

The error is also smooth rather than random, which is why the refinement did not
fail honestly but returned a distorted cell. A monoclinic-looking answer from a
sample known to be orthorhombic is the signature of a systematically deformed
instrument description.

### 14.4 The fix: stop using the analytic id

`mcstas_to_nexus_v3.py --assign-by-position <geometry.npz>` places every event on
the nearest voxel of the same mesh that `MAGiC_Definition.xml` is built from,
using the position McStas recorded for it. The analytic model and the id map
drop out of the chain, and the events agree with the instrument file by
construction.

    conda run -n py python mcstas_to_nexus_v3.py \
        --mcstas fe4o5_1.h5 --template coda_magic_999999_00016485.hdf \
        --out fe4o5_1.nxs --events-a 2000000 --events-monitor 10000 \
        --pulses 1100 --seed 1 --mantid-friendly \
        --build-idf MAGiC_Definition.xml \
        --assign-by-position mccode_v2_geometry.npz --tof-window 21,71

Note also `--events-a`: the earlier runs took 100 000 events out of a 9.6 GB
McStas file, which is what made the peak search work so hard against the
background.

### 14.5 One residual, left on purpose

The neutron was captured on a boron plane; Mantid will place it at the centre of
whichever voxel it is assigned to, **0.240 deg** away. The plane is equidistant
from both voxels of the pair, so the choice is unbiased and the size is the same
either way: 0.015 A^-1 at 1.75 A, 0.042 A^-1 at 0.62 A, i.e. 0.25 to 0.71 of the
budget. Tolerable.

An IDF that placed both voxels of a pair on their shared boron plane would remove
it, and would be a truer description of the detector: absorption happens at the
boron, not at the centre of the gas volume. Worth doing, and worth raising with
the instrument team, because it applies to real MAGiC data as much as to
simulated data.

### 14.6 What stays open

Which description is the real detector A: even vertical binning or even angular
binning; `omega_vs` = -9.101 deg or about -5.7 deg; `r_vs` = 0.530 m or 0.5368 m.
For simulated data the question can be side-stepped, as above, because the same
mesh is used at both ends. For real MAGiC data it cannot: whatever produces the
detector_number in the DAQ has to agree with the IDF, and right now two documents
of the same instrument disagree by 1.5 degrees. This belongs in the report to
DMSC alongside the vlen strings and the nested NXevent_data - and unlike those
two, it is not a file-format matter.

---

## 15. The instrument file is validated; the sample was never given a lattice (24 Sep 2026)

After `--assign-by-position` and 10 million events per run, with the direct-beam
edge of bank A masked below 2theta = 20 deg:

| | fe4o5_1 | fe4o5_2 |
|---|---|---|
| peaks found | 790 | 767 |
| d-spacings on an allowed Fe4O5 reflection | **58 %** | **55 %** |
| the same, by chance alone | 30 % | 29 % |
| peaks above the largest possible d (6.290 A) | 0 | 0 |
| indexed by FindUBUsingLatticeParameters | 11 | 2 |

### 15.1 The moduli of Q are right, the directions are not

Twice the chance rate is not a small effect: the d-spacings really do sit on the
Fe4O5 reflection list. |Q| is set by the flight path, the time origin and the
scattering angle, so this validates L1 = 159.397 m, t0 = 3000 us, the voxel
positions and the id assignment all at once. Before the geometry was fixed the
same number sat at or below chance.

No orientation matrix indexes those peaks, though, and restricting the search to
the 150 strongest made it worse (1 of 150, from 11 of 790) - the strongest peaks
are the least lattice-like of all.

### 15.2 Two tests that did not work, and why

Recording these because both looked convincing and neither was.

**Azimuth of the peaks within a |Q| shell.** 75 % of peaks sit in shells of four
or more, spanning the full 360 degrees of azimuth. That looks like a ring - but
mmm gives every general reflection up to eight equivalents with the same |Q| and
different directions, so a spread shell is exactly what a crystal produces too.

**Azimuth of the events within a d band.** "Eight bins of ten degrees hold 100 %
of the band" sounds decisive until one notices that bank A only spans about
60 degrees of azimuth. The statement was true of any sample whatsoever.

The lesson is the same in both: before reading a distribution, check what the
instrument could have produced.

### 15.3 The test that does work: 2theta within a d band

Fix a narrow band in d and ask at which scattering angles its events arrive. A
powder puts a given d at every 2theta the band allows, each angle taking the
wavelength that satisfies Bragg there. A crystal has one direction per
reflection, so one or two angles. The bank covers 20 to 75 degrees, so there is
room to tell them apart, and the detector's coverage cannot fake the answer.

| band | events | voxels lit | voxels holding 90 % | 2theta bins occupied |
|---|---|---|---|---|
| run 1, d = 1.2052 A | 284 333 | 41 725 | 18 940 | 7 of 12 |
| run 1, d = 1.1775 A | 163 880 | 39 649 | 23 287 | 7 of 12 |
| run 2, d = 1.1045 A | 85 239 | 32 706 | 24 183 | 7 of 12 |
| run 2, d = 1.2847 A | 146 678 | 44 787 | 30 120 | 8 of 12 |

A reflection from a crystal with the nominal 10 arcmin mosaic makes a spot of
0.17 degrees - a few voxels, at one angle. Tens of thousands of voxels across
the whole angular range would need a mosaic of tens of degrees. These are rings.

### 15.4 Why: the crystal has no lattice vectors

From the component dump of `0120_sampleMantid` (`Single_crystal`):

    ax = ay = az = bx = by = bz = cx = cy = cz = 0
    aa = bb = cc = 0
    powder      = 0
    mosaic      = sample_mosaicity   (default 10 arcmin)
    reflections = fe4o5.hkl
    barns       = 0

The McStas documentation for Single_crystal is explicit: those nine numbers are
the unit cell vectors, and "if all are left at zero, the component will not
function properly for coherent scattering, as the crystal structure definition
would be incomplete". The cell magnitudes can be read from the file header,
which cif2hkl does write - and that is why the d-spacings come out right - but
the **orientation** lives only in ax..cz, and it was never given.

So the sample is not a powder by request (`powder = 0`); it is a single crystal
whose orientation was left undefined, and what comes out behaves like one.

### 15.5 The fix

Set the nine cell vectors in the instrument. Fe4O5 is orthorhombic, so with the
crystal axes along the component axes:

    ax = 2.89060   ay = 0         az = 0
    bx = 0         by = 9.80240   bz = 0
    cx = 0         cy = 0         cz = 12.58040

in Angstrom. The goniometer arms then rotate that crystal as intended.

Worth fixing in the same pass: **`barns = 0`**. cif2hkl writes |F|^2 in barns
(its header says so), and Single_crystal reads fm^2 unless `barns = 1`, so the
scattering strength is currently out by a factor of 100. It does not move any
peak, but it does set the intensities.

### 15.6 Ground truth for the goniometer

`mcstas_orientation.py` reads the component rotations, which are stored as
numbers rather than expressions:

| | sample rotation |
|---|---|
| fe4o5_1 | 90 deg about -y |
| fe4o5_2 | 0 deg |
| relative | **90 deg about +y, the vertical** |

So the two runs are genuinely two orientations, 90 degrees apart about the
vertical. Once the cell vectors are set and the runs re-simulated, stage `axis`
of `sx_magic.py` must return that 90 degrees about (0, 1, 0). That is now a test
with a known answer, which is the most useful kind.

Also recorded from the same dump: detector A gamma = 10 deg, detector B gamma =
5 deg, sample at z = 154.4973 m, source at z = -4.8997 m.

### 15.7 Where this leaves the project

The Mantid chain is finished and tested as far as a ring pattern can test it,
which is further than the Ge powder went: geometry, ids, flight path, time
origin, wavelength band and now the absolute scale of Q all check out. The
angular part remains untested, and cannot be tested until a simulation produces
a real single crystal.

The request to the simulation side is now precise: **set ax..cz (and barns = 1),
re-run the two orientations, then extend to the omega scan and the vanadium of
section 0**. Everything downstream is written and waiting.

---

## 16. The IDF now describes where the neutron is captured (24 Sep 2026)

Section 14.5 left a known 0.240 deg offset: Mantid placed each event at the
centre of a gas voxel, while the capture happened on the boron layer beside it.
`MAGIC.py --pair-planes` removes it.

### 16.1 The rule, checked rather than assumed

Along a row of either bank the angular step alternates - short inside a pair,
longer from one boron layer to the next:

| bank | step inside a pair | step between pairs | sum | delta_gamma_vs |
|---|---|---|---|---|
| A | 0.4827 deg | 0.5673 deg | 1.0500 deg | 1.05 deg |
| B | 0.4551 deg | 0.4849 deg | 0.9400 deg | 0.94 deg |

The sums match `delta_gamma_vs` of each bank in voxelization.py exactly. The
midpoints of the short-step pairs reproduce that model's boron planes to
**0.033 deg in bank A** and **0.002 deg in bank B**, with zero scatter in both.
So the pairing is (0,1), (2,3), ... and the plane is the midpoint. The code
detects this from the positions rather than hard-coding it, and says what it
found.

### 16.2 What it does

    magic_detector_a   boron planes: pairs start at index 0,
                       step inside 0.0085 m, between 0.0100 m
                       491520 voxels moved by a median 0.0054 m = 0.240 deg
    magic_detector_b   131072 voxels moved by a median 0.0052 m = 0.232 deg

Heights and radii are untouched; only the azimuth inside each pair changes. The
491 520 voxels of bank A now occupy 245 760 distinct positions, two detector ids
per boron plane - which is what the detector is.

In Q that is 0.015 A^-1 at 1.75 A and 0.042 A^-1 at 0.62 A. Both were already
inside the indexing budget of 0.060 A^-1, so this is not a repair; it is the
instrument description matching how a neutron is actually recorded. It also
matters for real MAGiC data, not only for simulation.

### 16.3 How to use it

    python3 MAGIC.py --nxs <file> --out MAGiC_Definition.xml --pair-planes

or, in the converter, `mcstas_to_nexus_v3.py ... --build-idf MAGiC_Definition.xml
--pair-planes`.

Off by default on purpose, so that an IDF with and without it can be compared on
the same data. Once the single-crystal runs confirm it changes nothing for the
worse, it should become the default - and the argument for it should go to the
instrument team, because the same question applies to whatever geometry DMSC
ships with real data.

---

## 17. Batch conversion of a scan (24 Sep 2026)

`batch_convert.py` converts a whole goniometer scan in one call. It is not only
a loop: three things found while working through the two Fe4O5 runs are fixed
here, because a scan is where they begin to hurt.

### 17.1 The goniometer angle now reaches the file

Section 13.7 recorded that `sample_stick_rotation` sits in the CODA template as
an empty NXpositioner and the converter never fills it, so `SetGoniometer` has
to be told the angle by hand. But the angle **is** in the McStas file: component
rotations are stored as numbers, not as expressions - which is what
`mcstas_orientation.py` exploited.

So the batch converter reads the sample rotation of each run, turns it into an
omega and writes it into the output as a log with units. After that

    SetGoniometer(Workspace=ws, Axis0="sample_stick_rotation,0,1,0,1")

works, which is how a real CODA run will be handled. `sx_magic.py` now uses the
log when it is present and falls back to identity when it is not, saying which
it did.

The extraction is checked, not assumed. For a pure rotation about the vertical,
R = [[c, 0, s], [0, 1, 0], [-s, 0, c]], so omega = atan2(R02, R00); the script
then rebuilds that matrix and reports the residual. On the two Fe4O5 runs:

| run | omega | residual | verdict |
|---|---|---|---|
| fe4o5_1 | -90.000 deg | 4e-23 | pure rotation about the vertical |
| fe4o5_2 | +0.000 deg | 0 | pure rotation about the vertical |
| difference | **+90.000 deg** | | matches mcstas_orientation.py |

A rotation about chi comes back with a residual of 0.296 and is flagged, because
one angle is then not enough and SetGoniometer needs three axes.

### 17.2 Each run is now a separate run

`start_time` and `end_time` came from the template, so a whole scan looked like
one run repeated. Mantid keys peaks by run number, so a scan needs its files to
be distinguishable. Each output now gets its own run number and its own start
time, spaced by the run duration.

### 17.3 The IDF is built once

It is identical for every run, so it is built from the first conversion and
embedded in the rest - with `--pair-planes` passed through when wanted.

### 17.4 Use

    conda run -n py python batch_convert.py \
        --mcstas 'fe4o5_*.h5' \
        --template coda_magic_999999_00016485.hdf \
        --geometry mccode_v2_geometry.npz \
        --events-a 10000000 --tof-window 21,71 --pulses 1100 \
        --pair-planes

`--dry-run` reads and prints every angle without converting anything: on a scan
of forty files that is the cheapest way to find out that the angles are wrong
before spending an hour. One failed run is reported and the rest continue.

---

## 18. Powder reduction, and what it says about the resolution (24 Sep 2026)

`powder_magic.py`: stages `focus`, `lines`, `resolution`, `normalise`. Run on
`powder_Ge.nxs` (16.6 M events, 7.9 M inside the band) with `vanadium.nxs`.

### 18.1 The measurement

Focusing converts each voxel to d with its own L2 and 2theta before summing, so
the focused pattern is where the geometry shows up. Two groupings are made: the
whole of bank A into one spectrum, and 5-degree slices in 2theta (12 of them).

Nothing is discovered: the Ge line positions are known, and each is measured in
a window by moments and half-maximum width. Discovery was tried first and was a
mistake - see 18.3.

### 18.2 The result: the resolution is the source pulse

| line | expected d | centroid | error | Delta d / d | contrast |
|---|---|---|---|---|---|
| 111 | 3.2664 | 3.2520 | -0.44 % | 0.0491 | 45 |
| 022 | 2.0002 | 1.9984 | -0.09 % | 0.0490 | 12 |
| 113 | 1.7058 | 1.7099 | +0.24 % | 0.0498 | 13 |

**Delta d / d is 4.9 %, the same for all three.** Turned into a time -
Delta t = (Delta d / d) * t, with t = L * lambda / 3956 and lambda = 2 d sin th:

| line | 2theta where it is seen | lambda | t | Delta t |
|---|---|---|---|---|
| 111 | ~22.6 deg | 1.28 A | 51.9 ms | 2.5 ms |
| 022 | ~35 deg | 1.20 A | 48.6 ms | 2.35 ms |
| 113 | ~45 deg | 1.31 A | 52.9 ms | 2.6 ms |

One constant time of about 2.5 ms, independent of d and of angle. **That is the
ESS pulse length (2.86 ms).** The simulation ran without effective pulse shaping,
and the resolution is set by the source and nothing else.

Two consequences.

**The angular term is invisible.** The voxel size contributes 0.5 to 1.0 deg,
which is under 1 % in d - a twentieth of what is being measured. The powder data
cannot test the angular geometry either. To do that the choppers have to shape
the pulse; the McStas instrument has them (psc1, psc2, sc, bc), and `PSC_nu` is
an instrument parameter.

**Only three Ge lines are resolved.** At 4.9 % width, everything below about
1.5 A overlaps its neighbours. The line profile is strongly asymmetric - a slow
rise to a plateau, the long-pulse shape - so the centroid is not the Bragg
position and the -0.4 to +0.2 % scatter above should not be read as a t0 error
until the profile is modelled.

### 18.3 Three ways of measuring a line width, two of them wrong

Kept because each looked right until its output was examined.

1. **Discover peaks, fit Gaussians.** Found 205 "lines" in a pattern with eight,
   because the threshold came from the median step size rather than from
   sqrt(counts). With the threshold fixed it still split the Ge (111) into three
   lines at 3.2058, 3.2494 and 3.2938 A - a Gaussian cannot fit a flat top.
2. **Measure known lines in a narrow window.** The window was +-3.5 % and the
   lines are 4.9 % wide, so the half maximum was never crossed inside it and the
   width came back as the window edge - 0.0417 - while lines outside their
   slice's wavelength range returned noise spikes at 0.0013. The same reflection
   appeared at both values in neighbouring slices.
3. **Measure known lines, window wider than the line, contrast cut, and only
   where the band allows.** Delta d / d = 0.0491, 0.0490, 0.0498 for the three
   lines - consistent to 2 %.

The filter that mattered in (3) is the simplest one: lambda = 2 d sin(theta), so
each 2theta slice only sees part of the pattern, and asking for a line outside
that range measures background.

### 18.4 Normalisation

`normalise` divides the focused sample by the focused vanadium. Vanadium is
incoherent, so this removes the incident spectrum, the solid angle and the
detector efficiency together. Absorption in either sample and the vanadium's own
Debye-Waller fall-off are not removed and will matter if the intensities are
ever used quantitatively.

### 18.5 What to ask the simulation side

Both the single-crystal and the powder paths now converge on the same request:
re-run with the instrument configured as it will actually be used.

* **the crystal**: set `ax..cz` (and `barns = 1`) - section 15.5;
* **the pulse**: choose `PSC_nu` so the pulse is shaped. At 4.9 % nothing about
  the angular geometry can be tested, and no Rietveld refinement of Ge below
  1.5 A is possible either.

---

## 19. The angular budget, measured (24 Sep 2026)

Sections 16 and 18 both quoted "the voxels are 0.5 to 1.0 deg on their own".
That was wrong by five to ten times, and Iurii caught it: only one face of the
voxel is used, so the angle the detector subtends should be smaller. It is.

The mistake was taking the voxel's bounding box, dividing by the distance, and
forgetting two things - the projection onto 2theta, and the 1/sqrt(12) of a
uniform distribution inside a bin.

### 19.1 What the mesh actually says

2theta step between neighbouring voxels of bank A:

| direction | step in 2theta |
|---|---|
| inside a boron pair | 0.4541 deg |
| between boron pairs | 0.5210 deg |
| along the anode (vertical) | 0.0941 deg (5-95 %: 0.009 - 0.319) |
| along the cathode (depth) | 0.0502 deg |

Neighbour spacing: 17.0 mm in depth, 9.5 mm vertically, 11.6 mm along the row.

### 19.2 The budget

| source | contribution to 2theta, RMS |
|---|---|
| along the row - **the position is the boron plane** | ~0 |
| anode, 0.0941 / sqrt(12) | 0.027 deg |
| cathode, 0.0502 / sqrt(12) | 0.015 deg |
| 4 mm sample sphere, R/sqrt(5) at 1.26 m | 0.081 deg |
| **total** | **~0.10 deg RMS, 0.23 deg FWHM** |

The detector is not the limit - the sample is.

**On the three boron layers.** The question was whether the neutron crossing
about three layers before capture adds to this. From the geometry file alone it
cannot be settled: if the cathode index says which layer absorbed it, there is
no uncertainty, only the 0.05 deg quantisation. If the depth is ambiguous over
three layers, the term grows to 3 x 0.0502 / sqrt(12) = 0.043 deg - still half
the sample's contribution. Either way it does not change the total much. Whether
the electronics resolve individual layers is a question for the instrument team.

### 19.3 The consequence: boron planes are now the default

Using voxel centres instead of the shared plane puts every event 0.227 deg off,
with the sign alternating inside a pair - an RMS of 0.227 deg against an
intrinsic 0.10 deg. It is not the small residual section 16.5 called it: **it is
the largest single angular term, more than doubling the total.**

`MAGIC.py` and `mcstas_to_nexus_v3.py` now use boron planes by default;
`--no-pair-planes` restores voxel centres for comparison.

### 19.4 And the pulse conclusion is weaker than stated

Section 18.2 said the resolution is set by the source pulse. The median time
width of 2.48 ms next to the ESS pulse of 2.86 ms is suggestive, but the data do
not separate two different hypotheses:

* **constant Delta t** - then Delta d / d = Delta t / t should change by a factor
  of two over the accessible band, since lambda runs from 0.78 to 1.56 A;
* **constant Delta d / d** - the widths measured are 0.042 to 0.055, which
  barely move.

The cleanest test available is one line at two angles. The Ge (111) is seen at
22.6 and 27.6 deg with lambda = 1.28 and 1.558 A. Constant Delta t predicts
0.0513 -> 0.0421; constant Delta d / d predicts 0.0513 -> 0.0513. Measured:
0.0443 - between them, nearer the first. Suggestive, not conclusive, and with
three resolved lines it will not become conclusive.

The script now says this instead of asserting the pulse.

---

## 20. Correction: the Fe4O5 runs ARE a single crystal (24 Sep 2026)

Sections 15 and 18 concluded the sample scattered as a powder. That is wrong.
Iurii indexed the Bragg peaks with his own scripts, and the saved peak list
agrees: with the reciprocal axes of Fe4O5 and the orientation matrix at
identity, taking h = Qx/a*, k = Qy/b*, l = Qz/c*,

| run | peaks with all three indices within 0.15 of an integer | by chance |
|---|---|---|
| fe4o5_1 | **17.0 %** | 2.5 % |
| fe4o5_2 | **12.0 %** | 2.9 % |

Seven times chance. The reflections are on a lattice.

### 20.1 Why the ring test lied

The test that produced the wrong answer took a band of +-1 % in d and asked at
which scattering angles its events arrived, expecting "one or two" from a
crystal and "all of them" from a powder. It got "all of them".

The powder work done afterwards explains it: **the resolution here is
Delta d / d = 5 %**, five times wider than the band. Any 1 % window therefore
collects the tails of many different reflections from all over the detector, and
answers "all angles" whatever the sample is. The test assumed a resolution it
never checked, in a project where the resolution had not yet been measured.

Three tests in this project have now failed the same way - by reading a
distribution without first asking what the instrument could have produced. The
azimuth test (section 15.2) forgot the bank's 60-degree coverage; the width test
(section 18.3) used a window narrower than the line; this one used a band
narrower than the resolution. Worth stating as a rule for the course material:
**before interpreting a spread, compute the spread the apparatus imposes.**

### 20.2 Why Mantid could not find the UB

Not because the peaks are bad, but because five peaks in six are background.
`FindUBUsingLatticeParameters` has to find the cell and the orientation at once
in that list, which is a hard search, and restricting it to the strongest peaks
made it worse - the strongest are the most background-like, since FindPeaksMD
ranks by density.

The orientation does not have to be searched for. The Single_crystal component
was given no cell vectors, so the crystal axes lie along the component axes, and
each run's sample rotation is recorded in the file. Stage `knownub` of
`sx_magic.py` sets UB = B directly, tries all six assignments of a, b, c to the
Cartesian axes, and lets `IndexPeaks` check rather than search. `q_projections.py`
shows the same thing as a picture: Q-space projections and thin slabs with the
expected reciprocal lattice drawn on them.

### 20.3 What this changes upstream

Section 15.4 blamed the missing `ax..cz` for making the sample behave as a
powder. It did not - the component clearly produced a proper single crystal.
What the missing vectors do is leave the ORIENTATION to a default convention
that is not recorded anywhere in the output, which is why the axis order has to
be found by trying all six. Setting them explicitly is still worth doing, for
that reason rather than the one given before. `barns = 1` stands on its own.

---

## 21. Why IndexPeaks really failed: the peak positions were on a grid (24 Sep 2026)

The Q-space projections settle the sample question by eye - the Qy-Qz panel of
both runs shows a regular array of discrete spots. Single crystal, no argument.
They also uncovered the reason the UB search kept failing, which is not the one
given in section 20.2.

### 21.1 The finding

Clustering the difference vectors between peak positions gives, for both runs,
vectors whose components are multiples of about **0.065 A^-1**. That is the MD
box: with `MinValues/MaxValues` at +-20.27 and the default splitting, the box at
the deepest level is 40.54 / 5^4 = 0.0649 A^-1, and `FindPeaksMD` reports the
centre of a box, not of a peak.

So every peak position carried a quantisation of 0.065 A^-1 - **13 % of
c* = 0.4994**, an uncertainty of +-0.032 A^-1 or +-0.065 in l. The indexing
tolerance is 0.12. The positions were smeared over half the tolerance before
IndexPeaks ever saw them.

The lattice was visible underneath even so: in fe4o5_1 the difference vector
(-0.059, +0.003, +0.497), length 0.5001, appears 20 times against a random
control of 5 - that is c* to one part in five hundred.

### 21.2 The fix

`CentroidPeaksMD` with a radius of 0.15 A^-1 - larger than the box, smaller than
the shortest reciprocal vector - refines each peak to the centroid of the events
around it. It is stage 5 of the ORNL workflow in section 5 of this plan, and it
should have been used from the start. `sx_magic.py` now runs it inside the
`peaks` stage and reports how far the peaks moved and what fraction of their
components still sit on the 0.0649 grid.

### 21.3 Two more self-inflicted artefacts, same week

Both found by measuring a property of the analysis instead of the data.

* **Spot detection in 2D.** Non-maximum suppression with a 3-bin exclusion
  radius forces every detected maximum at least 4 bins from its neighbour, so
  all difference vectors came out multiples of 4 bins = 0.267 A^-1. Fixed by
  refining each spot to sub-bin by its centroid.
* **The comb scan over a binned profile.** With 240 bins over +-8 A^-1 the bin
  is 0.0667 A^-1, and the "preferred" spacings it reported - 0.268, 0.336,
  0.532 - are 4, 5 and 8 bins. A period commensurate with the binning scores
  well whatever the data do.

Together with the three of section 20.1, that is five results in this project
produced by the apparatus rather than the sample - three by the instrument, two
by the analysis. The rule generalises: **before believing a spacing, check it is
not the spacing of something you built.**

---

## 22. The orientation is settled; the peak list is the bottleneck (24 Sep 2026)

### 22.1 What `knownub` and `centroid` gave

`CentroidPeaksMD` at radius 0.15 A^-1 moved the peaks by a median 0.011 A^-1 and
cut the share of components still sitting on the 0.0649 MD grid from 60 % to
29 %. Setting UB = B directly and letting IndexPeaks check rather than search:

| run | best axis order | indexed | runners-up |
|---|---|---|---|
| fe4o5_1 | a, b, c along x, y, z | **46 of 610** | 18, 18, 16, 15, 12 |
| fe4o5_2 | c, b, a along x, y, z | 27 of 758 | 22, 15, 14, 12, 12 |

fe4o5_1 prefers the identity by a factor of two and a half. fe4o5_2 prefers the
x-z swap - which is exactly the 90-degree rotation about the vertical that
`mcstas_orientation.py` read out of the McStas files. The two runs agree with
each other and with the simulation.

A search over orientations confirms it: scanning +-12 degrees about all three
axes in 1.5-degree steps, the best rotation for fe4o5_1 is **exactly zero**, and
for fe4o5_2 it is (-3, 0, +1.5) degrees with the swap. The orientation is right.

### 22.2 So why only 9 %

Not the orientation, and not the resolution either. Decomposing each peak's
distance to the nearest lattice point into radial and transverse gives medians
of 0.41 and 0.33 A^-1 for fe4o5_1 - and for a point placed at random in a
lattice of spacings 2.17, 0.64, 0.50 the expected distance is about 0.57. Most
of the peaks are simply not on the lattice.

**About nine peaks in ten are background.** FindPeaksMD ranks MD boxes by
density, and on data with a large diffuse component the densest boxes are not
reflections. Lowering the threshold adds noise; raising it removes real peaks
with it, which is why restricting the search to the strongest peaks made
indexing worse rather than better.

### 22.3 The way out: predict, do not search

With the UB known there is nothing to search for. Stage `predict` of
`sx_magic.py`:

1. sets UB from the axis order above,
2. `PredictPeaks` with `ReflectionCondition="C-face centred"` - Fe4O5 is Cmcm,
   so h + k even; Ge was all-face centred and that condition does not carry over,
3. `CentroidPeaksMD` moves each predicted peak to where the intensity is,
4. reports the shift, split into radial and transverse.

That last number is what this project has been trying to measure all along. The
radial shift is the resolution, which we know is poor. **The transverse shift is
the geometry** - how far the reflections sit from where `MAGiC_Definition.xml`
says they should be, measured in the direction the pulse width does not smear.
It is the angular test that the powder could not provide and that the ring test
got wrong twice.

---

## 23. The goniometer angle, measured from the data (24 Sep 2026)

The Q-space pictures showed fe4o5_1's reflections sitting on the reciprocal
lattice and fe4o5_2's not, which looked like the 90-degree rotation having gone
in about the wrong axis. It had not. The fault was in section 22: stage
`knownub` searched over axis PERMUTATIONS, and a 90-degree rotation about y is a
permutation **and** a sign change. Without the signs the best permutation for
fe4o5_2 scored 27 peaks where the true rotation scores 44.

Scanning omega continuously, with the lattice known and the axis taken as
vertical:

| run | best omega | indexed |
|---|---|---|
| fe4o5_1 | **+0.5 deg** | 57 of 610 (9.3 %) |
| fe4o5_2 | **+89.0 deg** | 44 of 758 (5.8 %) |

The difference is **88.5 degrees about the vertical** - the rotation the
simulation was given, about the axis it was given about. The goniometer
convention is confirmed: `Axis0="omega,0,1,0,1"`.

### 23.1 One discrepancy to settle

The McStas component rotations say it is **fe4o5_1** that carries the 90 degrees
and fe4o5_2 that sits at zero. The data say the opposite. One of the two labels
is inverted - either the `Rotation` dataset means the inverse of what
`mcstas_orientation.py` assumes, or the two runs were written with their angles
swapped.

With two files it does not matter: the rotation between them is right either
way. With a scan of forty it would quietly ruin the whole set, since every file
would be reduced at the wrong angle. Worth resolving before the scan is run, by
simulating one crystal at a known, deliberately asymmetric angle - say 37 degrees
- and seeing which way it comes out.

### 23.2 What changed in the code

`sx_magic.py` gains stage `omega`, which finds each run's rotation from its own
peak list and caches it in `sx_peaks/omega.json`. Stage `predict` now uses it:
the goniometer carries the orientation and the UB carries only the cell, which is
what the two are for - and it means one UB serves every run of a scan, as it
should.

Run `omega` on every file of a real scan as a check: the angles it recovers
should match the ones that were set, in order and in sign.

---

## 24. Reflections drift off their nodes with index: which scale is wrong (24 Sep 2026)

With the goniometer angles applied, both runs put their reflections on the
reciprocal lattice - but the fit worsens as the Miller indices grow. That is a
scale error, and the three candidates are separable because they depend on
different things.

| cause | signature |
|---|---|
| cell edge wrong | along one axis, growing with that axis's index, same at every wavelength |
| flight path wrong | radial, the same fraction at every wavelength |
| t0 wrong | radial, fraction going as 1 / lambda |

Writing the measured radial scale as

    |Q|meas / |Q|node = 1 - dL/L - (dt * 3956 / L) / lambda

a straight line in 1/lambda separates the last two: the intercept gives the
flight path, the slope gives t0. Checked against synthetic data with known
offsets, it recovers dL to a millimetre and dt to a microsecond.

### 24.1 A first look, and why it is not yet trustworthy

Run on the peak lists with a loose 0.25 tolerance:

| | fe4o5_1 | fe4o5_2 |
|---|---|---|
| a | +1.76 % | +3.00 % |
| b | +1.32 % | +0.92 % |
| c | -0.53 % | -0.66 % |
| radial scale | 0.980 | 0.994 |

`c` is consistent between the runs, `a` is not - 1.76 against 3.00 for the same
crystal. The reason is arithmetic rather than physical: a* = 2.174 A^-1 is large,
so inside the wavelength band h barely reaches 1 or 2 and there is nothing to fit
a slope to, while c* = 0.4994 lets l run past 10. On top of that, at a tolerance
of 0.25 the nearest node is often the wrong node, which biases the slope.

**An axis whose index never exceeds 2 cannot be measured this way.** That is a
property of the cell against the band, not something better analysis fixes.

### 24.2 Where the measurement belongs

In stage `predict`, where each peak's reflection is known by construction rather
than guessed from proximity. `scale_analysis` now runs there and reports the
flight-path and t0 corrections with their scatter, then the per-axis cell scales
with the radial part already removed, and says for each axis how far the indices
actually reached - so an unmeasurable axis declares itself instead of returning
a number.

---

## 25. The chain closes: predicted reflections find their intensity (24 Sep 2026)

Stage `predict` run with the measured goniometer angles:

| | fe4o5_1 | fe4o5_2 |
|---|---|---|
| reflections predicted on the bank | 67 of 594 allowed | 59 of 580 |
| of those, found intensity | **54 (81 %)** | **51 (86 %)** |
| total shift from prediction | 0.087 A^-1 | 0.098 A^-1 |
| radial (the resolution) | 0.062 (dd/d 0.010) | 0.048 (dd/d 0.006) |
| transverse (the geometry) | 0.060 = **0.58 deg** | 0.075 = **0.65 deg** |

Four fifths of the reflections the lattice says should be there, are there, where
the instrument file says they should be, to within a fraction of a degree. That
is the first end-to-end confirmation of the whole chain - geometry, detector ids,
flight path, time origin, band, orientation - on a single crystal.

### 25.1 The transverse number is an upper bound, not a measurement

Omega was found by a scan in half-degree steps, so it is known to +-0.5 deg. At
|Q| = 5 A^-1 half a degree is 0.044 A^-1 of transverse shift on its own, against
the 0.060 and 0.075 measured. **Most of what is labelled geometry here may be
the angle.**

Stage `refine` therefore runs `FindUBUsingIndexedPeaks` on the predicted
reflections - whose indices are known by construction, not by proximity - and
refines the cell and the orientation together. What survives that is the part
neither can absorb, and only that deserves to be called the instrument. It is to
be compared with the 0.10 deg RMS of section 19.

### 25.2 The scale analysis is not yet conditioned

| | fe4o5_1 | fe4o5_2 |
|---|---|---|
| flight path | +0.58 m | -1.44 m |
| t0 | +0.24 ms | +0.45 ms |
| a | +0.03 % (|h| <= 3) | -0.02 % (|h| <= 2) |
| b | +1.50 % (|k| <= 8) | +2.45 % (|k| <= 9) |
| c | +1.59 % (|l| <= 10) | +1.45 % (|l| <= 15) |

The flight path comes out +0.58 m in one run and -1.44 m in the other, which is
the separation failing rather than the instrument moving: over a band of 0.63 to
1.58 A the lever arm in 1/lambda is short, and with a scatter of 0.009 on the
ratio the intercept and the slope trade against each other freely.

`a` is reassuring but weakly determined - h never passes 3. `c` is consistent at
about +1.5 % in both runs, `b` less so. Since the per-axis slopes are taken after
removing a radial scale that is itself poorly determined, they inherit its
uncertainty; the joint refinement in 25.1 is the right way to get the cell, not
this sequential one.

## 26. The error is vertical, and it is in the detector

`refine` let the cell and the orientation absorb whatever they could. What came
out:

| axis | fe4o5_1 | fe4o5_2 | error on the fit |
|---|---|---|---|
| a | +0.28 % | -0.44 % | 0.10 %, 0.22 % |
| b | +2.28 % | +2.12 % | 0.24 %, 0.30 % |
| c | +0.63 % | +0.29 % | 0.15 %, 0.14 % |

Taking out the common scale (the badly conditioned flight-path/t0 term, which
the joint refinement is free to absorb), the shape that is left is
a -0.8 / -1.1 %, **b +1.2 / +1.5 %**, c -0.4 / -0.4 %.

b is not a property of the crystal. The goniometer turns about y and the B
matrix puts b* along y, so b* is vertical in the laboratory in BOTH runs, while
a* and c* trade places. An error that survives a 90-degree rotation of the
crystal and keeps its sign at eight standard deviations is an error in the
vertical coordinate of the detector.

The cell is not in doubt: `fe4o5.hkl`, which the simulation read, has
`CELL 2.89060 9.80240 12.58040 90 90 90` in its header.

### Where a vertical scale error can come from

The two descriptions of bank A disagree in exactly this direction. Comparing
`voxelization.py` (what McStas used) with the `detector_faces` mesh (what
`MAGiC_Definition.xml` is built from), over all 491520 voxels:

```
y_mesh = 0.96953 * y_analytic + 0.01863      residual rms 13.8 mm, max 49 mm
rho_mesh = 1.00571 * rho_analytic - 0.00545  residual rms  0.4 mm
out-of-plane angle: mesh = 0.97295 * analytic + 0.788 deg   rms 0.567 deg
```

The horizontal radius agrees to 0.4 mm. The vertical does not: a 3 % slope and
a 19 mm offset. The reason is known - the analytic model divides a segment
evenly in HEIGHT, the mesh divides it close to evenly in ANGLE; they agree at
both ends of a segment and part company by up to 49 mm in the middle. A
straight line through a bow reads as a scale.

`--assign-by-position` should remove this: an event is given the mesh voxel
nearest its McStas position, so Mantid's y should be within half a voxel
(6.5 mm) of the truth, at random rather than systematically. That it has not
been removed is the thing to check.

### Stage `geometry`

Fitting b is the wrong way to measure an instrument: the cell is an input to the
simulation and is known exactly. So stage `geometry` holds the cell at the
`fe4o5.hkl` values and asks instead which instrument parameter would put the
reflections where they are. Five candidates, each a known derivative of Q:

| parameter | dQ |
|---|---|
| flight path dL | Q (dL / L), along Q |
| time offset dt0 | Q dt / (252.7784 L lambda), along Q |
| vertical scale, y -> y(1+e) | k u_y (y_hat - u u_y) |
| vertical offset, y -> y+d | k (y_hat - u u_y) / L2 |
| detector yaw about y | k (y_hat x u) |

A crystal misorientation also moves reflections sideways, so the rotation is
fitted at the same time and the two are iterated: what the orientation can
explain is not charged to the instrument. The first two terms are what stage
`predict` called resolution, the last three what it called geometry.

The output is in instrument units - metres, microseconds, millimetres, degrees -
and the vertical scale is converted back into the b it would produce, so it can
be held against the +2.2 % above. If the two agree, the chain is understood end
to end.

## 27. Found: the two files were converted without `--assign-by-position`

Stage `geometry` holds the cell at the `fe4o5.hkl` values and asks which
instrument parameter would put the reflections where they are. Both runs:

| parameter | fe4o5_1 | fe4o5_2 | moves a reflection by |
|---|---|---|---|
| flight path dL | +1.43 m | +1.94 m | 0.056 / 0.077 A^-1 |
| time offset dt0 | -334 us | -316 us | 0.064 / 0.063 A^-1 |
| **vertical scale** | **+2.52 %** | **+2.67 %** | 0.046 / 0.047 A^-1 |
| vertical offset | +2.9 mm | +0.2 mm | 0.017 / 0.001 A^-1 |
| detector yaw | +0.40 deg | +0.25 deg | 0.051 / 0.032 A^-1 |

The vertical scale repeats to 0.15 % between two runs 90 degrees apart. Nothing
about the crystal survives that rotation, so it is the instrument file.

A sign to be careful with: Mantid's peak Q is **k_i - k_f**, not k_f - k_i.
Every derivative that goes through the detector direction carries a minus sign
because of it, and the first version of this stage had it the wrong way round -
same magnitude, opposite conclusion about which way to move the detector.

### Three independent routes, one number

| route | vertical error |
|---|---|
| b from `refine`, both runs | +2.28 %, +2.12 % |
| stage `geometry`, both runs | +2.52 %, +2.67 % |
| mesh vs `voxelization.py`, all 491520 voxels | +3.16 % |

The last one is not a measurement of the data at all - it is a comparison of two
files - and it lands on the same number.

### Which conversion produced it

Simulating the assignment on 4000 voxels: give each analytic position the mesh
voxel nearest to it, then compare the vertical coordinates.

```
with --assign-by-position : y = 0.99937 * y_true - 0.5 mm, rms 3.1 mm, max 12.7 mm
using the analytic id      : y = 0.96838 * y_true + 18.5 mm, median 29 mm, max 59 mm
```

Only 16 % of voxels keep their anode index - in the middle of a segment the two
models are several anodes apart - but the POSITION survives to 3 mm, which is
what matters. So `--assign-by-position` removes the vertical error almost
completely, and the 2.5 % measured in the data says plainly that
`fe4o5_1.nxs` and `fe4o5_2.nxs` were converted without it.

### The prediction

Re-converting with the geometry and re-running `geometry` should move the
vertical scale from 2.5 % to about 0.06 %, bring b back to within 0.1 % of
9.80240, and drop the transverse residual towards the 0.10 deg RMS of section
19. If it does not, the vertical error is in the instrument file itself and not
in the conversion, and that is a question for DMSC: `voxelization.py` divides a
segment evenly in height, the CODA mesh divides it evenly in angle, and they
cannot both be the detector.

### Still not conditioned

dL and dt0 remain degenerate: +1.4 m with -334 us, and +1.9 m with -316 us,
are two ways of writing almost the same correction over a band of 0.63 to
1.58 A. Their effects very nearly cancel. Separating them needs a longer lever
in 1/lambda - which is the shaped pulse (PSC_nu) already asked for.

## 28. The conversion was not the cause

`--assign-by-position` was already in use. Re-converting both runs with it
explicitly and re-running `geometry` reproduced every number to the last digit -
+25189.0540 ppm, 0.0864 -> 0.0499 - which can only happen if the detector ids
were the same before and after. The section 27 prediction was falsifiable and
was falsified.

The conversion log makes it plain how well the geometry already agrees:

```
assigned by position: 10000000 events,
   distance to the voxel centre median 0.0058 m, 90 % below 0.0085 m
```

Each McStas impact point sits 5.8 mm from the mesh voxel it is given. A 2.5 %
vertical scale is 25 mm at the bottom of bank A. A discrepancy of that size is
not present in the positions, so it is not coming from the geometry.

### What the vertical term might be instead

`CentroidPeaksMD` averages the intensity inside a sphere. Near the edge of the
bank part of that sphere contains no data, so the centroid is pulled inwards.
Bank A reaches from y = -0.97 m to +0.41 m - the vertical coverage is lopsided,
and a pull towards its middle is, to first order, indistinguishable from a
vertical scale. The sign fits: the fit says the measured |Q_y| is too small,
which is a pull towards the horizontal plane.

Two tests, both in stage `sensitivity`:

1. **Residual against the out-of-plane angle**, in five bins. A geometric scale
   is linear in u_y all the way across the bank. A clipped centroid only bites
   where the data run out.
2. **The same decomposition at six centroid radii**, 0.08 to 0.22 A^-1. A
   number that changes when you change how you measured it is not a property of
   the instrument.

    python3 sx_magic.py sensitivity

## 29. The geometric chain is verified, and the error is still there

Stage `idf` compares the instrument file Mantid actually loads with the mesh the
events are placed on, voxel by voxel, all 491520 of them:

```
matched 491520 of 491520 bank A voxels
y  (vertical)             idf = 1.00000 * npz -0.00000   rms 0.0000 m
rho (horizontal radius)   idf = 0.99998 * npz +0.00001   rms 0.0004 m
|idf - npz| per voxel: median 0.0054 m, max 0.0066 m
```

The only difference is the 5.4 mm boron-plane shift, which is horizontal by
construction. So the chain is now checked end to end in the vertical:

| link | agreement |
|---|---|
| McStas impact point -> npz mesh voxel | 5.8 mm median |
| npz mesh voxel -> instrument file | 0.0 mm in y, exactly |

Nowhere in that chain is there room for 25 mm.

### The centroid is not the explanation either

Stage `sensitivity` runs the whole decomposition at six centroid radii:

| radius | 0.08 | 0.10 | 0.13 | 0.15 | 0.18 | 0.22 |
|---|---|---|---|---|---|---|
| vertical %, fe4o5_1 | 1.93 | 1.96 | 2.17 | 2.52 | 1.67 | 2.74 |
| vertical %, fe4o5_2 | 1.02 | 1.94 | 2.26 | 2.67 | 2.80 | 2.47 |
| dL [m], fe4o5_1 | 1.61 | 2.19 | 1.55 | 1.44 | 1.79 | 2.77 |
| dL [m], fe4o5_2 | -0.20 | 0.43 | 1.65 | 1.94 | 2.06 | 3.53 |

The vertical term holds near +2.2 % over a factor of three in radius, with
scatter of about 0.6. Edge clipping would fade as the radius shrinks; at 0.08 it
is still 1.9 %. Meanwhile dL wanders from -0.2 m to +3.5 m, which settles that
dL and dt0 are not being measured at all and should stop being quoted as
numbers.

### What is left

Two explanations, and no omega scan can separate them, because omega turns about
y and b* lies along y - it stays vertical whatever omega does:

1. the detector's vertical coordinate is wrong by 2.2 % - but the chain above
   says it is not;
2. the crystal the simulation used has b near 10.02 A rather than the 9.80240
   in the header of `fe4o5.hkl`.

Explanation 2 is now the one carrying no contradiction. `mcstas_sample.py`
reported ax..cz all zero on the Single_crystal component, which means the cell
McStas actually used was never confirmed - only assumed from the .hkl header.

### Stage `vertical` in powder_magic.py

Ge decides it without a crystal orientation anywhere in the argument. Its cell
is not in question and a powder line has no orientation. The Ge data are focused
into six slices of OUT-OF-PLANE angle, and the centre of each known Ge line is
measured in each slice.

* If the detector's vertical coordinate is wrong, the same line comes out at a
  different d in each slice, following the `predicted` column, which is computed
  by scaling each detector's y by 2.2 % and re-deriving its scattering angle.
* If it is right, every slice gives the same d, and the question moves to what
  cell McStas was given.

This is the first test in the project that touches the vertical geometry without
passing through a crystal orientation.

    python3 powder_magic.py vertical

## 30. Ge clears the detector; the cell question is parked

Six Ge lines, six slices of out-of-plane angle:

| psi [deg] | predicted | 220 | 311 | 400 | 331 | 422 |
|---|---|---|---|---|---|---|
| -35.7 .. -28.1 | 1.0057 | 0.9980 | 0.9989 | 0.9999 | 1.0017 | 1.0040 |
| -28.1 .. -20.7 | 1.0043 | 0.9987 | 0.9987 | 1.0005 | 1.0005 | 1.0036 |
| -20.7 .. -12.8 | 1.0023 | 0.9981 | 0.9989 | 0.9993 | 1.0010 | 1.0041 |
| -12.8 .. -3.9 | 1.0005 | 0.9981 | 0.9987 | 1.0002 | 1.0015 | 1.0055 |
| -3.9 .. +5.6 | 1.0000 | 0.9988 | 0.9980 | 0.9996 | 1.0025 | 1.0023 |
| +5.6 .. +15.0 | 1.0008 | 0.9985 | 0.9979 | 0.9994 | 1.0004 | 1.0046 |

A 2.2 % vertical scale had to produce a 0.57 % drift from the bottom slice to
the horizontal one. The lines are flat to 0.0008, which excludes a vertical
scale down to about 0.3 % - seven times below what is needed. (The 0.9870 in the
111 column is the one weak cell: d = 3.27 A has almost no intensity in the
lowest slice.)

So the vertical geometry is right, and the 2.2 % belongs to the crystal:
**b = 10.02 +- 0.03 A in the simulation against 9.80240 in the header of
`fe4o5.hkl`**, with a and c correct - the error sits on exactly one axis.

### Parked, with the test that will settle it

Two more simulations are coming, and between them they close this without any
argument from geometry:

* **a cubic sample.** One lattice parameter, so there is no vertical axis to
  single out. If a cubic cell refines 2.2 % long in one direction and right in
  the others, the instrument is at fault after all and Ge was somehow
  insensitive. If it refines isotropically correct, the instrument is cleared
  for good.
* **a tetragonal sample mounted with b vertical.** In a tetragonal cell two axes
  are equal by symmetry. If the vertical one comes out 2.2 % longer than its own
  symmetry partner, the instrument is doing it. If the two stay equal, the
  instrument is not.

Between the two, one asks whether any direction is special, the other asks
whether the VERTICAL direction is special. Fe4O5 could answer neither, because
omega turns about y and b* is along y, so b* is vertical in every orientation
this scan can reach.

Also outstanding for the simulation side: what `ax..cz` (or a, b, c) the
`Single_crystal` component actually received for Fe4O5.

### A number worth keeping

The Ge lines drift slightly with d: 0.9982 at d = 2.00, 0.9998 at 1.41, 1.0040
at 1.15. That is the radial scale - t0 and flight path - measured honestly by a
powder, and it is about 0.6 % across the whole band. The single-crystal fit was
throwing dL from -0.2 m to +3.5 m; the powder says the truth is an order of
magnitude smaller. When t0 is finally refined, this is the measurement to refine
it against, not the single-crystal one.

## 31. Integration: the reduction produces structure factors

| | fe4o5_1 | fe4o5_2 | merged |
|---|---|---|---|
| predicted on the bank | 69 | 59 | |
| I/sigma > 3 | 47 (68 %) | 46 (78 %) | |
| median I/sigma | 29.3 | 28.2 | |
| best I/sigma | 445 | 666 | |
| **R(int)** | **0.0703** | **0.0416** | **0.0579** |

R(int) is the first number in the project that judges the data rather than the
instrument file, and at 0.058 the reduction is usable. The chain is:

    predict with the cell from fe4o5.hkl -> centroid -> FindUBUsingIndexedPeaks
    -> predict again on the refined UB -> centroid -> IntegratePeaksMD
    -> Lorentz -> merge in mmm

The Lorentz factor matters here and is easy to leave out. In TOF Laue,
I = |F|^2 lambda^4 / (2 sin^2 theta); equivalent reflections are measured at
different wavelengths, so without dividing it out R(int) measures the geometry
of the experiment rather than the agreement of the data. The MD workspace is
built with `LorentzCorrection=False` on purpose - it distorts the density the
peak finder works on - so the factor is applied to the integrated intensity
instead.

### Three things the first run taught

* **Integration spheres overlap.** Pairs 0.30 to 0.40 A^-1 apart, against a
  background shell reaching 0.21 on each side. `BACKGROUND_OUTER` is now 0.165
  so the shell fits in the gap.
* **`MaskBTP` has no entry for MAGiC**, so `IntegrateIfOnEdge` cannot work out
  where the edge is and only prints an error. One for the DMSC list: MAGiC
  needs adding to that algorithm's instrument table.
* **`SaveHKL` has a fixed-width intensity field** and silently dropped the six
  strongest reflections of run 1 and four of run 2. `ScalePeaks=0.05` now.

## 32. Stage `compare`: the answer key

R(int) says the data agree with themselves. Simulated data allow a stronger
question that no real experiment can ask: the simulation was given |F|^2 for
every reflection in `fe4o5.hkl`, so the measured intensities can be held
against the numbers that produced them.

One scale factor should be enough. Anything else that varies is a correction
that is missing, and the shape of the variation names it:

| what varies | what it is |
|---|---|
| a trend with wavelength | absorption, or the detector efficiency vanadium is for |
| the strongest reflections falling below the line | extinction |
| weak reflections reading high | background under the peak |
| a single reflection far off | two peaks sharing one integration sphere |

The stage prints R(F^2) against the input, the ratio in four bands of
reflection strength, the eight worst disagreements, and writes
`sx_peaks/compare.png`.

    python3 sx_magic.py integrate compare

## 33. The intensities carry no structure, and why

Stage `compare` holds the integrated intensities against the |F|^2 the
simulation was given:

```
one scale factor: I = 24.77 * |F|^2
R(F^2) = 2.6864
correlation of log I with log |F|^2 = 0.0005
```

Zero. And yet R(int) = 0.052 and the centroids land within 0.06 A^-1 of the
predicted positions. Those three facts have to be explained together.

The ratio sliding from 21.2 to 0.20 across four bands of |F|^2 is not
extinction, as the printed note suggests - it is what regression to the mean
produces when the correlation is zero. That note needs correcting.

### What is not the explanation

* **A labelling convention.** The permutation scan gives (k, h, l) a correlation
  of +0.63 against +0.0005 for the identity, which looks like a find until one
  notices that the intensity also correlates +0.62 with wavelength. Both are
  smooth functions of |Q|; the agreement is between those, not between
  structures. The cell lengths rule a genuine h/k swap out anyway - a = 2.89
  against b = 9.80.
* **Vanadium.** It is not in `sx_magic.py` at all (only `powder_magic.py` has
  it) and that gap must be closed, but a detector-efficiency correction is a
  few per cent on a smooth surface. It cannot make 10^5.

### What the integrated intensity actually follows

| against | correlation of logs |
|---|---|
| wavelength | +0.6161 |
| d | +0.2677 |
| 2theta | +0.2456 |
| \|F\|^2 | +0.0005 |

The geometry of the measurement, not the structure.

### Stage `profile`: there are peaks, but the radii are wrong

Integrating in spheres of growing radius with no background subtraction, and
splitting the reflections by the |F|^2 the simulation was given:

| | fe4o5_1 | fe4o5_2 |
|---|---|---|
| structure demands strong/weak | 70 x | 14 x |
| measured at r = 0.13 | 0.9 x | 3.8 x |

So a real peak is there - the shell density of the strong group of fe4o5_1 runs
3.8e5, 2.1e5, 0.6e5 over 0.04-0.06, 0.06-0.09, 0.09-0.13, a fall of six times
from core to rim - but by r = 0.13 the sphere is collecting background, and the
background shell at 0.15-0.165 sits in the skirt of the peak. Subtracting that
takes away a share of the peak proportional to the peak, which is how a |F|^2
relation gets erased. The background also varies strongly from place to place:
in fe4o5_1 the weak-|F|^2 positions carry five times the background of the
strong ones.

## 34. Stage `tune`: calibrate the radii against the answer

On simulated data the radii need not be guessed. The simulation was given
|F|^2, so a set of radii can be judged by how well the intensities it produces
reproduce them. This is a calibration of the method against a known answer -
not fitting the data, since the quantity being maximised was never derived from
them.

Eleven settings of (peak, background inner, background outer), each scored by
the correlation with |F|^2, R(F^2), and the measured strong/weak ratio.

* correlation climbing to 0.9 -> the pipeline was sound and only the radii were
  wrong; take the best row and re-run `integrate`.
* nothing above about 0.3 -> no sphere fixes it, and the question moves to the
  sample: mosaicity, delta_d/d, and what `Single_crystal` was actually given.

    python3 sx_magic.py tune

## 35. Still owed

* **Vanadium normalisation in the single-crystal path.** Absent. The powder
  path has it; the single-crystal path needs either a per-pixel efficiency from
  the vanadium run applied before `ConvertToMD`, or `MDNorm` with a vanadium
  normalisation workspace.
* **`MaskBTP` has no entry for MAGiC**, so `IntegrateIfOnEdge` cannot find the
  edge. For the DMSC list.

## 36. Two corrections to what I said about vanadium and edges

Both raised by Iurii, both right, and the first one I had understated badly.

**Vanadium normalises the incident spectrum, not just the detector
efficiency.** Over 0.62 to 1.75 A the ESS spectrum varies by a large factor,
and every reflection is measured at its own wavelength, so an unnormalised
spectrum puts a factor Phi(lambda) on each |F|^2. That is exactly the signal
already measured: the integrated intensity correlates +0.6161 with wavelength.
Calling it "a few per cent on a smooth surface" was wrong.

**Edges under-count, in time of flight as well as in angle.** The frame is
cropped to 0.62 A and the measured wavelengths start at 0.63 - reflections
against the lower edge lose part of their peak to the crop. The same happens at
the vertical and horizontal edges of the bank, which Mantid already names in
its warnings, and which `IntegrateIfOnEdge` cannot handle because `MaskBTP` has
no entry for MAGiC. Both under-count particular reflections rather than all of
them, so both damage the comparison with |F|^2 much more than they damage
R(int). Now filtered in `usable_peaks`: 0.06 A clear of each band edge, 2
degrees clear of each end of the bank.

## 37. Stage `tune`: the radii are not the problem, the runs differ

| setting | fe4o5_1 | fe4o5_2 |
|---|---|---|
| 0.09 / 0.20 / 0.28 | -0.028 | +0.290 |
| 0.07 / 0.09 / 0.14 | -0.053 | **+0.473** |
| 0.13 / 0.15 / 0.17 | -0.063 | **+0.459** |
| 0.09 / 0.11 / 0.17 | -0.081 | +0.436 |
| best strong/weak | 0.73 | 10.16 |

fe4o5_2 carries a structure signal at every sensible setting. fe4o5_1 carries
none at any of the eleven - the correlation is negative in every row, and its
weak reflections come out about twice as strong as its strong ones.

One sample, one instrument, one pipeline, two orientations. Radii do not make
that difference. A wrong orientation does, and it is the one failure that every
test so far would have missed: the peaks still sit on lattice points, so every
lattice test passes, but each is given the label of a different reflection and
the intensities land on the wrong names.

## 38. Stage `orient`: let the structure choose the orientation

Every orientation test up to here has been a lattice test. A lattice carries
the symmetry of mmm whatever the structure does, which is why "how many peaks
index" answers weakly, and why the standing contradiction has survived so long:
McStas records a sample rotation of -90 degrees for fe4o5_1 and 0 for fe4o5_2,
the data say +0.5 and +89, the difference agrees and the assignment does not.

The structure is not symmetric. So scan omega at 15-degree steps, and at each
one integrate and correlate with the |F|^2 the simulation was given. The
orientation that makes the intensities agree with the structure is the
orientation, and no lattice argument can overrule it.

    python3 sx_magic.py orient

## 39. Next, in order

1. **Vanadium in the single-crystal path.** Incident spectrum first, detector
   efficiency second. Without it a factor Phi(lambda) sits on every structure
   factor.
2. **Re-run `tune` with the edge filter** now that it exists.
3. **The orientation**, from `orient` above.
4. `MaskBTP` needs a MAGiC entry - for the DMSC list.

## 40. Stage `orient` did not work, and the reason is instructive

Both runs peak at the same angle, +-45/135 degrees - fe4o5_1 at +0.247, fe4o5_2
at +0.580 - while the two runs are genuinely 90 degrees apart, which the
positions prove. A metric that cannot tell them apart is not measuring
orientation.

The fault is in the design. At each omega `PredictPeaks` returns a DIFFERENT
set of reflections, each with its own spread of |F|^2, and a correlation
computed over a different sample at every angle is not comparable between
angles. Rebuilding the MD workspace in Q_lab fixed the first version (Q_sample
is defined through the goniometer, so an MD built in it belongs to one omega
only, and every other angle came back empty) but it did not fix this.

The 180-degree period IS physics: a half turn about y sends (h,k,l) to
(-h,k,-l), which has the same |F|^2.

So the orientation stands where the lattice put it. 81 % and 86 % of predicted
reflections find intensity, and that is a strong test.

## 41. The incident spectrum, measured

```
flux Phi(lambda) over 0.62 .. 1.75 A: 2.24e+03 .. 9.32e+04, ratio 41.5
efficiency per detector: median 0.715, 10-90 % 0.155 .. 2.332
```

**41.5 times across the band**, and 15 times between the tenth and ninetieth
percentile of the detectors - up to about 600 between the most and least
favoured combination of wavelength and pixel. Against |F|^2 spanning 10^5 that
is not everything, but it is by far the largest factor that was missing, and it
is precisely the shape of the anomaly: intensity correlating +0.6161 with
wavelength and +0.0005 with the structure.

### How it is applied

V(detector, lambda) = Phi(lambda) * epsilon(detector) is measured factorised. A
full per-pixel V is a workspace of hundreds of megabytes whose statistics are
poor anyway - a voxel this small collects few vanadium counts - while the two
factors can each be measured where the counts are: Phi from every detector
summed, epsilon from each detector integrated over the band. The assumption is
that efficiency does not depend on wavelength, which for a gas detector over
this band is close enough.

Conversion to wavelength happens BEFORE the spectra are summed. Summing in time
of flight adds detectors at different L2, where the same arrival time means a
different wavelength in each.

### A side effect worth knowing

Only 231502 of the 446944 unmasked spectra have any vanadium counts - almost
exactly half. That is `--pair-planes`: both voxels of a boron pair are given the
same position, so the nearest-neighbour assignment always picks the same one of
the two and its partner never receives an event. Physically right - the neutron
is absorbed on the plane - and sample and vanadium go through the same
procedure, so the normalisation is unaffected. But the bank has half as many
live pixels as its id count suggests.

## 42. `tune` now prints the correlation twice

Once with Lorentz alone, once with Lorentz and vanadium, side by side, over
eleven settings of the radii and with the edge filter in place.

If Phi(lambda) * epsilon(detector) is the missing factor, the second column
should rise clearly above the first in both runs. If it rises only for
fe4o5_2 and fe4o5_1 stays near zero, then fe4o5_1 has a fault of its own and
it is not normalisation.

    python3 sx_magic.py tune

## 43. The indices are ours; the degeneracy is the structure's

The permutation scan gave (k,h,l) a correlation of +0.7836 against +0.1084 for
the identity, and after vanadium the wavelength correlation had fallen from
+0.6161 to +0.2659 - so the "both follow |Q|" explanation I used to dismiss it
the first time no longer held. It needed settling, and d-spacing settles it,
because a measured d comes from time of flight and scattering angle and owes
nothing to any naming convention:

| lookup | n | median \|dd\|/d | 90 % below |
|---|---|---|---|
| (h, k, l) | 64 | **0.0124** | 0.0304 |
| (k, h, l) | 68 | 0.4238 | 1.5008 |
| (h, l, k) | 34 | 0.0906 | 0.2109 |
| (l, k, h) | 26 | 1.3320 | 2.7792 |

1.24 % is our resolution. 42 % is a different reflection. Our indices are the
file's indices.

### Why the permutation scores at all

Every atom in `fe4o5.hkl` sits at x = 0. Cmcm sends x to +-x and the C centring
adds (1/2, 1/2, 0), so every atom in the cell is at x = 0 or 1/2:

    F(h,k,l) = [1 + (-1)^(h+k)] * sum_j b_j exp(2 pi i (k y_j + l z_j))

The whole h dependence is the centring factor, and for allowed reflections
there is none. Measured on the file: over 1334 families of fixed (k,l) the
relative spread of |F|^2 across different h is 1.5e-06.

```
k,l = (3,1) -> h=1: 85.006, h=3: 85.006, h=5: 85.006, h=7: 85.006
k,l = (0,4) -> h=0: 0.094508, h=2: 0.094508, h=4: 0.094508
```

So |F|^2 is a function of (k,l) alone. The (k,h,l) lookup substitutes a
function of (h,l), which varies with |Q| and therefore picks up what is left of
the wavelength trend. That is where its 0.78 comes from.

### Three consequences

**The comparison was unfair.** In our 64 reflections h runs 0 to 3 and carries
nothing. A large share of the scatter against |F|^2 is reflections that are
supposed to be equal, which caps the correlation from above. The fair
comparison is one measurement and one |F|^2 per (k,l) family.

**There is now a test stronger than R(int), and it needs no file.** Reflections
sharing (k,l) and differing in h must give the same corrected intensity. They
are measured at very different wavelengths, scattering angles and places on the
detector - so the test bites on exactly what the corrections are for. R(int)
over mmm cannot do this, because symmetry equivalents land in similar
conditions. A family of fixed (k,l) does not. Stage `family`.

**`cross` was keyed wrongly.** h changes completely between two orientations
90 degrees apart, which is why a key of (h,k,l) found zero reflections in
common between the runs. Keyed on (k,l) they should meet.

    python3 sx_magic.py family cross

## 44. The goniometer sense, settled

The oldest open question in this project -- which way the sample turns, and
where its zero is -- now has an answer, and it came from the data rather than
from the simulation input.

Stage `orient` builds the MD in `Q_lab` once per run, then, for each trial
angle, sets the goniometer, predicts the reflections that angle implies,
centroids them and integrates them with a background shell. The score is the
fraction of predicted reflections that come out above background together
with the median I/sigma. Background subtraction is what makes the metric
work: the earlier version asked only whether a centroid found any counts,
and with 80 % diffuse scattering the answer was yes at every angle.

Fine scans, 1 degree steps:

| run | McStas rotation | best angle | fraction above background | median I/sigma |
|---|---|---|---|---|
| fe4o5_1 | -90 | **+0** | 82 % of 69 | 14.8 |
| fe4o5_2 | 0 | **+90** | 85 % of 56 | 21.5 |
| fe4o5_3 | -37 | **+127** | 52 % of 53 | 7.7 |

Each maximum is isolated. For run 3, 126 and 128 degrees give 30 % and 52 %;
everything outside that three-degree window sits at 0-10 % with median
I/sigma at or below 1.1. This is not a broad optimum -- at |Q| = 6 an error
of 8 degrees moves a reflection 0.84 A^-1 against an integration radius of
0.07, so the signal does not weaken with distance, it disappears.

The rule is

    omega_data = -omega_McStas - 90

    run 1: -(-90) - 90 =   0     matches
    run 2: -( 0 ) - 90 = -90 = 90 matches
    run 3: -(-37) - 90 = -53 = 127 matches

Run 3 is the test that mattered. Runs 1 and 2 are both degenerate under a
sign flip (0 and 90 are their own images), so they were consistent with
`omega = omega_McStas + 90` as well; that rule predicts 53 degrees for run 3,
and 53 degrees is empty.

So the goniometer turns in the negative sense relative to the McStas
rotation, with a 90 degree zero offset. Two equivalent ways to apply it:

* keep `GONIOMETER_SENSE = +1` and write `-omega_McStas - 90` into the
  `sample_stick_rotation` log at conversion time (one line in
  `batch_convert.py`); or
* write `omega_McStas + 90` into the log and set the axis sense to -1 in
  `SetGoniometer`.

The first is preferable because the log then holds the angle Mantid will
actually apply, and nothing downstream has to know about the convention.

What this buys: a 40-point omega scan can be indexed straight from the
McStas rotations with no searching. `stage_orient` stays as the check on a
new dataset, not as the way every dataset is processed.

Worth refining later: 127 and 128 score equally on the fraction, so the true
angle is probably near 127.5. A quarter-degree scan would sharpen it, and
that is also the natural place to fit a small constant zero offset across all
runs rather than assuming the -90 is exact.

## 45. Next, in order

1. `ellipsoid` -- written, never run. Five integration settings compared on
   correlation with |F|^2, R(F^2) and family spread. This is the answer to
   "the peaks are drawn out along the radial direction, so why a sphere?"
   A sphere of radius 0.15 occupies 0.014 A^-3; an ellipsoid with semi-axes
   0.145 x 0.025 x 0.025 occupies 3.8e-4 -- the sphere collects about 37
   times more background volume than the peak fills.
2. `integrate family cross` on all three runs now that all three
   orientations are known. First three-run R(int) and first real test of
   the (k,l) keying.
3. Why fe4o5_1 carries no correlation with |F|^2 at any setting, while
   fe4o5_2 reaches 0.1-0.3.
4. The cubic and tetragonal simulations, to settle b = 10.02 vs 9.80.

## 46. The ellipsoid: right idea, and Mantid could not act on it

Six integration settings, three runs, correlation of the corrected intensity
with the reference |F|^2 and R(F^2):

| setting | run 1 corr / R | run 2 corr / R | run 3 corr / R |
|---|---|---|---|
| sphere 0.07 fixed      |  0.043 / 1.62 | 0.470 / 1.29 | 0.337 / 2.05 |
| sphere adaptive 0.04   | -0.079 / 1.63 | **0.624 / 0.95** | 0.328 / 2.23 |
| ellipsoid, fitted      | -0.020 / 1.65 | 0.548 / 1.59 | 0.220 / 1.44 |
| ellipsoid, fitted, +q  | -0.020 / 1.65 | 0.548 / 1.59 | 0.220 / 1.44 |
| ellipsoid 0.12/0.14/0.18 | 0.141 / 1.49 | 0.392 / 1.33 | 0.299 / 2.38 |
| ellipsoid 0.08/0.10/0.14 | **0.309 / 1.47** | 0.494 / 1.27 | 0.241 / 3.08 |

Four things came out of this, three of them mechanisms rather than statistics.

**The fitted ellipsoid did not fit.** With `RegionRadius = 0.25` the printed
principal axes are `median 0.198425 = maximum` on the long axis for every run:
the cap. The covariance fit expanded until it hit the boundary of the region
it was allowed to search. It measured the diffuse background, not the peak.
This is the silent failure the setting was written to guard against, and the
guard fired. The axis ratio it reports, about 2 : 1, is the ratio of the cap
to whatever the transverse fit settled on -- not a measurement of anything.

**`AdaptiveQMultiplier` is inert on `IntegrateEllipsoids` when `SpecifySize`
is false.** The two rows are identical to the last printed digit, principal
axes included. In Mantid that parameter scales the *specified* size, so with
a free fit it has nothing to act on. The combination worth testing -- a
specified size that grows with |Q| -- had therefore never been tested at all.

**The family column was empty by construction.** Two reflections with the
same (k, l) and different h are 2.17 A^-1 apart and would both have to satisfy
the Laue condition at the same omega inside a 0.62-1.75 A band. That almost
never happens, so a per-run family count is zero and the column printed `nan
(0)` everywhere. Families live *between* runs. The stage now pools the three
runs, each divided by its own fitted scale, and prints the column once at the
end.

**The ranking is mostly noise.** Three runs, three different winners. At
n = 40 the standard error of a correlation near 0.3 is about 0.15, so 0.49
against 0.62 is not a difference. What is outside the noise is the trend
within the fixed-size ellipsoids for run 1: -0.02 at cap 0.198, 0.14 at 0.12,
0.31 at 0.08 -- monotone, and the first time run 1 has shown any |F|^2 signal
at all. Smaller is better, and 0.08 was the smallest tried.

Run 3 is systematically the worst by R(F^2) (1.44 to 3.08 against run 2's
0.95 to 1.59). That is consistent with its orientation being about half a
degree off: at |Q| = 6, 0.5 degrees is 0.05 A^-1, comparable to the whole
transverse width, so each reflection is clipped by a different amount.

## 47. Stop guessing the shape, measure it

The peak shape is a property of the instrument -- pulse, chopper, voxel --
not of each reflection, so it should be fitted once over all peaks and then
applied, instead of being re-fitted per peak against a background that wins.

Stage `shape` bins the MD workspace in a frame attached to each strong
reflection: one axis along Q, two across it (`BinMD` with
`AxisAligned=False`, `NormalizeBasisVectors=False`, `Translation` at the
peak). Each profile is summed over the *core* of the other two axes, not the
whole box, or a peak 0.025 wide would drown in the corners. The width is
taken two ways -- second moment and half-maximum -- because they fail
differently: the moment uses every bin and so is steady on a weak peak but
reads low once the box cuts the tails, while the half-maximum ignores the
tails and so is immune to truncation but moves with one noisy bin at the top.
On synthetic profiles at the box sizes used here the moment reads 12 % low at
sigma = 0.123 and the half-maximum 4 % low; where the two agree, the width is
real.

The prediction to test: dd/d = 4.9 % from the Ge powder means dQ/Q = 4.9 %,
so `sigma_radial = a + b|Q|` should come back with b near 0.049 / 2.3548 =
0.021 and a near zero, and the two transverse terms should be flat. If it
does, the integration volume stops being a tuning parameter and becomes
three sigma of a measured function. If it does not, the 4.9 % is coming from
something other than the pulse, and that is worth knowing before any more
integration settings are tried.

    python3 sx_magic.py shape

## 48. The peak shape, measured

71 strong reflections over the three runs, binned in a frame attached to each
one. Two width estimators were printed. One of them failed, and the way it
failed is worth recording.

**The half-maximum width had to be thrown out.** At these bin sizes -- 0.0099
A^-1 along Q, 0.0049 across -- it kept returning one or two bins: reported
transverse widths of 0.004 where the moment said 0.015, and the collapse
tracked how weak the reflection was. It walks outwards from the single highest
bin, so one noise spike stops it at once. Its fit came out with a *negative*
slope in |Q| and a scatter of 0.0395 on values of order 0.1, which is the
estimator announcing its own failure. It is replaced by a windowed moment:
centre and width re-estimated inside +-2.5 sigma until they stop moving, with
the truncation that window imposes corrected for analytically. On synthetic
profiles at the real bin sizes it recovers 0.015 from a peak buried in a broad
pedestal with noise (the plain moment reads 0.017), 0.103 from a weak noisy
peak of true 0.100, and on pure noise returns something far too *wide* rather
than something far too narrow -- a failure that is visible instead of
flattering.

What the surviving column says:

| axis | sigma [A^-1] | FWHM at \|Q\| = 6 |
|---|---|---|
| along Q  | 0.0481 + 0.0091 \|Q\| | 0.242 |
| across, horizontal | 0.0089 + 0.0016 \|Q\| | 0.044 |
| across, vertical | 0.0152 + 0.0012 \|Q\| | 0.053 |

Two things follow.

**It agrees with the powder.** The Ge lines gave dd/d = 4.9 %, so at |Q| = 6
the radial FWHM should be 0.294 A^-1. The moment reads 0.242 and is biased
about 12 % low by the box cutting the tails, which puts it at 0.27. Two
independent measurements -- powder line widths in d, single-crystal peak
widths in Q -- agree to under 10 %. The split between the constant term and
the proportional one is not well determined by 71 points with 0.02 scatter:
taken at face value dd/d would be 5.9 % at |Q| = 3 and 4.0 % at |Q| = 6,
where the powder said 4.9 % flat. The magnitude is settled, the shape of the
|Q| dependence is not.

**No sphere can work.** The peak is about **5 times longer along Q than across
it**, at every |Q| measured. At |Q| = 6 it needs 3 sigma = 0.31 A^-1 along Q
and 0.055 across. A sphere that contained it would have radius 0.31 and
volume 0.125 A^-3; the matching ellipsoid is 0.0039 A^-3. The sphere collects
32 times more background than the peak occupies.

The spheres actually used cut the radial profile at 0.7 sigma (radius 0.07)
and 1.5 sigma (0.15). So they were never collecting the reflection; they were
collecting a *fraction* of it, and that fraction changes with |Q| because
sigma_r does. This is the |Q|-dependent error the family test found, and it is
the whole of the tension between R(int) and the |F|^2 correlation: a small
sphere truncates consistently, so symmetry-equivalents at similar |Q| agree
and R(int) looks good, while reflections at different |Q| are wrong relative
to each other and the correlation stays low. A larger or adaptive sphere gets
the |Q| dependence closer and pays for it in background.

An earlier estimate in these notes -- semi-axes 0.145 x 0.025, sphere 37 times
the volume -- had the right conclusion for the wrong reasons. Both extents
were about a factor of two small; the volume ratio only survived because both
errors went the same way.

## 49. What to integrate with

`IntegrateEllipsoids` takes a single `PeakSize` for all three axes, so a fixed
5 : 1 shape cannot be expressed through it at all: specifying a size makes a
sphere, and leaving it free makes the fit that already failed by expanding to
the cap. Before writing an integrator by hand, stage `props` prints the actual
property list of `IntegratePeaksMD`, `IntegrateEllipsoids` and `BinMD` in this
build -- some versions of `IntegratePeaksMD` have ellipsoid options, and
guessing from memory which ones are present is how an afternoon gets lost.

If nothing suitable is there, the integrator is about thirty lines on top of
the machinery `shape` already has: bin the box in the local frame, sum inside
`(r/a)^2 + (t1/b)^2 + (t2/b)^2 < 1` with `a = 3 sigma_r(|Q|)` and `b = 3
sigma_t(|Q|)` from the fit above, and take the background from the shell
between 1 and 1.6 in the same coordinates, scaled by volume.

    python3 sx_magic.py props shape

## 50. The two width estimators now agree, and Mantid can do it after all

With the half-maximum replaced by a windowed moment, the two columns track
each other to a few per cent over 65 reflections. Fits, sigma = a + b |Q|:

| axis | a [A^-1] | b | scatter | FWHM at \|Q\| = 6 |
|---|---|---|---|---|
| along Q, moment | 0.0471 | 0.0090 | 0.0183 | 0.239 |
| along Q, window | 0.0393 | 0.0115 | 0.0198 | 0.256 |
| across 1, window | 0.0054 | 0.0019 | 0.0080 | 0.040 |
| across 2, window | 0.0140 | 0.0013 | 0.0076 | 0.051 |

The windowed radial FWHM at |Q| = 6 is 0.256 against the 0.294 the Ge powder
implies -- 13 % low, and the windowed estimator has little truncation bias
left, so this is a real if modest disagreement rather than an artefact of the
box. Both say the same thing about the anisotropy: **the peak is 5.1 to 5.8
times longer along Q than across it**, growing slowly with |Q|.

At 3 sigma that is 0.22 x 0.044 at |Q| = 3 and 0.33 x 0.058 at |Q| = 6. A
sphere holding the same peak would waste 26 to 33 times the volume.

**`props` settled the tooling.** `IntegratePeaksMD` v2 in this build takes
`PeakRadius`, `BackgroundInnerRadius` and `BackgroundOuterRadius` as *lists*
of doubles, and has `Ellipsoid`, `FixQAxis`, `FixMajorAxisLength`,
`UseCentroid` and `MaxIterations`. So the measured 5 : 1 shape can be handed
to Mantid directly. `IntegrateEllipsoids`, with its single `PeakSize`, never
could -- that was the real obstacle, and it was in the wrong algorithm.

`AdaptiveQMultiplier` still cannot express this: it grows all three axes at
one rate, and the measured rates are 0.0115 along Q and 0.0019 across. So
`integrate_banded` splits the reflections into six bands of |Q|, integrates
each band with the radii its own centre asks for, and gives every peak the
result from its own band.

Three new rows in the comparison: 3 sigma with a background shell out to
1.25, 2.5 sigma out to 1.35 (the tighter shell matters -- at |Q| = 7.5 a
1.35 shell already reaches 0.42 A^-1 and Mantid has warned about neighbours
as close as 0.376), and the same 3 sigma shape with the long axis moved to
the second slot. Nothing in the documentation states which entry of
`PeakRadius` `FixQAxis` makes parallel to Q, and getting it backwards
integrates a long thin volume *across* the peak. If the swapped row wins, the
order is the other way round; that is cheaper to measure than to argue about.

Also fixed: `sketch` drew with spaces, so every picture collapsed to the left
margin the moment the output was pasted anywhere. It draws with dots now, and
marks the centre of the box.

    python3 sx_magic.py ellipsoid

## 51. Mantid's ellipsoid does not work here, so the integration is done by hand

Run 1, the three `banded` rows against the spheres:

| setting | corr \|F\|^2 | R(F^2) |
|---|---|---|
| measured, 3 sigma | 0.0238 | 1.615 |
| measured, 2.5 sigma | 0.0779 | 1.625 |
| measured, axes swapped | 0.0357 | 1.729 |
| sphere 0.07 fixed | 0.0425 | 1.622 |
| sphere adaptive 0.04 | -0.0788 | 1.629 |

The measured shape is no better than the sphere, and worse than the small
fixed `ellipsoid 0.08` row from the previous round, which reached 0.309.

Two causes, both diagnosable from the output rather than guessed.

**The axis order barely matters**, 0.0238 against 0.0357. If `PeakRadius[0]`
were the semi-axis along Q, swapping it into slot 1 would turn a long thin
volume along the peak into a long thin volume across it, and that is not a
15 % effect. So `Ellipsoid=True` is fitting the axis *directions* from the
event cloud, the same fit that `IntegrateEllipsoids` already failed, and the
radii are being applied to directions nobody chose.

**The background shell reaches into the neighbours.** It is scaled from the
peak radius, so at |Q| = 8.8 it is 1.25 x 0.42 = 0.53 A^-1 -- and Mantid's own
warnings in the same run list neighbouring reflections 0.42 to 0.50 A^-1 away.
The background was being measured on top of other Bragg peaks, by an amount
that grows with |Q|. That is the exact error being hunted, reintroduced by the
cure.

So `integrate_local` does it directly. For each reflection the MD workspace is
binned in the frame attached to that reflection, the peak is summed inside
`(r/a)^2 + (rho/b)^2 <= 1` with `a = n sigma_r(|Q|)`, `b = n sigma_t(|Q|)` and
`rho` the distance across Q, and the background comes from the collar
`|r| <= a`, `b < rho <= 1.8 b` -- *beside* the peak, not beyond it. At
|Q| = 6 the collar sits between 0.058 and 0.105 A^-1 across Q, where nothing
else lives; the nearest neighbours are four times further away.

The grid is built in units of the two semi-axes rather than in A^-1, so the
masks are identical for every reflection and are computed once. Checked
numerically before running:

* the peak mask holds 97.10 % of a 3 sigma Gaussian
* 1.07 % of the peak leaks into the collar, which leaves the integral 0.32 %
  low
* a flat background subtracts to exactly zero

The leak matters less than its constancy: because the geometry is defined in
units of sigma, the captured fraction is the same at every |Q|. A fixed sphere
captures 52 % at |Q| = 3 and 87 % at |Q| = 8, and *that* variation is what has
been destroying the |F|^2 correlation all along.

`IntegrateEllipsoids` is out of the comparison. It hung twice on a laptop in
power-saving mode, it fits directions from a cloud that is 80 % background,
and its single `PeakSize` cannot express a 5 : 1 shape in any case. One
`banded` row stays, labelled as the one that did not work.

    python3 sx_magic.py ellipsoid

## 52. The hand integrator helps, and says the shape was not the main error

| setting | run 1 | run 2 | run 3 | family, pooled |
|---|---|---|---|---|
| local, 3 sigma | 0.046 / 1.55 | **0.496 / 0.892** | **0.465** / 2.32 | 0.763 |
| local, 2 sigma | **0.094** / 1.65 | 0.458 / 1.28 | 0.403 / 2.65 | 0.804 |
| local, 3 sigma, wide collar | 0.040 / 1.55 | 0.490 / **0.888** | 0.402 / **2.29** | 0.778 |
| Mantid ellipsoid, 3 sigma | 0.024 / 1.62 | 0.493 / 1.01 | 0.297 / 2.48 | 0.825 |
| sphere 0.07 fixed | 0.043 / 1.62 | 0.470 / 1.29 | 0.337 / **2.05** | 0.883 |
| sphere adaptive 0.04 | -0.079 / 1.63 | **0.624** / 0.947 | 0.328 / 2.23 | **0.709** |

Real gains: R(F^2) on run 2 falls from 1.290 to 0.892, and run 3's correlation
rises from 0.337 to 0.465. The measured anisotropic volume beats Mantid's
ellipsoid on every run, which settles that argument.

But the adaptive sphere still wins run 2's correlation and the pooled family
spread. A crude sphere whose radius scales with |Q| is competitive with a
measured 5 : 1 ellipsoid. **So the integration shape is not the dominant
remaining error.** The family spread is still 0.7 to 0.9 -- 70 to 90 % scatter
between reflections that are identical by construction. Nothing about an
integration volume produces a factor of two.

Two specific causes, both visible in the output that produced the table.

**The peak volumes overlap each other.** Run 1 warns repeatedly about
neighbours 0.498 A^-1 apart, and c* = 0.4994. The 3 sigma radial semi-axis is
0.256 at |Q| = 4 and 0.394 at |Q| = 8, so above |Q| = 4 two such reflections'
*peak* volumes intersect -- not their background shells, the peaks. Each
collects part of the other, by an amount that depends on |Q| and on how nearly
c* lies along the scattering vector. At 2 sigma the same pair stays clear to
|Q| = 8, and `local, 2 sigma` is the best row run 1 has ever produced. Run 1
sits at omega = 0, where c* often does lie near the scattering direction, which
is a specific mechanism for run 1 being the dead one rather than a mystery.

`isolated_peaks` now flags them, with the ellipsoid test
`(D_r / 2a)^2 + (D_t / 2b)^2 >= 1` on the separation decomposed along and
across Q. Checked on constructed pairs: 0.498 apart *along* Q at |Q| = 5
overlaps, the same separation *across* Q does not, and at 2 sigma neither does
-- the direction dependence is the whole point of the test, so it is worth
confirming rather than assuming. The stage prints the correlation and R(F^2)
again over the isolated reflections only, so the cost of the overlap is read
off instead of argued about.

**The family metric was measuring run 1.** It pools the three runs, each
divided by its own fitted scale, and run 1 carries no signal at any setting.
So 0.7 to 0.9 is largely "run 1 disagrees with 2 and 3", not a statement about
integration. The table is now split by run pair as well as pooled; a pair that
disagrees far more than the others names the offending run, which no
single-run column can do.

    python3 sx_magic.py ellipsoid

## 53. The overlap prediction was wrong, and the family metric is too thin

**Falsified.** I predicted that run 1's reflections overlap each other and that
this is why it carries no signal. The test says `isolated from their
neighbours: 69 of 69`. Not one overlap. Mantid's warnings about neighbours
0.498 A^-1 apart are sphere-based and fire whenever the separation is under
twice the *background outer* radius, about 1.0 A^-1 at high |Q|; those
neighbours are not along Q, so the anisotropic volumes never touch. Overlap is
not run 1's problem.

Where the filter did earn its place is run 3: 42 of 53 isolated, and dropping
the other 11 improves the correlation for every method at once --

| method | all | isolated |
|---|---|---|
| local, 3 sigma | 0.465 | 0.501 |
| Mantid ellipsoid | 0.297 | 0.434 |
| sphere 0.07 | 0.337 | 0.458 |
| sphere adaptive | 0.328 | 0.404 |

-- four methods moving the same way is a real effect rather than a fluctuation.

**The family metric cannot decide anything yet.** Split by pair:

| method | all | 1+2 | 1+3 | 2+3 |
|---|---|---|---|---|
| local, 3 sigma | 0.763 (26) | **0.569 (12)** | 0.949 (5) | 0.734 (9) |
| local, 3 sigma, wide | 0.778 (27) | 0.558 (12) | 0.947 (5) | 0.778 (10) |
| sphere adaptive | 0.709 (24) | 0.606 (9) | 0.871 (5) | 0.732 (10) |
| sphere 0.07 | 0.883 (28) | 0.896 (12) | 0.946 (5) | 0.826 (11) |

The counts are 5 to 12 families. A spread estimated from 12 has a standard
error of about spread / sqrt(24) = 0.12, so 0.569 against 0.734 is one sigma.
And 1+2 is the *best* pair, not the worst, so run 1 is not a uniform outlier
either. This metric needs the forty-file scan, not three runs.

## 54. Stage `look`: stop optimising a scalar

Ten rounds of correlations, R factors and spreads, and not once the actual
numbers of the run that does not work. That is a mistake in method. A scalar
says whether something is wrong; only the rows say what.

The contradiction to explain: run 1 has the **best** peak-finding score of the
three -- 82 % of 69 reflections above background, median I/sigma 14.8 -- and
the **worst** intensity correlation, 0.046. The reflections are exactly where
predicted and they are strong. Something between "there are counts here" and
"this is |F|^2" is wrong.

`look` prints, per run, the strongest 28 reflections with every factor in that
chain separately: hkl, |Q|, lambda, raw counts, I/sigma, the vanadium factor,
the corrected value, the expected |F|^2, and the ratio of the last two -- so
1.00 is right and the pattern of departures from 1.00 names the culprit. Peaks
on an edge or overlapping a neighbour are flagged rather than hidden. Then the
log ratio is correlated against |Q|, lambda, raw counts, the vanadium factor
and the Lorentz factor: if it is flat against all of them and still scatters,
the error is per-reflection and not a correction at all, which would rule out
the entire class of explanations tried so far.

    python3 sx_magic.py look

## 55. The reference structure factors were transposed in h and k

The question that broke it open was not mine. Asked whether we were sure b is
vertical -- the expectation being c -- I checked, and the answer settled a
different pair of axes.

Run 3's intensities against the reference looked up six ways:

| key | n | corr | R(F^2) |
|---|---|---|---|
| (0, k, l) as used all along | 28 | -0.017 | 3.026 |
| (0, l, k) | 20 | +0.220 | 4.056 |
| **(k, 0, l)** | 20 | **+0.952** | **0.359** |
| (k, l, 0) | 20 | -0.044 | 1.479 |
| (l, k, 0) | 9 | -0.138 | 4.722 |
| (l, 0, k) | 9 | -0.295 | 6.788 |

Then on all three runs, with the transpose applied properly:

| run | (k, h, l) transposed | (h, k, l) as written |
|---|---|---|
| fe4o5_1 | n=53 corr **+0.884** R **0.335** | n=51 corr +0.034 R 1.492 |
| fe4o5_2 | n=48 corr **+0.964** R **0.311** | n=46 corr +0.498 R 0.885 |
| fe4o5_3 | n=22 corr **+0.965** R **0.359** | n=33 corr +0.408 R 3.026 |

Run 1 - dead since the first day, 0.043 at every integration setting ever
tried - goes to 0.884. R(F^2) lands at 0.31 to 0.36 on all three, against 0.9
to 3.0 before. Symmetry-equivalents now agree with the prediction and not
merely with each other: -2 0 4 gives 0.90, -2 -2 4 gives 0.81, -2 2 4 gives
1.46, -2 4 4 gives 0.72.

**The lattice was never wrong.** Against 28 measured |Q|, the current setting
- b* vertical, c* horizontal - fits to 0.91 % rms; c* vertical is out by
15.7 %, a* vertical by 46 %. The peak positions, the orientation search, the
goniometer sense: all of that stands.

**The structure was.** In `fe4o5.hkl` every atom sits at X = 0, so its F
depends only on (k, l) and not on h. The data say the measured |F|^2 depends on
our (h, l) and is independent of the vertical component. Combined with the
metric - the vertical spacing is 0.641 A^-1, which is 9.80 A - the simulated
crystal has

    a = 9.80 A and it is vertical;  b = 2.89 A along the beam

while the file has a = 2.89 and b = 9.80. The same physical crystal in two
settings of the same group with a and b interchanged. So in the file's labels b
is vertical; in the simulation's own labels it is **a**. That mismatch is what
scrambled every intensity.

Two things this does NOT explain, and it would be wrong to let it take credit
for them:

* The parked b = +2.2 % anomaly. The vertical axis is the 9.80 A one under
  either labelling, so the transpose leaves that untouched. It still waits for
  the cubic and tetragonal simulations.
* Which side is at fault. The data fix the mapping, not its cause: either
  McStas was handed a structure in the other setting, or `cif2hkl` wrote the
  file in a setting other than the one used. The question for the simulation
  side is now precise: which reflection file did `Single_crystal` read, and
  what did its orientation vectors receive?

## 56. What this voids

Every comparison of integration methods from sections 46 to 52 was scored
against a scrambled reference. The ranking of `local` against the adaptive
sphere, the conclusion that "the integration shape is not the dominant
remaining error", and the family-spread table are all measurements taken with
a meaningless target and have to be redone. The mechanisms found along the way
survive - the fitted ellipsoid does expand to its cap, `AdaptiveQMultiplier`
is inert without `SpecifySize`, the background shell did reach into
neighbours, the peak shape is 5 : 1 and measured - but none of the *rankings*
mean anything yet.

Also fixed here: the `scale %.4g` line printed its own format string, and the
vanadium column printed 1.000 for every reflection while `corrected` plainly
carried a lambda dependence beyond Lorentz. The factor was being applied and
then asked for a second time in a way that failed silently; it is now divided
back out of the two intensities, so the column cannot disagree with what was
used.

    python3 sx_magic.py ellipsoid       # the method comparison, redone
    python3 sx_magic.py integrate family cross

## 57. The method comparison, against a reference that means something

| method | run 1 | run 2 | run 3 | run 3, isolated |
|---|---|---|---|---|
| **local, 3 sigma** | 0.934 / 0.326 | 0.966 / 0.311 | 0.963 / 0.372 | **0.989 / 0.339** |
| local, 3 sigma, wide collar | 0.936 / 0.324 | 0.968 / 0.307 | 0.961 / 0.374 | 0.990 / 0.343 |
| local, 2 sigma | 0.715 / 0.497 | 0.886 / 0.555 | 0.937 / 0.623 | 0.949 / 0.719 |
| Mantid ellipsoid, 3 sigma | 0.834 / 0.456 | 0.907 / 0.445 | 0.940 / 0.429 | 0.979 / 0.402 |
| sphere 0.07 fixed | 0.684 / 0.518 | 0.904 / 0.669 | 0.934 / 0.551 | 0.962 / 0.579 |
| sphere adaptive 0.04 | 0.749 / 0.366 | 0.927 / 0.351 | 0.945 / 0.439 | 0.982 / 0.463 |

`local, 3 sigma` wins on every run and on both metrics. The widest margin is
run 1: 0.934 against the sphere's 0.684, R(F^2) 0.326 against 0.518.

**So section 52's conclusion was wrong.** "The integration shape is not the
dominant remaining error" rested on the measured ellipsoid failing to beat an
adaptive sphere - and that comparison was made against the transposed
reference, whose noise hid the difference. With a target that means something,
the difference is large and consistent. The shape matters.

Two more earlier readings retract with it:

* **2 sigma is clearly worse than 3 sigma** everywhere, 0.715 / 0.886 / 0.937
  against 0.934 / 0.966 / 0.963. It truncates. The earlier finding that 2 sigma
  was run 1's best row was an artefact of the same broken reference.
* **The collar width does not matter**: 0.9356 against 0.9344, 0.9679 against
  0.9655. A difference in the third decimal. The background beside the peak is
  as flat as the collar was designed to assume, which is worth knowing.

Run 3 with the 11 overlapping reflections dropped gives corr 0.989 and
R(F^2) 0.339 - the best numbers this project has produced.

The family spread is still not usable: 1 to 12 families per pair. Reading
0.796 against 0.814 on those counts would be reading noise.

## 58. A loose end the transpose leaves behind

Run 3 contributes 20 reflections of 53. The predicted list and the transposed
reference disagree about which reflections exist. C-centring survives an
a <-> b swap, because it is on the ab face and h + k even is symmetric in the
two. The glide conditions do not: in the simulation's setting they fall on
different index combinations. So `PredictPeaks` offers reflections that are
forbidden in the simulated structure, and misses some that are present.

The transposed lookup is therefore a correct but partial patch: it silently
drops reflections instead of predicting their absence. The clean fix is to run
the whole reduction in the simulation's setting - a = 9.80, b = 2.89, with UB
set by the permutation - so that indices, extinction conditions and the
reference all speak one language. That is worth doing after the simulation
side answers, not by guessing a second time.

    Settled for now: local, 3 sigma, collar 1.0 to 1.8.

## 59. The pipeline, and two stages that were asking the wrong question

`compare`, on 96 reflections from three runs: **correlation +0.9048, R(F^2)
0.3321**, one scale factor. That is the result.

`family` gave R(family) = 0.6931 and `cross` gave a run-to-run correlation of
-0.4300. **Both were my bug, not the data.** They group reflections on (k, l),
from the old fact that |F|^2 in the file does not depend on h. After the
transpose |F|^2 depends on (h, l) and is free in k. So `family` declared
reflections equivalent that must differ, and then faithfully reported that they
differ. Its own output says so: family (k = 4, l = 12) held h = 0 at 0.00435
and h = 2 at 0.192, a factor of 44 - and correct. `cross` matched runs on the
same wrong key.

Fixed with one helper, `family_key`, which returns (|h|,|l|) with the free
index k when the transpose is on and (|k|,|l|) with free h when it is off, used
by `measured_families`, `stage_cross` and `family_spread` alike. Checked on
constructed indices: (0,4,12), (0,2,12) and (0,-2,12) now share a family while
(2,4,12) and (2,0,12) form their own, where before the first and the last were
pooled.

**The d-spacing table does not refute the transpose.**

| lookup | n | median \|dd\|/d |
|---|---|---|
| (h, k, l) | 99 | 0.0111 |
| (k, h, l) | 96 | 0.4730 |

d tests the *lattice*; the transpose is a statement about the *structure*. Our
cell is the file's cell - confirmed to 0.9 % by |Q| and to 1.1 % by d here - so
the straight key must win, and its winning is the check. Look up d with the
straight key and |F|^2 with the transposed one. The printed note said "the
lookup that reproduces d is the one our indices mean", which is true and
misleading in this context; it now says which test measures which thing.

**R(int) rose from 0.04-0.07 to 0.16-0.24, and that is an improvement.** The
stage's own caption explains it: a small R(int) with a sphere is the background
agreeing with itself. Now peaks are being integrated and the scatter is real.

**The parked cell anomaly, now on three orientations.** The refined cells:

| run | a | b | c |
|---|---|---|---|
| fe4o5_1 | 2.89967 | 9.99305 | 12.58150 |
| fe4o5_2 | 2.89181 | 10.01041 | 12.62898 |
| fe4o5_3 | 2.89201 | 9.94563 | 12.62233 |
| file | 2.89060 | 9.80240 | 12.58040 |

b comes out +1.5 to +2.1 % while a and c sit within a few tenths of a per cent.
The same size at three different orientations, in the vertical axis, and not
explained by the transpose. It still waits for the cubic and tetragonal
simulations.

Run 3 remains the weak one: 28 of 58 above I/sigma 3, lower quartile 0.1,
consistent with its orientation being about half a degree off.

    python3 sx_magic.py family cross compare

## 60. The reduction works

With the family key corrected to (|h|,|l|):

| | wrong key | corrected |
|---|---|---|
| R(family) | 0.6931 | **0.2944** |
| spread inside a family, median | 0.713 | **0.380** |
| correlation, averaged per family | +0.1964 | **+0.9783** |
| R(F^2), averaged per family | 1.7947 | **0.1963** |

**R(F^2) = 0.196 at correlation 0.978, over 36 families.** For scale: this
session began at correlation 0.0005 and R(F^2) 1.65.

`compare`, over all 96 reflections without the family averaging, gives
correlation 0.9048 and R(F^2) 0.3321. The family average is the fairer of the
two - one measurement and one |F|^2 per family - and it is better, as it should
be, because averaging removes the per-reflection noise.

**`cross` is now inapplicable, for a structural reason.** It reports zero
reflections in common. A rotation about the vertical preserves the *vertical*
index, which in our labels is k; |F|^2 depends on (h, l); and a rotation about
the vertical turns h and l into each other. So two runs at different omega
share almost no (h, l) pairs - each of these has fourteen, and they do not
meet. This is not a bug to fix but a fact to work around.

`scales` replaces it: fit each run to the reference on its own and compare the
scale factors. One number per run, no shared reflections needed. If the three
agree to a few per cent the runs merge honestly; if one is off by a factor,
that run is on a different footing and the merged set is a mixture whatever its
R(int) says.

**Two captions had premises that flipped and have been rewritten.** The
band-ratio note said the bands could not be read while the correlation was near
zero. It is 0.90 now, so by its own terms they can, and what they say is that
there is no extinction: 0.959, 0.840, 0.703, 1.024 across the bands, with the
*strongest* band the highest, where extinction would make it the lowest. For a
simulation that may not model extinction, that is the answer to expect. The
other caption still spoke of "the spheres", which the pipeline no longer uses.

## 61. What is actually left

1. `scales` - do the three runs merge honestly.
2. The intensity still correlates +0.33 with 2theta after all corrections.
   Small next to |F|^2 at +0.90, but it is a residual with an angle
   dependence, which is what absorption and a detector efficiency that
   vanadium did not fully catch both look like.
3. The b = +1.5 to +2.1 % anomaly, now confirmed at three orientations.
   Waits for the cubic and tetragonal simulations.
4. The glide-condition loose end of section 58: our predicted list still
   contains reflections that the simulated structure forbids. They enter the
   families as full members carrying background.
5. The question for the simulation side, now precise: which reflection file
   did `Single_crystal` read, and what did its orientation vectors receive?
6. The DMSC report: vlen strings, nested NXevent_data, the voxelisation
   disagreement, the boron-plane convention, and MaskBTP needing a MAGiC entry.

    python3 sx_magic.py scales compare

## 62. The runs do not merge on one scale, and lambda explains only part of it

`scales`, each run fitted to the reference on its own:

| run | n | scale | corr | R(F^2) | median lambda | median 2theta |
|---|---|---|---|---|---|---|
| fe4o5_1 | 53 | 0.000910 | 0.842 | 0.327 | 0.857 | 53.4 |
| fe4o5_2 | 50 | 0.000729 | 0.941 | 0.311 | 0.831 | 56.9 |
| fe4o5_3 | 21 | 0.001005 | 0.926 | 0.369 | 1.046 | 64.4 |

Spread 13.0 %, max / min 1.38. Not "a few per cent".

**First, a correction to my own lead.** Section 61 called out the +0.33
correlation of intensity with 2theta as a residual worth chasing. It is not:
that is the correlation of I with 2theta, and I is dominated by |F|^2, so the
two are confounded. The correlation of the *residual* - observed over expected
- with 2theta is +0.119. The residual against lambda is +0.223, the largest of
them, and the per-run scales track median lambda with +0.829 while tracking
median |Q| at -0.009. Three points can only rule a thing out, but the order is
exact.

**So: is the 13 % one residual lambda dependence acting on three different
lambda distributions?** Partly, and less than hoped. The pooled residual fits
lambda^0.83; dividing it out gives

| power | spread | max / min |
|---|---|---|
| 0 | 13.0 % | 1.38 |
| 0.83 (fitted) | 8.8 % | 1.24 |
| 1 | 9.0 % | 1.24 |
| 2 | 13.4 % | 1.38 |

and improves the pooled figures slightly, correlation 0.896 to 0.903, R(F^2)
0.345 to 0.329. But it is not a physical correction, and two things say so:

* What remains is still twice counting statistics. Observed spread of the
  three scales 10.7 %, expected from R(F^2)/sqrt(n) alone 5.2 %, ratio 2.08.
* It is not uniform. Run 1 goes 0.327 to 0.317 and run 3 goes 0.369 to 0.251,
  but run 2 goes 0.311 to **0.394** - worse. A global power that helps two runs
  and hurts the third is fitting a mixture, not removing a systematic.

**Conclusion: a real run-to-run systematic of order 20 %** - after the lambda
fit, run 1 sits 24 % above run 2 - of which lambda accounts for about a third.
It is not the dominant error any more: R(F^2) = 0.196 per family is measured
*within* runs, where this does not enter. But it is what limits merging, and it
is the next thing to chase.

Candidates, with the sign that distinguishes them: absorption in the sample
(sigma_abs = 40.96 barns) attenuates the long wavelengths, so leaving it out
makes the residual *fall* with lambda - the opposite of what is seen, so
absorption is not it. Absorption in the vanadium makes Phi(lambda) too small at
long lambda and the corrected intensity too large there, which has the right
sign. That is the first thing to test.


## 63. The cubic test, set up

The +1.5 .. +2.1 % on b reproduces on all three Fe4O5 runs while a and c come
back within tenths of a per cent. Two explanations survive: the simulation was
given a cell we do not have, or the instrument definition has the wrong scale
along the vertical. Nothing in the Fe4O5 data separates them, because in that
crystal the long axis and the vertical axis are the same axis.

A cube separates them. If a cubic crystal refines cubic, the +2 % belonged to
Fe4O5. If it refines with one axis long, and that axis is the vertical one in
the laboratory, the instrument definition is wrong and the geometry reopens.

`sc_c60.nxs` (749 MB, 26 Sep) is that test. There is no C60 reflection file in
the folder and none is needed: the question is answered by the cell, not by the
intensities.

Settings, and why each one had to change:

* `SAMPLE` selects between Fe4O5 and C60 rather than the file list being edited
  by hand. The Fe4O5 numbers stay in the file, untouched.
* `FindUBUsingFFT` had `MaxD = 14.0`. C60 is a = 14.17 A. It would have failed
  and told us nothing about why. Now 3.0 .. 20.0.
* The cell is written down for C60 but must not be used: `FindUBUsingLattice-
  Parameters` would be handed the answer. The run is `ubfft`, which indexes
  with no prior cell at all. This is also the first real test of the
  "index UB at a given crystal system" item in the workflow plan.

What is accessible. a* = 0.4434 A^-1. The 2theta > 20 deg mask with
lambda <= 1.75 A puts the smallest measurable |Q| at 1.25 A^-1, so the two
strongest low-angle reflections are outside the data:

      111   |Q| = 0.768   below the cut
      002   |Q| = 0.887   below the cut
      022   |Q| = 1.254   the first one we can see

Everything from (022) up is in range, out to |Q| = 12.4.

Whether the peaks are resolved, from the widths measured in section 48. The
reciprocal lattice of fcc is bcc with edge 2a* = 0.887, so the nearest allowed
neighbours are (sqrt(3)/2) x 0.887 = 0.768 A^-1 apart. Our 3-sigma radial half-
length at |Q| = 6 is 0.325, so two peak ellipsoids span 0.650 against a spacing
of 0.768. Clear, but by 15 %. C60 is therefore also the hardest integration
case we have had, and worth keeping for that after the cell question is closed.

One number to watch in `check`: `--tof-window 21,71` ms at L = 160 m is
0.52 .. 1.75 A, wider at the short end than the 0.62 A the Fe4O5 runs are
cropped to. The crop is left at 0.62 for now so the two samples are comparable;
if the cell comes out cleanly there is a free 20 % more reflections in that
band.


## 64. The cubic test cannot be done on C60

`C60_tetra.hkl` arrived and settles what was simulated. The file name says
tetragonal; the header does not:

      # CELL   14.04078 14.04078 14.04078  90 90 90
      # SPCGRP  P a -3 [Number 205]

Cubic, primitive, a = 14.04078 A - the low-temperature C60 setting, not the
room-temperature fcc one. The indexing had already said so before the file was
opened: 73.5 % of the indexed reflections have mixed h,k,l parity, which fcc
forbids outright. The file name should be corrected at the simulation end
before it misleads someone.

### Why FindUBUsingFFT failed twice

Two separate reasons, one fixed and one not.

The first was ours. `ConvertToMDMinMaxGlobal` returns +-20.27 A^-1, the worst
case over the whole bank and the whole band, while the data cannot reach past
12.95. The deepest MD box is that range divided by SplitInto^depth, so the box
was 0.0649 A^-1 - 14.5 % of a* = 0.4475. Quantisation alone puts 0.042 rms on
every index. Cropping the range to what the geometry can produce and letting
the splitting go deeper brings the box to 0.00034 A^-1. Fixed.

The second is the instrument. The radial resolution measured in section 48 is
sigma_r = 0.0393 + 0.0115 |Q|, so for this cell

      |Q|          2      4      6      8     10
      sigma_r/a*  0.14   0.19   0.24   0.29   0.35

and the Fourier scores of the three basis vectors, read back as a Gaussian
width, gave 0.145, 0.166 and 0.237 independently. The two agree. An isotropic
tolerance of 0.08 on |dh| therefore throws away nearly every peak, because the
radial component alone is three times that. `FindUBUsingFFT` and `IndexPeaks`
both work on an isotropic tolerance. Neither can index a 14 A cell here, and no
setting will make them.

### What does work

The transverse width is five times smaller, so the *direction* of a peak is
good to 0.19 .. 0.51 deg while its |Q| is not. Indexing on directions - pair
the strongest low-|Q| peaks, match their angle against every allowed pair of
compatible reflections, build the rotation from each match and score it - found
an orientation matching 433 of 762 peaks within 2 sigma_t, against 90 for the
best isotropic attempt. The residuals of those 433 come out at 0.91 sigma
transverse and 0.72 sigma radial, so the resolution model of section 48
describes this crystal too.

This is worth keeping. It is the indexing step the workflow needs, and Mantid
does not have it.

### But the cell still cannot be measured

Two separate obstructions, and both are fatal for the vertical-scale question.

*Coverage.* One bank, one crystal orientation, no goniometer log. Every
indexed peak has the same sign of Q_x. The scatter matrix of the Q directions
has eigenvalues 0.900, 0.084, 0.015 - condition number 59, against 1 for an
isotropic set. Nine free lattice parameters against that is not a measurement.
The 7 % "anisotropy" the free fit returns is the fit running loose along the
two directions nobody sampled: its principal axes sit 28 deg off the vertical
with a bootstrap range of 19 .. 40 deg, which is not what a vertical scale
error looks like. A vertical scale error makes the two horizontal axes agree
with each other and the vertical one stand apart.

*Resolution against cell size.* For a cubic cell |Q|_n = a* sqrt(n) and the gap
to the next order is a*^2 / 2|Q|. Against sigma_r:

      crystal      a, A     gap/sigma at |Q| = 2.5   6.0   9.0
      C60 Pa-3   14.041             0.59            0.15   0.08
      Ge          5.658             3.63            0.95   0.48
      Si          5.431             3.93            1.03   0.52
      diamond     3.567             9.12            2.39   1.21

For C60 the ratio is below 1 everywhere: adjacent orders are never separated,
and 180 to 2600 reflections fall within +-sigma_r of any given |Q|. The order n
along a direction is therefore not determined by the data, and neither is the
cell scale. Three defensible procedures gave a = 14.11, 14.32 and 14.65 A, and
a drifts by 4.7 % across the wavelength bands. Those are not three answers;
they are the absence of one.

C60 is the wrong crystal for this instrument. Its reciprocal lattice is denser
than the radial resolution everywhere in the accessible range.

### What to ask for instead

A small-cell cubic single crystal at two or three omega values. Ge is the
natural choice: a = 5.6575 A puts gap/sigma at 3.6 low down, t0 and the
resolution were both calibrated on Ge powder already, so the two measurements
are directly comparable, and it is a standard crystal. Si or diamond would be
better still on resolution. Three orientations fix the coverage the same way
the three Fe4O5 runs did.

Until then the vertical scale is untested. Nothing here supports it being
wrong, and nothing here clears it either.

### The lead this opens on Fe4O5

The b = +2 % anomaly was measured with Mantid's machinery, which weights the
radial and transverse components of a Q residual equally. We now know that on
MAGiC the radial one is five times worse. Fe4O5 is no better off than C60 on
the |Q| side - 1300 reflections lie below |Q| = 6 and their |Q| values are
separated by 0.005 A^-1 against sigma_r = 0.108 - so the cell refinement was
being driven largely by the component that carries the least information.
Refitting the three runs with the anisotropic weights, and a shared cell across
the three orientations, is the next thing to try. If b comes back to 9.80 the
oldest open question in this file closes.


## 65. The bank is five degrees out  [CONCLUSION RETRACTED - see 66]

Section 64 was wrong in its conclusion and the reason it was wrong matters.

C60 *can* be processed. Three separate claims got tangled there:

* Integrating intensities. The resolution ellipsoid is a thin cigar, long
  radially and narrow across, so its volume is small even though it is long.
  Reflections inside a peak's own 3-sigma volume, for C60: 0.036 at |Q| = 3,
  0.088 at 6, 0.174 at 9. Eighty-four to ninety-six per cent of reflections are
  alone in their integration volume. Integration is fine.
* Assigning an index. With the orientation known, extra lattice points inside
  the 3 sigma_t cone and the 3 sigma_r radial window number 0.05 at |Q| = 3 and
  0.26 at 9. The index is unique for most peaks. Indexing is fine.
* Measuring the cell. The gap/sigma table in section 64 compared the spacing of
  *orders* along |Q|, as if candidates were chosen by |Q| alone. They are not.
  Along a given ray the next lattice point sits at a* sqrt(n0), which at
  |Q| = 6 puts it out near |Q| = 12, not a*^2/2|Q| away. The direction breaks
  the degeneracy that table called fatal. Scanning the cubic edge with the
  orientation re-optimised at each step gives a clean parabolic minimum at
  a = 14.159 A against the simulated 14.04078, chi2/dof 0.82 on 381 peaks.
  The cell is measurable.

So the +0.84 % was real, and so was the vertical term: scanning a single
stretch parameter, Q_y measured = (1 + eps) Q_y true, with the cell and the
orientation re-fitted at every eps, gave eps = -1.83 +- 0.09 % and took the
indexed count from 381 to 422. Same sign and size as the Fe4O5 b anomaly. That
sent us to the geometry, and the geometry is where the answer was.

### The measurement

The IDF is built from the NeXus file. `mccode_v2_geometry.npz` is the mesh the
McStas simulation actually scattered from. Reconstructing every voxel position
from the IDF tree and fitting a rigid rotation between the two:

      bank    rotation of the IDF from the mesh    gamma from the simulation
      A            -5.0000 deg about y                 da_gamma = +10.0
      B           -10.0000 deg about y                 db_gamma = -10.0

Exactly -gamma_A/2 and exactly +gamma_B. The vertical coordinates are identical
to 5e-7 m in both banks - y was never the problem. What is left after removing
the rotation is 5.2 to 5.4 mm, below one voxel (13 to 19 mm), and is the
boron-plane pairing already on the report list.

### The data decide

Same pair indexer, same cell fixed at the simulated 14.04078 A, same tolerance,
only the bank position differs:

      geometry                    within 1 sigma_t   2 sigma_t   3 sigma_t
      IDF as built                     126             357         514
      bank rotated back 5 deg          566             601         621

At one sigma the peaks stop straddling the lattice and sit on it. 47 % to 79 %
at two sigma. The data agree with the mesh, not with our instrument file.

### Why this hid for so long

`stage_idf` had been comparing the IDF against the mesh since the start. It
compared y, the horizontal radius, and |r|. All three are invariant under a
rotation about the vertical. The one check we had was structurally incapable of
seeing the one error we had. The stage now takes the rotation out explicitly
and says so when it is not zero.

### What this costs

Everything measured so far was measured with Q directions wrong by about 2.7
deg at lambda = 1 A - five to thirteen peak widths. The b = +2 % anomaly, the
glide-condition mismatch, the fraction of peaks that would not index and quite
possibly the 20 % run-to-run scale all have to be re-examined against the
corrected geometry before any of them is treated as a result.

`MAGiC_Definition_derot.xml` is the corrected file: bank A and bank B rotated
onto the mesh, verified at 0.0000 deg residual rotation. A rotation about the
vertical only mixes x and z, and in this IDF x and z live on the voxel
components while y lives on the rows, so the edit touches the voxel offsets and
nothing else.

Which of the two is right for the real instrument is a question for DMSC, and a
sharper one than the items already on the list: the numbers are round, one bank
is off by half its gamma and the other by all of it. For reducing these
simulated data the mesh is right by definition - it is where the neutrons went.


## 66. Retraction: the five degrees belong to C60 alone

Section 65 concluded that our instrument file has bank A five degrees out and
that every Fe4O5 result was computed on a wrong geometry. That is wrong. The
comparison behind it was made against the wrong file.

`MAGiC_Definition.xml` in the working folder is not what Mantid loads. It was
generated by MAGIC.py from `sc_c60.nxs`. Mantid loads the copy in
`~/.mantid/instrument/`, and `stage_idf`, reading detector positions out of
Mantid itself, reports the rotation between that and the mesh as **0.0000 deg**
with 5.4 mm left over - sub-voxel, the boron-plane pairing. Mantid's geometry
agrees with `mccode_v2_geometry.npz`.

### What the data say, with the rotation scanned rather than assumed

Same pair indexer, cell fixed at the published value, orientation searched
globally at each angle, peaks matching within two and one sigma_t:

      phi, deg     C60 (762 peaks)        Fe4O5 run 1 (542 peaks)
       -10.0        222 / 63                    6 / 3
        -7.5        289 / 98                   12 / 4
        -5.0        193 / 65                    7 / 3
        -2.5        277 / 92                    8 / 3
         0.0        226 / 95                   76 / 69
        +2.5        247 / 89                   11 / 6
        +5.0        601 / 567                   5 / 2
        +7.5        115 / 50                    6 / 2
       +10.0        153 / 23                   12 / 8

Each has one sharp spike and nothing anywhere else. **Fe4O5 peaks at zero.
C60 peaks at +5 degrees.** The two datasets disagree with each other, not with
the instrument file.

Fe4O5's 69 reflections within one sigma is the same 69 that stage `integrate`
has been finding isolated all along, which is a pleasant independent check on
both.

### So where do the five degrees come from

Three positions, ten degrees apart end to end, with the mesh exactly in the
middle:

      positions stored in sc_c60.nxs        mesh - 5 deg
      mccode_v2_geometry.npz (= Mantid)     mesh
      where the C60 data say the bank was   mesh + 5 deg

Ten degrees is `da_gamma` exactly. The natural reading is that the bank should
carry the full da_gamma, the NeXus carries none of it and the mesh carries
half - but `mccode_v2_geometry.npz` is dated 23 September and `sc_c60.h5` was
simulated on the 26th, so the simpler explanation is that the McStas instrument
changed between the two and the geometry file is simply stale for C60.

Either way it is a question for the simulation side, and a precise one: the
C60 events index at +5 deg from the mesh and nowhere else.

### What stands and what does not

* Mantid's geometry is right for Fe4O5. Nothing measured on those runs was
  computed on a wrong detector position, and the b = +2 % anomaly is still
  unexplained. Section 65's claim that it was explained is withdrawn.
* `stage_idf` really was blind to a rotation about the vertical - it compared
  y, the horizontal radius and |r|, all three invariant under one. That fix
  stands and is worth keeping whatever the answer here.
* C60 needs either the geometry that matches `sc_c60.h5`, or, to work now,
  `MAGiC_Definition_c60.xml`: bank A rotated onto where its peaks actually
  index, verified at 5.4 mm against roty(+5) of the mesh. It must not be used
  for Fe4O5.
* The C60 numbers of section 65 - a = 14.159 A and eps_vertical = -1.83 % -
  were all measured at phi = 0, which for that run is the wrong geometry. They
  have to be redone at +5 deg before they mean anything.

### The lesson worth keeping

Twice today a real, sharp, reproducible signal pointed at a conclusion that was
one comparison away from being checked, and twice the check reversed it. The
angle scan is the pattern to keep: do not test a hypothesis against its
absence, scan the parameter and look for a spike. A single spike at one angle,
with a flat background either side, is an answer. Two numbers are not.


## 67. The five degrees were the detector, moved on purpose

Bank A sat at 10 degrees for the Fe4O5 runs and at 15 for C60. Both banks can
be moved between experiments, and they were. `mccode_v2_geometry.npz` is dated
23 September and carries the 10-degree setting; the instrument file is built
from it. So it is right for Fe4O5 and 5 degrees out for C60, and the angle scan
in section 66 measured exactly that:

      Fe4O5   peaks index at  0.0000 deg from the mesh
      C60     peaks index at +5.0000 deg from the mesh      15 - 10 = 5

Measured before the angles were known, which is the useful part: the scan found
the right number from the data alone.

This is not a bug in the instrument file. It is a per-run parameter that has to
travel with the run, and nothing in our pipeline was carrying it.

One thing still looks wrong at the conversion end. The voxel positions stored
inside `sc_c60.nxs` sit at *minus* five degrees from the mesh - at 5, not 15.
MAGIC.py builds an instrument file straight from those positions, so anyone
rebuilding the IDF from that NeXus gets a bank 10 degrees from where it was.
It does not bite today because Mantid loads the npz-based file from
`~/.mantid/instrument`, but it will.

### What the script does now

`SAMPLES` carries `bank_a_gamma` per sample - 10 for Fe4O5, 15 for C60, unset
for Ge until the simulation says. `load_prepared` applies the difference with
`RotateInstrumentComponent` on the workspace, so nothing on disk is edited and
the correction travels with the sample. `stage_idf` now prints the rotation it
expects from that angle alongside the one it measures against the mesh, and
says whether they agree.

`MAGiC_Definition_c60.xml` stays as an alternative: bank A at 15 degrees,
verified against roty(+5) of the mesh at 5.4 mm. It is no longer needed.

## 68. Stage `index`: indexing that works on this instrument

`FindUBUsingLatticeParameters`, on the three Fe4O5 runs with the published
cell and the 150 strongest peaks, indexed 5, 0 and 1. `FindUBUsingFFT` on C60
fails outright. Neither is a settings problem. Both judge a peak by |dh|
against a single isotropic tolerance, and on MAGiC the radial component of a
peak's index carries 0.14 to 0.35 of a lattice period while the two transverse
components are good to 0.05. A tolerance tight enough to reject the radial
noise rejects everything; one loose enough to keep the good peaks admits the
neighbourhood.

The stage does it the other way round:

* the orientation is searched on *directions* alone - the strongest low-|Q|
  peaks are paired, each pair's angle matched against every allowed pair of
  reflections of compatible |Q|, a rotation built from each match and scored;
* indices are then assigned by transverse distance, with |Q| allowed to be
  wrong by three sigma_r;
* the cell is refined with the resolution ellipsoid as the metric, under the
  crystal system named in the sample table. For cubic, tetragonal and
  orthorhombic the residual is linear in the free reciprocal edge lengths once
  the orientation is fixed, so each half of the alternation is a closed form.
  Triclinic falls back to all nine components free.

Against the same peaks and the same cell: Fe4O5 run 1, 5 -> 76 indexed with 69
inside one sigma; C60, nothing -> 601 of 762.

### Checked against a synthetic set with a known answer

Fe4O5 cell, a random orientation, only the reflections inside a wedge as narrow
as the real one, anisotropic noise at the measured sigma_r and sigma_t, and 58
junk peaks mixed into 90 real ones. The stage was handed a starting cell three
per cent wrong on every axis:

      edge   recovered       true      start     error
      a        2.89960    2.89060    2.97732   +0.31 %
      b        9.80698    9.80240    9.50833   +0.05 %
      c       12.64155   12.58040   12.95781   +0.49 %

74 of the 90 real reflections indexed, one junk peak of 58 accepted, residuals
0.97 sigma transverse and 0.70 sigma radial.

That last table is also the calibration this project has been missing: with one
bank and one orientation the estimator's own bias is half a per cent or less.
A b that comes back +2 % is therefore a real +2 %, not the fit wandering.

### The first version of the stage was wrong, and how it showed

Run 1 returned a = +2.54 %, b = +3.02 %, c = +2.71 % - all three edges up by
the same amount - with a transverse residual of 0.23 sigma and 86 of 87 peaks
inside one sigma. Residuals four times smaller than the resolution are not a
good fit, they are a fit to nothing. The mechanism: the refinement re-assigned
indices at every step, and a larger cell means a denser reciprocal lattice,
which puts a lattice point near every direction. Inflating always pays.

Two changes fix it. The indices are now held FIXED while the cell is solved
for, and the cell may not drift more than 5 % from the input, so a
re-assignment cannot walk it away one round at a time. Every step must also
lower a capped score over ALL peaks, not just the accepted ones.

And the stage now prints what a random peak list would have produced -
`expected_accidental`, the acceptance volume times the lattice density. Since
that density grows with the cell volume, it is the same number that catches
inflation. Anything under three times chance is reported as a failed indexing.

Run 2 crashed outright: the pair search found three matches, the least squares
was singular. The seed peaks had 4 to 10 candidate reflections each where run 1
had 24 to 50, because run 2 has no strong peaks at low |Q|. The seed window now
widens until the seeds between them carry enough candidates, and nothing
proceeds on fewer than eight matches.

### What it can and cannot do, measured

The pair search matches *angles* between reflections, and those depend on the
shape of the cell, so a wrong starting cell is fatal rather than merely slow.
Synthetic Fe4O5, one wedge of coverage, 90 real reflections and 81 junk:

      start out by   pass 1 indexed / real   pass 2 indexed / real   final error
         1.0 %             68 / 68                 75 / 75             0.39 %
         1.5 %             58 / 58                 70 / 70             0.50 %
         2.0 %             44 / 44                 61 / 61             1.30 %
         3.0 %              8 / 2                   8 / 2             fails

So the stage runs two passes, the second searching again from the cell the
first refined. Up to 2 % out every indexed peak is a real reflection, which is
how a near-miss is told from a failure; at 3 % only two of eight matches are
real and the chance-level line says so.

From a correct start it stays put: 71 of 90 real reflections, zero junk of 81,
residuals 0.90 sigma transverse and 0.67 radial, edges +0.25 / +0.24 / +0.44 %.
That last row is the calibration the project needed - with one bank and one
orientation the estimator's own bias is half a per cent. A b that comes back
+2 % is a real +2 %.


## 69. The b anomaly closes: it was scale, not shape

The refinement kept returning all three edges up by the same amount - run 1
+2.60 / +3.03 / +2.64 %, run 2 +2.75 / +3.03 / +2.79 % - with a transverse
residual of 0.24 and 0.16 sigma. I read that as the fit inflating the cell to
catch more peaks, added a capped monotone score to stop it, and it went on doing
it. The capped score was never a guard: it is minimised by an infinitely dense
lattice, which I had noticed and used anyway.

Two checks said the indexing was not the problem.

*Chance.* 87 indexed against 3 expected from the acceptance volume times the
lattice density - thirty-one times chance, and 30 and 15 times on runs 2 and 3.

*The centring condition.* Indices are assigned on the full integer lattice, and
Cmcm allows only h+k even. Random assignment gives 50 %. The assignment gives
**99 to 100 % at every scale from 0.98 to 1.05**. These are real reflections.

So the peaks were right and the cell was being asked the wrong question. Split
it:

      scale = the geometric mean of the three edges
      shape = each edge divided by that mean

Scale moves with lambda, t0 and L and is carried by the radial coordinate - the
one with 0.14 to 0.35 of a lattice period of error. Shape is carried by the
transverse coordinate, five times better. Only shape is about the crystal.

      run   scale     shape: a        b        c
        1  x1.0273    -0.14 %   +0.27 %   -0.12 %
        2  x1.0286    -0.09 %   +0.16 %   -0.07 %

Started from scales of 0.99, 1.00, 1.01, 1.02, 1.03 and 1.04, the shape moves by
**0.00 to 0.01 %** and the scale converges to the same 1.0273 every time. Both
are stable; they are simply different questions.

**The b anomaly is gone.** It was +1.5 to +2.1 % through Mantid's isotropic
tolerance. With the resolution ellipsoid as the metric, b sits +0.27 % and
+0.16 % above a and c, against an estimator bias of 0.5 % measured on the
synthetic set. There is nothing left to explain about the cell.

What is left is an isotropic +2.8 %, which is a wavelength statement: |Q| is
being computed 2.8 % too small, so lambda is 2.8 % too large. At a median
lambda of 1.2 A over L = 160.4 m that is dt = 1379 us, i.e. t0 near 4380 rather
than 3000. The ESS pulse is 2860 us long, so a correction of that size is not
absurd, but t0 was fitted on Ge powder and this disagrees with it - and C60,
measured the same way, wanted +0.8 %. That is the next thread, and it is a
calibration thread, not a crystallography one.

Run 3 came back completely unrefined, shape and scale both exactly the input.
The refinement was rejecting its own first step: the acceptance test compared
the new score against the old one from the very first iteration, and at fixed
indices that first step is a plain weighted least squares with nothing to guard
against. It is now unconditional, and only the later re-assignment rounds have
to earn their place.

### Two lessons about the estimator, not the sample

Both of today's wrong turns had the same shape. A number moved, I attributed it
to the thing I was looking for, and the check that would have separated the two
was one step away. The b anomaly was a scale-shape confusion; the five degrees
were a per-run detector angle. In both cases the fix was to stop asking whether
the effect was there and instead scan the parameter and look at where the
optimum sits, and at what the same measurement says about a quantity that
cannot move.

And: never trust a residual smaller than the resolution. 0.24 sigma was the
alarm in plain sight for three iterations of this stage.

### Run 3 measures two axes, not three

Run 3 came back with the cell untouched a second time, and the reason is in the
indices: **all 33 of its indexed reflections have h = 0.** The hkl matrix has
rank 2. The a* axis is nearly perpendicular to the wedge one bank reaches at
that omega, so nothing in the run constrains a at all, the least-squares column
for it is empty, the fit returned zero for that edge, and the guard against a
non-positive edge threw the whole refinement away.

That is the right instinct and the wrong action. `refine_constrained` now tests
each column's weighted norm, holds the edges nothing measures at their input
value, refines the rest, and reports which is which. Scale and shape are taken
over the determined edges only.

Checked both ways on a synthetic set started 1.5 % out:

      all axes present            a +0.20 %   b +0.38 %   c +0.32 %  all refined
      every reflection h = 0      a +1.50 %   b +0.57 %   c +0.49 %  a held

The held value is exactly the start, which is what it should be.

Worth keeping in view: the wedge is narrow and one-sided in every run. Run 1 has
h from -3 to -1, run 2 from -2 to -1, run 3 exactly 0, and l is negative in all
three. Three omega settings cover more of reciprocal space than one, but not by
as much as three runs suggests.


## 70. The scale is a wavelength calibration, and t0 alone will not do it

The remaining +2.7 % is uniform across the three edges and reproduces on all
three runs: scale +2.76, +2.85, +2.67 %, with the shape right to 0.27, 0.17 and
0.21 %. |Q| = 4 pi sin(theta) / lambda and theta comes from the detector, so a
uniform scale error in |Q| is a scale error in lambda. It is a calibration, not
a crystal.

Mantid computes lambda = K (t - t0) with K = 3.9560e-3 / L, which gives the two
candidates different signatures:

      t0 wrong   ->   lambda_meas - lambda_true   is constant
      L  wrong   ->   lambda_meas / lambda_true   is constant

Neither is. Both leave a monotone trend against lambda, t0 alone being about a
third better than L alone:

      lambda band (run 1)      t0 model      L model
      0.63 .. 0.80              +0.0064      +0.0096
      0.80 .. 0.89              +0.0061      +0.0063
      0.89 .. 1.08              +0.0005      -0.0038
      1.08 .. 1.36              -0.0146      -0.0228

So both terms are needed. Fitting lambda_true = A lambda_meas + B on the 198
indexed reflections of all three runs, with the cell held at the published
value, the trend vanishes: rms falls from 0.0207 to 0.0155 A and the weighted
residual from 1.147 to 0.937 - consistent with the resolution. A quadratic term
changes nothing.

### Why the two numbers cannot be quoted

      B = -0.05813 +- 0.00589 A
      A = +1.04032 +- 0.00675
      correlation  -0.9846

Read as L alone that is 154.18 m instead of 160.4; read as t0 alone, 5265 us
instead of 3000. Both are implausible, and at 98.5 % correlation neither is a
measurement - they are two ends of a degenerate valley that the 0.63 .. 1.70 A
band cannot resolve. Per run the fit gives L = 153.16, 155.39, 154.34 m and
t0 = 5460, 5016, 5273 us, which is the same valley seen three times.

What the data do determine is the correction itself:

      lambda_meas      lambda_true        correction
         0.65        0.6181 +- 0.0017       -4.91 %
         1.00        0.9822 +- 0.0014       -1.78 %
         1.15        1.1382 +- 0.0022       -1.02 %
         1.70        1.7104 +- 0.0058       +0.61 %

It crosses zero near 1.5 A. And the 0.0155 A left over is the pulse and nothing
else: 2860 us at 160.4 m spans 0.0705 A, so one reflection's wavelength is
uncertain by 0.0204 A on its own.

### How to break the degeneracy

Three ways, in order of how cheap they are.

*Ask.* This is a simulation, so L is an input, not a fitted quantity. The
moderator-to-sample distance is known exactly at the McStas end. And
`mccode_v2_geometry.npz` carries `source_z = -76.550 m` against the -159.397 in
the instrument file. If L1 really were 76.55 the cell would come out twice
wrong and it does not, so source_z must mean something else - but L is exactly
the parameter in question, so it needs an answer rather than an assumption.

*Widen the band.* The lever arm on A is the range in lambda. The C60 conversion
already supports 0.52 A at the short end against the 0.62 we crop to, and the
frame reaches further at the long end than 1.75.

*Use the Ge powder.* t0 = 3000 came from Ge, over a much wider range of
d-spacings than 87 single-crystal reflections cover, and refitting both
parameters there would constrain the same valley from a different direction.

Stage `calib` does the fit and prints all of the above, including the per-run
values and the correlation, so the degeneracy is never hidden behind a single
number.


## 71. Retraction again: the +2.8 % is not the wavelength either

`plan.md` section 13 settles it, and I should have read it before building a
calibration stage on top of the single-crystal number: **the Ge powder puts the
d-spacings right to 0.126 % with t0 = 3000 and L1 = 159.397**. A 2.8 % error in
lambda cannot hide behind that.

So the single-crystal scale is not a calibration statement. What it is:

      run 1   all indexed   +1.86 %    strongest 20   +0.63 %
              |Q| < 5       +1.39 %    |Q| > 5        +1.97 %
      run 2   all indexed   +1.84 %    strongest 20   +0.61 %
              |Q| < 5       +0.25 %    |Q| > 5        +2.61 %
      run 3   all indexed   +1.47 %    strongest 20   +1.06 %
              |Q| < 5       -0.07 %    |Q| > 5        +1.84 %

A wavelength error is a constant *relative* offset - the same per cent at every
|Q| and every intensity. This is not that. It vanishes at low |Q| and on strong
peaks, and the distribution of the signed radial residual is one-sided (10th
percentile -0.37 sigma, 90th +2.50). That is a weak-peak, high-|Q| effect in the
peak list, and the honest reading is that the cell scale from these data is not
a measurement at all - only the shape is, and the shape is right to 0.3 %.

The ambiguity check came back clean, though: every accepted peak has exactly one
candidate lattice point inside both tolerances, mean 1.00 at every |Q|. So it is
not mis-assignment. It is where the peak centre lands for a weak peak at high
|Q|, which is a peak-finding question and belongs with the integration work.

## 72. The calibration has to come from the powder, and here is why it can

Refusing to ask the simulation for L is right: in an experiment both L and t0 are
unknown and have to come from measurement. But then the degeneracy has to be
beaten rather than lived with, and the single crystal cannot do it.

      correlation between the additive and multiplicative terms
        single crystal, Laue, 0.63 .. 1.70 A          -0.985
        one powder band                               -0.981
        powder, ten bands across 2theta               -0.75

The reason is geometric, not statistical. In d-space a wrong flight path and a
wrong time origin give

      d_true = alpha d_meas + dt0 / DIFC ,   DIFC = 2 sin(theta) L / 3.9560e-3

alpha is common to every detector; dt0/DIFC is not - it goes as 1/sin(theta).
Across bank A sin(theta) runs over a factor of eight, so the two columns of the
design matrix are not collinear. A single crystal in Laue geometry has no such
lever: each hkl arrives at one 2theta, and widening the wavelength band barely
helps, because the correlation of a straight-line fit is -<x>/sqrt(<x^2>) and
even 0.5 .. 6 A only gets that to -0.90.

Stage `powder` does this on `powder_Ge.nxs`. Two details matter and both were
found by testing rather than by thinking:

* Of the 22 Ge reflections in 0.70 .. 3.40 A only six are separated by more than
  6 % in d, which is what a 4.9 % FWHM can tell apart. Six is enough - the fit
  is carried by the 2theta range, not the line count.
* The search window has to start wide. dt0/DIFC reaches 0.12 A at the low-angle
  end for a 760 us error, so a window of a few per cent of d misses the line
  entirely and the fit converges on the wrong feature. Three passes at 0.14,
  0.05 and 0.03.

Checked on synthetic patterns at the measured resolution, with the answer
planted:

      planted                     recovered
      alpha 1.0040, dt0 +760      1.00391 +- 0.00009, +761 +- 3
      alpha 1.0000, dt0    0      1.00003 +- 0.00010,   -1 +- 3
      alpha 0.9950, dt0 -400      0.99502 +- 0.00012, -400 +- 4

The first version of the stage fitted alpha and beta per band and then fitted
beta against 1/DIFC, and it failed: the per-band fit is 98 % correlated, so the
sloppiness propagated. One global fit over every (band, line) pair is the whole
difference.

The stage also prints each band's own dt0 at the fitted alpha. If one band
disagrees, that is a geometry problem in that band, not a calibration.

### Retraction: the powder does not break it either, and nothing can

Section 72's claim is wrong, and the synthetic test that supported it was built
without the one fact that matters: **each band only reaches the d-spacings its
own angle allows, and that range goes as 1/sin(theta)**. Low-angle bands see
large d, high-angle bands see small d, so d and 1/DIFC track each other by
construction and the two columns of the design matrix are collinear after all.
Run on a synthetic set that respects the reachable range, the stage recovers
dt0 = -359 us where zero was planted, at a correlation of -0.976.

The general statement, which should have come before any of the testing:

      t = t0 + (2 L / 3.9560e-3) . (d sin(theta))   and   d sin(theta) = lambda/2

It is a straight line in lambda/2. The intercept is t0, the slope is L, and the
only lever is the range in lambda. Not the number of banks, not the number of
bands, not the crystal, not the geometry. The correlation is
-<lambda>/sqrt(<lambda^2>) and nothing else:

      0.62 .. 1.75 A   -0.964      0.50 .. 3.0 A   -0.930
      0.52 .. 1.75 A   -0.956      0.50 .. 6.0 A   -0.899

Reaching -0.80 needs a coefficient of variation of 0.75 in lambda, which no
single frame provides.

### So do what TOF powder diffraction does

Calibrate the pair and apply the pair: d = (t - ZERO)/DIFC, with DIFC per
detector group and ZERO common. Nobody quotes t0 and L apart from Bragg data,
and this is why. The pair is well determined over the band that was measured -
the single-crystal fit already pinned the wavelength correction to +-0.0015 A -
and the pair is what enters the reduction. Only extrapolation outside the band
needs the split, and nothing here extrapolates.

Concretely: `PDCalibration` on the Ge powder for DIFC per group, `ApplyDiffCal`
in front of the single-crystal conversion. Mantid is built for exactly this and
the degeneracy is a non-issue once the two are never separated.

And the thing that should be said plainly: the Ge powder already puts d right to
0.126 % with the current t0 and L. The calibration is not the problem. The
+2.8 % is a peak-position problem on weak reflections at high |Q|, and that is
where the effort belongs - it is the same estimator question as the integration.


## 73. Every voxel was a quarter of a degree out, with a mean of zero

Stage `pdcal` failed its own test - Mantid's Gaussian fit left 1.84 % rms per
line against 2.63 % for the hand-rolled moment - and the failure is the answer.
Three independent estimators (moment, Gaussian, back-to-back exponential) all
returned a per-line scatter of order the resolution sigma, 2.1 %. A broken
estimator does not do that; its scatter changes when you change it. The line
positions genuinely scatter by a full sigma while counting statistics allow
0.01 %.

What makes a line in a summed band scatter by sigma is a spread of effective
DIFC inside the band, i.e. detectors at the wrong angle. Converting the fitted
spreads through dd/d = cot(theta) d(2theta)/2 gives an implied **0.519 deg
median, 0.087 .. 1.148 deg** of 2theta error, correlated with cot(theta) at
+0.605 as that model predicts - and `plan.md` has carried
"voxelization.py vs mesh geometry difference (0.5 - 1.4 deg in 2theta)" as an
open item since the beginning.

### What it is, exactly

The instrument file puts **both members of every boron-plane pair at the same
position** - identical to 1e-9 m - while the mesh separates them by 8.5 to
13.2 mm, 0.4797 deg in 2theta. The shared position is the midpoint:

      even index in a row   d2theta = -0.2305 deg +- 0.034
      odd index in a row    d2theta = +0.2306 deg +- 0.034
      even minus odd        d2theta = -0.4611 deg +- 0.068
      all voxels            d2theta = -0.0004 deg, rms 0.2195

So every voxel is a quarter of a degree out and the mean is exactly zero. That
is why `stage_idf`, which fits a rigid rotation, reported 0.0000 deg with 5.4 mm
left over, and why I dismissed those 5.4 mm as "sub-voxel, the boron-plane
pairing". The comparison that matters is not the voxel size, it is sigma_t:
0.24 deg is 0.64 sigma_t at |Q| = 3 and 1.21 sigma_t at |Q| = 9. I threw away
as harmless the term that dominates.

### The fix, and why it is exact

The existing IDF structure can hold the mesh with no redesign: (x, z) is
identical across every row of a segment to 0.0000 mm, and y is identical along
every row. So only the 32 row types and 32 segment types per bank need their
locations rewritten, one per voxel, from the mesh.

`MAGiC_Definition_pairs.xml` is that file. Both banks, verified against the mesh
at a median of 0.0005 mm and a maximum of 0.00086 mm - 0.00004 deg, which is the
six-decimal rounding of the XML and nothing else.

### What it should change, with the numbers to check against

* `stage_idf`: the rotation stays 0.0000 deg, the residual falls from 5.44 mm to
  about 0.0005 mm. That is the check that the file is the one Mantid loaded.
* `stage_powder`: the per-line spread of 1.84 % (fit) and 2.63 % (moment) should
  collapse. Only then is the median d error a calibration statement rather than
  a geometry one.
* `stage_index`: 87 of 542 indexed on run 1, and a radial bias that grows from
  0.25 % at |Q| < 5 to 2.6 % at |Q| > 5. Both should improve, and the +2.8 %
  cell scale should shrink toward the shape's 0.3 %.

Calibration waits until after this. t0 and L cannot be separated in principle
(section 72) and their joint effect - a median d error of +0.6 % - is smaller
than the 1.8 % per line that the geometry is contributing.

### The pairing measured, with a null control

Iurii objected, correctly, that the detector is built so that two adjacent
voxels report one position - the boron plane between them is where the neutron
converts, so the cuboid centres are not where anything happened. If that holds,
rewriting the instrument file is wrong.

The first test of it was worthless and for an instructive reason. It fitted Ge
lines one at a time, and Ge's 1.0888 A line has a neighbour 6.1 % away against a
4.9 % FWHM: the finder locked onto the neighbour's shoulder in every band and
for both parities, putting that line 4.1 to 4.8 % out. **That also kills the
earlier argument that "three independent estimators agree, so the 1.8 % scatter
is real"** - the moment, the Gaussian and the back-to-back fit shared one
candidate list and one search window, so they agreed on the same wrong feature.
They were not independent in the way that mattered.

The question needs no line identified. Sum the two sides of every pair
separately, put both patterns on a log-d grid and cross-correlate: a shift in
log d IS the fractional difference in d, and it uses every count. Validated
against planted shifts, good to 0.02 % where the correlation exceeds 0.99,
against a 1 % effect.

      split      2theta        corr    even-odd, %   predicted, %
      pair     20.0 .. 30.0    0.983      +1.487        +1.866
      control  20.0 .. 30.0    0.992      -0.067         0 by design
      pair     30.0 .. 40.0    0.991      +1.006        +1.324
      control  30.0 .. 40.0    0.993      -0.032         0
      pair     40.0 .. 50.0    0.988      +0.949        +1.012
      control  40.0 .. 50.0    0.993      -0.015         0
      pair     50.0 .. 62.0    0.977      +0.748        +0.788
      control  50.0 .. 62.0    0.986      -0.033         0
      pair     62.0 .. 75.4    0.965      +0.742        +0.629
      control  62.0 .. 75.4    0.977      +0.067         0

The control splits by ROW instead of by pair - vertical neighbours, which are
not paired - and must be zero. It is: -0.032 +- 0.045 %. That is what makes the
pair number a measurement rather than an artefact of my sign conventions, which
I had already got wrong once and talked myself across twice.

      pair, even minus odd   +0.949 +- 0.121 %
      cuboid centres predict +1.012 %
      ratio per band          0.797  0.760  0.938  0.950  1.179   median 0.938

Thirty times the control, in the predicted direction, at 94 % of the predicted
size, and falling with angle as cot(theta). **The two sides of a pair report d
differently in these files.** For reducing them, each voxel needs its own
position, and `MAGiC_Definition_pairs.xml` is that file.

What this does not settle is the detector. If the real instrument does put both
members at the boron plane, then the McStas model does not - it placed events at
the cuboid centres - and that is a simulation-against-instrument difference for
the report, not a reduction choice. Worth asking with the numbers attached: the
pair separation is 8.5 to 13.2 mm, 0.4797 deg, and the data see 94 % of it.

Also tightened: POWDER_MIN_GAP from 0.06 to 0.15, three times the FWHM. Only
three Ge lines survive it and all sit above d = 2 A, so Ge cannot check the
high-angle bands in this wavelength band at all. Diamond would - a = 3.567 gives
2.059, 1.261, 1.075 and 0.892 A with gaps of 63, 17 and 20 %.


## 74. The geometry fix, verified, and what it did and did not do

The instrument definition does not come from `~/.mantid/instrument` for these
files. `LoadEventNexus` uses the definition embedded in each .nxs and only takes
`MAGiC_Parameters.xml` from the instrument directory, so copying a corrected
`MAGiC_Definition.xml` there changed nothing - and MAGIC.py's standalone IDF was
never what the reduction used. It also explains an apparent contradiction from
earlier: the file in the working folder was generated from `sc_c60.nxs` and
carries the C60 bank angle, while stage `idf` reads `fe4o5_1.nxs` and sees the
Fe4O5 one. The definition is now applied explicitly with `LoadInstrument` and
`RewriteSpectraMap=False`, in all three places that load a run - stage `idf`
included, since it reads positions back out of Mantid and would otherwise have
confirmed whatever the file already said.

### Verified

      stage idf     residual against the mesh   5.44 mm  ->  0.0000 m
      stage parity  pair, even minus odd        +0.949 % ->  +0.097 +- 0.024 %
                    control, split by row                    -0.010 +- 0.023 %
                    ratio to the predicted 1.012 %           0.074

The test that found the error is also what confirms the fix, which is as good as
verification gets here.

### What improved

      cell SHAPE, worst axis      run 1   0.27 %  ->  0.12 %
                                  run 2   0.17 %  ->  0.06 %
                                  run 3   0.21 %  ->  0.13 %
      transverse residual         run 1   0.24    ->  0.17 sigma
      Ge line scatter, per line           2.63 %  ->  1.41 % rms

The shape is now right to about a tenth of a per cent on three runs, against an
estimator bias of 0.5 % measured on synthetic data. As a cell measurement that
is finished.

### What did not

The indexed fraction barely moved - 87 of 553, 73 of 484, 39 of 515 - so the
quarter of a degree was not what limited indexing. And the scale did not improve.

But the geometry fix did separate the scale into two pieces that behave
differently:

      slice                    run 1   run 2   run 3      Ge powder
      strongest 20 peaks       0.99    0.63    1.11
      |Q| < 5                  1.31    0.53    0.31
      |Q| > 5                  2.54    3.06    1.95
      d measured / d true                                +0.97 +- 0.41 %

Strong and low-|Q| peaks agree with the powder. Weak high-|Q| peaks are two to
three times worse. A wavelength error is a constant relative offset at every |Q|
and every intensity, so the first piece can be one and the second cannot.

So: **about +1 % is a calibration, and the rest is where a weak peak's centre
lands at high |Q|.** Two problems, two owners.

### Next

Stage `radius` tests the second. `CENTROID_RADIUS` is 0.15 A^-1 while sigma_r
reaches 0.153 at |Q| = 10 - the averaging sphere is smaller than the peak it is
averaging, and a sphere that truncates a long thin cigar pulls the centroid
toward its own centre, worse the further out in |Q|. The stage builds the MD
once, finds the peaks once, and then centroids the same list at radii from 0.06
to 0.40. Nothing else changes, so whatever moves is the estimator.

The first piece needs a better calibrant. Ge has only three lines the 4.9 %
resolution can separate and all three sit above d = 2 A, so the high-angle bands
cannot be checked with it at all. Diamond, a = 3.567, gives 2.059, 1.261, 1.075
and 0.892 A with gaps of 63, 17 and 20 % - four lines across the whole range.

## 75. Vanadium: the detector is 0.51 m deep, and that is the whole effect

The vanadium run was meant to give a normalisation table V(voxel, lambda) that
separates as Phi(lambda) x epsilon(voxel) - the flux seen by every voxel times a
per-voxel efficiency. Rank one held to 0.99888 of the variance, so the shape was
right, but the residual sat well above the counting error and would not come down
for any grouping of 2theta: 1, 2, 3, 4, 6, 8, 12, 16 and 24 groups gave 6.505,
6.391, 6.317, 6.261, 6.090, 5.964, 5.611, 5.311 and 4.545 % - flat from one to
six, and the fall towards 24 was two fine rows per coarse group, which rank one
fits almost exactly whatever the data.

Turning the test around settled it. Bin the voxels by a variable and fit rank
one: if the efficiency couples to that variable the structure stays in the matrix
and rank one fails, and if it does not, the binning averages the structure away
and rank one looks clean. Of seven variables only two failed, and both are
distance:

      grouped by            residual, %   over noise (median)
      2theta                      5.181         1.64
      azimuth                     5.180         1.71
      L2                         20.317         5.11
      voxel along a row           4.574         1.69
      row in a segment            4.801         1.71
      segment                    21.049         7.93
      incidence angle             5.236         1.70

The incidence angle at 1.70 kills the idea that this is the path through a
converter coating. What the two winners have in common is that they sort the
voxels by how far they are from the sample.

The 32 "segments" of bank A are depth layers. Mantid's own positions give a step
of 15.95 mm between consecutive groups, 99.65 % of it radial, each group a
self-similar shell about 1.07 x 0.95 m with a 0.15 m sagitta, at mean radius
0.982 m rising to 1.475 m. A neutron crosses them in turn through 0.51 m of
detector. Hence counts falling from 602451 to 63422, a factor 9.5 where the solid
angle gives 2.26, and long wavelengths cut hardest and progressively with depth,
because absorption goes as lambda.

Beer-Lambert in the depth,

      V(voxel, lambda) = Phi(lambda) epsilon0(voxel) exp(-k(depth) lambda),

takes the residual from 1.44 to 1.02 times the counting error. The power of
lambda is not distinguishable in the data - 0.8, 1.0 and 1.2 give 1.79, 1.79 and
1.80 - so 1.0, which is what a 1/v absorber like boron gives, is the physical
choice and not a fitted one. Letting k depend on 2theta as well as depth (256
numbers instead of 32) gives 1.76 against 1.79: nothing. The scatter of k inside
one layer, 0.2356 against 0.0170 between layers, is noise in the estimate.

Vanadium's own self-shielding does not appear at all: adding exp(-c(2theta)
lambda) moves the residual from 2.53 to 2.52, and every c lies between -0.089 and
+0.032. That is worth knowing in itself, because absorption in the standard is a
property of the standard and would have to be divided out rather than carried
into the table.

## 76. The two jumps in k are the blinds, not a wall - Iurii's correction

k(depth) rises slowly inside three blocks and jumps between them:

      layers  0-7    k from -0.664 to -0.548,  step per layer about 0.013
      7 -> 8         +0.284, some 22 layers' worth
      layers  8-17   k from -0.190 to -0.028
      17 -> 18       +0.233, some 18 layers' worth
      layers 18-31   k from  0.277 to  0.539

I read those as structural absorbers between detector modules. Iurii: the
detector is built like blinds - vertical blades turned about the vertical axis by
9.101 deg - and that is what puts the jumps there. That composes with the
numbers. At 9.101 deg to the radial direction a neutron crosses a blade at
grazing incidence and travels 1/sin(9.101 deg) = 6.32 times its thickness, which
is why one crossing is worth twenty shells of ordinary absorption. The radial
extent of a blade at that tilt is of the order of ten shells, so the 32 shells
hold three blades deep, and the two jumps are the two crossings from one blade
into the next. Blocks of 8, 10 and 14 shells.

My own check of the blade orientation was worthless and is worth recording as a
trap. I read magic_detector_a_pos in file order and ignored magic_detector_a_ids,
which the same file carries, and the answer contradicted itself: by the mesh a
group was a compact 0.31 x 0.28 m plate, which at 1 m cannot cover 2theta from 9
to 75.6 deg, while by the data that same group covered all of it. Taking the
positions from Mantid instead removed the mapping question - and showed that the
plane fit measures the shell, not a blade, so it cannot see the 9.101 deg at all.
The normal coming out 0.005 deg from the direction to the sample is not a
measurement of anything; a shell centred on the sample has that by construction.

## 77. Retraction: there was never a 2.7 % systematic in the vanadium

Every "over noise" number in sections 75 and 76 and in the stages before them is
a MEDIAN of |residual| sqrt(N), and I compared it against 1.0 throughout. For a
normal distribution the median of |z| is 0.674, not 1.0, so the reference was
wrong by 1/0.674 = 1.48 everywhere, in one direction, for the whole
investigation.

The counting error also is not sqrt(N). Splitting the same run into two halves
and asking how far apart they fall - which needs no model - gives rms 2.658 for
odd against even rows, and the excess does NOT grow with the count: across
quartiles of N spanning a factor 12, where sqrt(N) grows 3.44 times, the rms goes
2.29, 2.81, 2.74, 2.76. Variance about 6.5 times Poisson, which is what weighted
McStas events give: one event carries some 0.15 of an independent neutron's worth
of information. Splits that keep the pairing whole give 2.545 to 2.706, and 2.545
is the estimate.

Read against the measured error, by median and by rms both:

      model                     median   rms   x noise (med)  x noise (rms)
      separable only             2.527  3.548       1.44           1.39
      with depth k(layer)        1.792  2.698       1.02           1.06

So the depth model sits on the counting error and nothing is left. And the
earlier conclusions that rested on the same comparison go with it:

      vnorm, Phi x epsilon          1.72  ->  0.98 x noise
      vlevels, one group            1.70  ->  0.97
      vwhich, 2theta                1.64  ->  0.93
      vwhich, azimuth               1.71  ->  0.97
      vwhich, incidence angle       1.70  ->  0.97
      vwhich, voxel along a row     1.69  ->  0.96
      vwhich, L2                    5.11  ->  2.91
      vwhich, segment               7.93  ->  4.52

The "1.72 times counting noise, rising with counts, some 2.7 % real systematic in
the brightest cells" of the earlier vanadium work was noise at 0.98. So was the
2theta grouping, which is why grouping bought nothing: there was nothing to buy.
L2 and segment remain the only real effects, and they are one effect.

Two lessons for the rest of this work. Compare a median against 0.674 or do not
use a median. And measure the counting error rather than assuming sqrt(N), by
splitting the data - it costs one stage and it decided this question after four
stages of modelling had not.

## 78. Neighbouring voxels along a row differ by a factor two

The split tests turned up something separate and large. Splitting by parity of
the voxel index along a row gives rms 59.7 with a MEAN of -28.1 - a systematic,
not a scatter - and it grows with the count (2.25 times while sqrt(N) grows
1.97), so it is a fixed fraction of the signal. In counts: at N = 5553 in a cell,
one parity holds about 3820 and the other about 1733, a ratio near 2.2.

Splitting in pairs instead - (voxel // 2) % 2 - gives 3.90 with mean 2.31, and in
fours 3.85 with mean 2.28, both close to the 2.545 counting error. So the
alternation is between the two members of a pair and largely cancels once a pair
is whole.

This is the pairing Iurii described: events from two neighbouring voxels are
placed at one point, the centre of the face they share. What the vanadium says is
that the two members of a pair do not share the events evenly, they share them
about 2.2 to 1. It does not touch an integrated intensity summed over both
members, and it does not affect anything in sections 75 to 77, which sum over
whole rows. It does affect any use of a single voxel, and any profile taken along
a row. It needs confirming on a second run before it goes to DMSC, and the number
to quote is the ratio, not the sigma.

## 79. What the vanadium table can and cannot give at this statistics

8312577 events over 491520 voxels is 17 counts per voxel. With the counting error
2.545 times sqrt(N), a per-voxel efficiency from this run carries 2.545/sqrt(17)
= 62 % error. A per-voxel table is therefore out of reach, and no amount of
modelling changes that - it is the statistics.

What this run does give, and give well: Phi(lambda) on the whole band, k(depth)
as 32 numbers, and the statement that nothing else in the detector couples to
wavelength above the counting error. For a per-voxel table at 5 % the vanadium
simulation needs 2.545^2/0.05^2 = 2590 counts per voxel, so about 1.3e9 events -
150 times what is here. That is the number to ask the simulation side for.

## 80. Half of bank A never receives an event

The normalisation table was built and then failed a check, and the failure was
worth more than the table. 260171 of 491520 voxels hold nothing at all - 52.9 %,
or 48 % of the unmasked ones. That is not statistics. A live voxel holds 32
counts; spread over every unmasked voxel it would be 16.6 each, and the chance of
a zero at a mean of 16.6 is 6e-8.

The pattern, taken straight from the live mask - shell 16, row 64, the whole row:

      001010101010101010101010101010101010101010101010101010101010...

Strict alternation. Every run of dead voxels along the row has length one. The
same holds along every row; what changes is the phase, which of the two members
is the live one:

      rows within a shell agree with each other  72 to 96 %
      shells agree with shell 0                 100 % down to 37 %, near
                                                anti-phase

Pairing the voxels 0-1, 2-3 and pairing them 1-2, 3-4 give the same answer, 76 %
of pairs with exactly one live member, which is what a strict alternation must
give - it has no preferred origin.

This is the pairing Iurii described: two neighbouring voxels share a conversion
plane and the event is placed at the centre of the face between them, so one of
the two receives it, and which one follows from the local geometry. Hence a phase
that varies with row and with depth shell.

The live fraction per shell falls from 0.746 at the front to 0.318 at the back,
which is the weighted-event statistics of section 77 rather than more dead
voxels: at shell 31 a live voxel holds about 8 events, some 1.2 independent
neutrons at a weight of 0.15, for which a zero has probability near 30 %.

What follows for the reduction. Left alone those voxels enter as live detectors
reading zero, and they bias every background estimate, every profile along a row,
and the solid angle ConvertToMD divides by. They are now masked, from the
vanadium run itself, which is the only thing that knows which member of a pair is
live: stage vanadium writes the mask, load_prepared applies it. MASK_DEAD turns
it off.

And it puts the geometry work of sections 73 and 74 in its place. Every voxel now
sits at its own mesh position, verified to 0.00086 mm, but the data only ever use
half of those positions - and the used half is the one at the centre of a shared
face, which is what the converter writes and what the real instrument will
deliver.

## 81. Retraction: the 2.2 to 1 share between pair members was an artefact

Section 78 said the two members of a pair share events about 2.2 to 1, from a
mean of -28 sigma in the parity split, and the first build of the table said 0.33
from medians along the row. Both are wrong and both die for the same reason: they
were computed over groups in which half the values are structural zeros, and the
sign even flipped between the two - odd less than even in one, more in the other.

There is no share to measure. One member of each pair gets everything and the
other gets nothing. Averaged over rows of differing phase that looks like 0.43
against 0.62, and over live voxels only the share along the row is flat: even
0.935, odd 1.065, with the tenth to ninetieth percentile 0.918 to 1.073.

## 82. What the normalisation table is now

      Phi(lambda)             the incident spectrum, 53.7 times across
                              0.62 to 1.75 A
      exp(-k(depth) lambda)   transmission of the detector in front of a voxel,
                              32 numbers, k from 0 to 1.274, three blocks with
                              jumps at the blade crossings 7/8 and 17/18
      depth_scale(depth)      the wavelength-independent part of the same, 1.91
                              front to back
      solid(voxel)            solid angle from the instrument definition, exact
      share(along)            the remaining variation along a row, flat to
                              within 0.918 .. 1.073 - so it carries almost
                              nothing, as it should

The model reproduces the depth-by-wavelength table at the counting error: median
1.730 against a measured 1.755. Per-voxel efficiency is NOT in the table and
cannot be, at 32 counts on a live voxel; section 79 has the statistics needed.

The check printed with the table - the front-to-back ratio, 4.61 times 1.91 =
8.81 against 10.22 in the counts - is not a model failure but a mismatch in the
check itself: depth_scale is a mean per live voxel while the counts ratio is a sum
over all of them, and the live fraction falls with depth by exactly the missing
factor, 10.22/8.81 = 1.16.

## 83. The dead-voxel mask changes nothing in the peak search, and why

The mask of section 80 was applied and the peak search and indexing repeated on
all three Fe4O5 runs:

      run   peaks      indexed   x chance   transverse   radial   shape
      1     553->558   83->84    30->30     0.16->0.17   0.96->0.95   0.13->0.06 %
      2     484->501   65->66    28->28     0.23->0.24   1.22->1.23   0.20->0.22 %
      3     515->520   36->37    15->16     0.29->0.31   0.84->0.83   0.13->0.10 %

Every difference is inside the run-to-run spread and inside the estimator's own
0.5 % bias. I predicted a background improvement and was wrong. The reason is
plain in hindsight: FindPeaksMD works on the density of events in Q space, and a
dead voxel contributes no events at all, so it enters neither as signal nor as a
zero. The mask will matter where an algorithm divides by solid angle or estimates
a background from a detector neighbourhood - peak integration, not peak finding -
and it stays in for that. The 0.13 -> 0.06 % on run 1 is not an improvement,
it is noise.

## 84. The single crystal cannot separate t0 from L either

The scale by run is +1.18, +0.71 and +0.74 %, one crystal and one instrument, so
the 0.5 % spread wants explaining, and run 1 - the one with the shortest
wavelengths among its brightest peaks - carries the largest error. That is the
shape of a t0 error, and it looked separable from an L error, because

      an error in L    gives a constant fractional error in d at all lambda
      an error in t0   gives a fractional error proportional to 1/lambda

Two different functions of lambda, so two parameters from one crystal. Everything
needed is already in the saved index files: sin(theta) comes out of the Q vector
exactly and free of any wavelength assumption, as Qz/|Q|, so

      lambda_measured = 4 pi sin(theta) / |Q|_measured
      lambda_true     = 4 pi sin(theta) / |Q|_published cell
      lambda_measured = A + B lambda_true,  A = dt0/(C L),  B = L_true/L

and a straight line gives both. It does not work. The two-parameter fit runs off:

      run 1   dt0 = 5381 +- 734 us   dL = -20.1 +- 3.0 m
      run 2   dt0 = 2335 +- 291 us   dL =  -6.6 +- 1.2 m
      run 3   dt0 = 2254 +- 434 us   dL =  -6.3 +- 1.6 m

with correlation -0.97 throughout. dL of -20 m out of 160, dt0 of 5381 us against
the 3000 us in use, and the runs 4 sigma apart: that is a fit sliding along the
degenerate direction wherever the scatter pushes it. Each parameter alone is
modest and they describe the data equally well - t0 alone 446 us at rms 0.0158 A,
L alone +0.75 % or +1.20 m at rms 0.0168 A - so the data do not choose between
them. The lever is real in principle and far too small against a scatter of 1.3 %
in lambda. I overestimated it.

What IS real is that the error is not flat in wavelength:

      1/lambda   1.382  1.247  1.156  1.060  0.919  0.745
      error, %   +3.84  +3.26  +2.51  +2.57  +1.62  -0.31

A pure L error would be a constant, so a wavelength-dependent term exists. But it
is confounded with the weak-peak bias already measured at about +0.9 %: sigma
radial is 0.0393 + 0.0115|Q|, so the short-wavelength peaks are the broadest and
weakest ones, and a weak peak is pulled by the background under it. These data
cannot separate those two, and modelling further without a calibrant would be
fitting the confusion.

So the conclusion of the earlier t0/L work stands rather than falls: measure the
pair and apply the pair, DIFC and ZERO style, on a standard measured over the same
wavelength range as the sample.

## 85. Every validated result was made with t0 = 0, not 3000 (28 Sep 2026)

`sx_magic.py peaks index` on 28 Sep no longer reproduced section 83: runs 1 and 2
indexed with the shape right to 0.05 % but the scale at -5.3 and -5.5 %, and run 3
did not index (pass 1 hit the 5 % drift clamp). Nothing in the code had changed:
every archived revision, r20 to r86, takes t0 from the instrument parameter 't0'
and falls back to 3000. Rerunning the same stages with t0 forced to 0 reproduced
section 83 exactly - 558/501/520 peaks, 84/66/37 indexed, scale +1.24/+0.93/
+0.64 % (a, b, c of run 1). So the parameter Mantid found up to 26 Sep said 0,
and now the search finds `MAGiC_Parameters.xml` with 3000. Which file it was is
not known from here (the instrument directory, most likely).

Consequences:
* the "t0 = 3000 in use" of sections 70-72 and 84 was in fact t0 = 0; the
  t0-alone fit of section 84 (+446 us) is then t0 ~ 450 us absolute;
* the Ge powder validation "t0 = 3000 to 0.126 %" needs the same check;
* `sx_magic.py` now takes t0 from `T0_US` only (set to 0, which reproduces the
  validated state) and prints the instrument parameter when it differs.
  `magic_workflow.py` must be compared at `--t0 0`.

## 86. Why magic_workflow.py did not index what sx_magic indexes (28 Sep 2026)

Three differences, found by running the workflow's `_orientation` offline, in
plain numpy, on sx_magic's own saved peak lists (sx_peaks/fe4o5_*_q.npz, t0 = 0):

1. FindPeaksMD without PeakDistanceThreshold. Mantid's default 0.1 A-1 splits a
   MAGiC peak - a streak ~0.3 A-1 long along Q at |Q| = 5 - into several; the
   workflow found 4x the peaks sx_magic finds at the same density factor. Now
   0.25, as sx_magic (--peak-distance).
2. A trial orientation was scored by the capped Mahalanobis mean over ALL
   peaks, 500-800 of which are mostly background. Now as sx_magic: the count
   indexed among the 80 brightest, capped score as tie-break; seeds are the 11
   brightest below 3.2 A-1 with the window widened until they carry >= 150
   candidates. Old scoring on sx's peaks: 71/5/7 indexed; new: 71/64/35.
3. The radial width was fitted as sqrt(a^2 + (b|Q|)^2) with a free a. The clouds
   sit at |Q| 4-9, so a is barely determined; one run gave a = 0.088, doubling
   the radial window at the seeds, and with it runs 2 and 3 fail again
   (71/3/5). Radial is now b|Q| alone, which is the TOF physics anyway.
   With b = 0.0187 (what the fit gives) the new search indexes 74/66/35 on
   sx's peaks - sx_magic itself gets 84/66/37 after its second pass.

The free lattice search (no --cell) still finds nothing on these peaks, even
sx's; sx_magic never had a working free search for Fe4O5 either (ubfft failed).

## 87. magic_workflow indexes all three runs; omega goes into the NeXus (28 Sep 2026)

With the fixes of section 86, `magic_workflow.py --cell ... --t0 0` indexes
72/65/32 -> 83/73/37 after re-indexing on the refined cell (sx_magic: 84/66/37),
0 errors. The cell comes out +2.26/+2.32/+2.21 %, shape right to 0.1 %: a pure
scale, i.e. the t0 question of section 85, not an indexing one.

The relative orientations, taken modulo the four proper rotations of the
orthorhombic lattice (the check now does this; before, it reported "axes do NOT
agree" for correct orientations): run1->run2 90.02 deg, run1->run3 126.88 deg,
both about +y, axes agreeing to 0.11 deg.

McStas (mcstas_orientation.py) has the sample rotated 90, 0 and 37 deg about -y
in runs 1, 2, 3, i.e. atan2(R02, R00) = -90, 0, -37. The log value
-angle - 90 = 0, -90, -53 reproduces the measured differences: -90 == +90 and
-53 == +126.9 modulo the 2-fold about b, which lies along y. This is the
convention section 17.1 found for batch_convert.py (whose source is lost).

`mcstas_to_nexus_v3.py` now derives omega from the sample's rotation matrix in
the McStas file (sampleMantid, else arm_sample_rot_1), checks it is a pure
rotation about the vertical, and writes sense*angle + offset (defaults -1, -90;
--omega, --omega-sense, --omega-offset) into
entry/instrument/sample_stick_rotation/value, where a CODA file carries it.

Note: the converter's --write-parameters defaults to MAGiC_Parameters.xml with
t0 = 1000*delta_t = 3000 us. That is where the 3000 of section 85 comes from;
pass --write-parameters "" when reconverting.

## 88. Open: --assign-by-position ignores the real detector shape (Iurii, 28 Sep)

McStas scatters onto rectangular plates, but the real MAGiC segments are
trapezoidal vertical segments, and that shape is described correctly by the
voxelization map (voxelization.py), not by the plate. So not every event McStas
records lies inside a real voxel of bank A or B. --assign-by-position snaps
EVERY event to its nearest voxel of mccode_v2_geometry.npz, which keeps events
that fell outside the true detector volume and puts them on edge voxels.
To be done as its own task: test each McStas event position against the
voxelization map, drop those outside any real voxel, and assign the rest.
(Also note: the mesh carries bank A at 10 deg, so it is only valid for runs at
that angle - section 67.)

## 89. One converter: batch_convert.py (28 Sep 2026)

mcstas_to_nexus.py, _v2 and _v3 are archived (archive/converters/); their code is
now inside batch_convert.py, which is the only converter. Fixed on the way:

1. omega was written as the raw McStas angle atan2(R02, R00) (-90, 0, -37),
   not as the goniometer angle; now log = sense*angle + offset, -1 and -90 by
   default (0, -90, -53), which matches the measured orientations (section 87).
2. write_goniometer deleted the template's NXlog `value` inside the
   sample_stick_rotation NXpositioner and put bare datasets there; now the
   NXlog is filled as a CODA file has it (value, time in absolute ns,
   average/min/max, units deg instead of the template's mm).
3. start_time/end_time were moved per run but the pulse times were not, so a
   file's events lay before its own start; now the pulses move with the run.
4. --idf defaulted to rebuilding MAGiC_Definition.xml from the first run,
   i.e. overwriting it with that run's bank angle baked in; now the given IDF
   (default MAGiC_Definition_zero.xml) is embedded, --build-idf is explicit.
5. No MAGiC_Parameters.xml is written (t0 belongs to the reduction, section 85).

Mantid does not read logs from inside an NXpositioner (neither this layout nor
the old one); magic_workflow.py reads sample_stick_rotation with h5py, as it
reads detector_a_rotation, and makes it the goniometer log `omega_nexus`.

Also seen: with the three _om files converted by v3 (identical run start and
pulse times), runs 2 and 3 showed TOF +3000 us inside one workflow session but
not when loaded alone; not understood yet - tof_check.py tests it.

## 90. The +3000 us came from MAGiC_Parameters.xml (28 Sep 2026)

tof_check.py, three files loaded into one Mantid session: the first came in right,
every later one had its TOF raised by exactly 3000 us at LoadEventNexus itself
(21288 -> 24288 .. 74000 for run 2), before any LoadInstrument. With
MAGiC_Parameters.xml (t0 = 3000) moved to archive/MAGiC_Parameters_t0_3000.xml,
all three load correctly in any order. So Mantid applied the file's t0 to the
event times of every file after the first - not documented behaviour we know of,
and a strong candidate for how "t0 = 3000 in use" and "effectively t0 = 0" (section
85) could both have been true at different times. The file is gone for good:
t0 is set in the reduction only (sx_magic T0_US, magic_workflow --t0), and
batch_convert.py no longer writes it.

## 91. Goniometer from the files works; frame unwrapping is a separate task (28 Sep 2026)

With batch_convert.py files (omega 0/-90/-53 in sample_stick_rotation) and no
MAGiC_Parameters.xml, magic_workflow.py indexes 85/73/37 and every run has the
same orientation in the sample frame to 0.066 deg - the logged angles are right.
Two bugs found on the way: spin_of() returned "no rotation" for a half turn (the
axis of a 180 deg rotation is not in the antisymmetric part; used for the
refinement's starting rotation too), and PredictPeaks ran on the LeanElasticPeak
list, which carries no goniometer, so runs 2 and 3 were predicted at omega = 0
(I/sigma 0). Now it predicts from the run's MD workspace with the run's UB.

OPEN (task of its own): events from the previous pulse. The converter drops
every McStas event outside --tof-window 21,71 ms (~15 %): lambda < 0.52 A and
lambda > 1.76 A. McStas times are true flight times, so the simulated files
contain no previous-pulse events at all. On the real instrument a slow neutron
of lambda > 1.76 A arrives in the NEXT frame and shows up at t - 71.43 ms, i.e.
below 21 ms. Neither the converter nor the workflow handles that. To do: (1) the
converter optionally folds McStas times modulo 71.43 ms, as the detector would
see them, instead of dropping; (2) the workflow unwraps (t < t_split ->
t + 71.43 ms) where the chopper settings guarantee no overlap, and uses the
extended band.

## 92. First complete chain on files with the goniometer in them (28 Sep 2026)

fe4o5_{1,2,3}_om.nxs (batch_convert.py), magic_workflow.py --cell ... --centring C
--t0 0 --two-theta-min 20 --lambda 0.62,1.75 --norm vanadium.nxs: 85/73/37
indexed, one orientation for all runs to 0.066 deg, cell +2.22 % uniformly
(t0), 81/74/65 reflections predicted and integrated, median I/sigma 1.5/3.0/0.0,
centroids moving a median 0.09-0.10 A-1 (about one radial sigma at |Q| = 5).
Written: fe4o5_om_all.csv and one .int/.csv per run. Run 3 stays the weak one,
as in section 49.

## 93. The integrated intensities of magic_workflow.py are wrong (28 Sep 2026)

check_intensities.py compares fe4o5_om_all.csv with F^2 from fe4o5.hkl, with the
metrics of section 57 (sx_magic, local 3 sigma: corr 0.93-0.97, R(F^2) 0.31-0.37):

      run            I/sigma > 3        corr
      fe4o5_1_om     37 reflections     0.17
      fe4o5_2_om     34                 0.23
      fe4o5_3_om     16                 0.42

The failure is not statistical: strong reflections come out significantly
NEGATIVE (-3-3-6 at -21 sigma, F^2 = 73), and symmetry equivalents that must be
equal in mmm are not ((-3,1,-7) +822 against (-3,-1,-7) -278; (-2,-2,-4) 4020
against (-2,2,-4) 544). Negative at many sigma means the background shell holds
more than the core: the ellipsoid is not where the peak is, or the shell reaches
a neighbour. The predicted positions still move ~0.1 A-1 on centroiding.

Next session, first task: compare the workflow's integration step with
sx_magic's `integrate` stage on the same run, the way indexing was compared in
section 86 - same peak list, same UB, then find where they part.

## 94. Where the workflow's integration parts from sx_magic's (28 Sep 2026)

The integration KERNEL is the same code in both (local frame, (r/a)^2 +
(rho/b)^2 <= 1, collar 1.0-1.8 b across Q, LOCAL_HALF/BINS identical). They
part in what goes into it:

| | sx_magic `integrate` | magic_workflow (section 92 run) |
|---|---|---|
| reference key in the check | (k, h, l), HKL_TRANSPOSE (section 55) | check_intensities.py used (h, k, l) |
| ellipsoid size | 3 sigma | 2.5 sigma |
| sigma along Q | 0.0393 + 0.0115 abs(Q) | 0.0175 abs(Q) (proportional, made for indexing, section 86) |
| sigma across Q | 0.0140 + 0.0019 abs(Q), the WIDER of the two directions | sqrt(0.0125^2 + (0.0013 abs(Q))^2), the MEAN of the two |
| b at abs(Q) = 4 / 8 | 0.065 / 0.088 A-1 | 0.034 / 0.040 A-1 |
| centroid radius | 0.15 | 2 sigma_r at the mean abs(Q), about 0.2 |
| UB | refined per run on centroided predictions, predicted again | the common UB; centroids move a median 0.09-0.10 A-1 |
| d range | 0.7-6.3 | from band and bank (rows down to d = 0.58) |

1. **The checker was wrong.** With the (k, h, l) key the same fe4o5_om_all.csv
   gives corr 0.697 / 0.643 / 0.710 (I/sigma > 3) instead of 0.17 / 0.23 / 0.42.
   check_intensities.py now transposes by default (`--straight` for the old
   key) and also prints R_int over mmm equivalents and the count below -3 sigma,
   which need no reference: R_int 0.54 / 0.30 / -, 43 rows below -3 sigma.
2. **The rest is real.** The workflow's box is about half as wide across Q as
   sx_magic's, so the collar (1-1.8 b) lies in the peak's own tails: that is the
   mechanism for reflections at -20 to -80 sigma. The across width was fitted
   as the mean of two directions that differ, and the radial one without a
   constant term, which is right for the indexing windows but truncates
   the integration at low abs(Q).

magic_workflow.py got three switches to reproduce sx_magic step by step
(defaults unchanged, so section 92 is reproducible):
`--int-shape sx` (sx_magic's sigma for the integration ellipsoid only; indexing
keeps the fitted one), `--centroid-radius R`, `--ub-per-run`. The version
before this is archive/magic_workflow_before_s94.py.

Test matrix (B, C, D) run by Iurii; results go below.

## 95. Integration task parked; correction to section 94 (Iurii, 28 Sep 2026)

Decisions:
* `--int-shape sx` is REMOVED again. There must be one peak shape: indexing and
  integration both take it from the same strong reflections, so a separate
  "integration shape" copied from sx_magic's old constants is the wrong fix.
  magic_workflow.py keeps only `--centroid-radius R` and `--ub-per-run`.
* The (k, h, l) transpose of section 55 is NOT to go into magic_workflow.py
  (it never was there): there is still an unresolved rotation/setting problem
  behind it, not solved in sx_magic either. It stays only in
  check_intensities.py, the local check in use now.
* check_intensities.py now also writes <table>_check.png: I/k against F^2 per
  run and all runs; I/(k F^2) against d, lambda, 2theta; mmm equivalents of the
  same run against each other (needs no reference).

Why the two shapes differ although both come from strong reflections - the
widths are measured with the same box and profile code (SHAPE_HALF, BINS, CORE
identical); they part only in how the widths are SUMMARISED:
1. across Q: step 5 takes the MEAN of the two transverse directions,
   sx_magic's `shape` took the WIDER one. The two transverse directions of a
   MAGiC peak are not equal (in-plane and out-of-plane of scattering), so the
   mean holds neither.
2. functional form: step 5 fits the radial width proportional to abs(Q) with
   no constant (chosen in section 86 so the INDEXING windows do not blow up at
   the seeds), the transverse one in quadrature; sx_magic fitted a + b abs(Q).
3. sx_magic's constants were measured on older files (before the zero IDF, t0
   and omega fixes), so they are not a reference either.
Proposed fix when the task resumes: one resolution function with three axes
(along, transverse in-plane, transverse out-of-plane), each fitted on the step-5
widths with a free constant where the abs(Q) range supports it; indexing uses
it as a window, integration as n sigma of the same function. Then the B/C/D
test matrix (with centroid radius and per-run UB) against sx_magic.

Status: PARKED. Resume from here.

## 96. assign-by-position: the trapezoid cut already happens, in read_h5.py (28 Sep 2026)

Task of section 88 resumed. Reading the chain:

* read_h5.read_detector_a_from_nexus() passes every McStas event through
  voxelization.voxelization_of_mcstas_events_for_detector_a(), which computes
  (n_vs, n_a, n_c) from the event position with the trapezoidal segment of
  voxelization.py (top a_t -> b_t and bottom a_b -> b_b vary linearly with
  depth) and DROPS every event with an index out of range. So events on the
  rectangular McStas plate outside the real segment never reach
  batch_convert.py. What batch_convert prints as "events in the McStas data"
  (68 015 696 for fe4o5_1) is already after that cut; how many were cut is
  printed nowhere.
* The tilt used for that cut is A_casette_omega from the McStas parameters;
  read_h5 falls back to 0 (not the -9.101 deg of DetectorA) if it is missing.
* --assign-by-position then snaps the surviving events to the nearest centre
  of the MESH (mccode_v2_geometry.npz, what the IDF is built from): median
  5.8 mm, 90 % below 8.5 mm. The mesh is trapezoidal too (y from -1.065 to
  +0.408 m), but tilted differently (section 11.1: azimuths agree at the front
  face and part by 1.31 deg at full depth). So the only events still handled
  wrongly are those inside the analytic segment and outside the mesh voxels,
  i.e. at the bank's edges - to be counted.

Open decision (Iurii): which volume is the real detector for the cut and for
the ids - voxelization.py (then the IDF should be built from it) or the mesh
(then the cut must be a point-in-voxel test on the mesh). Section 11.1 again.

check_assign.py <mcstas.h5> reads the raw bank-A events with h5py and prints:
fractions (count and weight) outside the analytic segments per face; the
distance to the nearest mesh centre for events inside and outside, with the
number beyond half a voxel diagonal; figure <stem>_assign.png (depth x height,
depth x azimuth, trapezoid drawn in).

## 97. Reference geometry decided: voxelization.py; the CODA mesh is outdated (Iurii, 28 Sep 2026)

Decision: the trapezoidal segments of voxelization.py are the real detector, so
the cut read_h5.py already makes is the right one. The detector_faces mesh of
the CODA template (and with it mccode_v2_geometry.npz and the IDFs built from
it: MAGiC_Definition_pairs.xml -> _zero.xml) is OUTDATED. Iurii will say when
the CODA file carries the new mesh; then the geometry npz and the IDF are
regenerated from it and --assign-by-position works on the new mesh unchanged.

Done now:
* read_h5.py prints, per bank, how many McStas events (and how much weight)
  survive the voxelization.py cut, and warns when A/B_casette_omega is missing
  from the McStas parameters (the fallback is 0 deg, not the -9.101 of
  DetectorA). Old copy: archive/read_h5_before_s97.py.
* batch_convert.py, --geometry: prints how many events lie further than half
  a voxel diagonal from their nearest mesh voxel. With a mesh that describes the
  detector of voxelization.py this must be ~0; with the current mesh it is the
  size of the disagreement. Report only, nothing is dropped. Old copy:
  archive/batch_convert_before_s97.py.
* check_assign.py (section 96) stays as the quick check without converting.

Section 88 is therefore closed on the conversion side; what remains waits for
the new mesh (open item: regenerate npz + IDF, rerun, the "further than half a
diagonal" count must drop to ~0). Section 11.1 is settled in favour of
voxelization.py.

### 96, measured (Iurii's run of check_assign.py on fe4o5_1.h5, 5 M of 142 M events)

A_casette_omega -9.101 deg (present), da_gamma 10 deg. Inside the voxelization.py
segments: 47.6 % of the McStas events (48.2 % of the weight). Out through the
top 35.6 %, the bottom 16.8 %, front/back ~0, sides 0 - exactly the rectangular
plate against the trapezoid. Of the events inside, 0.52 % (0.96 % of the
weight) lie further than half a voxel diagonal from the nearest (outdated) mesh
voxel, all in segment pair n_vs 0..1 at depth n_c 13..31: the mesh/analytic
disagreement is confined to the first segment. matplotlib is not in Iurii's
converter python; both check scripts now skip the figure then.

## 98. Previous-pulse neutrons: fold in the converter, unwrap in the workflow (28 Sep 2026)

Converter: build_event_arrays() ALREADY folds - frame = floor(t/T), offset =
t mod T - so a slow neutron goes into the next pulse at t - 71.43 ms. Nothing
reached it only because --tof-window 21,71 cut everything beyond the frame.
--tof-window is in true flight time and now plays the ideal bandwidth chopper:
a window beyond the frame edge, e.g. 22,92 (70 ms, lambda 0.54..2.26 A at
L = 160.7 m), is written folded; the converter prints how many events fold and
the resulting layout of the recorded frame (0..20.57 ms previous pulse, empty
20.57..22, 22..71.43 this pulse), and warns if the window is longer than a frame
(overlap, inseparable). The window is on time, not on lambda, so the empty
stretch is the same for every voxel and a fixed split is exact.

Workflow: --unwrap auto|MS. Right after LoadEventNexus (runs AND the
normalisation run), events below the split go to t + 71428.6 us
(FilterByXValue, ChangeBinOffset, Plus; event count checked). 'auto' finds the
widest empty stretch of the recorded frame (50 us bins, circular): across the
frame edge = nothing to unwrap (the current 21..71 files), inside = split at its
middle. Checked offline on synthetic times: 22..92 -> split 21.30 ms, gap
1.40 ms; 21..71 -> nothing to unwrap. The split is found once and used for
every file. t0 is applied after, so the unwrap is in raw frame time.
Not yet run in Mantid. Old copies: archive/*_before_s98.py.

### 98, run in Mantid (Iurii, 28 Sep 2026)

Converted with --tof-window 22,92 (fe4o5_{1,2,3}_uw.nxs, vanadium_uw.nxs): the
window keeps 99.9 % of the drawn events (21..71 kept 85 %), 13.5-17.0 % of
them fold into the next pulse; recorded frame 0..20.57 previous pulse, 20.57..22
empty, 22..71.43 this pulse, exactly as intended. Also printed now: 47.2-47.8 %
of McStas events inside the voxelization.py segments; 0.9-1.3 % of the kept
events further than half a voxel diagonal from the outdated mesh.

magic_workflow.py --unwrap auto: split found at 21300 us (gap 1400 us) on run 1
and used for all; 14.3 / 17.0 / 13.5 % of events moved (identical to the counts
the converter folded), vanadium 16.1 %. Event count conserved. Band
lambda 0.55..2.25 A (was 0.62..1.75).

      §92 (21..71, 0.62-1.75 A)  vs  §98 (unwrapped, 0.55-2.25 A)
      indexed after refinement   85 / 73 / 37      95 / 77 / 35
      cell                       +2.22 %           +2.14 / +2.21 / +2.13 %
      predicted & integrated     81 / 74 / 65      118 / 107 / 108
      rows with lambda > 1.76    0                 9 (3 with I/sigma > 3)

The unwrapped slow neutrons index with the rest and do not disturb the cell.
The gain in reflections is mostly from the wider band at the SHORT end and the
larger lambda range for prediction; beyond 1.76 A there are few reflections in
this bank's 2theta range. Integration quality unchanged (section 95, parked).

Section 91's open item is done for the simulation. For the real instrument the
chopper passes a LAMBDA band, i.e. a time band that grows with L2 (0.3 % across
the bank); a fixed split is then only safe while the recorded gap is wider than
that spread - frame_gap() will show it on real data.
New reference run: the _uw files with --unwrap auto --lambda 0.55,2.25.

## 99. Does sx_magic still work on the new files? Test set-up (28 Sep 2026)

Note: the mesh has NOT changed (still the outdated CODA mesh, npz and IDFs);
what changed is the converter's time window (22..92 ms, folded) and the
unwrapping. sx_magic knew neither, so it got:

* run-time options on the command line, mixed with the stage names:
  sample=fe4o5|ge|c60, suffix=_uw (runs, VANADIUM, POWDER_RUN and the vanadium
  cache all get it; sx_peaks outputs are keyed on the file stem, so the old
  results stay), unwrap=auto|ms (in load_prepared, right after LoadEventNexus,
  same algorithm as magic_workflow), lambda=lo,hi.
* measured_omega(): a label with the suffix falls back to the base label
  (fe4o5_2_uw -> fe4o5_2 in omega.json), same McStas files.
* defaults bound at definition time fixed: build_vanadium(path=None),
  reference_*(filename=None) now follow the configured sample.
Old copy: archive/sx_magic_before_s99.py.

Test matrix, A = old files as before, B = _uw files, unwrap=auto, 0.55..2.25 A:
  Fe4O5    vanadium peaks index integrate compare   (reference 84/66/37 indexed,
           scale +1.18/+0.71/+0.74 %, shape <= 0.22 %; compare corr/R(F2))
  Ge       powder
  C60      sample=c60 peaks ubfft
Ge and C60 need converting to _uw first (scipp environment).

## 100. The instrument file from voxelization.py; omega only from the NeXus file (Iurii, 28 Sep 2026)

Iurii, correcting section 97: voxelization.py is the procedure that assigns the
detector ID to a registered neutron, so the positions Mantid uses must be
generated from the same model - there is nothing to wait for. Right. Section
97's "wait for the new CODA mesh" is withdrawn.

Checked offline: voxelization.py bank A at gamma 0, turned by +10 deg about y,
lies on the mesh (nearest mesh centre 4.2 mm median, 6.1 mm 90 %), 2theta 6.88..
75.37 against the mesh's 8.04..75.58. But the NUMBERING differs: for the same
position n_c agrees, n_vs runs the other way (n_vs_mesh ~ 120 - n_vs) and n_a
differs by the vertical binning. So the current chain (--geometry: snap to the
mesh, mesh ids, mesh IDF) and the new one (voxelization ids, voxelization IDF)
are each self-consistent, but ids of one are meaningless in the other.

New chain:
* make_idf_voxelization.py writes MAGiC_Definition_vox.xml: bank A (and B if
  B_casette_omega is known) at reference angle 0 (zero-IDF convention), omega_vs
  from the McStas parameters, structured 32 x 128 x 120 (693 kB), monitors from
  the CODA template, source at -159.397. --pairs plane (calc_xyz_by_id: both
  voxels of a pair on their shared plane; id round trip 50 % exact, 100 % within
  the pair) or --pairs centre (each voxel at the middle of its half segment,
  +-delta_gamma/4; round trip 100 %).
* batch_convert.py WITHOUT --geometry: the ids are voxelization's own.
* check_assign.py part 4: where inside the segment the absorbed McStas neutrons
  lie (t = 0 on the shared plane, 1 at the edge; uniform absorber -> mean 0.5,
  absorption on the plane -> ~0). That decides plane or centre for the
  simulation. Tested on synthetic events: 0.000 and 0.495.
* sx_magic: idf= and idf_gamma= options (idf=MAGiC_Definition_vox.xml
  idf_gamma=0); vanadium/powder take the suffix only if that file exists.

omega: sx_peaks/omega.json removed (moved to archive/omega_json_before_s100.json).
sx_magic.measured_omega() reads entry/instrument/sample_stick_rotation from the
run's NeXus file (h5py) and warns - identity goniometer - if the file carries
none (the pre-section-87 fe4o5_{1,2,3}.nxs). Stages `omega` and `orient` still
measure it from the data as a check but write nothing. The file values are
0/-90/-53 where omega.json had 0/90/127: they differ by 180 deg about the
vertical, which for this mmm crystal with U = I maps (h,k,l) -> (-h,k,-l), the
same reflections - only the index signs of runs 2 and 3 change.

## 101. The bank-angle sign was wrong all along; the vox chain becomes the default (28 Sep 2026)

Iurii: pairs on the shared plane (--pairs plane). check_assign.py part 4 agrees
for the simulation: mean t = 0.014, all weight in the first tenth - McStas
absorbs on the plane.

First run of the vox chain (fe4o5_{1,2,3}_vx.nxs, MAGiC_Definition_vox.xml):
indexed 6/10/5 - nothing. Cause: the file says bank A at +10, the workflow
turned it by -(10 - 0) = -10, and bank A came out at 2theta 0.03..59.91, which is
exactly voxelization.py turned by a standard right-handed R_y(-10) (checked
offline). The right place is R_y(+10): 6.88..75.37, on the 10-deg mesh to
4.2 mm (section 100). So:

* Mantid's RotateInstrumentComponent is right-handed about +y, and the McStas
  bank angle is the same rotation. The turn is +(gamma - gamma_file), in
  magic_workflow.py and in sx_magic.bank_a_correction().
* "Mantid angle = -delta gamma" (section 87) was an artefact: make_zero_idf.py
  put <rot val=+10> on the 10-deg pairs file, i.e. bank A at 20 deg, and the
  runtime -10 took it back to 10. Two opposite errors, exact only for runs at
  the file's own 10 deg. The C60 correction of section 67 (-5 from the 10-deg
  file) needs rechecking under the new sign: the C60 test will tell.
* The mesh chain is retired to archive/mesh_chain/: MAGiC_Definition.xml,
  _pairs, _zero, _c60, _vox_centre, make_zero_idf.py. mccode_v2_geometry.npz
  stays (check_assign.py compares against it).
* Defaults now: batch_convert --idf MAGiC_Definition_vox.xml (and no
  --geometry); sx_magic IDF_FILE vox, GEOMETRY_GAMMA_A 0, runs *_vx.nxs,
  vanadium_vx.nxs, powder_Ge_vx.nxs, sc_c60_vx.nxs, lambda 0.55..2.25, unwrap auto.
Old copies: archive/*_before_s101.py.

## 102. The vox chain works; first numbers (28 Sep 2026)

Sign fixed: bank A loads at 2theta 6.88..75.37 (turned +10).

magic_workflow.py on fe4o5_{1,2,3}_vx.nxs (unwrap, 0.55..2.25 A):
indexed 93 / 82 / 40 (mesh chain _uw: 95 / 77 / 35), cell +2.26 / +2.32 /
+2.21 %, sigma across Q = sqrt(0.0092^2 + (0.0018|Q|)^2) (scatter 0.0018, was
0.0032-0.0048). check_intensities (I/sigma > 3, (k,h,l) key):
corr 0.818 / 0.615 / 0.701, R_int 0.19 / 0.24 (mesh chain: 0.71 / 0.61 / 0.79,
R_int 0.61 / 0.39), 28 rows below -3 sigma (was 50-58). The integration is
still the parked problem of section 95, but it got clearly better with the
geometry the ids actually come from.

sx_magic (defaults = vox chain): index 96 / 67 / 34 (was 84 / 66 / 37), scale
+1.29 / -0.05 / +0.61 %, shape right to 0.09 / 0.15 / 0.12 %. integrate: 60/66,
58/64, 50/76 reach I/sigma > 3; R(int) 0.044 (run 1), 0.160 (run 3), merged
0.115. compare: R(F^2) = 0.310 over 115 reflections (section 57: 0.31-0.37),
correlation of logs 0.868.

Dead voxels: the vanadium leaves 12.9 % of voxels empty, but no longer "every
second one along a row" - the fraction grows with depth, 0 at n_c = 0 to 39 %
at n_c = 31: counting statistics behind 0.5 m of absorbing detector, not a
structural hole. Odd n_vs are emptier than even (16.5 against 9.3 %): McStas
absorbs ON the shared plane (t = 0.014), so which side of the pair gets an
event is decided by rounding at the plane. Worth telling the simulation side.

Ge powder (vox, 0.55..2.25 A): 15 lines, median d error -0.25 %, rms 1.44 %,
band medians -1.37..+2.55 %; alpha 1.040, dt0 -2256 us (corr -0.96). Not yet
comparable with section 74 (+0.97 +- 0.41 %): needs the same code on the old
chain and the vox chain at the old band.

C60: stage ubfft fails (FindUBUsingFFT, as in section 68 - not a new failure);
the test is stage `index` (section 68: 601 of 762). MAGiC_Definition_c60.xml
was "verified against roty(+5) of the mesh" = arm +15, which agrees with the new
sign, so C60 should index with its file angle 15 and no correction.

sx_magic: runs=, vanadium=, powder= options; the vanadium cache is named after
the vanadium file (vanadium_vx_normalisation.npz), so chains never share one.
The `vanadium` stage of this run had overwritten sx_peaks/vanadium_normalisation.npz
with the vx table; renamed to vanadium_vx_normalisation.npz.

## 103. Old chain against vox chain, same sx_magic (28 Sep 2026)

      sx_magic                  mesh chain (_om, 0.62-1.75)   vox chain (_vx, 0.55-2.25)
      indexed                   84 / 66 / 37                  96 / 67 / 34
      scale, %                  +1.18 / +0.71 / +0.74         +1.29 / -0.05 / +0.61
      shape, %                  0.06 / 0.22 / 0.10            0.09 / 0.15 / 0.12
      I/sigma > 3 (integrate)   52/68, 50/61, 26/59           60/66, 58/64, 50/76
      R(int) per run            0.140 / 0.131 / 0.071         0.044 / - / 0.160
      R(int) merged             0.136 (54 refl.)              0.115 (83 refl.)
      compare: common refl.     96                            115
      compare: R(F^2)           0.229                         0.310
      compare: corr of logs     0.964                         0.868
      dead-voxel mask           47.9 % (pair holes)           12.9 % (statistics)

      Ge powder                 mesh, 0.62-1.75               vox, 0.55-2.25
      lines                     12 (6 bands)                  15 (9 bands)
      median / rms d error, %   +0.51 / 1.45                  -0.25 / 1.44
      alpha, dt0                1.031, -1711 us               1.040, -2256 us

C60 on the vox chain, stage index, bank at its file angle 15 deg with no
correction: 670 of 729 peaks, cell shape right to 0.02 %, scale -0.39 %. This
settles the sign of section 101 on a second sample at a different angle.
(The log said "crystal system: orthorhombic": INDEX_SYSTEM was bound at import
to the default sample; sample= now updates it. The free fit still came out
cubic to 0.02 %.)

Reading: the vox chain gives more reflections, more of them strong, and
better internal agreement (R(int)), but agrees WORSE with the input F^2
(R(F^2) 0.31 against 0.23). Two things changed at once - geometry and band -
so the band has to be taken out: vox chain at 0.62-1.75. If R(F^2) comes back
to ~0.23 the wide band carries a correction problem (vanadium/flux at the
long-wavelength end, or the unwrapped slow neutrons); if not, the geometry.

## 104. Vox chain at the old band: partial result (28 Sep 2026)

Ge powder, vox chain, 0.62..1.75 A: 11 lines, median +0.40 %, rms 1.39 %
(mesh 0.62-1.75: 12 lines, +0.51 / 1.45; vox 0.55-2.25: 15 lines, -0.25 / 1.44).
The geometry change leaves the powder d errors where they were; the wide band
adds three high-angle bands of single lines.

Fe4O5 integrate at 0.62..1.75 on the vox chain: R(int) 0.043 (run 1), 0.063
(run 2) against 0.140 / 0.131 on the mesh chain at the same band - the vox
geometry is the more self-consistent one, independent of the band. Run 3
crashed: FindUBUsingIndexedPeaks "invalid hkl or Q values" on the centroided
predictions (in this band all its reflections have h = 0, so the peak set is
coplanar and the UB has no solution; with the wide band a few h != 0 appear).
sx_magic now catches that and integrates on the given cell, unrefined, instead
of stopping. compare did not run, so R(F^2) for vox-narrow is still missing.

## 105. The vox geometry is the better one; the wide band is what costs (28 Sep 2026)

      sx_magic, Fe4O5         mesh 0.62-1.75   vox 0.62-1.75   vox 0.55-2.25
      R(int) merged           0.136 (54)       0.052 (58)      0.115 (83)
      compare: common         96               96              115
      compare: R(F^2)         0.229            0.186           0.310
      compare: corr of logs   0.964            0.970           0.868
      corr of logs with lambda                 -0.076          -0.171

At the same band the voxelization.py geometry beats the mesh on every number:
R(F^2) 0.186 is the best this project has produced, merged R(int) 0.052.
Widening the band to 0.55-2.25 is what degrades it, and the residual then
correlates with lambda (-0.17): reflections at the band ends come out weaker
than F^2 says. Suspects: the normalisation at the ends (vanadium flux beyond
1.75 A = unwrapped events, and below 0.62 A), coverage at the band edges, the
lambda^4 Lorentz factor amplifying a small flux error. Next test: one end at a
time - lambda=0.55,1.75 and lambda=0.62,2.25.
(Run 3 at 0.62-1.75 integrated on the given cell: FindUB failed, all h = 0.)

## 106. It was not the band: run 3's per-run cell (28 Sep 2026)

      vox chain, sx_magic      0.62-1.75   0.55-1.75   0.62-2.25   0.55-2.25
      R(F^2)                   0.186       0.310       0.185       0.310
      corr of logs             0.970       0.853       0.972       0.868
      R(int) merged            0.052       0.116       0.050       0.115
      run 3 per-run cell       FindUB fails  a=3.0395   FindUB fails  a=3.0389

The long end (unwrapped neutrons up to 2.25 A) is harmless: 0.185, and more
reflections. Everything that goes wrong goes wrong when the band reaches below
0.62 A - and that is exactly when run 3 gets its first h != 0 reflections, so
FindUBUsingIndexedPeaks stops failing and "refines" a on a handful of short-
wavelength peaks to +5.2 % (3.039 against 2.891). Run 3's predictions then sit
on a wrong lattice: R(int) of run 3 0.156-0.160, and R(F^2) 0.31 for all runs.

Fix in stage integrate: a per-run cell with any edge more than MAX_CELL_DRIFT
(3 %) from the given one is not trusted; the orientation alone is fitted on the
given cell (CalculateUMatrix). Old copy: archive/sx_magic_before_s106.py.
magic_workflow.py is not affected (one common, refined cell for all runs).

### 106, checked (Iurii's run, 0.55-2.25 A)

Run 3's cell (a = 3.039, +5.1 %) rejected, orientation only on the given cell:
R(F^2) 0.310 -> 0.225, corr of logs 0.868 -> 0.950, 111 reflections in common,
merged R(int) 0.087; runs 1 and 2 R(int) 0.044 / 0.042. Not yet the 0.186 of the
narrow band, and the residual still correlates with lambda (-0.18): run 3 is
integrated on the NOMINAL cell while the trusted runs refine to about +1 %
(t0/L). The fallback now uses the given cell times the mean scale of the runs
already trusted in that pass.

## 107. The short end of the band is the problem, through its low flux (28 Sep 2026)

The scale fallback changed nothing (R(F^2) 0.2248 against 0.2252). Per run, from
sx_peaks/fe4o5_*_vx_hkl.npz of the 0.55-2.25 run, (k,h,l) reference, one scale:

      run   n    R(F^2)   corr of logs   share at lambda < 0.62
      1     60   0.213    0.972          4   (I/kF median 0.51)
      2     58   0.191    0.979          3   (0.97)
      3     33   0.372    0.873          12 of 33

Runs 1 and 2 are as good as the narrow band. Run 3 is not, and a third of its
reflections sit at 0.55-0.62 A. That is below where the incident spectrum
really starts: step 2 of the workflow puts the 2 %-of-maximum edge of the frame
at 26.3-27.5 ms, lambda 0.649-0.678 A. Between 0.55 and 0.65 A the flux is a
tail, the vanadium table divides by a small, noisy number, and lambda^4 in the
Lorentz factor weights exactly that end least. So the band should start where
the flux does - about 0.65 A - not at the converter window.
Test: lambda=0.65,2.25.

### 107, checked: lambda 0.65-2.25 A

R(F^2) 0.1835, corr of logs 0.975, merged R(int) 0.051 (runs 0.047 / 0.056 /
0.085), 95 reflections in common. The best numbers so far, equal to the narrow
band's 0.186 and with the long end (unwrapped neutrons) kept. Run 3 again has
only h = 0 reflections, FindUB fails, integrated on the given cell. The
residual still correlates -0.20 with lambda: a real, smaller correction left
(normalisation or Lorentz), not a band-edge artefact.
Default now: sx_magic lambda_band (0.65, 2.25); workflow reference --lambda 0.65,2.25.

## 108. The (k,h,l) transpose: what the data fix, and what a frame convention can and cannot do (29 Sep 2026)

Iurii's hypothesis: no transpose in McStas; the UB is in Busing-Levy notation
(z vertical) while the NeXus/McStas local frame has y vertical.

1. All six index permutations against the vox-chain intensities (0.65-2.25 A,
   sx_peaks/fe4o5_*_vx_hkl.npz):

      our (h,k,l) <- file    n     R(F^2)   corr run1 / run2 / run3
      h k l                 127    1.51     0.22 / 0.44 / 0.29
      k h l                 124    0.183    0.97 / 0.92 / 0.97
      the other four       49-70   2.0-4.4  -0.5 .. +0.4

   Only the h<->k swap works, and it works for all three runs.

2. What that means, independent of any frame: the file's FIRST index sits on
   the lattice direction with the 9.80 A spacing, the second on 2.89 A, the
   third on 12.58 A. Our labels come from lengths (a* = 2.14, b* = 0.64,
   c* = 0.50 A^-1 measured), so the crystal McStas simulated had its index-1
   vector 9.80 A long and its index-2 vector 2.89 A long.

3. In the laboratory frame (run 2, McStas sample rotation 0; the Mantid and
   McStas lab frames coincide - the detector positions from voxelization.py
   land where Mantid puts them): index 1 (9.80) along y, vertical; index 2
   (2.89) along z, the beam; index 3 (12.58) along x.  The default
   Single_crystal construction from a header (a along x, b along y, c along z)
   would put 2.89 along x and 12.58 along z.

4. A change of Cartesian frame (z-up <-> y-up) is a rotation or a relabelling
   of the x,y,z COMPONENTS: it moves every lattice vector to a new direction
   but keeps each vector's length with its own index. On its own it can explain
   the orientation part (3) - where each axis points, the -90 deg omega offset,
   even the sense -1 - but not (2), which needs index 1 to carry lattice_b's
   length. That takes a relabelling of the VECTORS: e.g. the orientation
   vectors ax..cz written from a matrix whose rows and columns mean different
   things in the two conventions (Busing-Levy/Mantid UB have a*, b*, c* as
   COLUMNS in the lab frame; ax..cz are the direct vectors as ROWS), or a
   reflection list in a setting with a = 9.80, b = 2.89. A frame change plus
   such a row/column confusion is exactly how "UB in Busing-Levy, z up" would
   produce a pure h<->k swap - so the hypothesis is plausible, but in that
   combined form, and only the actual parameters can decide.

5. Section 15.4 (an earlier McStas file) read ax..cz = 0 on Single_crystal. If
   the current files are the same, the lattice came from the header of
   whatever .hkl McStas read, and the question becomes which file that was.

mcstas_crystal.py <mcstas.h5> dumps what Single_crystal received (all its
parameters, position, rotation, the simulation parameters, and the instrument
source around Single_crystal if stored). Next: run it on fe4o5_2.h5
(rotation 0, so its frame is the lab frame) and fe4o5_1.h5.

## 109. The transpose is in McStas Single_crystal, and it is a swap of a and b (29 Sep 2026)

Iurii sent MAGiC_instr.instr (McStas 3.7.14). The sample:

    SPLIT 10 COMPONENT sampleMantid = Single_crystal(
     reflections = "fe4o5.hkl", radius = 0.001*sample_radius,
     mosaic = sample_mosaicity, barns = 0)
    AT (0, 0, 0) RELATIVE arm_sample_rot_3

mcstas_crystal.py on fe4o5_2.h5: ax..cz = 0 and aa = bb = cc = 0 on the
component, so the cell comes from the .hkl header (lattice_a 2.89060, lattice_b
9.80240, lattice_c 12.58040, lattice_aa/bb/cc 90). The header values are applied
only where a parameter is zero, the angles become non-zero, and Single_crystal
takes its "lengths and angles" branch (McCode main, mcstas-comps/samples/
Single_crystal.comp):

    as = info->m_a;  bs = info->m_b;  cs = info->m_c;
    info->m_bz = as;                     info->m_by = 0;  info->m_bx = 0;
    info->m_az = bs*cos(cc);             info->m_ay = bs*sin(cc);  info->m_ax = 0;
    info->m_cz = cs*cos(bb);
    info->m_cy = cs*(cos(aa) - cos(cc)*cos(bb))/sin(cc);
    info->m_cx = sqrt(cs*cs - cz*cz - cy*cy);

For Fe4O5 that is  a = (0, 9.80240, 0),  b = (0, 0, 2.89060),  c = (12.58040, 0, 0):
the vector called a carries lattice_b's length and the vector called b carries
lattice_a's. Reflections are then placed at tau = h a* + k b* + l c*, with h,k,l
and |F|^2 read from the file in its own setting - so every |F(h,k,l)|^2 sits at
the position of (k,h,l). That is the transpose, exactly.

It also reproduces the measured geometry of section 108 point 3, with no frame
transformation at all: run 2 (McStas rotation 0) has index 1 (9.80) along y,
index 2 (2.89) along z, index 3 (12.58) along x. The McStas and Mantid lab frames
are the same.

Iurii's intuition about a z-axis convention is in there: the construction is
Busing-Levy-like, one reference vector along z and the next in the yz plane at
the angle gamma, with alpha and beta measured as if the z vector were a. The
angles are handled consistently for that reading; only the two lengths and the
names a/b are swapped. Ge and C60 are cubic (a = b), which is why they never
showed it.

Consequences:
* The Fe4O5 simulation is a crystal whose h and k are exchanged relative to the
  .hkl it read. Our reduction is right; the reference for these files is F(k,h,l)
  (check_intensities.py default, sx_magic HKL_TRANSPOSE). No change needed in
  magic_workflow.py.
* To simulate the intended crystal: give the direct vectors AND keep the header
  from supplying angles, e.g. ax = 2.89060, by = 9.80240, cz = 12.58040 with
  reflections = "fe4o5_direct.hkl" (the same file without the lattice_* lines,
  written here). McStas should then print "Mode: Direct mode lattice". Setting
  only ax..cz is NOT enough while the header has lattice_aa/bb/cc: the angles
  come from the file, the "lengths and angles" branch runs and overwrites the
  vectors.
* Worth reporting upstream (McCode, Single_crystal.comp).
* The goniometer: ROTATED (0, sample_omega, 0) is stored as a rotation of
  -sample_omega about y, so batch_convert's log = -angle - 90 = sample_omega - 90.
  The -90 only chooses which U is called zero; log = sample_omega would make
  U the McStas component frame.

### 109, closed (Iurii reports it to the McStas developers)

* sx_magic: the transpose is a property of the SAMPLE's simulation, no longer a
  hard-coded constant: SAMPLES["fe4o5"]["hkl_transpose"] = True, option
  transpose=0|1 for files simulated with explicit ax..cz.
* check_intensities.py: default stays (k,h,l); --straight for such files.
* magic_workflow.py needs nothing: it indexes by lengths and never reads |F|^2.
* Section 58's "forbidden reflections in the predicted list" is explained by
  the same swap: in our labels the simulated crystal is Cmcm with a and b
  exchanged, so its extra condition is 0kl: l = 2n (the file's h0l). PredictPeaks
  only applies the C centring, so those reflections are predicted and come out
  near zero. Harmless; a space-group filter would remove them.
Only open: confirm with a new simulation (fe4o5_direct.hkl + ax..cz) that
--straight / transpose=0 then fits.

## 110. t0/L: in a simulation L is known, and the instrument file's L1 is not it (29 Sep 2026)

From MAGiC_instr.instr and the McStas component positions:
* the source (ESS_butterfly) is at the absolute origin; the sample
  (sampleMantid) at (-0.034, -0.6742, 154.4973) m, so the moderator-to-sample
  distance is 154.4988 m (the guide kinks add nothing measurable);
* the instrument file carries L1 = 159.3970 m. It comes from
  mantid_source_pos = -(EGS1_el1_pos + ltot + sample_pos) = -(6.897 + 151 + 1.5),
  the "sourceMantid" arm placed 4.898 m BEHIND the real moderator;
* 4.898 m is what a 1 A neutron flies in 1.238 ms, and delta_t23 = 1.25 ms is
  the instrument's "centre time of the pulse". Whether by design or not, the
  extra length absorbs the emission time - but only at lambda near 1 A.

With t0 = 0 and L1 = 159.397 the wavelength of an event is off by
t/(t - t_e) * L_true/L_file:  +1.7 % at 0.65 A, 0.0 % at 1.0 A, -1.0 % at 1.5 A,
-1.6 % at 2.2 A (t_e = 1.25 ms assumed). A ZERO-type error, zero near 1 A. It
explains the run-dependent cell scales (+1.29 / -0.05 / +0.61 %, each run's
peaks sit at different lambda), the Ge band-by-band d errors, and it feeds the
intensities through lambda^4 and the flux table (the -0.20 lambda residual).

The fix is not a fit of two correlated numbers but: L1 = 154.4988 m from the
geometry, and t0 alone from Ge with L held - one parameter, no correlation.

Done:
* sx_magic takes L1 from the instrument file actually loaded (was the constant
  MODERATOR_Z, used in DIFC and in the printed L); options t0=US and fix_l=1
  (stage powder fits dt0 alone: d_true - d_meas = dt0/DIFC).
* make_idf_voxelization.py --source-z -154.4988 writes the IDF with the true L1.
Old copy: archive/sx_magic_before_s110.py.
Test: Ge with fix_l=1 -> t0; then Fe4O5 and C60 `peaks index` at that t0 - the
cell scale should go to ~0 on every run, and the Ge band medians flat.

### 110, first result: L from the geometry holds, t0 = 1.7 ms

Ge powder, vox chain with L1 = 154.4988 m (MAGiC_Definition_vox_L1.xml), t0 = 0:
* L free:  alpha = 0.9984 +- 0.0070 -> L = 156.15 +- 1.09 m against 155.90 from
  the geometry (L1 + 1.4); t0 = 1623 +- 406 us. The free fit now lands ON the
  geometric L (it gave 154.59 +- 0.51 with the old L1 of 159.397).
* L held:  t0 = 1715 +- 106 us (passes: 1450, 1568 +- 60, 1715).
t0 = 1.7 ms is the mean emission time (ESS pulse 2.86 ms, delta_t23 = 1.25 ms
the pulse centre, plus moderation). The 4.9 m of the old L1 had stood in for it.
At t0 = 0 every Ge band still reads +1.8 .. +4.1 % (median +2.67 %): expected,
that is the t0 not yet applied. Check next with t0 = 1715.

### 110, checked at t0 = 1715 us, L1 = 154.4988 m

      Ge powder             before (L1 159.397, t0 0)   now
      median / rms, %       -0.25 / 1.44                -0.03 / 0.85
      worst band, %         2.55                        0.95 (no trend with 2theta)
      free fit              alpha 1.040, t0 2256        alpha 1.0010 +- 0.0050, t0 1833 +- 291

      Fe4O5 sx_magic index  before                      now
      indexed               96 / 67 / 34                89 / 74 / 40
      cell scale, %         +1.29 / -0.05 / +0.61       +0.05 / +0.25 / -0.03
      shape, %              0.09 / 0.15 / 0.12          0.03 / 0.07 / 0.09

      C60                   670/729, scale -0.39 %      692/766, scale -0.64 %, shape 0.00 %

The calibration question of sections 70-72 and 84 is closed for the
simulation: L from the geometry, t0 = 1715 us from Ge with L held, and the
Fe4O5 cells come out at their input values to 0.25 % on every run. C60's -0.64 %
cannot be judged: its 14.17 A is a literature value written into SAMPLES, not
what the simulation read (c60.hkl is not here).

Intensities in that run: R(F^2) 0.214, corr 0.967, lambda residual -0.25 -
slightly worse than 0.184, but the vanadium table (sx_peaks/
vanadium_vx_normalisation.npz) was the one built with the OLD L1 and t0 = 0, so
flux and sample were on different wavelength scales. Rerun with stage vanadium.

Defaults now: MAGiC_Definition_vox.xml carries L1 = 154.4988 (the 159.397
version is archive/MAGiC_Definition_vox_L1_159.397.xml); make_idf_voxelization
--source-z default -154.4988; sx_magic T0_US = 1715; workflow reference run
with --t0 1715.

### 110, with the vanadium table rebuilt at the new calibration

sx_magic vanadium integrate compare: R(F^2) 0.192, corr 0.971, merged R(int)
0.048, 92 reflections; residual against lambda -0.19, against d -0.32. So the
calibration leaves the intensities where they were (0.184 before); the lambda
residual is NOT a calibration effect - it is the normalisation / Lorentz
question, a task of its own.

magic_workflow.py (--t0 1715, L1 154.4988): indexed 85 / 75 / 37; its common
cell refines to +0.80 / +0.90 / +0.83 % (was +2.1 .. +2.3 %). What is left is
the workflow's estimator: it refines on every indexed peak, and weak high-|Q|
peaks are biased outward (section 74); sx_magic takes the brightest 15 % and
gets +0.05 / +0.25 / -0.03 % from the same data.

## 111. The "lambda residual" was the wrong number; the real one is the far edge of the bank (29 Sep 2026)

The -0.19 / -0.25 "against wavelength" that compare prints is the correlation
of log I itself with log lambda - it carries the structure (|F|^2 falls with d)
and says nothing about a missing correction. The residual log(I / k F^2) of the
calibrated vox run (121 reflections, sx_peaks/*_vx_hkl.npz):

  corr with log lambda -0.08, log d +0.07, log sin(theta) -0.20, log F^2 -0.32

  median I/(k F^2), common k:
  lambda   0.65-0.8 1.04 (36)  0.8-0.95 1.03 (32)  0.95-1.1 1.01 (21)
           1.1-1.3 0.93 (15)   1.3-1.6 0.91 (9)    1.6-2.3 0.88 (8)
  2theta   20-30 1.08  30-40 0.96  40-50 1.01  50-60 1.00  60-70 1.03
           70-80 0.73 (14)
  |F|^2    0-10 0.99  10-30 1.02  30-80 1.07  80-150 0.93  150-400 0.90

The one large effect: the 14 reflections above 2theta = 70 deg are 27 % low.
Without them R(F^2) = 0.144 (107 reflections) against 0.189 - the best number
yet. Bank A reaches 75.4 deg only at its corners; in the horizontal plane its
last segment is near 72 deg, so a peak above 70 deg is likely cut by the side
edge of the bank. What remains after removing them is small: ~5 % lower
above 1.1 A, and a mild extinction-like fall for the strongest |F|^2
(slope of log ratio on log F^2 -0.09).

Done: compare now prints the RESIDUAL per bin of wavelength, 2theta, d and for
the strongest 20 % of |F|^2; integrate saves each peak's detector id;
check_residuals.py (no Mantid) bins the residual by the distance of the
peak's voxel from the side edges (segments), the top/bottom (rows) and the
depth. Old copy: archive/sx_magic_before_s111.py.
Next: rerun integrate compare, then check_residuals.py - if the low ratio sits
in the last segments, it is edge coverage (a coverage cut / correction in both
scripts; the workflow's coverage uses the bank's 2theta_max, 75.4, which is too
generous at the side edge).

### 109, patch for McStas (Peter Willendrup asked for one)

mcstas_patch/single_crystal_lattice_ab.patch against McCode main 8b056e8 (applies
cleanly), notes in mcstas_patch/single_crystal_lattice_ab_NOTES.md. The same
block was in four components: mcstas samples/Single_crystal, union/
Single_crystal_process, contrib/Single_crystal_inelastic, mcxtrace samples/
Single_crystal. Fix: b = (0,0,bs), a = as(0, sin g, cos g), c_z = cs cos(alpha),
c_y = cs (cos(beta) - cos(g) cos(alpha))/sin(g) - same directions as before,
each vector its own length, alpha/beta in their proper places (the old code
also exchanged them). Checked with a C harness on the extracted blocks:
lengths and alpha/beta/gamma correct for orthorhombic, triclinic and hexagonal
cells, right-handed, unchanged where it was already right (a = b, alpha = beta).
Texture_process (union) is left alone: its active branch uses `as` for both a
and b, valid for a = b only.

## 112. The low reflections are the ones on the edges of bank A (29 Sep 2026)

check_residuals.py on the calibrated vox run (detector ids saved), median
I/(k F^2) by the distance of the peak's voxel from the bank edges:

  segments from a side edge   0-1: 0.34 (6)  1-2: 0.81 (5)  2-4: 1.17  4-8: 1.14  8-16: 1.11  16+: 1.10
  rows from top/bottom        0-2: 0.61 (8)  2-5: 1.03  5-10: 1.16  10-20: 1.09  20-40: 1.19  40+: 1.07
  lowest ten: n_vs = 57 63 87 111 117 119 119 119 119 119

So the "2theta > 70 deg" effect of section 111 is the far side edge (n_vs 119,
the last segment), plus the top and bottom rows: part of those peaks falls off
the detector. Cutting them:

  cut                          n     R(F^2)   corr
  none                         121   0.189    0.954
  segment >= 2                 110   0.151    0.971
  segment >= 2, row >= 2       103   0.121    0.981
  segment >= 3, row >= 3        97   0.111    0.982

With the 2/2 cut what is left is a gentle lambda trend (1.08 at 0.65-0.8 A to
0.92 at 1.6-2.3 A) and nothing in 2theta or |F|^2.

Done: near_bank_edge() in sx_magic.py and magic_workflow.py (EDGE_SEGMENTS = 2,
EDGE_ROWS = 2, decoded from the voxelization.py id layout, checked against it
on 50 000 ids; flags 9.8 % of bank A). sx_magic drops those reflections from
its tables; the workflow gives them coverage 0, so --min-coverage drops them.
Old copies: archive/*_before_s112.py.

### 112, checked in Mantid

sx_magic with the edge cut: 6 / 5 / 13 reflections dropped per run; R(F^2)
0.122 over 83 reflections, correlation of logs 0.991, merged R(int) 0.032
(run 1: 0.021). The residual table is flat to +-10 % in lambda, 2theta and
|F|^2 (strongest 20 %: 1.01 against 1.08 for the rest).
Workflow with the edge cut: 6 / 8 / 13 given coverage 0; corr 0.77 / 0.79 /
0.70, R_int 0.19 / 0.24 - the workflow's integration is now the one thing
behind sx_magic (section 95).
check_residuals.py writes check_residuals<stem>.png (I/k against |F|^2 per run,
log and linear, and the ratio against lambda, 2theta, d, edge distance).

## 113. magic_workflow.py integrates the way sx_magic does (29 Sep 2026)

Section 95's plan, done in the workflow (old copy archive/magic_workflow_before_s113.py):
* ONE resolution function from step 5, for indexing and integration alike, in
  sx_magic's form: sigma = a + b|Q| (non-negative fit), along Q; across Q the
  WIDER of the two transverse widths at each cloud (was: quadrature form,
  radial proportional to |Q|, across = mean of the two). If the fitted radial
  constant exceeds 0.06 A-1 it is not trusted (section 86) and the radial width
  falls back to proportional.
* integration ellipsoid 3 sigma (was 2.5), centroid radius 0.15 A-1 (was
  2 sigma_r at the mean |Q|, ~0.28), per-run UB on the centroided predictions
  with a second predict + centroid (was off), and the drift guard of section
  106: an edge moving > 3 % keeps the orientation only, on the common cell.
  --common-ub switches the per-run UB off; --peak-sigmas, --centroid-radius
  still override.
* the edge cut of section 112 stays.
What still differs from sx_magic: the normalisation table (the workflow builds
its own Phi x depth x solid angle, section 82; sx_magic uses build_vanadium)
and the d range of the prediction. If the numbers do not reach sx_magic's, that
is where to look next.

### 113, first run, and a bug in the workflow's normalisation (section 114)

Workflow with sx_magic's integration: indexing unchanged (86 / 75 / 39); the
one resolution function came out 0.0081 + 0.0166|Q| along Q (constant trusted)
and 0.0098 + 0.0010|Q| across (wider direction); centroids now move a median
0.04 A-1 (was 0.06-0.09). check_intensities: corr 0.90 / 0.85 / 0.85 (was 0.77
/ 0.79 / 0.70), R_int 0.073 / 0.152 (was 0.19 / 0.24), none below -3 sigma.
With sx_magic's metric (one scale, unique reflections): R(F^2) 0.305, corr of
logs 0.942 - against sx_magic's 0.122 / 0.991 on the same files.

Reflection by reflection (106 matched): log(workflow/sx_magic) scatters by 55 %
rms and trends with lambda (0.86 at 0.6-0.8 A to 1.28 above 1.3 A). Two causes:

1. (fixed) the normalisation table divided each reflection by the vanadium
   counts summed over its (2theta x L2) GROUP of voxels, so a reflection in a
   group with more live voxels was divided by more. Now per voxel.
2. the integration ellipsoid is narrower across Q than sx_magic's: the widths
   step 5 measures on the vox geometry give 3 sigma_t = 0.044 A-1 at |Q| = 5
   where sx_magic's (older) constants give 0.070. A few reflections come out
   5-15x below sx_magic - a box missing its peak or a collar in its tails.
   Test: --peak-sigmas 4.

### 115, results of section 114 and the ellipsoid size chosen from the data

Runs on the same three files (sx_magic metric: one scale, unique reflections):
* fe4o5_int3, normalisation per voxel, 3 sigma: R(F^2) 0.292 (was 0.305).
* fe4o5_int4, the same with --peak-sigmas 4: R(F^2) 0.258, corr of logs 0.972,
  R_int 0.023 / 0.065; scatter against sx_magic 26 % rms (was 55 %) and the
  lambda trend against sx_magic is gone.
So 3 sigma of the measured resolution function cuts the peaks: the function is
fitted to the core, the tails are wider.

Change: --peak-sigmas auto (default). Each reflection's box is binned once in
sigma units (+-6 n_max along and across Q), and the net intensity is computed for
n = 2.5, 3.0 ... 6.0 with the same collar rule (|u| <= n, n < rho <= 1.8 n).
On the strong reflections (I/sigma > 10 at 3 sigma) the median of I(n+0.5)/I(n)
is taken; n is the first value where the next half sigma adds < 2 %. The table
is printed in the log; --peak-sigmas X still fixes n by hand.
Checked offline on synthetic peaks 1.5x wider than the model: n = 4.5.

### 116, fe4o5_auto, and the normalisation taken from sx_magic

fe4o5_auto (--peak-sigmas auto): the saturation table on 56 strong reflections
gives +16 % from 3.0 to 3.5 sigma, +7.7 % to 4.0, +1.9 % to 4.5 -> n = 4.0,
the value found by hand (fe4o5_int4). Same numbers: R(F^2) 0.257, corr(log)
0.972, scatter against sx_magic 27 % rms, no lambda trend against sx_magic.

Reflection by reflection against sx_magic (same run, same hkl):
* the median ratio workflow/sx_magic is 0.53 / 0.49 / 0.66 for runs 1/2/3 - a
  different scale per run.  Cause: normalisation_factor divided the factor by
  its mean over the reflections of THAT run. Removed; the table now has one
  constant for all runs.
* the remaining scatter is in the workflow, not in sx_magic (corr of the
  difference with the workflow's own residual 0.62, with sx_magic's -0.08);
  it does not follow lambda, 2theta, I/sigma or position (the peak positions
  agree to 0.5 % in lambda, 0.05-0.24 deg in 2theta).
* what is left different is the normalisation: the workflow's empirical table
  (per-voxel average over a 2theta x L2 group) against sx_magic's model
  Phi(lambda) x exp(-k(depth) lambda) x epsilon(voxel).

Change: vanadium_model() = sx_magic's build_vanadium ported (depth, along from
the detector id, 32 levels, solid angle x depth scale x share), used by default;
--norm-model groups keeps the old table.  The CSVs get four more columns:
detector, raw (counts before Lorentz and normalisation), norm_depth,
norm_groups - so both normalisations can be compared offline from one run.

Noted, not changed: every reflection's detector id is a FRONT-layer voxel
(sx_magic: 101 of 107 at depth 0, 6 at depth 1), while the integrated counts
come from all 32 depths of the column.  Normalising by the front voxel's
spectrum is therefore not the column's efficiency.  A test on sx_magic's
reflections with a column spectrum rebuilt crudely from the cache
(sum_L c_L exp(-k_L lambda)) turns sx_magic's residual trend 1.07 -> 0.97 into
0.88 -> 1.24 (R 0.122 -> 0.114): the effect is real but the crude
reconstruction overdoes it.  To revisit with the column sum measured directly
from the vanadium (sum over depths per direction block).

### 117, fe4o5_norm: sx_magic's normalisation closes most of the gap

fe4o5_norm (depth model, one scale for all runs): R(F^2) 0.158 (was 0.257),
corr(log) 0.986, scatter against sx_magic 16 % rms (was 27 %), no lambda trend.
check_intensities: per-run scale 172 / 144 / 160 (sx_magic 162 / 148 / 155),
R(F^2) 0.121 / 0.190 / 0.176, R_int 0.026 / 0.071.  The same run with the old
groups table (from the new CSV columns): R 0.240.

What is left is in the integration, not the normalisation: the raw counts
differ from sx_magic's by 10-15 % rms, the normalisation factors by 4 %.
sx_magic is better on the strong reflections (rms log residual 0.156 against
0.208), and the difference sits at high |Q|: 4.5-6 A-1 0.116 vs 0.185, above
6 A-1 0.168 vs 0.230; below 4.5 A-1 the two agree.
Shapes: sx_magic 3 sigma of (0.0393 + 0.0115|Q|, 0.0140 + 0.0019|Q|); the
workflow 4 sigma of (0.0081 + 0.0166|Q|, 0.0098 + 0.0010|Q|).  At |Q| = 8 the
workflow's radial semi-axis is 0.56 A-1 (sx_magic 0.39) - longer than the
distance to the next reflection along Q (0.42-0.50) - and its transverse one
is narrower (0.071 against 0.088).  One n for both axes cannot fix both.

Change: the saturation is measured on a grid n_r x n_t (SATURATION_N each):
first across Q with the radial axis at 6 sigma, then along Q at that n_t.
--peak-sigmas R,T sets them by hand (one value = both).  Each run also writes
<out>_<run>_shape.npz: the net and variance for every (n_r, n_t), the rows and
the factor from counts to intensity, so any other ellipsoid (e.g. |Q|-capped
radial axis) can be tried offline without rerunning.

### 118, fe4o5_shape: the workflow matches sx_magic on the same reflections

fe4o5_shape chose 3.0 x 4.0 sigma (along x across) with the 2 %-step rule;
R(F^2) 0.160, as before.  The shape tables (<out>_<run>_shape.npz) settle it
offline, without another run:

* along Q every |Q| band holds >= 99 % of the plateau at 3.0-3.5 sigma, so the
  4 sigma of section 115 was too long along Q;
* across Q the low-|Q| bands saturate at 4.0 but bands between 5 and 11 A-1
  need 4.5-5.5 (93-97 % at 4.0): the peaks are wider across Q than the fitted
  function there, and a median over all |Q| hid it.
* R(F^2) on the reflections sx_magic also has (82 unique): 3.0 x 4.0 0.135,
  3.0 x 5.0 0.112, 3.0 x 6.0 0.105 - sx_magic 0.115 on the same set.
* the rest of the gap in the overall R is 12 reflections sx_magic never
  predicts: sx_magic has MinDSpacing = 0.7 fixed, the workflow predicts down to
  what the band and the bank reach (d 0.57, |Q| 11).  They are all at |Q| 8.8-11,
  lambda 0.66-0.75, and come out 1.2-1.4 x F^2 (one 0.27).  With d >= 0.7 the
  workflow gives R 0.108-0.120, corr 0.991-0.992 (sx_magic 0.122 / 0.991).

Change: the saturation rule is now "the smallest n holding >= 99 % of the
plateau (net at 6 sigma) in EVERY band of |Q|" (bands of 8 strong reflections),
printed per band; SATURATION_STEP replaced by SATURATION_KEEP = 0.99.  On the
fe4o5_shape tables it picks 3.5 x 5.5 for run 1 and for run 2; offline that
gives R 0.108 (d >= 0.7) / 0.142 (all d), corr 0.992 / 0.988.

Open: why d < 0.7 A comes out high (band edge of the flux? overlap at |Q| > 9?).
The workflow keeps the full range; --d-range 0.7,6.3 reproduces sx_magic's set.

Confirmed in Mantid (29 Sep):
* fe4o5_final (all d): chosen 3.5 x 5.5 sigma; R(F^2) 0.142, corr(log) 0.988;
  check_intensities R_int 0.013 / 0.019 (sx_magic 0.032).
* fe4o5_final07 (--d-range 0.7,6.3, as sx_magic): chosen 3.0 x 5.5; R(F^2)
  0.117, corr(log) 0.993 against sx_magic 0.122 / 0.991; no lambda trend.
The workflow now integrates as well as sx_magic.  Task closed.

## 119. Diamond powder: the calibrant for t0 / L (29 Sep 2026)

sim_powder_Diamond.h5 (3.8 GB, McStas 3.7.14, 26 Sep): sample NCrystal
"C_sg227_Diamond.ncmat;temp=300", sphere r = 4 mm, omega 0, da_gamma 10.
NCrystal cells (datalib): C_sg227_Diamond 3.56679 A, Ge_sg227 5.65735 A (sx_magic
had 5.65750 for Ge: 0.003 %, harmless).

Found while setting it up: germanium_lines applied only the F-centring
condition. Ge and diamond are Fd-3m, where all-even reflections also need
h + k + l = 4n, so (200) and (222) have no intensity. Section 110's three Ge
lines were 3.2664, 2.8288, 2.0002 - the 2.8288 is (200), a line that is not in
the simulation; with the rule applied the three are 3.2663, 2.0002, 1.7058.
Section 110's t0 = 1715 us therefore has to be rechecked.

Diamond with the 15 % separation rule: 2.0593 (111), 1.2611 (220), 1.0754 (311)
((400) 0.8917 is only 9 % from (331) 0.8183). The same structure at 0.63 x the
scale: the lines reach 2theta 35-80 deg at short lambda, where Ge has nothing
below d = 1.7.

Changes to sx_magic.py (old copy archive/sx_magic_before_s119.py):
* germanium_lines: the d-glide condition;
* POWDER_CELLS {ge, diamond}; the cell is taken from the powder file name
  (powder=...), or powder_cell=A.
Tests: diamond and Ge, each with fix_l=1 (t0 alone) and free (alpha, t0), at
the present default t0 = 1715 us - dt0 should come out near 0.

### 119, results: t0 = 1715 us confirmed; no powder separates t0 from L here

Converted: sim_powder_Diamond_vx.nxs (bank A 20.1 M of 46.9 M McStas events in
the voxelization segments, 10 M written).  sx_magic stage powder, L1 = 154.4988 m,
t0 = 1715 us applied, 10 bands in 2theta (DIFC 10999 .. 44665):

                         lines   L held: t0, us    d at t0 = 1715: median / rms / worst band
    diamond              19      1744 +- 50        +0.023 % / 0.51 % / 0.61 %
    Ge (lines corrected) 20      1771 +- 55        -0.002 % / 0.48 % / 0.63 %
    (section 110, Ge with the absent (200) line: 1715 +- 106)

    free fit             alpha              L, m                t0, us       corr
    diamond              1.0066 +- 0.0029   154.88 +- 0.45      2096 +- 167  -0.960
    Ge                   1.0003 +- 0.0035   155.85 +- 0.55      1790 +- 205  -0.962
    geometry                                155.90

* With L held both calibrants give t0 within 1 sigma of 1715 us (weighted mean
  1756 +- 37 us); at the current 1715 the medians are +0.02 % and -0.00 %.
  The difference of 40 us is 0.1-0.2 % of d at the shortest TOF - below the
  line-to-line scatter (0.5 %). t0 = 1715 us stays.
* The free fit does NOT improve with diamond: correlation -0.96 for both. The
  lever that separates t0 from L is the range of TOF, and in a powder that is
  set by the wavelength band (0.65-2.25 A, a factor 3.5), not by the lines of
  the calibrant.  Section 72's "a powder cannot do better" holds for any powder
  in this band. For the simulation L is known from the geometry, so this is
  closed; for the real instrument L has to come from a survey (or from a run
  with a different wavelength band / chopper phasing).
* Diamond band medians drift from +0.25..+0.46 % (20-38 deg) to -0.14..-0.39 %
  (54-75 deg), with band 5 at -0.61; Ge shows no trend. Within the 0.3-0.6 %
  per-band spread, so noted, not acted on; if it persists on real data it is a
  geometry term (cot theta), not t0.

## 120. Release for colleagues: two scripts and dependencies/ (30 Sep 2026)

Iurii: the release is tools only (colleagues simulate their own crystals), and
minimal: batch_convert.py + magic_workflow.py + README at the top level,
everything they need in dependencies/. The instrument definition is not
shipped: it is generated from voxelization.py.

batch_convert.py (old copy archive/batch_convert_before_s120.py):
* dependencies/ next to the script is put on sys.path (read_h5, voxelization,
  MAGIC, make_mantid_file, make_idf_voxelization); the flat AI folder still works;
* --template defaults to coda_magic_999999_00016485.hdf in dependencies/ (or next
  to the script, or the working folder);
* --idf defaults to None: for every batch make_idf_voxelization.main() builds
  MAGiC_Definition_vox.xml in --outdir from voxelization.py and the first McStas
  file's casette omega (pairs on the plane, source at -154.4988 m), and it is
  embedded in every file. --idf FILE still embeds a given one. In the AI folder
  this rewrites MAGiC_Definition_vox.xml with the same generator (the previous
  one: archive/MAGiC_Definition_vox_before_s120.xml).
magic_workflow.py needs no --idf: the embedded definition is used, the bank is
turned by the run's angle as before.
make_release.sh builds magic_workflow_release/ (+ .tar) with that layout.
check_intensities.py is a local check tool, not part of the release.
Not tested yet in the scipp environment (the VM here has no scipp/h5py).

## 121. The release tested in a clean folder (30 Sep 2026)

Iurii ran the release (tar unpacked elsewhere) on fe4o5_1.h5 and vanadium.h5,
outputs in AI/test:
* batch_convert.py found its modules and the template in dependencies/, built
  MAGiC_Definition_vox.xml from voxelization.py - identical to the reference
  file apart from the time stamp - and embedded it;
* magic_workflow.py without --idf: 64 reflections (reference run 1: 63), 54 kept
  in both; against fe4o5_final run 1, 52 matched, median ratio 0.999, rms 3.5 %;
  check_intensities: corr 0.992, R(F^2) 0.102, R_int 0.014 (reference 0.990 /
  0.102 / 0.013).
Two faults, fixed in magic_workflow.py (old copy archive/magic_workflow_before_s121.py):
* SaveReflections: [Errno 2] for the .int. Mantid resolves a relative Filename
  against its own save directory, not the working folder; the path is now
  made absolute (os.path.abspath) as Python does for the .csv.
* out_name: a run tag equal to the --out stem gave STEM_STEM.csv; now STEM.csv.
make_release.sh now replaces a previous build instead of stopping.

## 122. The CODA file is an input, not part of the release (30 Sep 2026)

Iurii: the same chain will be used to test CODA files, so the template is given,
not shipped. batch_convert.py: --template required again (old copy
archive/batch_convert_before_s122.py); make_release.sh no longer packs it; the
README says which file was used for the validation. Release = batch_convert.py,
magic_workflow.py, README + dependencies/ (read_h5, voxelization,
make_idf_voxelization, MAGIC, make_mantid_file) - about 0.3 MB.

## 123. The ~18 % between run scales: the converter's fixed event count, then the estimator (9 Nov 2026)

Offline, from fe4o5_final07_all.csv, the *_shape.npz tables and the McStas .h5 weights (no Mantid run).

1. **batch_convert.py draws exactly `--events-a` (10 M) events from every McStas file**, whatever the
   file's total weight. Each run's events therefore carry a different weight per event, and the absolute
   scale between runs is lost. Weights summed over bank A (all events / inside the voxelization.py segments):
       fe4o5_1  765 584 x 48.14 % = 368 552      monitor_at_sample 2.4215e8
       fe4o5_2  797 623 x 50.22 % = 400 566      monitor_at_sample 2.4227e8
       fe4o5_3  792 251 x 45.42 % = 359 840      monitor_at_sample 2.4221e8
   The incident flux is the same to 0.05 %, but the scattered weight differs by up to 11 %, so the runs
   get intensities scaled by 1 / W_seg: run 2 comes out 8.7 % low against run 1, run 3 2.4 % high.
2. **The per-run k in check_intensities is a 1/sigma^2-weighted fit, dominated by a few strong
   reflections** (top 3 carry 38 / 61 / 94 % of the weight in runs 1 / 2 / 3; run 3 has 14 reflections).
   Weighted k 175 / 146 / 161 (+-2 / 3 / 10 % bootstrap); median of I/F^2 188 / 170 / 192 (+-2 / 2 / 6 %).
3. With both: median k after re-weighting by W_seg = **188.3 / 184.2 / 187.8** - runs 1 and 2 agree to 2 %
   (1 sigma), run 3 within its 6 %. One scale for all runs: R(F^2) 0.112 -> 0.099.
4. Not the cause: integration (the shape tables gain 0.3-0.7 % from 3.0 x 5.5 to 6 x 6 sigma, the same
   for weak and strong reflections); lambda, 2theta, norm_depth (|corr| with the residual < 0.1).
   Left: the strongest reflections (F^2 > 100) sit ~4 % below the median - consistent with weak
   secondary extinction (McStas Single_crystal, mosaic 1') - which is why the weighted k is 7-15 % lower.

Fix (not yet done): number of events proportional to the McStas weight, e.g. N = sum(p) x t with a
measuring time t (realistic counting statistics too), or at least write sum(p) per bank into the file
and scale in the reduction. Same for vanadium. Until then, merge with k_i x W_seg,i, or one robust k.


## 124. New McStas set, pulses from U0, events proportional to sum(p) (9 Nov 2026)

New input: raw_data/mcstas/sim_SC_fe4o5_sample_omega_{0..120}_da_gamma_{10,60,110}.h5 (cfg in
raw_data/reference/sim_SC_fe4o5.cfg). Event lists are now `*_t_U0`: 9th column U0 = emission time
of the pulse (k/14 s, n_pulses = 1000 in the simulation). Bank B is present. Lattice given as
vectors, so the a/b swap of §109 does not occur.

Converter changes (mcstas_to_nexus/batch_convert.py, read_h5.py; old versions in archive/before_U0_pulses/):
* read_h5 adds a `pulse_time` coordinate from U0; the converter takes the pulse of every event
  from it (pulse = rint(U0 x 14)) and the number of pulses from the n_pulses parameter.
  `--pulses` removed; a file without U0 is refused. Cave monitor (histogram) still spread uniformly.
* Number of events per bank = round(events_per_weight x sum(p)); `--events-a/--events-b` replaced
  by `--events-per-weight` (default 0.4). Runs converted with the same value share one scale (§123).
  Smoke test (omega 0, da_gamma 110): bank B sum(p) 1.83e6 -> 0.73 M events (2.7 draws per McStas
  event), bank A ~2.1 draws per event; 1000/1000 pulses populated, event_index monotone, 99.9 % in
  the 22..92 ms window. Full bank A does not fit the 4 GB test VM (fine on the Mac).
* check_intensities.py: `--straight` removed, reference read as (h,k,l).

Still needed: real CODA .hdf (the 9 Nov download was a 403 HTML page), new vanadium simulation,
optionally diamond for t0/L, and cif_fe4o5_xtal.hkl for the intensity check.


## 125. New CODA file 00028891, vanadium, hkl reference (9 Nov 2026)

raw_data/coda/coda_magic_999999_00028891.hdf (786 MB): detector_number 1..491520 (A) and
491521..622592 (B) as before; event groups have the same layout (int32 event_id/offset, uint64
event_time_zero). Differences: beam_monitor_1 is a da00 histogram (`data/signal` 813 x 744), no
`beam_monitor_1_events`; source has no `transformations` (depends_on "."); 23 NXuser groups.
Converter: CHANGED 13 writes the McStas cave monitor (tof_egs2_1, 101 bins of 1.68 ms) INTO the
da00 histogram (Iurii: the real file will be a histogram, so the simulation follows the CODA
layout): counts = events_per_weight x weight, TOF window + folding as for the detectors, rebinned
flat onto the 96 us frame_time bins, one row per 14 pulses, Poisson per bin. Old event-layout
templates still get events;
CHANGED 14 compacts the file (823 -> 264 MB). make_idf_voxelization works with it (monitor at
the origin, id -1; the reduction loads no monitors).

Test conversion of raw_data/mcstas/sim_vanadium.h5 (bank A cut to 150 000 of its bins, the full
bank does not fit the 4 GB test VM): file ok, IDF embedded, omega -90, detector rotations +15/-15.
The vanadium is short: 1.06 M bank-A events for sum(p) 2.5e7, so 0.4 events per weight means
11-16 draws per McStas event (Fe4O5: 2-3). Needs ~5-10x more neutrons, or a lower
--events-per-weight for the vanadium alone (its scale does not matter for the normalisation).

raw_data/reference/cif_fe4o5_xtal.hkl (cif2hkl, 47 434 reflections, lambda > 0.5 A, column 6 =
|F|^2) has the layout check_intensities.py reads; cell 2.8906 / 9.8024 / 12.5804 as the simulation.
Not yet run: full conversion + magic_workflow.py on the Mac (Mantid not in the VM).


First Mac run (da_gamma_10, 7 omegas, 9 Nov): check_intensities crashed with 7 runs (6 hard-coded
colours, fixed: cycle C0..C9). Results were nonsense (corr ~0) because magic_workflow.read_bank_angles
took detector_a_rotation/idle_flag/value = 1 (new CODA has idle_flag + target_value under the bank
positioners) -> banks turned to 1 deg instead of 10. Fixed: motor channels idle_flag/target_value
skipped for the banks as for omega. Converter now also writes average/min/max and target_value of
the bank rotation. The .nxs files need no re-conversion; re-run the reduction.

Re-run after the fix (processed/reduction/fe4o5_g10): banks read 10 / -15 deg; 64-113 indexed per run
(30-45x chance), C centring confirmed (0.6 % in the forbidden class), 44-77 reflections predicted and
integrated per run, 381 kept, median I/sigma 75-120. Two findings:
* cell +2.92/+2.76/+2.88 % (common, +2.85 %): a wavelength-calibration shift. With t0 = 1715 us held,
  L1 would have to be ~158.9 m instead of 154.4988 - close to the old sourceMantid 159.397. The new
  model's time reference seems to differ from the one §110 calibrated; wait for the diamond.
* intensities: corr(log) 0.83 overall, but log I vs log F^2 has slope 0.40 in every run (0.32-0.44):
  I ~ (F^2)^0.4, i.e. very strong secondary extinction in McStas Single_crystal - the new
  simulation uses mosaicity 1' (the old default was 10') with a 5 mm radius. Per-run k (25..337)
  scatter follows from it. Not a reduction error; for testing the reduction use mosaic ~10' or a
  smaller crystal (or add an extinction model).
Vanadium normalisation: 47 % of the 18x18 (2theta, L2) cells reach 5 % error - vanadium too short.

## 126. Extinction in check_intensities (9 Nov 2026)

McStas Single_crystal does model secondary extinction (MAGiC_instr.c: the scattering point is drawn
with l = -log(1 - rand*(1 - exp(-tot_xlen*l_full)))/tot_xlen, "taking secondary extinction into
account", tot_xlen including the Bragg cross-section of the mosaic crystal) and multiple scattering.
check_intensities.py now fits I = k_run F^2 (1 + eps F^2 lambda^3/sin2theta)^(-1/2) (SHELXL EXTI form,
one eps for the crystal, k per run, log I weighted by (I/sigma)^2 capped at 100^2); --no-extinction
skips it. Extinction is not applied in the reduction (crystal property, belongs to refinement).
fe4o5_g10 (mosaic 1', r = 5 mm): eps runs to the top of the grid - full-extinction limit,
I ~ F sqrt(sin2theta/lambda^3), eps undetermined. With it: corr 0.93 (0.89-0.97 per run), R(F2) 0.23,
k spread 1.21 (was 14x), slope log I vs log F^2 0.39 -> 0.88. For testing the reduction a smaller or
more mosaic crystal is needed.

da_gamma 60 / 110 (9 Nov, same vanadium at 15 deg - normalisation is per voxel, Iurii): banks read 60/110.
Common cell shift depends on the bank angle: +2.85 % (g10), +2.17 % (g60), +2.02 % (g110) - not a pure
L1 scale (that would be the same everywhere); a t0 error is λ-dependent, so t0 and L1 are both off.
g60: omega 20 and 90 not indexed (11 and 14 of 798/517 peaks, chance level) - the seed matching works
on given-cell lengths within 3 radial sigma, and a 2.2 % cell error is ~2 sigma at |Q| ~ 3.
g110: 260-294 strong per run, all indexed. With extinction: corr 0.87 (g60 good runs 0.89-0.96) / 0.85,
R(F2) 0.21-0.36, k spread within a set 1.12 (g110). k differs between sets: 2.47e7 / 2.64e7 / 3.39e7
(g10/g60/g110) - either the sin2theta form of the full-extinction limit or a 2theta-dependent
normalisation (vanadium Debye-Waller); open until a crystal without extinction is simulated.

g60 with the cell scaled by +2.2 % (fe4o5_g60_cell): the good runs index more (348 vs 234 of ~750
peaks), but omega 20 and 90 still fail (20 and 14 indexed). So the cell error was not the cause.
Cause: at da_gamma 60 bank A sees no peak below |Q| ~ 3.6-4.2 (omega 20: 4.19, omega 90: 4.04), the pair
seeds are high-|Q| and the pair search does not find the rotation. Fix (_orientation_from_other_runs):
peaks are in the sample frame (goniometer applied), the good runs' U agree to 0.03 deg, so a run below
5x chance takes the U of the runs above 10x chance and refines the rotation on its own peaks; taken
only if it then indexes > 5x chance and better than its own search. Synthetic test: correct donor
(0.5 deg off) -> 124x chance; wrong donor -> refused. Note: the refined cell came out +1.16 % ABOVE the
scaled input (+3.4 % total vs +2.2 % before) - the cell scale is not well defined while t0/L are off.
Re-run g60 with the fallback (nominal cell): omega 20 took U from omega 10 (266 indexed, 30x), omega 90 from
omega 0 (214, 35x); after cell refinement 306-378 indexed per run, all 7 runs. 1330 strong reflections,
with extinction corr 0.91 (0.80-0.96), R(F2) 0.24, k spread 1.07. Cell +2.29/+2.18/+2.32 %.

## 127. High-statistics Fe4O5 (mosaic 10', r 2 mm) and vanadium (11 Nov 2026)

New inputs (old simulations deleted): sim_SC_fe4o5_sample_omega_0_da_gamma_10.h5 (88 M bank-A events,
sum p 3.7e6 n/s, ~24 s at 5 MW) and sim_vanadium.h5 (106 M, 2.5e7 n/s, ~4 s). Converted with
--events-per-weight 24 / 4 into processed/nexus/hi_stat (0.66 / 0.92 draws per McStas event).
* The vanadium file has U0 = 0 for every event (n_pulses says 1000): all events in one pulse. Harmless
  for the normalisation (summed in lambda), but the McStas run should be checked; the converter now
  warns when all events share one U0.
* Vanadium: 99.6 % of voxels hold counts (was 17.9 %), depth scale back/front 0.294 (was 2.07 from the
  sparse file), 37 % of 3481 table cells at 5 %.
* Fe4O5 (processed/reduction/fe4o5_hi): 74 -> 104 indexed (25x), C confirmed (1.0 %), cell +2.25/+2.54/
  +2.46 %; 66 predicted, 62 kept, median I/sigma 199. Raw: corr 0.94 (old omega 0 g10: 0.85), R(F2) 1.63
  (3.43). log I vs log F^2 slope 0.46 (0.36).
* Per reflection (k = median I/F^2): F^2 > 5 and lambda < 1.4 A mostly 0.8-1.05 x F^2. Two systematic
  departures: (a) weak reflections carry an ADDITIVE excess of ~2 F^2 units (F^2 0.03 -> 85x, 0.3-1 ->
  3-6x; I/k - F^2 ~ 1.6-3 for all of them, lambda 0.66-1.03, 2theta 39-72) - background left in, or
  multiple (Umweg) scattering, which Single_crystal simulates; (b) lambda > 1.4 A all 0.5-0.7 x
  regardless of F^2 (5.9..74), -1 5 -3 (F^2 130, 1.64 A) 0.14x - a lambda-dependent deficit (depth
  normalisation at long lambda?) plus extinction of the very strongest. The Zachariasen fit cannot
  describe (a)+(b) and runs to the full-extinction limit (R 0.53), so its R is not meaningful here.
  Next: --norm-model groups (now that the vanadium fills the table) to test (b).
--norm-model groups vs depth (same 62 reflections): R_med (k = median I/F^2 of the stronger half)
0.305 vs 0.201, corr 0.90 vs 0.94, R_int 0.039 vs 0.020 -> depth stays the default. The long-lambda
deficit is in both (lambda 1.5-2.0, F^2 > 5: 0.66 groups / 0.77 depth), so it is not the depth model;
the incident spectra of the two simulations (lambda_at_sample) agree to 0.1 % at every lambda, so it is
not the vanadium either. Weak excess the same in both (I/k - F^2 = 2.0 / 2.1).
check_intensities now prints R_med next to the weighted-k R(F2): with the weighted k the strongest
(extinguished) reflections set the scale, which made R(F2) 1.63 where R_med is 0.20.
Proposed test for the weak excess: same crystal with Single_crystal order = 1 (single scattering only);
if the excess disappears it is Umweg/multiple scattering, not the reduction.
Against the old 11.7 % (fe4o5_final07: 3 runs merged, d >= 0.7, old crystal): hi-stat run, I/sigma > 3:
all d R_med 0.201; d >= 0.7 0.197; d >= 0.7 and lambda < 1.4 A (53 of 59) R 0.103 (weighted k) / 0.108
(R_med). So the gap to 11 % is entirely the 6 reflections at lambda 1.46-1.91 A, which are among the
strongest (F^2 6-130, they dominate sum F^2) and come out 0.14-0.77. corr(log) 0.88 (old 0.993) is set
by the additive excess of the weak ones.
Long-lambda reflections, from fe4o5_hi_*_shape.npz (net in ellipsoids of n_along x n_across sigma; chosen 4 x 5):
* -1 5 -3 (F^2 130, 1.64 A, 0.16 x): net(4, 6)/net(4, 5) = 2.34, net(6, 5)/net(4, 5) = 1.17 - the spot is
  far wider than the ellipsoid, so this one is an integration loss (a broadened spot), not a count deficit.
* the others at lambda >= 1.46 A (-1 5 -4/-2/-1/0/1, F^2 6-74) are saturated (ratios <= 1.03) and all
  0.54-0.76 x, independent of F^2 -> not extinction (Zachariasen x of -1 5 -1 is 3x smaller than that
  of -2 12 0, which is 0.94 x), not integration, not the normalisation model (groups too), not the
  incident spectrum (V and Fe4O5 lambda_at_sample identical). Vanadium self-attenuation, uncorrected,
  would push long lambda UP, not down. All are -1 5 l at 2theta 58-69 deg, i.e. one region of the bank.
  Open; check after the t0/L calibration (the true lambda of these is ~2.4 % lower).
* -3 13 -6 (F^2 60, 0.69 A) 0.31 x, saturated - a single outlier at 2theta 73 (bank edge?).
