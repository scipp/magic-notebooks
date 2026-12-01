# Plan: MAGiC (ESS) instrument geometry in Mantid

Goal: load MAGiC NeXus event files (`.nxs`) into Mantid with correct detector geometry,
then run the single-crystal reduction chain.

## 0. Key fact: how Mantid finds the geometry

`LoadEventNexus` tries, in this order:

1. Embedded IDF (`instrument_xml` inside `NXinstrument`) -> `LoadIDFFromNexus`
2. **Embedded NeXus geometry** (`NXdetector` + `detector_number` + pixel offsets or
   `NXoff_geometry` with `detector_faces`, positioned via `depends_on` / `NXtransformations`)
3. IDF found by name from `/entry/instrument/name` (`<NAME>_Definition*.xml`)

=> For ESS-format files an IDF is often **not needed at all**.

## 1. First look at `mccode.nxs` (done, quick scan with `strings`, no h5py available)

File: `mccode.nxs`, ~670 MB, HDF5, McStas-generated in ESS file-writer layout.
Found:

- `NXentry`, `NXinstrument`, instrument name string `MAGiC`
- two detectors: `magic_detector_a`, `magic_detector_b` (4x `NXdetector`),
  event data groups `magic_detector_a_event_data`, `magic_detector_b_event_data`
- `NXevent_data` with `event_id`, `event_time_offset`, `event_time_zero`, `event_index`
- `detector_number`, `pixel_shape`, **2x `NXoff_geometry`** with `vertices`, `faces`,
  `winding_order`, `detector_faces` -> the voxel geometry is described as an OFF mesh
  where each face is mapped to a detector ID (ESS style, supported by Mantid's NeXus
  geometry parser)
- positioning chain: `detector_a_rotation/transformations/detector_a_translation`,
  same for `b`; `NXsource`, `NXsample`, `NXmonitor` (`beam_monitor_1`), choppers, slits,
  many `NXlog` motor logs (`magic_motion`, sample_stick_rotation, ...)
- NOT found: `x/y/z_pixel_offset`, `instrument_xml`

Conclusion: the file very likely already contains a complete geometry -> try Mantid directly.

To verify precisely (on a machine with h5py or Mantid):

```bash
h5ls -r mccode.nxs | grep -Ei 'detector|off|event|source|sample|name'
```

```python
import h5py
f = h5py.File("mccode.nxs", "r")
print(f["/entry/instrument/name"][()])
f["/entry/instrument"].visititems(lambda n, o: print(n, dict(o.attrs).get("NX_class", "")))
```

Check: `detector_number` shape (number of voxels per bank), range of `event_id`
(must be a subset of `detector_number`), units of `event_time_offset`,
and that `depends_on` chains end at `.`.

## 2. Load directly in Mantid (15 min)

```python
from mantid.simpleapi import *
ws = LoadEventNexus(Filename="mccode.nxs")
inst = ws.getInstrument()
print(inst.getName(), ws.getNumberHistograms(), ws.getNumberEvents())
print(inst.getSource().getPos(), inst.getSample().getPos())
```

Then Workbench: right-click workspace -> **Show Instrument**. Check:

- both banks present, at the right 2theta, 1 m radius, correct orientation
- voxel depth layers visible (3D view, not only the 2D unwrapped view)
- counts land where expected (Bragg spots)
- L1 ~ 160 m; spot-check L2 / 2theta of a few spectra:
  `ws.spectrumInfo().l2(i)`, `ws.spectrumInfo().twoTheta(i)`

Useful alternative: `LoadNexusGeometry` / `LoadEmptyInstrument` to test geometry only.

If this works -> go to step 4. Nothing else required.

## 3. Fallback: write an IDF (only if step 2 fails) (0.5-1 day)

Possible failure reasons: OFF/`detector_faces` not parsed, missing `depends_on`,
transformations Mantid does not support, geometry OK but ID mismatch.

Approach: **generate the IDF with a Python script**, never by hand.

1. Extract voxel centres (x, y, z in sample frame, metres) and IDs from the NeXus file
   (face centroids from `vertices`/`faces`/`detector_faces`, then apply the
   `depends_on` transformations), or from the McStas instrument description.
2. Write `MAGIC_Definition.xml` (file name must match `/entry/instrument/name`,
   case matters: `MAGiC` vs `MAGIC`):

```python
import numpy as np
pos = np.load("voxels.npy")   # (N,3) metres, sample frame
ids = np.load("ids.npy")      # detector_number values from the .nxs
with open("MAGiC_Definition.xml", "w") as f:
    f.write('''<?xml version="1.0" encoding="UTF-8"?>
<instrument xmlns="http://www.mantidproject.org/IDF/1.0"
 xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance"
 xsi:schemaLocation="http://www.mantidproject.org/IDF/1.0 http://schema.mantidproject.org/IDF/1.0/IDFSchema.xsd"
 name="MAGiC" valid-from="2020-01-01 00:00:00">
<defaults><length unit="meter"/><angle unit="degree"/>
 <reference-frame><along-beam axis="z"/><pointing-up axis="y"/>
 <handedness val="right"/><theta-sign axis="x"/></reference-frame></defaults>
<component type="moderator"><location z="-160.0"/></component>
<type name="moderator" is="Source"/>
<component type="sample-position"><location/></component>
<type name="sample-position" is="SamplePos"/>
<type name="voxel" is="detector"><cuboid id="c">
 <left-front-bottom-point x="-0.002" y="-0.002" z="-0.001"/>
 <left-front-top-point x="-0.002" y="0.002" z="-0.001"/>
 <left-back-bottom-point x="-0.002" y="-0.002" z="0.001"/>
 <right-front-bottom-point x="0.002" y="-0.002" z="-0.001"/>
</cuboid><algebra val="c"/></type>
<component type="detector" idlist="voxels"><location/></component>
<type name="detector">\n''')
    for x, y, z in pos:
        f.write(f'  <component type="voxel"><location x="{x:.5f}" y="{y:.5f}" z="{z:.5f}"/></component>\n')
    f.write('</type>\n<idlist idname="voxels">\n')
    for i in ids:
        f.write(f' <id val="{i}"/>\n')
    f.write('</idlist>\n</instrument>\n')
```

Notes:
- **Detector IDs in the IDF must equal `event_id` values in the file.**
- Make banks A and B separate components (easier masking/calibration).
- Voxel size/shape above is a placeholder; take the real one from `pixel_shape`.
- Source position (-160 m) to be confirmed from `/entry/instrument/source`.
- Later optimisation: one `RectangularDetector` / nested `<type>` per depth layer.

Validate: `LoadEmptyInstrument(Filename="MAGiC_Definition.xml")` -> Instrument View.

Use it:
- A) put it in a user instrument directory (Workbench: File -> Manage User Directories,
  `instrumentDefinition.directory`) - picked up automatically by name, or
- B) `LoadInstrument(Workspace=ws, Filename="MAGiC_Definition.xml", RewriteSpectraMap=False)`
- Optional: `SaveNexusGeometry` to embed the geometry back into files.

## 4. Single-crystal reduction chain

```python
SetGoniometer(ws, Axis0="sample_stick_rotation,0,1,0,1")  # check log name/axis/sense
md = ConvertToMD(ws, QDimensions="Q3D", dEAnalysisMode="Elastic",
                 Q3DFrames="Q_sample", LorentzCorrection=True)
pk = FindPeaksMD(md, MaxPeaks=100, PeakDistanceThreshold=0.5)
FindUBUsingFFT(pk, MinD=3, MaxD=20)
IndexPeaks(pk)
IntegratePeaksMD(md, PeaksWorkspace=pk, PeakRadius=0.1)
SaveHKL(pk, Filename="magic.hkl")
```

## 5. ESS/MAGiC-specific pitfalls

- `event_time_offset` is relative to the pulse (`event_time_zero`), not a true TOF from
  a point source. With 160 m flight path and the ESS long pulse, frame unwrapping /
  chopper-defined time origin (pulse-shaping choppers) may be needed before
  converting to wavelength / Q.
- Large file (~670 MB): use `FilterByTofMin/Max`, `FilterByTimeStart/Stop`,
  or `BankName` in `LoadEventNexus` for quick tests.
- Check that McStas event weights (if any) are handled (Mantid events can be weighted).
- Rotation logs: confirm which `NXlog` is the sample omega and its sign convention.

## Fastest path

Step 1 (verify structure) -> Step 2 (load directly). Expected: half a day if the embedded
geometry works; 1-2 days with the IDF fallback.

## References

- Mantid IDF: https://docs.mantidproject.org/nightly/concepts/InstrumentDefinitionFile.html
- LoadEventNexus: https://docs.mantidproject.org/v6.13.0/algorithms/LoadEventNexus-v1.html
- MAGiC at ESS: https://ess.eu/instruments/magic

## 6. Chosen route: embed the IDF in the NeXus file (`instrument_xml`)

Reason: `LoadEventNexus(Filename="mccode.nxs")` crashes Mantid (probably in the NeXus-geometry
parser for the OFF/voxel description). An embedded IDF is tried FIRST, so the NeXus-geometry
path is bypassed.

Layout (same as Mantid's SaveNexusProcessed):

    /entry/instrument/name                    "MAGiC"  (must equal IDF name attribute)
    /entry/instrument/instrument_xml          NXnote
        data                                  full IDF XML (fixed-length string)
        type                                  "text/xml"
        description                           "XML contents of the instrument IDF"

Worked example: `simple_tof_example/` (toy TOF diffractometer TOYTOF, synthetic events,
d-spacing self-check in Mantid). Tool: `simple_tof_example/embed_idf.py in.nxs IDF.xml out.nxs`.

Next steps for MAGiC:
1. Extract voxel IDs + centres from `mccode.nxs`: `detector_number`, `NXoff_geometry`
   (`vertices`, `faces`, `winding_order`, `detector_faces`) + the `depends_on` chain
   (`detector_a_rotation` -> `detector_a_translation`, same for b).
2. Generate `MAGiC_Definition.xml` (two banks, one `detector` per voxel, IDs = `detector_number`).
3. `LoadEmptyInstrument` -> Instrument View; compare with McStas geometry.
4. `embed_idf.py mccode.nxs MAGiC_Definition.xml mccode_idf.nxs` -> `LoadEventNexus` (test first
   with `FilterByTimeStop` / one bank) -> d-spacing / Q check.

## 7. MAGIC.py - IDF generator driven by the NeXus file

`MAGIC.py` (the TOPAZ-derived version is kept as `MAGIC_topaz.py`) now builds the MAGiC IDF
straight from `mccode.nxs`:

    python3 MAGIC.py --report                     # describe detectors, source, monitors, events
    python3 MAGIC.py                              # write MAGiC_Definition.xml
    python3 MAGIC.py --embed mccode_idf.nxs       # + copy of the .nxs with the IDF inside
    python3 MAGIC.py --voxel-size 0.01,0.01,0.004 # override the voxel shape
    python3 MAGIC.py --with-geom-xml              # also write the legacy SNS geometry XML

How it works: voxel centres come from `x/y/z_pixel_offset` if present, otherwise from the
`NXoff_geometry` mesh (`vertices`, `winding_order`, `faces`, `detector_faces`); detector IDs
come from `detector_number`; each bank is placed with its full `depends_on` /
`NXtransformations` chain. Every voxel becomes one `<component>` in a per-bank `<type>`,
with an `<idlist>` in the same order, so Mantid detector IDs equal the file's `event_id`.
The script prints per-bank voxel count, ID range, L2 and 2theta range, and checks a sample
of `event_id` values against the IDs it wrote.

## 8. Why Mantid crashes on mccode.nxs, and the fix

Findings from `inspect_nxs.py` (see `nxs_warnings.txt`):

| problem | where | why it matters |
|---|---|---|
| ~50 variable length strings (h5py dtype=object) | `/entry/start_time`, `/entry/title`, `/entry/instrument/name`, every `depends_on`, all of `/entry/sample` | the NeXus C API inside Mantid expects fixed length NX_CHAR - prime suspect for the hard crash |
| `event_id` is float64 | `beam_monitor_1_events` | event IDs must be integers |
| no `offset` attribute on `event_time_zero` | all three event groups | Mantid reads `offset` for the absolute pulse time; the file only has `start` |
| very large NXoff_geometry meshes | `magic_detector_a/pixel_shape`: 2.9 M faces, 3.9 M vertices | slow to parse, unnecessary once the IDF is embedded |

Detector layout extracted from the file:

    magic_detector_a  491520 voxels, ids 1..491520,      32 segments x 128 rows x 120 voxels
                      L2 1.008..1.857 m, 2theta 8.0..75.6 deg, voxel 17.0 x 13.0 x 18.8 mm
    magic_detector_b  131072 voxels, ids 491521..622592, 32 segments x  16 rows x 256 voxels
                      L2 1.022..1.529 m, 2theta 6.4..129.5 deg, voxel 17.6 x 8.5 x 17.2 mm
    source at z = -76.55 m, event_id ranges match the detector IDs

Inside a segment every row shares the same (x, z) pattern and differs only in y, so the
IDF uses bank -> segment -> row -> voxel. That is 1.5 MB instead of ~60 MB for a flat list.

Workflow:

    conda run -n py python inspect_nxs.py mccode.nxs          # structure + warnings + geometry
    conda run -n py python MAGIC.py --nxs mccode.nxs          # MAGiC_Definition.xml
    conda run -n py python make_mantid_file.py mccode.nxs mccode_mantid.nxs \
            --idf MAGiC_Definition.xml --drop-mesh --drop-empty-logs
    # then in Mantid:  ws = LoadEventNexus(Filename='mccode_mantid.nxs')

## 9. TODO - continue here

Status: `mccode_mantid.nxs` (sanitized + embedded IDF) loads in Mantid in 1.3 s, 622592 spectra.

- [ ] copy `MAGiC_Parameters.xml` into `~/.mantid/instrument/` to silence the LoadParameterFile message
- [ ] run `check_in_mantid.py` (set the full path first) and confirm:
      spectra 622592, events 200000 (none dropped), 2theta 8..76 deg (bank a) and up to 130 deg (bank b),
      wavelength band around 1 A - if it is wildly off, the TOF units (ns) are misread
- [ ] Instrument View: two banks, wide one on +x, narrow one on -x reaching backwards
- [ ] check that L1 = 76.55 m is really the flight path meant for these data (McStas source position)
- [ ] frame / TOF origin: event_time_offset is time since the pulse; check whether a
      chopper-defined time origin or frame unwrapping is needed before ConvertUnits
- [ ] single crystal chain: SetGoniometer(sample_stick_rotation) -> ConvertToMD(Q_sample)
      -> FindPeaksMD -> FindUBUsingFFT -> IndexPeaks -> IntegratePeaksMD -> SaveHKL
- [ ] decide whether to keep the IDF external (instrument directory) or embedded per file
- [ ] open question: monitor detector ID (event_id = 0 in the file, IDF uses the same)

## 10. Status after the converter work (mcstas_to_nexus_v2.py)

DONE
- `mcstas_to_nexus_v2.py` writes a CODA-format file whose only differences from the
  template are the intended ones: 23 NXuser groups removed (115 paths), `instrument_xml`
  added (4 paths), 83 variable-length strings rewritten as fixed length, and the `offset`
  attribute added to the three `event_time_zero` datasets. Ranks, shapes and NX_class
  are untouched; event dtypes match the template (int32 / int32 / uint64 / int64).
- `--pulses N` spreads the events over N pulses (11000 pulses = 786 s run), every pulse
  listed in event_time_zero, pulse-major order, time of flight preserved.
- `delta_t` (3 ms) and `delta_L` live in `MAGiC_Parameters.xml` as `t0` (us) and
  `delta_L` (m), because they are refinable; the event times in the file stay raw.

NEXT
- [ ] copy `MAGiC_Parameters.xml` to `~/.mantid/instrument/`
- [ ] run `check_in_mantid.py` on `mccode_v2.nxs`: 200000 events, 2theta 8..76 / up to 130 deg,
      wavelength band around 1 A, and what t0 / delta_L do to it
- [ ] Instrument View: wide bank on +x, narrow bank on -x
- [ ] then the single-crystal chain: SetGoniometer -> ConvertToMD(Q_sample) -> FindPeaksMD
      -> FindUBUsingFFT -> IndexPeaks -> IntegratePeaksMD -> SaveHKL

## 12. Detector ID mapping McStas <-> CODA (solved)

Both sides are the same lattice:

    McStas  n_id  = n_vs + (n_a + n_c * N_a) * 2 * N_vs + n_id_0   (voxelization.py)
    CODA    index = (segment * N_a + row) * 2 * N_vs + column      (detector_faces mesh)
    bank A: 2*N_vs = 120, N_a = 128, N_c = 32
    bank B: 2*N_vs = 256, N_a =  16, N_c = 32

Scoring every axis-reversal combination against the analytic voxel positions:

    bank A   segment identical, row identical, COLUMN REVERSED   (median 0.037 m)
    bank B   identity                                            (median 0.014 m)

Bank A was the reason the d-spacing pattern was featureless: its events sat on
voxels ~0.65 m away along the ring, so every 2theta was wrong.

What is left after the mapping (37 mm for A, 14 mm for B) is NOT a mapping error:
the residual varies smoothly with segment (-0.03 deg to -1.37 deg across the 32
cassettes), i.e. the analytic model in voxelization.py and the engineering mesh in
the CODA file differ slightly. A wrong permutation gives scattered half-metre
residuals instead.

    conda run -n py python build_id_map.py mccode_v2_geometry.npz   # -> id_maps.npz
    python3 mcstas_to_nexus_v2.py ... --id-map id_maps.npz

Open question: which of the two geometries is the reference one? The 0.5-1.4 deg
spread in 2theta is worth about 1-2 % in d, so it should be settled before the
data are used quantitatively.

## 13. The chain closes: Ge lines in both banks

With the source at L1 = 159.397 m, the bank A id map applied and the wrapped part
of the frame cropped out (lambda 0.62 .. 1.75 A), the germanium powder lines come
out in both banks: (220), (311), (331), (400), (422), (440).

The time origin is the last piece. d is proportional to the time of flight, so a
constant t0 rescales every d by the same factor. Scanning t0:

    t0 = 2500 us : 6/8 lines, mean error 1.171 %
    t0 = 3000 us : 5/8 lines, mean error 0.126 %   <- the physical answer

3000 us is delta_t, the ESS long-pulse correction, confirmed by the data to about
0.13 % in d. (The first scan picked 2500 us because the matching tolerance was a
fixed 0.04 A, wide enough for spurious peaks to count as matches; it is now 0.5 %
of d, so accuracy enters the ranking.)

Memory note: never Rebin all 622592 spectra with PreserveEvents=False - that is
~14 GB per call and it froze the laptop. The order that works is
ConvertUnits -> Rebin(PreserveEvents=True, common bins only) -> SumSpectra ->
Rebin(PreserveEvents=False) on the single summed spectrum.

NEXT
- [ ] rerun with the fixed scoring, confirm t0 ~ 3000 us and write it into
      MAGiC_Parameters.xml
- [ ] the leftover 0.1-1.4 % scatter per bank: is it the voxelization.py vs mesh
      geometry difference (0.5-1.4 deg in 2theta)? Compare the two banks.
- [ ] then SINGLE_CRYSTAL = True: goniometer sign, Q_sample, FindPeaksMD, UB
