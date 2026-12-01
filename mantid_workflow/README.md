# MAGiC: McStas simulation -> ESS NeXus -> single-crystal reduction in Mantid

```
data_reduction/    ESS NeXus *.nxs -> integrated intensities       (Mantid)
docs/              STATUS.md (read first), plan_single_crystal.md (history; grep it), plan.md
```

Step 1, McStas `*.h5` + CODA template -> ESS NeXus `*.nxs`, is no longer
here (1 Dec 2026): preparing the files belongs to the simulation, so the
converter moved to the McStas repository `magic` (`extra/mcstas_to_nexus/`, GUI tab **Export to NeXus**). For this
reduction convert with **`--mantid`** ("Adapt for Mantid"): it embeds the
instrument definition (`instrument_xml`) that Mantid needs; without it the
file is a plain CODA file for scipp. The only link between the two
repositories is the NeXus file.

Project folder layout (`AI/`):

```
raw_data/          inputs only: mcstas/ (McStas *.h5, MAGiC_instr.instr), coda/ (CODA files), reference/ (*.hkl)
mantid_workflow/   this folder: the algorithm
processed/         everything written by conversions, reductions and tests (nexus/, reduction/, logs/, diagnostics/)
archive/           old versions and research scripts (sx_magic.py, ...), not used
```

The reduction needs only the NeXus files and `mantid_workflow/`: the
instrument definition is rebuilt from `voxelization.py` at every conversion
(`magic/extra/mcstas_to_nexus/dependencies/`) and embedded in the NeXus files
by `--mantid`; no .npz/.npy/.png is read.
