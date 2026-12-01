# MAGiC workflows

This repository contains two independent workflows for processing MAGiC data:

- [`scipp_workflow/`](scipp_workflow/) contains the Scipp notebooks, Voila
  applications, and their Python modules.
- [`mantid_workflow/`](mantid_workflow/) converts McStas output to NeXus and
  reduces NeXus files with Mantid. See its [workflow guide](mantid_workflow/README.md).
- [`mantid_gui/`](mantid_gui/) contains the desktop GUI for NeXus inspection,
  conversion, and reduction. See its [README](mantid_gui/README.md).
- [`assets/`](assets/) contains reference figures and detector documentation.

## Scipp

Open a terminal in `scipp_workflow/` before starting Jupyter or Voila. The
notebooks import the local Python modules in that directory.

## Mantid

Follow the [Mantid workflow guide](mantid_workflow/README.md). It documents
the McStas-to-NeXus conversion and Mantid reduction steps, including their
separate Python environments.
