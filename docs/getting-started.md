# Getting Started

Wildlife Identification and Analysis provides Python tools for processing camera-trap images and analysing labelled detections.

## Requirements

Python 3.14 is the only supported version, for the tools, web container and CI. Python 3.15 is not yet supported because PyTorch has no compatible wheel.

Install [uv](https://docs.astral.sh/uv/getting-started/installation/), then create the environment from the lockfile:

```bash
uv sync --locked
```

## Run the application

Copy camera exports into `data/<location>/`, then start the main interface:

```bash
uv run wildl_id.py
```

The menu can organise images, detect and classify wildlife, generate
visualisations, download images from email, or run the full pipeline. Original
camera photographs are not included. Organisation deletes videos and corrupt
images from `data/`; back up your exports before running it.

For the browser interface, see [web setup](https://github.com/rob-weiss/wildl-id/blob/main/web/README.md#run-locally).
The local administrator interface has no login; do not expose it directly to
the internet. The separate visitor deployment requires the access controls
described in the web setup. The locked `orjson` dependency has
[unpatched security advisories](https://osv.dev/vulnerability/PYSEC-2026-4404);
restrict access to trusted users until a fix is available and tested.

For manual workflows, reviewer controls, configuration, and other details, see the
[full project guide](project-guide.md).

[Home](index.md)
