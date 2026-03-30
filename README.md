# DataCV 2026 Task2 Repository

This repository contains the final Task2 codebase, one archived local run output for execution verification, and the historical competition submission prediction snapshot.

Team name: `yangfanqihang`

## Scope

This package includes:

- the core runtime code under `evaluator/`
- the task entry script `evaluate_simple.py`
- the runtime and packaging scripts for rerun and submission export
- the dependency file `requirements.txt`
- the runtime configuration file `vlm_config.json`
- the archived prediction snapshots retained for reference and record keeping

This package excludes:

- private API keys
- local key files
- temporary logs
- development-time caches
- local evaluation reference files
- generated submission output under `output/`

## Included results

This repository retains two archived prediction snapshots:

1. Archived local run output:
- `artifacts/prediction.txt`
- `artifacts/model.json`
- provided to demonstrate that the pipeline can produce the packaged submission inputs

2. Historical competition submission snapshot:
- `artifacts/prediction_competition.txt`
- retained as a record of the final competition submission prediction file

The archived local output and the historical competition snapshot are both stored in `artifacts/` for reference.

Because this pipeline depends on an externally hosted API service, reruns may exhibit noticeable variation due to service availability, routing, latency, and response variability. Consequently, users reproducing the pipeline outside the original submission environment may obtain outputs that differ from the archived local output or from the historical competition snapshot.

## Quick start

Run the packaging entrypoint and generate the final submission bundle:

```bash
conda activate datacv_task2
bash run_all.sh
```

This creates:

- `output/prediction.txt`
- `output/model.json`
- `output/result.zip`

By default, the packaged `output/` directory is generated from the archived local snapshot in `artifacts/`. The `output/` directory is ignored by Git.

## Environment

Install dependencies with:

```bash
pip install -r requirements.txt
```

## Notes on models and weights

This solution is API-oriented. No local model weight files are included in this repository.

`vlm_config.json` is configured for `gpt-5.2` and reads the API key from `VLM_API_KEY`.

## Online rerun

If you want to regenerate predictions online, configure `VLM_API_KEY` externally and run:

```bash
conda activate datacv_task2
python evaluate_simple.py \
  --mcq-data /path/to/test.json \
  --image-dirs /path/to/images \
  --output result.txt \
  --config vlm_config.json
```

## Directory layout

```text
.
|-- artifacts/            # Stored archived prediction snapshots
|-- evaluator/            # Task2 runtime code
|-- output/               # Runtime-generated packaged submission output
|-- evaluate_simple.py    # Main entry script
|-- make_result_zip.py    # Submission zip packer
|-- run_all.sh            # Packaged output entrypoint
|-- requirements.txt      # Python dependencies
`-- vlm_config.json       # Runtime VLM config
```
