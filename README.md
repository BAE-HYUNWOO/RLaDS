# RLaDS

Latent-state detection and steering for answerability-aware
question answering.

## Overview

RLaDS addresses two failure modes:

- AnsU: answering unanswerable questions.
- AbsA: abstaining on answerable questions.

The framework uses PRE and G_FIRST hidden representations
for error detection and targeted activation steering.

## Repository Structure

| Directory | Description |
|---|---|
| src/rlads | Core implementation |
| scripts | Experiment CLI |
| analysis | Paper reproduction |
| configs | Experiment configuration |
| prompts | Role and grading prompts |
| tests | Unit tests |
| data | Benchmarks and splits |
| artifacts | Detectors and steering directions |
| cache/activations | FP16 hidden representations |
| results | Frozen experimental results |
| reports | Tables, figures and audits |

## Installation

    pip install -e ".[dev]"

For GPU experiments:

    pip install -e ".[gpu,dev]"

## Reproduce Paper Results

    python analysis/reproduce_paper.py --model qwen3_8b --bootstrap 2000
    python analysis/paper_supplements.py --model qwen3_8b

## Verify Frozen Detectors and Directions

    python scripts/detect.py replay --model qwen3_8b --role all --workers 8
    python scripts/steer.py replay --model qwen3_8b --role all --workers 8

## Tests

    PYTHONPATH=src python -m pytest tests/ -q

## Model

The verified backbone is Qwen3-8B.
Additional model architectures may require implementation changes.

## Reproducibility

Frozen results, detector scores, selected steering directions
and statistical analyses have been verified.

Fresh GPU generation, full retraining and historical ablation
execution require additional validation.

## Credentials

Never publish api_keys.txt or other credentials.


## Local Storage Layout

Raw benchmarks and backbone weights are stored externally
and accessed through symbolic links.

- data/raw: /root/RLaDS_data_store/raw
- models: /root/rlads_models
- data/benchmarks: canonical experimental benchmark
- data/splits: frozen experimental split registries
- data/provenance: benchmark and compression provenance

Raw JSON and JSONL files may be GZIP-compressed.
Parquet files use ZSTD compression.


## Benchmark Storage

The full benchmark contains 24,015 questions in
data/benchmarks/full.parquet.

Benchmark membership and historical split records for Smoke,
Small, Middle and Full are stored in
data/splits/benchmark_sizes.json.

The active frozen experimental benchmark contains 7,008
questions in questions.jsonl and questions.parquet.

The IID/OOD and LODO split registries remain unchanged.
Raw datasets and backbone weights are accessed through
external symbolic links.
