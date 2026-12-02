# RLaDS — answerability-aware latent detection and steering

RLaDS detects two behavioral errors in contextual QA: answering unanswerable
questions (AnsU) and abstaining on answerable questions (AbsA). It uses PRE and
G_FIRST representations, binary error detectors, and targeted activation steering.
The frozen Qwen3-8B experiments constitute the current reference release.

## Reproduce the frozen release

Install in the original Python environment where possible:

```sh
pip install -e '.[dev]'
PYTHONPATH=src python -m pytest tests/ -q
python analysis/reproduce_paper.py --model qwen3_8b --bootstrap 10000
python analysis/paper_supplements.py --model qwen3_8b
```

Use `pip install -e '.[gpu,dev]'` for fresh GPU experiments. See the observed
AutoDL package versions in `analysis/release/environment-observed.txt`; these
are not an independently resolved environment lock. No API keys are included.

Run the six numbered notebooks in order. The default is frozen Qwen replay /
read-only planning, with paid calls and new generation disabled. The final audit
writes a new archive rather than overwriting the original. Set `EXECUTE=True`
only for the desired stage. For historical additional experiments, consult the
archived notebooks; do not run them indiscriminately.

| Notebook | Purpose |
| --- | --- |
| 01_Collection | Validate existing collection or collect a registered new model |
| 02_Detection | Replay or fit fresh binary ERM detectors |
| 03_Steering | Verify frozen directions |
| 04_Intervention | Reproduce frozen policies and controls |
| 05_Baselines | Read completed external QA results or explicitly finalize cache |
| 06_Final_Analysis | Historical audit, paired statistics, export |

**Fresh model support is partial.** See [release status](analysis/release/STATUS.md)
for blocked stages. The Qwen implementation is preserved byte-for-byte rather
than merged at the cost of changing cache identities. The fresh collection and
binary detector entry points use isolated `runs/<model>/<run>/` directories.
Do not claim fresh-model end-to-end reproduction until the remaining stages and
architecture adapters are implemented and validated.

## Evidence and storage

The frozen active benchmark has 7,008 questions from nine datasets. The full
benchmark has 24,015 questions. `data/benchmarks/questions.jsonl` and `.parquet`
are the active manifest, and `data/splits/iid_ood.json` / `lodo.json` are signed
split registries. No resplitting or question ID regeneration is permitted.
`data/raw` and `models` are local symlinks. `results/qwen3_8b` contains frozen
outcomes, `artifacts/qwen3_8b` contains detector and direction registries, and
`cache/activations/qwen3_8b` contains FP16 sharded representations. Generated
reports and interrupted checkpoints are not evidence of completed methods.

Private HF repositories are used for data and representations. See
[publication procedure](analysis/release/PUBLICATION.md). Repository visibility
and dataset redistribution rights must be reviewed before public release.
Source code can be published separately. No license is asserted on third-party
benchmark content; document the applicable dataset and code licenses before
public submission. Do not publish credentials or local model weights.

## Reproducibility and limitations

- `source_manifest.json` records exact hashes of preserved implementation files.
- `notebooks/archive/qwen3_8b/` contains output-cleared historical notebooks.
- `analysis/final_audit_spec.md` specifies the final audit and metric denominators.
- Final QA cache identity is tied to original prompt and code hashes.
- Original and post-intervention results, actual completed methods, and
  exploratory policies must be distinguished; unknown values remain unknown.
- Paired inference uses question or context-group units, not independent role variants.
- Existing test exposure is not an independent fresh holdout.
- Full new-model GPU runs and remote publication are not verified by this release.

The release tooling does not modify or delete frozen results and does not upload
anything without explicit action. See `analysis/release/PUBLICATION.md` for the
read-only inventory, verification and publication steps.
