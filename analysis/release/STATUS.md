# Release status and scope

The frozen Qwen3-8B modules, prompts, configs, scripts and original tests are
byte-preserved. See `source_manifest.json` for their hashes. In particular,
changing qa_baselines.py would invalidate the historical cache protocol.
The five original notebooks are archived with output cells cleared; the installer
backs up the executed originals locally. Archive notebooks are historical records,
not recommended fresh entry points. Some intentionally launch expensive stages.

| Stage | Qwen frozen release | Fresh backbone |
| --- | --- | --- |
| Collection | Verify existing outcomes | Existing singleton KV capture + grading, compatibility gate |
| Detection | Replay existing detectors | Fit fresh IID/LODO binary ERM candidates under runs/ |
| Steering | Replay existing directions | BLOCKED: recover and port original candidate selection and validation |
| Intervention | Replay historical evidence | BLOCKED: requires selected fresh directions and outcomes |
| QA baselines | Read completed tables or explicitly resume Quick Finalize | BLOCKED: historical dependencies and architecture-specific prompt handling |
| Final analysis | Existing complete audit runner | BLOCKED: generic outcome adapter not implemented |

Do not use Qwen thresholds, directions, hidden dimensions or chosen roles on a
new model. A model registration is not architecture certification. The fresh
capture engine is a singleton reference implementation (not a batched capture).
The existing detector implementation fits only G_FIRST, and is not a claim of
exact historical refit. Explicit layer search grid is required. Model compatibility
proof covers a real two-token capture and template checks, not full equivalence.

Existing dataset construction is not fully recovered. Frozen signed split
registries must be preserved; historical test exposure means the analysis is
exploratory rather than an independent confirmatory holdout. External QA baselines
cover only Direct/Sufficiency or role-independent prompts. Sampling baselines and
interrupted latent steering are not completed experiments. No new results are
claimed here. Review the actual final audit report, including missing metrics,
before manuscript submission.
