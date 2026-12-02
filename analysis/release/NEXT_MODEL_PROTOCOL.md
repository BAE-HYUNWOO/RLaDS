# Next backbone: protocol decisions to lock before any full run

Original capture: role-specific system prompt, exact Context/Question user
message, greedy KV decoding, 64 generated tokens, BF16, no truncation,
PRE-last and first-generated-token re-feed before final normalization.
The current fresh collection uses the original reference engine; a non-Qwen
chat template and actual decoder hooks must pass compatibility testing.

Historical binary ERM: fit / screen / validation, separate AbsA and AnsU
probes, source-only layer selection, OOD calibration only after selection.
For new depth, pre-register the one-based candidate layer grid and the
search budget before looking at holdout outcomes. Do not copy Qwen's selected
layer numbers or probe thresholds blindly.

Historical steering source notebooks 09–14 used conditional PRE mean contrast,
AbsA correctness contrast, PRE ERM normals and boundary candidates; the
initial layer grid was 18–36 for the 36-layer Qwen model. The source-fit
contrast and source-screen boundary threshold preceded IID-validation pilot
selection. Parameter optimization compared alpha values 0.5/1/2/3/5 (boundary
1/2/3) and required both original-relative and paired-restart-relative
improvements, with TP/FP population weighting. Historical fold provenance and
any prior evaluation exposure must be kept explicit. The currently supplied
consolidated replay code does not regenerate these pilot cohort definitions
and selection steps end-to-end on a new model. That is a release blocker for
fresh steering and downstream evaluations, not a reason to reuse Qwen vectors.

Before porting, collect the exact original generation/grading protocols,
selected and candidate registries, pilot manifests/provenance, and the final
audit report (no raw activations or keys needed). Decide the next model ID
and architecture, candidate layer search budget and whether the comparison
uses the original six roles. Review grading configuration drift and freeze it.
