# Qwen3-8B 실험 Final Audit 및 분석 자료 Export

추가 baseline 구현 및 새로운 방법론 실험은 일단 보류한다.

현재까지 완료된 Qwen3-8B의 RLaDS 및 외부 QA baseline 결과를 대상으로 상세 audit과 추가 통계 분석을 진행하고, 논문 작성 및 다음 모델 실험에 필요한 자료를 하나의 ZIP으로 묶어 줘.

기존 inference 및 grading 결과를 최대한 재활용하고, 추가 GPU inference나 API 채점이 필요한 경우에는 먼저 별도로 보고할 것.

## 1. Experiment Integrity Audit

다음 사항을 확인해 줘.

- Method별, role별, dataset별, split별 sample count.
- Missing, duplicate, failed, invalid outcome count.
- Original / final response의 question ID matching.
- Dataset 및 context-group split leakage 여부.
- 기존 논문 수치와 현재 재집계 결과 일치 여부.
- Method별 실제 사용된 system/user prompt.
- Model, tokenizer, generation configuration.
- Threshold 및 hyperparameter selection에 사용된 split.
- Role selection에 test/OOD holdout이 사용되지 않았는지 확인.
- 기존 cached outcome 재사용 과정의 오류 여부.

특히 다음 항목을 집중적으로 확인.

### 1.1 Joint vs. Hybrid

Sufficiency에서 Joint와 Hybrid의 accuracy 및 여러 세부 지표가 동일하게 나타난 원인을 확인.

- Instance-level final response equality.
- Correctness equality.
- Response behavior equality.
- AnsU steering 결과가 실제 ABSTAIN인지.
- Joint와 Hybrid 간 서로 다른 outcome count.
- Historical outcome reconstruction 과정의 오류 여부.
- 실제 intervention 및 regeneration count.

### 1.2 P(True) Score Audit

Threshold가 1에 매우 가까운 현상에 대해 다음 자료 확보.

- True/False label tokenization.
- Raw logits 및 logit margin.
- Probability distribution.
- Numerical saturation 여부.
- Score quantiles.
- Answerability 및 correctness별 score distribution.
- 기존 probability threshold와 logit-margin threshold의 결과 일치 여부.

### 1.3 CoVe / CoT Format Audit

- Verification planning JSON parsing failure.
- Final answer delimiter parsing failure.
- Max-token truncation rate.
- Parser failure와 실제 invalid response 구분.
- Fallback 처리 방식 및 발생 횟수.
- Dataset별 format failure rate.

CoT 및 Answerability-First의 Direct/Sufficiency 결과가 동일한 것이 의도된 role-independent implementation인지 확인.

## 2. Main QA Performance

현재 완료된 모든 method에 대해 다음 지표를 집계.

- Original accuracy
- Final accuracy
- Accuracy gain (pp)
- Answerable accuracy
- Unanswerable accuracy
- Coverage
- Selective risk
- AbsA rate
- AnsU rate
- Incorrect answering on A rate
- Invalid rate
- Correct answer count
- Sample count

다음 단위별 결과를 모두 저장.

- Model × Method × Role × Protocol
- Model × Method × Role × Protocol × Dataset
- Validation-selected best fixed role
- 전체 role pooled result (기존 RLaDS 결과 포함)

Protocol은 IID validation, IID test, OOD zero-shot, OOD calibrated, 기존 LODO zero-shot/calibrated를 구분.

실행되지 않은 method–protocol 조합은 임의로 계산하지 말 것.

## 3. Fixed Role Selection Audit

기존 여섯 role에 대해 가능한 모든 validation 결과를 확보.

- Original validation accuracy
- Post-intervention validation accuracy
- Hard abstention validation accuracy
- Hybrid validation accuracy
- Selected role
- Selection criterion
- IID test performance
- OOD zero-shot performance
- OOD calibrated performance

다음 조건을 구분하여 집계.

1. Direct
2. Best Original Role
3. Direct + RLaDS
4. Best Original Role + RLaDS
5. Best Post-Intervention Role + RLaDS
6. Best Fixed Role + Hard Abstention
7. Best Fixed Role + Hybrid

현재 외부 baseline은 Direct/Sufficiency만 비교했으므로, 이를 전체 여섯 role에서 최적화한 결과로 표기하면 안 됨.

## 4. Detector Performance Analysis

기존 AbsA 및 AnsU detector에 대해 다음 자료 확보.

- AUROC
- AUPRC
- Precision / Recall / F1
- TP / FP / FN / TN
- Detection threshold
- Detection net (TP − FP)
- Alert rate
- Error prevalence
- ROC curve coordinates
- PR curve coordinates
- Detector score distribution
- Threshold별 detection performance

Role별, dataset별, protocol별로 가능한 범위에서 저장.

기존 confidence-based baseline의 score distribution 및 ROC/PR curve도 가능하면 함께 산출.

## 5. Repairability 및 Oracle Analysis

AbsA와 AnsU의 실제 correction 가능성을 비교하기 위한 자료.

- Gold target error count
- Detected target error count
- Acted TP count
- TP-only repair count
- Oracle steering repair count
- Oracle restart repair count
- Oracle repair rate
- TP-only repair rate
- Behavior-change rate
- Correctness repair rate

계산식:

Oracle Repair Rate = Oracle repaired / All gold target errors

TP Repair Rate = Repaired TP / Acted TP

Oracle coverage가 전체 gold error를 포함하지 않는 경우, 실제 평가된 target 수와 coverage를 별도로 기록하고 전체 오류에 대한 repair rate로 간주하지 말 것.

특히 AbsA의 경우 답변을 생성하도록 수정하는 것과 실제 정답을 생성하는 것을 구분.

## 6. Outcome Transition Matrix

다음 여섯 state 사이의 original → final transition matrix를 산출.

- C/AnsA
- I/AnsA
- AbsA
- AnsU
- AbsU
- Invalid

기존 RLaDS와 original response를 갖는 모든 외부 baseline에 대해:

- Raw transition count
- Row-normalized transition rate
- Overall population transition rate
- Acted-only transition matrix

특히 다음 transition을 별도로 집계.

- AbsA → C/AnsA
- AbsA → I/AnsA
- AnsU → AbsU
- C/AnsA → AbsA
- C/AnsA → I/AnsA
- AbsU → AnsU

이는 Detectability–Repairability Gap 분석 및 논문 Figure 제작에 활용할 예정.

## 7. Repair–Harm Analysis

Method별, role별, dataset별, protocol별:

- Repair count
- Harm count
- Net repair (Repair − Harm)
- Repair rate
- Harm rate
- Unchanged correct count
- Unchanged incorrect count
- Intervention count
- Intervention rate

RLaDS의 경우 추가로 다음 strata를 구분.

- AbsA TP
- AbsA FP
- AnsU TP
- AnsU FP
- Both-alert instances
- No-alert instances

FP가 반드시 기존 정답이라는 의미는 아니므로 detector correctness와 QA correctness를 구분.

Repair rate의 분모는 개입된 기존 오답 수, Harm rate의 분모는 개입된 기존 정답 수로 정의.

## 8. Threshold 및 Domain Shift Analysis

OOD zero-shot에서 성능이 감소하는 원인을 분석하기 위한 자료.

- Source threshold
- OOD calibrated threshold
- Source/OOD detector score distribution
- A/U별 alert rate
- TP/FP별 alert rate
- Dataset별 alert rate
- Intervention count 변화
- Repair/Harm 변화
- Coverage 변화
- Accuracy 변화

기존 action outcome으로 정확하게 재구성할 수 있는 범위에서 다음 threshold sweep도 산출.

- Threshold vs. TP − FP
- Threshold vs. Repair − Harm
- Threshold vs. Accuracy
- Threshold vs. Intervention rate

기존 threshold 밖의 instance에 steering outcome이 없다면 해당 결과를 추정하거나 임의로 생성하지 말 것.

새로운 utility-aware policy를 정식 실험하는 것은 이번 작업에 포함하지 않는다.

## 9. Joint Alert 및 Hybrid Policy Audit

Role × Protocol별:

- AbsA-only alert
- AnsU-only alert
- Both alerts
- No alert
- Actual AbsA steering
- Actual AnsU steering
- Actual hard abstention
- Invalid exclusion
- Regeneration count
- Repair / Harm / Net

Joint, Hybrid, Hard Abstention, AbsA-only, AnsU-only를 동일 instance 기준으로 비교.

특히 Joint에서 Hybrid로 변경했을 때 다음 자료를 확보.

- Accuracy difference
- Correctness disagreement count
- Repair/Harm difference
- Saved regeneration count
- Saved generation call ratio

## 10. Statistical Significance

현재 결과의 실제 paired confidence interval을 계산.

### 필수 비교

- RLaDS vs. Original
- RLaDS vs. Best Fixed Role
- RLaDS vs. CoT
- RLaDS vs. P(True) Abstention
- RLaDS vs. Token Confidence
- RLaDS vs. Hard Abstention
- RLaDS Joint vs. Hybrid
- RLaDS vs. 현재 완료된 나머지 외부 baseline

### 저장 지표

- Paired sample count
- Accuracy difference (pp)
- 95% confidence interval
- Win / Tie / Loss
- Paired significance p-value
- Multiple-comparison-adjusted p-value

Question-level paired bootstrap을 기본으로 사용하고, context-group ID가 존재하면 context-group clustered bootstrap도 수행.

6개 role pooled 결과에서는 동일 question의 role variants를 독립적인 sample로 취급하지 말 것.

Bootstrap repetitions는 10,000, seed는 42를 기본값으로 사용하고 실제 설정을 기록.

기존 accuracy_lower/upper가 단순 placeholder라면 실제 CI와 구분.

## 11. Efficiency Analysis

현재 저장된 모든 inference log에서 다음 자료를 최대한 확보.

- Mean generation calls
- Prefill count
- Regeneration count 및 rate
- Total input tokens
- Total output tokens
- Intermediate reasoning tokens
- Total processed tokens
- Mean latency
- Median latency
- P95 latency
- GPU-seconds
- Throughput
- Peak GPU memory
- Offline probe training cost
- Steering configuration search cost
- Role optimization cost
- API grading cost (inference cost와 별도)

특히 기존 결과에서 RLaDS Joint 및 Hybrid의 input/output token과 latency가 NaN인 부분을 확인.

Token count는 실제 저장된 prompt와 response로부터 재계산할 수 있는 경우 산출하되, reconstructed token count와 실제 runtime log를 구분.

Latency나 GPU-seconds가 저장되어 있지 않다면 임의로 추정하지 말 것.

Generation call 감소율을 실제 latency 감소율이나 FLOPs 감소율로 해석하지 않음.

Accuracy–Efficiency Pareto Figure를 제작할 수 있도록 method별 operating point를 CSV로 저장.

## 12. Cross-Role Robustness

기존 여섯 role의 RLaDS 결과를 활용.

- Role별 original accuracy
- Role별 post-intervention accuracy
- Role별 accuracy gain
- Role별 detector performance
- Role별 repair/harm
- Role별 oracle repairability
- Mean / Std / Min / Max
- Worst-role performance
- Role별 dataset-level gain

각 role에서 detector 및 steerer를 별도로 학습한 결과는 cross-role applicability로 분류.

Frozen detector/steerer를 사용한 prompt sensitivity 결과가 없다면 새로 실험하지 말고 미실행으로 기록.

## 13. Router Diagnostic (기존 결과가 있는 경우)

Router를 추가로 학습하거나 실행하지 말 것.

기존 Router 결과만 정리하여 다음 자료를 확보.

- Best fixed role accuracy
- Learned router accuracy
- Oracle role accuracy
- Steering 전후 oracle gap
- Pairwise role correctness correlation
- Pairwise role disagreement
- Routing repair/harm
- Oracle gap closure rate

Router 결과가 논문 본문에 포함되지 않더라도 supplementary analysis에 사용할 수 있도록 보존.

## 14. 최종 Export 파일 구조

다음과 같은 구조로 분석 결과를 저장해 줘.

RLaDS_Qwen3_Final_Audit/
├── README.md
├── audit/
│   ├── experiment_integrity.json
│   ├── dataset_split_audit.json
│   ├── joint_hybrid_audit.json
│   ├── ptrue_score_audit.json
│   ├── format_failure_audit.json
│   ├── missing_metrics.json
│   └── final_audit_report.md
├── tables/
│   ├── main_qa_performance.csv
│   ├── benchmark_performance.csv
│   ├── answerability_specific_metrics.csv
│   ├── fixed_role_selection.csv
│   ├── fixed_role_performance.csv
│   ├── detector_performance.csv
│   ├── oracle_repairability.csv
│   ├── outcome_transition_counts.csv
│   ├── outcome_transition_rates.csv
│   ├── repair_harm.csv
│   ├── tp_fp_repair_harm.csv
│   ├── joint_alert_audit.csv
│   ├── hybrid_comparison.csv
│   ├── statistical_significance.csv
│   ├── efficiency_comparison.csv
│   ├── cross_role_robustness.csv
│   └── router_diagnostics.csv
├── figure_data/
│   ├── roc_curve.csv
│   ├── pr_curve.csv
│   ├── detector_score_distribution.csv
│   ├── role_error_distribution.csv
│   ├── detectability_repairability.csv
│   ├── threshold_sweep.csv
│   ├── domain_shift_analysis.csv
│   └── accuracy_efficiency_points.csv
├── raw/
│   ├── original_outcomes.parquet
│   ├── final_outcomes.parquet
│   ├── detector_scores.parquet
│   ├── oracle_outcomes.parquet
│   ├── generation_metrics.parquet
│   └── split_manifest.parquet
└── configs/
    ├── prompts/
    ├── generation_configs.json
    ├── detector_configs.json
    ├── steering_configs.json
    ├── selected_thresholds.json
    └── experiment_manifest.json

위 파일명과 구조는 권장 사항이므로 기존 저장 구조에 맞게 조정 가능.

실제 존재하지 않는 데이터는 빈 결과를 정상적인 산출물처럼 저장하지 말고 missing_metrics.json에 누락 사유를 기록.

Raw data에는 question ID, context-group ID, model, method, role, dataset, protocol, split, original response, final response, gold answerability, outcome state, correctness 등 분석에 필요한 column을 최대한 보존.

README에는 각 파일의 schema, metric 정의, denominator, 데이터 출처, 계산 방식, 사용한 split을 명시.

## 15. ZIP 생성 및 마무리

최종 ZIP 저장 경로:

/root/autodl-tmp/RLaDS_Qwen3_Final_Audit.zip

포함할 것:

- Instance-level 분석 데이터
- 집계 CSV
- Figure 제작용 데이터
- Audit report
- 실제 사용된 prompt/configuration
- 분석 재현에 필요한 최소 코드

포함하지 말 것:

- Model weights
- 대규모 activation tensor
- Hugging Face cache
- API keys 및 credentials
- 불필요한 checkpoint
- 중복 inference cache

ZIP 생성 후 파일 목록, 크기, row count, 누락 지표, audit PASS/FAIL, checksum을 출력.

기존 원본 실험 결과 및 코드는 삭제하거나 변경하지 말 것.

## 16. 최종 작업 원칙

- 추가 external baseline 구현하지 않음.
- 새로운 대규모 GPU inference 실행하지 않음.
- Router 추가 개발하지 않음.
- 기존 결과를 활용한 audit, 통계 분석 및 export에 집중.
- 논문 수치와 불일치하는 결과는 반드시 보고.
- 계산 불가능한 지표는 이유를 명시.
- 기존 평가 데이터의 method-development exposure 여부를 기록.
- 분석 과정에서 발견된 오류를 수정할 경우 기존 결과를 덮어쓰지 않고 별도 version으로 저장.

최종 목표는 Qwen3-8B 실험을 재현 가능한 상태로 정리하고, 분석 및 논문 갱신에 필요한 모든 자료를 확보하는 것이다.

이번 작업이 완료되면 다음 model family로 넘어갈 예정이다.