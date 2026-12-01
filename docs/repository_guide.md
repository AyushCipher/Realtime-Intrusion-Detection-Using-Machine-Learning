# Repository guide

A map of the repository: what each folder and file is for, and how the services talk to
each other. For results see `docs/RESULTS_SUMMARY.md`; for running it see
`docs/demo_runbook.md`.

---

## 1. Layout

```
Urop Project/
├── docker-compose.yml           # Default stack: kafka, ingestion, ml, tier2-reasoner, dashboard-api, dashboard-frontend
├── docker-compose.live.yml      # Override: live packet capture + traffic-gen container
├── docker-compose.realdata.yml  # Override: ml trains on real data; tier2 uses Ollama (Llama 3.2 1B)
├── SCHEMA.md                    # Verified JSON schemas of the Kafka topics
├── README.md                    # Overview, how to run, what integration found, known limitations
├── .github/workflows/tests.yml  # Runs each module's pytest suite
│
├── ingestion/                   # Packet capture and flow feature extraction
│   ├── src/ids_ingestion/       # capture.py (live sniffing), replay.py (pcap), flow.py, features.py, producer.py, pipeline.py
│   ├── scripts/benchmark_extraction.py
│   └── tests/                   # Unit tests; fixtures/sample_tcp.pcap is the demo pcap
│
├── ml/                          # Tier 1 detection (see section 3)
│   ├── Dockerfile               # Trains the demo model at build time on the synthetic fixture
│   ├── docker-entrypoint.sh     # Serves it, or trains a site model on mounted real data (ML_TRAIN_DATA)
│   ├── src/ids_ml/              # The detection package
│   ├── scripts/                 # Experiment, evaluation and data-preparation scripts (section 4)
│   └── tests/                   # Unit tests; fixtures/synthetic_cicids_sample.csv
│
├── tier2_reasoner/              # Tier 2: LLM explanations of escalated alerts (section 5)
│   ├── docker-entrypoint.sh     # Picks the LLM client (TIER2_LLM) and retrieval mode
│   ├── src/ids_tier2/
│   ├── scripts/                 # H3 experiments and offline retrieval evaluation
│   └── tests/
│
├── dashboard-api/               # FastAPI backend, SQLite alert store, WebSocket feed
│   ├── src/ids_dashboard/
│   ├── frontend/                # React / Vite / TypeScript dashboard
│   └── tests/
│
├── integration/                 # Cross-module checks run against a running stack
│   ├── test_e2e.py              # Demo pcap -> ingestion -> Kafka -> ml -> dashboard-api
│   ├── test_live_capture.py     # Live-sniffed flows reach the dashboard (live override)
│   ├── test_tier2_live.py       # Real-LLM explanations reach the dashboard (real-data override)
│   ├── live_traffic_gen.py      # Generates TCP traffic against our own dashboard-api
│   ├── test_feature_parity.py   # Ingestion's live features cover the ML feature vector
│   └── suricata_compare.py      # Small case study: our cascade vs Suricata on one pcap
│
├── results/
│   ├── paper/                   # Real-data results, one folder per experiment (section 6)
│   └── metrics.json, model_comparison.csv, ...   # Older synthetic-fixture benchmark
│
├── paper/                       # Paper draft (paper.html, paper.pdf)
└── docs/                        # Documentation (section 7)
```

Locally, `models/` may also hold model files from an older training run. It is not part
of the deployed stack: the ml container trains its own model.

---

## 2. How the services communicate

Services talk only through Kafka (KRaft mode, one broker). No module imports another's
code.

```
ingestion  --network.flow.features-->  ml
ml         --network.ids.alerts------>  dashboard-api, tier2-reasoner
tier2      --network.ids.explanations->  dashboard-api
dashboard-api  --REST + WebSocket-->  dashboard-frontend (browser)
```

Inside `ml`, for each flow:

1. Stage 1 (hybrid pre-filter) scores the flow. Unflagged flows are treated as benign.
2. Stage 2 (XGBoost) classifies flagged flows.
3. The escalation gate (kNN by default) decides whether the alert goes to an analyst
   (`escalated: true`). The threshold adapts to keep the escalation budget.
4. TreeSHAP attributions are attached to the alert.

Both stages are calibrated together so the end-to-end miss rate on known families is held
at the chosen budget (`--joint-miss-budget`).

`tier2-reasoner` reads only escalated alerts, retrieves candidate ATT&CK techniques
(keyed on the flow's behaviour for escalated alerts), asks an LLM for an explanation and
publishes it. It never changes a detection decision.

---

## 3. `ml/src/ids_ml`

**Data and features**
- `features.py`: the 35 canonical features, in a fixed order, shared by training and serving.
- `data.py`: loads CICIDS2017 / CSE-CIC-IDS2018 CSVs and maps labels to families.
- `split.py`: time-based splits.
- `context_features.py`: causal per-host context features. Evaluated, not shipped.
- `manifest.py`: run manifests (git commit, input hashes, seeds) for each result file.

**Stage 1**
- `stage1_hybrid.py`: `HybridPreFilter`, the deployed Stage 1. A supervised score and a
  nearest-benign distance, each turned into a percentile and fused (max by default).
- `stage1_iforest.py`: the original Isolation Forest pre-filter. Kept for comparison.
- `conformal_stage1.py`: conformal recall control for Stage 1, including per-family
  thresholds with a benign-cost cap.
- `adaptive_stage1.py`: `AdaptiveStage1Threshold`, online (ACI) miss-rate control from
  confirmed attack labels, with delayed feedback.

**Stage 2 and escalation gates**
- `stage2_xgboost.py`: XGBoost multi-class classifier.
- `ood_gates.py`: unknown-attack gates: `KNNGate` (deployed), `MahalanobisGate`,
  `EnergyGate`, `MaxLogitGate`, `FusedGate` (kNN + softmax), `EFCGate`.
- `openset_head.py`: OpenMax. Evaluated; not better than softmax.
- `softmax_gate.py`: softmax-confidence baseline gate.
- `efc.py`: Energy-based Flow Classifier, reimplemented for comparison.
- `conformal_gate.py`: static split-conformal escalation threshold.
- `adaptive_conformal_gate.py`: adaptive (ACI) escalation threshold.
- `drift_recalibration.py`: `DetectThenRecalibrate`, the KS detect-then-recalibrate baseline.

**Whole cascade**
- `cascade_crc.py`: end-to-end miss-rate control for both stages together (conformal risk
  control): `JointCRC`, `CostAwareJointCRC`, and the separate and Bonferroni baselines.
- `pipeline.py`: `TwoStageDetector`, chains the stages and builds alerts.
- `explainability.py`: TreeSHAP attributions per alert.
- `sequence_model.py`: optional per-source-IP sequence model.
- `evaluation.py`: metrics, leakage comparison, drift checks.

**Serving**
- `train.py`: training CLI (`--stage1-kind hybrid`, `--gate knn`, `--adaptive-escalation`,
  `--joint-miss-budget`, `--split random`, ...).
- `serve.py`, `scoring_service.py`, `flow_consumer.py`, `alert_producer.py`, `schema.py`:
  the live Kafka scoring service.

---

## 4. `ml/scripts`

| Group | Scripts |
|---|---|
| Data preparation | `build_cicids2018_subsample.py`, `dataset_audit.py`, `lycos_prepare.py`, `unsw_prepare.py` |
| Stage 1 | `stage1_separability.py`, `stage1_selection.py`, `stage1_hybrid_eval.py`, `stage1_stream_hybrid.py`, `stage1_recall_guarantee.py`, `stage1_threshold_sweep.py`, `stage1_context_eval.py`, `stage1_multinetwork.py` |
| Gates and open set | `run_cascade_openset.py`, `run_vaemax_protocol.py`, `run_closr_protocol.py`, `eval_fused_gate.py` |
| Main suite, drift, delay | `run_paper_experiments.py`, `run_real_data_experiments.py`, `run_cross_dataset.py` |
| Cascade calibration | `run_cascade_crc.py` |
| Robustness | `run_adversarial_calibration.py` |
| Deployed system | `eval_deployed_model.py`, `edge_benchmark.py` |
| Tier 2 data | `export_escalated_alerts.py` |
| Figures | `make_figures.py` |
| Older synthetic benchmark | `evaluate_and_compare.py` |

---

## 5. `tier2_reasoner/src/ids_tier2`

- `knowledge_base.py`: a small curated MITRE ATT&CK knowledge base, with a behaviour
  signature per technique.
- `retrieval.py`: TF-IDF retrieval, by predicted class or by behaviour
  (`retrieve_by_behaviour`).
- `behaviour.py`: turns an alert's top SHAP features into behaviour phrases ("very short
  connection", "reset flag"), for retrieval when the predicted class is wrong.
- `llm_client.py`: `StubLLMClient` (default, no key), `GeminiLLMClient`,
  `AnthropicLLMClient`, `OllamaLLMClient` (local open-weights model).
- `retry.py`: retry and rate-limit pacing for LLM calls.
- `reasoner.py`, `service.py`, `serve.py`, `alert_consumer.py`, `explanation_producer.py`,
  `schema.py`: the Tier 2 service.

Scripts: `run_h3_ablation.py` (original pilot), `run_h3_v2.py` (larger synthetic test),
`run_h3_real.py` (real escalated alerts), `eval_retrieval_real.py` (retrieval only, no LLM).

---

## 6. `results/paper`

Each folder holds the CSV/JSON output of one experiment, mostly with a `manifest_*.json`.

| Folder | Contents |
|---|---|
| `cicids2018/` | Uncleaned CSE-CIC-IDS2018: audit and the original suite |
| `cicids2018_dedup*/` | Cleaned CSE-CIC-IDS2018: Stage 1 selection and stream tests, gates, H2, adversarial calibration |
| `cicids2018_dedup_delay/` | Delayed labels (Part A) |
| `cicids2018_dedup_h1raw/` | Leave-one-attack-type-out gate comparison |
| `cascade_crc/` | End-to-end cascade calibration (Part B) |
| `fused_gate/` | Fused-gate test |
| `deployment/` | Deployed model evaluation and the live Tier 2 run log |
| `edge/` | 1 CPU / 1 GB container benchmark |
| `tier2/` | Real-alert retrieval and LLM results |
| `lycos2017*/`, `lycos_max3/` | LYCOS-IDS2017 (CLOSR protocol, Stage 1, cascade) |
| `unsw*/`, `smoke_unsw/` | UNSW-NB15 |
| `cse_max3/`, `multinetwork/` | Stage 1 variants and cross-network transfer |
| `figures/` | Paper figures |
| `suricata_case_study.json` | Suricata comparison |

---

## 7. `docs`

| File | Contents |
|---|---|
| `RESULTS_SUMMARY.md` | Report-ready summary of every key result, with sources |
| `real_data_findings.md` | Full real-data findings, protocols and caveats |
| `experimental_results.md` | Current results, plus the superseded earlier numbers |
| `VIVA_PAPERS.md` | Guide to the research papers behind the project |
| `demo_runbook.md` | How to run and check the stack |
| `live_capture_test.md` | Live-capture and live Tier 2 runs |
| `architecture.md`, `project_overview.md`, `dataset_and_features.md`, `model_selection.md`, `training_testing_evaluation.md` | Background documents |
| `viva_questions.md`, `meeting_presentation.md` | Presentation material |
| `repository_guide.md` | This file |
