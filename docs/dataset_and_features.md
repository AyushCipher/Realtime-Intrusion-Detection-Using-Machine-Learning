# Datasets and features: inputs, representations and outputs

This document describes the data the project uses, how it is cleaned, the 35 features every
model sees, and what the system outputs for each flow. All real-data numbers come from
`docs/RESULTS_SUMMARY.md`, `docs/real_data_findings.md` and the files under
`results/paper/`. The real datasets are not in the repository (size and licences); the
scripts in `ml/scripts/` rebuild them from the public downloads.

---

## 1. Datasets

### 1.1 The three real datasets

All three were produced with CICFlowMeter (or a corrected re-extraction of the same
captures), so the same 35 canonical features exist in each. All three are cleaned the same
way (section 1.3).

| Dataset | Flows after cleaning | Attack families | Time order | Prepared by |
|---|---|---|---|---|
| CSE-CIC-IDS2018 | 227,219 | 5 (Brute Force, DoS/DDoS, Botnet, Web Attack, Infiltration) | Yes (8 days) | `build_cicids2018_subsample.py`, then `dataset_audit.py --write-dedup` |
| UNSW-NB15 (CIC-UNSW-NB15 re-extraction) | 280,345 | 9 (Analysis, Backdoor, DoS, Exploits, Fuzzers, Generic, Reconnaissance, Shellcode, Worms) | No | `unsw_prepare.py --dedup` |
| LYCOS-IDS2017 (corrected CIC-IDS2017) | 1,540,331 (300,000 sampled where memory required) | CIC-IDS2017 families, relabelled | Yes | `lycos_prepare.py --dedup` |

Notes per dataset:

- **CSE-CIC-IDS2018** (AWS Open Data release). The 8 per-day CSVs total about 7.5M rows.
  `build_cicids2018_subsample.py` keeps at most 20,000 rows per (file, raw label) pair
  (`--cap`), one file at a time, to fit in memory. This gives a 333,648-row subsample,
  which cleaning reduces to 227,219. Cleaned class counts (`results/paper/cicids2018_dedup/summary.json`):
  BENIGN 137,923; DoS/DDoS 56,254; Infiltration 12,394; Brute Force 10,014; Botnet 9,983;
  Web Attack 651. Each day holds a different attack family, so a chronological split puts
  different families in train and test.
- **UNSW-NB15.** A different network, traffic generator and attack set from the CIC
  datasets, but the same flow-feature extractor. The file has no timestamps.
  `unsw_prepare.py` adds a `timestamp` column holding the row order so code that expects
  one runs; it must not be read as time. Only random-split and leave-one-family-out
  protocols apply.
- **LYCOS-IDS2017.** Rosay et al. re-extracted the CIC-IDS2017 pcaps with LycoSTand and
  relabelled them. The authors' own `labelling.py` was run unmodified, and
  `lycos_prepare.py` maps the result to the canonical features. 1,837,498 labelled flows
  reduce to 1,540,331 after cleaning. PortScan falls from 160,106 to 1,429 rows (its flows
  were near-identical); Heartbleed has 11 rows and SQL injection 12.

### 1.2 Data quality: why cleaning was necessary

`ml/scripts/dataset_audit.py` on the 333,648-row CSE-CIC-IDS2018 subsample
(`results/paper/cicids2018/audit_summary.json`):

| Check | Result |
|---|---|
| Exact duplicate feature rows | 31% overall; Brute Force 75%, Botnet 48%, DoS/DDoS 38% |
| Feature vectors with conflicting labels | 2,410 vectors (83,753 rows) |
| Chronological test rows also present in train | 13,263 of 50,048 (26%); 43% of test attack rows |
| Stage 1 attack-score ties (Isolation Forest) | 78% of attack scores are ties |

Results on the raw subsample are inflated: a quarter of the test set was already seen in
training. Every reported result uses the cleaned data.

A related problem limits what any model can do: 29% of CSE-CIC-IDS2018 Infiltration flows
have feature vectors identical to benign flows. This is why Infiltration is the weakest
family in every experiment.

### 1.3 Cleaning procedure

`dataset_audit.py --write-dedup <out.csv>` (and `--dedup` in `unsw_prepare.py` and
`lycos_prepare.py`) applies the same two rules:

1. Drop every row in a conflicting-label group (identical 35-feature vector, different labels).
2. Of exact duplicates, keep the first copy.

Effect on rare CSE-CIC-IDS2018 labels: FTP-BruteForce falls from 20,000 to 29 rows and
DoS-SlowHTTPTest from 20,000 to 13. Rows with non-finite values are dropped in
`lycos_prepare.py`.

### 1.4 The deployment training file

The deployed model is trained on `site_train_combined.csv`: 353,238 cleaned flows drawn from
all three datasets, with 60,000 benign flows per dataset and at most 15,000 flows per attack
label (`ml/scripts/build_site_train.py` rebuilds it exactly). It covers 15 attack families, plus a single Heartbleed flow from LYCOS-IDS2017: Analysis, Backdoor, Botnet, Brute Force, DoS, DoS/DDoS,
Exploits, Fuzzers, Generic, Infiltration, PortScan, Reconnaissance, Shellcode, Web Attack and
Worms. (UNSW-NB15's DoS stays separate from the CIC datasets' DoS/DDoS.)
`docker-compose.realdata.yml` mounts it from the host folder `NIDS_DATA_DIR` (default
`C:/nids_data`).

### 1.5 The synthetic fixture (tests and demo only)

`ml/tests/fixtures/synthetic_cicids_sample.csv` (built by `ml/tests/generate_ml_fixtures.py`)
is a small synthetic file in the raw CICIDS2017 column format: 1,224 rows, 38 columns (35
features plus `Timestamp`, `Source IP`, `Label`).

| Raw label | Rows |
|---|---|
| BENIGN | 800 |
| DoS Hulk | 200 |
| PortScan | 100 |
| FTP-Patator | 60 |
| Bot | 30 |
| Web Attack - Brute Force | 20 |
| Infiltration | 10 |
| Heartbleed | 4 |

It exists so the test suite and the Docker demo run without downloading gigabytes of data.
Its classes are easy to separate, so any accuracy measured on it says nothing about real
performance. Earlier versions of these docs reported fixture metrics as results; they are
not. On real data several conclusions drawn from the fixture failed (for example, the
Isolation Forest pre-filter; see `docs/model_selection.md`).

---

## 2. Input to the models

### 2.1 The 35 canonical features

Training and inference use the same feature list, `CANONICAL_FEATURE_COLUMNS` in
`ml/src/ids_ml/features.py`. It is restricted to features that both the live flow extractor
(`ingestion`) and the public CSVs provide.

1. **Duration and inter-arrival times** (seconds): `flow_duration`; `flow_iat_mean`,
   `flow_iat_std`, `flow_iat_min`, `flow_iat_max`; the same four for `fwd_iat_*` and `bwd_iat_*`.
2. **Volume and rate:** `total_fwd_packets`, `total_bwd_packets`, `total_fwd_bytes`,
   `total_bwd_bytes`, `flow_bytes_per_sec`, `flow_packets_per_sec`.
3. **Packet length statistics:** `fwd_packet_length_{min,max,mean,std}`,
   `bwd_packet_length_{min,max,mean,std}`.
4. **TCP flag counts:** `syn_flag_count`, `ack_flag_count`, `fin_flag_count`,
   `rst_flag_count`, `psh_flag_count`, `urg_flag_count`, `ece_flag_count`, `cwr_flag_count`.
   `cwr_flag_count` maps to CICFlowMeter's own mislabelled `CWE Flag Count` column.

No IP addresses, ports or payload are model inputs.

### 2.2 Preprocessing

`ml/src/ids_ml/data.py` (raw CICIDS CSVs) does the following:

1. Strips whitespace from column names (the CIC per-day files are inconsistent, e.g.
   `" Flow Duration"` vs `"Flow Duration"`).
2. For CSE-CIC-IDS2018, renames CICFlowMeter-V3's abbreviated columns (e.g. `Tot Fwd Pkts`)
   to the CICIDS2017 names, and parses its timestamps day-first.
3. Converts microsecond columns (duration and all IAT columns) to seconds, to match the live
   extractor. Example: 20,450 µs becomes 0.02045 s.
4. Coerces every feature to numeric; missing and infinite values (from zero-duration flows)
   become 0.
5. Maps raw labels to attack families (`attack_category`) and adds `is_attack`.

The preparation scripts write a **canonical CSV**: the 35 features plus `timestamp`,
`label` (raw), `attack_category` and `is_attack`. `train.py` reads canonical CSVs as they
are and sends raw CICIDS CSVs through `load_and_map`. The model input is a float array of
shape `(n_flows, 35)` in the order of `CANONICAL_FEATURE_COLUMNS`. Live flow events are
mapped to the same vector by `features.event_to_feature_vector`.

### 2.3 What these features cannot do

- **Per-flow features miss multi-flow behaviour.** In the Suricata case study (section 5 of
  `real_data_findings.md`) no burst or probe flow was flagged after site calibration: a scan
  spread over many short flows looks normal flow by flow.
- **Per-host context features were tried and not shipped.** On LYCOS-IDS2017 every family
  except Botnet comes from one attacker host, so context features learned "that host"
  instead of the attack. On Botnet they gave the hybrid filter +0.016 AUROC and made the
  supervised model much worse (0.929 to 0.698).
- **A model does not transfer between networks**, even with identical features. Stage 1
  trained on other datasets reached 0.34-0.80 AUROC on an unseen network (one source) and
  0.51-0.72 (two sources pooled). A new network needs at least its own benign traffic for
  calibration.

---

## 3. Output: the alert event

For each flow the scoring service publishes an alert event with the fields in
`ALERT_EVENT_FIELDS` (`ml/src/ids_ml/schema.py`):

| Field group | Fields |
|---|---|
| Identity | `alert_id`, `flow_id`, `src_ip`, `src_port`, `dst_ip`, `dst_port`, `protocol` (integer), `flow_start_time`, `scored_at` |
| Stage 1 | `stage1_anomaly_score`, `stage1_flagged` |
| Stage 2 | `stage2_predicted_class`, `stage2_confidence`, `stage2_class_probabilities` |
| Escalation | `unknown_mass` (the gate's novelty score; for kNN a distance-based score, not a probability), `escalated`, `escalation_trigger` (the gate type, e.g. `knn`; empty if no gate) |
| Context | `severity`, `explanation` (top TreeSHAP feature attributions), `model_version`, `schema_version` |

### 3.1 The three outcomes for a flow

`pipeline.TwoStageDetector.score` gives each flow one decision:

1. **Known-benign.** Stage 1 does not flag the flow, so Stage 2 never runs. Or Stage 1
   flags it, Stage 2 predicts BENIGN, the gate does not escalate it, and (when joint
   calibration is on) P(BENIGN) is at least the calibrated silence threshold.
2. **Known-attack.** Stage 1 flags the flow and Stage 2 names an attack family. With joint
   calibration, a flow Stage 2 calls BENIGN with too little confidence is also raised as its
   most likely attack class. This is what keeps the end-to-end miss rate within budget.
3. **Escalated.** The gate's novelty score is above the escalation threshold. The flow goes
   to Tier 2 and the analyst as a possible unknown attack. On real escalated alerts the
   predicted class is usually wrong (97.4% of 500 alerts; 413 of them predicted BENIGN),
   because Stage 2 has no class for a new family.

---

## 4. Dataset replay vs live traffic

- **Held-out test splits** of the real datasets give every quantitative result (ground
  truth is known).
- **Docker demo** (`docker compose up`): the `ingestion` service replays
  `ingestion/tests/fixtures/sample_tcp.pcap` into Kafka, and the ml service scores it with
  a model trained on the synthetic fixture. This tests the pipeline, not detection.
- **Live capture** (`docs/live_capture_test.md`): packet capture to dashboard passed end to
  end. The traffic was generated by a script against the project's own service, so it
  tests the pipeline, not detection of real attacks.
- **Real-data model on the demo pcap:** every replayed demo flow was escalated (6 of 6).
  The synthetic demo traffic is unlike the real training traffic. On a real network the
  escalation threshold must be calibrated on that network's own benign traffic.
