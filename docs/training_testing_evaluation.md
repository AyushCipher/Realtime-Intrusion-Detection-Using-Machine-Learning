# Training, testing and evaluation

This document covers how to train the detector (demo and real data), how the data is split,
which evaluation protocols and statistics are used, and how to reproduce the main results.
Numbers come from `docs/RESULTS_SUMMARY.md`, `docs/real_data_findings.md` and
`results/paper/`. Real-data paths below (`C:/nids_data/...`) are where the datasets were
kept on the development machine; they are not in the repository.

---

## 1. Workflow overview

```mermaid
flowchart TD
    A["Public downloads<br/>CSE-CIC-IDS2018, CIC-UNSW-NB15, LYCOS-IDS2017"] --> B["Prepare to canonical CSV<br/>build_cicids2018_subsample.py, unsw_prepare.py, lycos_prepare.py"]
    B --> C["Audit and clean<br/>dataset_audit.py --write-dedup (or --dedup)"]
    C --> D1["Experiments<br/>run_paper_experiments.py, run_cascade_openset.py,<br/>run_cascade_crc.py, eval_fused_gate.py, run_closr_protocol.py"]
    C --> D2["Deployment training file<br/>site_train_combined.csv (353,238 flows)"]
    D1 --> E1["results/paper/&lt;name&gt;/<br/>CSV + summary.json + manifest_*.json"]
    D2 --> F["python -m ids_ml.train<br/>--split random --stage1-kind hybrid --gate knn<br/>--adaptive-escalation --joint-miss-budget 0.05"]
    F --> G["Model directory<br/>stage1, stage2, knn gate, escalation gate,<br/>cascade_calibration.json"]
    G --> H["eval_deployed_model.py<br/>results/paper/deployment/deployed_eval.json"]
    G --> I["serve.py / Docker stack<br/>live scoring, Tier 2"]
```

---

## 2. Data splits

| Split | Where | Used for |
|---|---|---|
| **Chronological** 70/15/15 | `split.time_based_split`, `train.py --split time` (default) | Honest evaluation on one network's traffic. Train is earliest, test latest. |
| **Random** 70/15/15, seed 0 | `split.random_split`, `train.py --split random` | The multi-dataset deployment model. The datasets were recorded in different years, so a time split would put whole datasets in train or test. Also the exchangeable setting where conformal guarantees apply. |
| **Leave-one-family-out** | `run_paper_experiments.py --parts h1`, `run_cascade_openset.py`, `stage1_selection.py`, `eval_fused_gate.py` | Unknown-attack detection: one attack family is removed from training and appears only in test. |
| **Leave-one-attack-type-out** | `run_paper_experiments.py --parts h1raw`, `eval_fused_gate.py` | One raw label (e.g. DoS-Hulk) withheld while sibling labels (DoS-GoldenEye) stay known. 9 labels with at least 200 rows on cleaned CSE-CIC-IDS2018. |
| **CLOSR** (Wilkie et al.) | `run_closr_protocol.py` | LYCOS-IDS2017: 50/50 split, SQL injection and Heartbleed only in test as zero-days. |
| **Time-ordered stream** 30/15/55 | `run_paper_experiments.py --parts stage1` | Stage 1 fitted on the first 30%, calibrated on the next 15%, then the rest is streamed in order (drift and label delay). |
| **Cascade calibration** 50/15/15/20 | `run_cascade_crc.py` | Train / shaping / calibration / test, random or chronological. |

Points to keep in mind:

- **Cleaning comes first.** Before cleaning, 26% of chronological CSE-CIC-IDS2018 test rows
  (43% of test attacks) also appeared in train. After cleaning, exact duplicates are gone,
  so no test feature vector is a copy of a training one within a dataset.
- **Every fitted part sees training data only.** Thresholds are calibrated on the
  validation split (or a dedicated calibration split), never on test.
- **UNSW-NB15 has no timestamps.** Only random and leave-one-family-out protocols apply.
- **CSE-CIC-IDS2018's chronological split mixes two effects**: drift and new families. Each
  day is a different attack family, so the test families (Botnet, Infiltration) are new.

---

## 3. Training

All commands are run from the repository root with `PYTHONPATH=ml/src` (PowerShell:
`$env:PYTHONPATH="ml/src"`).

### 3.1 Demo model (synthetic fixture)

The Docker image trains this at build time (`ml/Dockerfile`):

```
python -m ids_ml.train --data ml/tests/fixtures/synthetic_cicids_sample.csv --model-dir models \
  --split random --stage1-kind hybrid --skip-leakage-check --skip-robustness-probe \
  --gate knn --adaptive-escalation --escalation-budget 0.1 --joint-miss-budget 0.05
```

The fixture is 1,224 synthetic rows. The demo model exists so the pipeline runs end to end.
Its metrics are not results and are not reported anywhere.

### 3.2 Deployment model (real data)

```
docker compose -f docker-compose.yml -f docker-compose.realdata.yml up -d --build
```

On first start, `ml/docker-entrypoint.sh` trains on `site_train_combined.csv` (mounted from
`NIDS_DATA_DIR`) with:

```
python -m ids_ml.train --data /data/site_train_combined.csv --model-dir /app/site_models \
  --split random --stage1-kind hybrid --joint-miss-budget 0.05 \
  --gate knn --adaptive-escalation --escalation-budget 0.1 \
  --skip-leakage-check --skip-robustness-probe
```

Training took 16 minutes in the container. The model is cached in a volume; `ML_RETRAIN=1`
forces a retrain. `ML_GATE`, `ML_MISS_BUDGET` and `ML_ESCALATION_BUDGET` override the gate
and budgets.

### 3.3 `train.py` options that matter

| Flag | Default | Meaning |
|---|---|---|
| `--data` | required | One or more CSVs: raw CICIDS or canonical form |
| `--split {time,random}` | `time` | Chronological or seeded random 70/15/15 split |
| `--train-frac`, `--val-frac` | 0.7, 0.15 | Split sizes |
| `--stage1-kind {iforest,hybrid}` | `iforest` | Use `hybrid` for real traffic. The default is kept for backward compatibility. |
| `--stage1-fusion {max,weighted}` | `max` | How the hybrid combines its two scores |
| `--stage1-supervised-weight` | 0.5 | Weighted fusion only: 1.0 supervised only, 0.0 density only |
| `--stage1-miss-budget` | none | Calibrate Stage 1 alone on validation attacks |
| `--gate {none,softmax,openset,knn,fused}` | `none` | Escalation gate. `knn` is the deployed choice. |
| `--escalation-budget` | 0.1 | Target share of known traffic escalated |
| `--adaptive-escalation` | off | ACI threshold instead of a static conformal one (needs a gate) |
| `--adaptive-gamma`, `--adaptive-window-size` | 0.01, 200 | ACI step size and window |
| `--joint-miss-budget` | none | Joint end-to-end calibration of both stages (needs a gate; overrides `--stage1-miss-budget`) |
| `--skip-leakage-check`, `--skip-robustness-probe` | off | Skip the two diagnostic reports |

What `train.py` does, in order:

1. Loads the data (`data.load_and_map` for raw CSVs; canonical CSVs as they are) and splits it.
2. Fits Stage 1 on train (the hybrid holds out 20% of benign training flows as its
   percentile reference) and Stage 2 on train.
3. Logs a Stage 2 standalone report and an end-to-end cascade report on the test split.
4. Unless skipped: a leakage check (time-split vs random-split macro-F1; a large gap means
   leakage, not quality) and a low-and-slow probe (attack test flows slowed 8x).
5. Fits the gate on train and calibrates the escalation threshold on the validation flows
   Stage 1 flags (what a deployed gate sees).
6. With `--joint-miss-budget`: splits validation into shaping and calibration halves, runs
   the cost-aware joint calibration (`cascade_crc.py`), and writes the Stage 1 threshold and
   the BENIGN-silence threshold to `cascade_calibration.json`.

Files written: `stage1_iforest.joblib` (the Stage 1 model, whatever its kind),
`stage2_xgboost.joblib`, `knn_gate.joblib` (or the chosen gate), `escalation_gate.joblib`,
`escalation_kind.txt`, `gate_type.txt`, `cascade_calibration.json`.

---

## 4. Testing the deployed model

`eval_deployed_model.py` rebuilds the same split `train.py` used and scores the test part
through `serve.py`'s loading path, with the saved thresholds:

```
python ml/scripts/eval_deployed_model.py --data /data/site_train_combined.csv \
  --model-dir /app/site_models --split random --out /data/deployed_eval.json
```

Result (`results/paper/deployment/deployed_eval.json`, 52,987 test flows, 25,922 attacks;
known families only):

| Measure | Result |
|---|---|
| Attacks raising an alert | 95.0% (miss 4.98%, the 5% budget) |
| Benign flows raising an alert | 4.3% |
| Benign flows escalated to an analyst | 2.4% |
| Families detected at >= 99% | 12 of 15 |
| Web Attack / PortScan | 94.5% / 93.5% (n = 164 / 31) |
| Infiltration | 33.8% |
| Miss rate by dataset | UNSW-NB15 0.5%, LYCOS-IDS2017 0.1%, CSE-CIC-IDS2018 9.9% |

An "alert" is any known-attack or escalated decision. These are known families. Unknown
families are measured with the leave-one-family-out protocols (section 2).

---

## 5. Metrics

Plain accuracy is not used: benign traffic dominates, and the questions that matter are
about misses and analyst cost.

| Metric | Definition | Used for |
|---|---|---|
| AUROC, benign vs attack | Ranking quality of a score, threshold-free | Stage 1 candidates |
| AUROC, known vs unknown | Same, for a gate's novelty score | Gate comparison |
| Recall at a matched false-escalation rate | Share of unknown flows escalated when every gate escalates 10% of known test flows | Gate comparison at equal analyst cost |
| Miss rate | Share of attacks passed without an alert | Stage 1 and end-to-end budgets |
| Benign flagged / benign alert rate | Share of benign flows Stage 1 flags / that raise any alert | Compute cost / analyst cost |
| Budget error | Absolute gap between realised and target escalation rate | Static vs adaptive thresholds |
| FPR at 95% TPR | Benign false-positive rate when 95% of attacks are caught | CLOSR comparison |
| Seeds over budget | Number of seeds whose miss rate exceeds the budget | Conformal guarantees, which hold in expectation, not per run |
| Per-family detection | Share of each family's flows raising an alert | Deployed model |

---

## 6. Statistics

### 6.1 Clustered Wilcoxon for gate comparisons

`evaluation.paired_gate_significance`. Seeds that share one held-out attack family are not
independent: they test the same unknown attack. So the test:

1. averages each gate's metric over seeds within each held-out family (or attack type);
2. runs a Wilcoxon signed-rank test over those per-family means;
3. also reports a sign count (families where gate A beats gate B).

The number of independent observations is the number of held-out families (5 on
CSE-CIC-IDS2018) or attack types (9), not seeds x families. An earlier analysis treated 25
seed-by-family runs as independent and reported OpenMax beating softmax with p = 0.00012.
That was pseudo-replication; the clustered test gives p = 0.31-0.95 and the claim was
withdrawn.

### 6.2 Wilcoxon over seeds for threshold methods

For static vs adaptive vs KS thresholds (H2) each seed is a separate random draw of the
data, so seeds are the unit. Adaptive beat both alternatives on all 10 seeds (Wilcoxon
p = 0.002). `evaluation.static_vs_adaptive_conformal_significance` and
`drift_method_significance` implement these tests.

### 6.3 Exact McNemar for Tier 2

Tier 2 conditions (e.g. behaviour-keyed retrieval vs no retrieval) are run on the same
alerts, so the outcomes are paired. The test uses only the discordant pairs (one condition
right, the other wrong) with an exact binomial test (`scipy.stats.binomtest`, in
`tier2_reasoner/scripts/run_h3_*.py`). Results on 100 real escalated alerts:
behaviour-keyed vs class-keyed p = 1.2×10⁻¹⁰; behaviour-keyed vs no retrieval p = 1.0×10⁻⁵.

### 6.4 Reproducibility records

Each experiment writes a `manifest_*.json` next to its results with the git commit, input
file hashes, seeds and the exact command.

---

## 7. Reproducing the main results

### 7.1 Build the cleaned datasets

```
# CSE-CIC-IDS2018: subsample the 8 per-day CSVs (run from ml/), then audit and clean
python -m scripts.build_cicids2018_subsample --input-dir <cicids2018 csv dir> --output C:/nids_data/real_cicids2018.csv
python ml/scripts/dataset_audit.py --data C:/nids_data/real_cicids2018.csv --name cicids2018 \
  --write-dedup C:/nids_data/real_cicids2018_dedup.csv

# UNSW-NB15 (CIC-UNSW-NB15) and LYCOS-IDS2017
python ml/scripts/unsw_prepare.py --input-dir C:/nids_data/cic_unsw --output C:/nids_data/unsw_canonical_dedup.csv --dedup
python ml/scripts/lycos_prepare.py --input-dir <lycos labelled csv dir> --output C:/nids_data/lycos2017_canonical_dedup.csv --dedup
```

### 7.2 Experiments

| Result | Command (data = cleaned CSV) | Output |
|---|---|---|
| Data audit | `dataset_audit.py --data ... --name cicids2018` | `results/paper/cicids2018/audit_summary.json` |
| Stage 1 selection (hybrid vs Isolation Forest) | `stage1_selection.py --data ... --name cicids2018_dedup` | `cicids2018_dedup/stage1_selection.csv` |
| Stage 1 recall control per filter | `stage1_hybrid_eval.py --data ... --name cicids2018_dedup` | `cicids2018_dedup/stage1_hybrid_eval.csv` |
| CLOSR zero-day protocol | `run_closr_protocol.py --data C:/nids_data/lycos2017_canonical_dedup.csv --name lycos2017 --seeds 3` | `lycos2017/closr_protocol.csv` |
| Gates, Stage 2 only (h1), thresholds under drift (h2), Stage 1 stream, Monte Carlo | `run_paper_experiments.py --data ... --name cicids2018_dedup --stage1-kind hybrid` | `cicids2018_dedup/{h1,h2,stage1,mc}.csv`, `summary.json` |
| Gates on attack-type variants | `run_paper_experiments.py --data ... --name cicids2018_dedup_h1raw --parts h1raw` | `cicids2018_dedup_h1raw/h1raw.csv` |
| Gates end to end through the cascade | `run_cascade_openset.py --data ... --name cicids2018_dedup` | `cicids2018_dedup/cascade_openset.csv` |
| Fused gate decision | `eval_fused_gate.py --data ...` | `fused_gate/{family,type}.csv`, `summary.json` |
| Stage 1 under delayed labels (union) | `run_paper_experiments.py --data ... --name cicids2018_dedup_delay --parts stage1 --stage1-kind hybrid --stage1-delays 0,1000,10000,100000 --stage1-seeds 5` | `cicids2018_dedup_delay/stage1.csv` |
| Joint vs separate cascade calibration | `run_cascade_crc.py --data cse=... unsw=... lycos=...` | `cascade_crc/cascade_crc_summary.csv` |
| Deployed model | section 3.2, then `eval_deployed_model.py` (section 4) | `deployment/deployed_eval.json` |
| Edge proxy | `edge_benchmark.py fit ...` then `edge_benchmark.py bench ...` in a container started with `--cpus=1 --memory=1g` | `edge/edge_benchmark_1cpu_1gb.json` |

`run_paper_experiments.py` skips a part whose CSV already exists unless `--force` is
given. Full datasets do not fit in 8 GB of RAM, which is why the data
is subsampled and LYCOS-IDS2017 is sampled to 300,000 flows where needed.

### 7.3 Unit tests

```
cd ml
PYTHONPATH=src python -m pytest
```

The ml suite has 186 tests. They run on the synthetic fixture and small generated data, so
they check that the code works, not how well it detects.

---

## 8. What not to report

| Earlier claim | Status |
|---|---|
| OpenMax beats softmax (0.166 vs 0.094 recall) | Does not reproduce; the significance came from pseudo-replication (section 6.1) |
| Static escalation threshold collapses to about 0.05% | Current code gives about 0.45% on the uncleaned data; on cleaned data it over-escalates instead |
| Isolation Forest is a useful pre-filter | AUROC 0.51 on real data; replaced by the hybrid |
| Accuracy, F1, latency or model size measured on the synthetic fixture | Demo output only (`results/classification_report.txt`, `results/model_comparison.csv`, `results/metrics.json`) |
