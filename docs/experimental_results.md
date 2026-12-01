# Experimental results

This file gives the current results in one place. They come from runs on real,
cleaned network-traffic datasets with the current code.

- `docs/RESULTS_SUMMARY.md` has the report-ready tables, with the result file for each.
- `docs/real_data_findings.md` has the full details, protocols and caveats.
- Raw result files are in `results/paper/<name>/`. Most have a `manifest_*.json`
  (git commit, input hashes, seeds).

Earlier versions of this file reported numbers that do not reproduce. See
"Superseded earlier results" at the end.

---

## Datasets

All three are cleaned: exact-duplicate flows and flows with conflicting labels removed.

| Dataset | Flows used | Notes |
|---|---|---|
| CSE-CIC-IDS2018 | 227,219 | 8 days, subsampled; 31% of the original sample were duplicates |
| UNSW-NB15 | 280,345 | 9 attack families |
| LYCOS-IDS2017 | 1,540,331 (300,000 sampled where memory required) | corrected relabelling of CIC-IDS2017 |

## 1. Data audit (CSE-CIC-IDS2018)

`ml/scripts/dataset_audit.py` on the 333,648-row subsample:

| Check | Result |
|---|---|
| Exact duplicate rows | 31% overall (Brute Force 75%) |
| Feature vectors with conflicting labels | 2,410 (83,753 rows) |
| Chronological test rows also in training | 26% (43% of test attacks) |

Results on the raw data are inflated. Everything below uses the cleaned data.

## 2. Stage 1 pre-filter

| Pre-filter | AUROC known families | AUROC unseen families | Benign flagged at a 5% miss budget |
|---|---|---|---|
| Isolation Forest (original) | 0.51 (chronological) | – | 91–100% (filters nothing) |
| Hybrid (supervised + nearest-benign distance, max fusion) | 0.975 | 0.835 | 21% (CSE-CIC-IDS2018), 0.3% (LYCOS-IDS2017) |

On LYCOS-IDS2017 under the CLOSR zero-day protocol the hybrid reached AUROC 0.999 on
known attacks and 0.992 on zero-days. The Isolation Forest premise ("drops almost all
benign traffic") held only on the synthetic fixture. Details: `real_data_findings.md`
sections 2 and 6.

## 3. Escalation gates (unknown attacks)

Significance is computed over held-out attack families, not over repeated runs.

**Entirely new families** (one family withheld at a time; end to end through the
cascade; all gates at the same analyst cost; `run_cascade_openset.py`):

| Gate | Withheld-family flows escalated |
|---|---|
| kNN | 0.634 |
| EFC | 0.623 |
| OpenMax | 0.342 |
| Energy | 0.328 |
| Mahalanobis / max-logit | 0.322 |
| Softmax | 0.215 |

5 families x 5 seeds, 10% escalation budget; every gate escalates 4.4-4.7% of known traffic.

**New variants of known families** (one attack type withheld, 9 types;
`cicids2018_dedup_h1raw`):

| Gate | AUROC |
|---|---|
| Softmax | 0.861 |
| OpenMax | 0.857 |
| kNN | 0.704 |

- OpenMax vs softmax: no significant difference in any test.
- The best gate depends on the kind of unknown attack. The deployed gate is kNN.
- A fused kNN + softmax gate was a compromise (AUROC 0.744 on new families, 0.814 on
  variants). It failed its pre-set deployment rule, so kNN was kept (`fused_gate`).
- Infiltration is undetectable by every gate (AUROC 0.47).

## 4. Escalation budget under drift, without labels

10% budget, cleaned CSE-CIC-IDS2018, 10 seeds, after drift (`cicids2018_dedup/h2.csv`):

| Threshold | Error from the 10% budget |
|---|---|
| Static (calibrated once) | 0.128 (escalated 22–33% of known traffic) |
| Detect-then-recalibrate (KS) | 0.017 |
| Adaptive (ACI) | 0.0009 |

Adaptive beat both alternatives on every seed (Wilcoxon p = 0.002). On the cleaned
data the static gate over-escalates; on the duplicated data it under-escalated. The
adaptive gate holds about 10.1% in both cases.

## 5. Delayed analyst labels (Part A)

Stage 1 on a time-ordered stream (37,195 attacks, 87,777 benign), 5% miss budget,
5 seeds (`cicids2018_dedup_delay`). Overall miss rate:

| Label delay (flows) | Static | Adaptive (delayed ACI) | Detect-then-recalibrate | Union |
|---|---|---|---|---|
| 0 | 25.2% | 4.8% | 2.5% | 1.8% |
| 1,000 | 25.2% | 14.6% | 4.5% | 3.1% |
| 10,000 | 25.2% | 22.2% | 17.6% | 7.6% |
| 100,000 | 25.2% | 47.3% | 43.7% | 43.7% |

- Union flags a flow if either online method flags it.
- It holds the budget up to a 1,000-flow delay. It costs 2–4 extra points of benign
  traffic flagged.
- At a 100,000-flow delay every adaptive method is worse than not adapting.
- No method holds the budget with labels 10,000 or more flows late.

## 6. End-to-end cascade calibration (Part B)

Random split, 10 seeds, 3 datasets (`cascade_crc`). End-to-end miss rate, with the
number of seeds over budget in brackets:

| Dataset, budget | Separate | Bonferroni | Joint (lockstep) | Joint (cost-aware) |
|---|---|---|---|---|
| CSE-CIC-IDS2018, 5% | 10.2% (10/10) | 4.9% (2) | 4.9% (5) | 4.6% (2) |
| CSE-CIC-IDS2018, 10% | 11.1% (10/10) | 9.7% (1) | 9.9% (5) | 9.4% (0) |
| UNSW-NB15, 5% | 5.07% (8) | 5.06% (5) | 5.05% (6) | 4.2% (1) |
| LYCOS-IDS2017, 5% | 3.8% (0) | 4.7% (1) | 4.9% (3) | 3.9% (0) |

- Calibrating the stages separately doubled the miss rate on CSE-CIC-IDS2018. Stage 2
  called 5.5% of the attacks Stage 1 flagged BENIGN.
- Cost-aware joint calibration stayed under budget on all three datasets.
- At a 10% budget on CSE-CIC-IDS2018, joint calibration raised half as many benign
  alerts as Bonferroni (4.8% vs 10.2%).
- The guarantee covers known families under exchangeability. Under drift
  (chronological split) no static calibration gave a useful operating point.

## 7. The deployed system

Trained on 353,238 flows from all three datasets (15 attack families (plus a single Heartbleed flow)): hybrid Stage 1,
XGBoost Stage 2, kNN gate with an adaptive threshold, joint calibration at a 5%
end-to-end miss budget. Held-out test split, known families
(`deployment/deployed_eval.json`, 52,987 flows, 25,922 attacks):

| Measure | Result |
|---|---|
| Attacks detected | 95.0% (miss rate 4.98%, the 5% budget) |
| Benign flows raising an alert | 4.3% |
| Benign flows sent to an analyst | 2.4% |
| Families detected at ≥ 99% | 12 of 15 |
| Web Attack / PortScan | 94.5% / 93.5% |
| Infiltration | 33.8% |

These are known families. For families never seen in training, the evidence is
section 3 (kNN escalated 0.634 of withheld-family flows).

## 8. Edge proxy

Container limited to 1 CPU and 1 GB. This is a proxy, not edge hardware
(`edge/edge_benchmark_1cpu_1gb.json`):

| Measure | Result |
|---|---|
| One flow per call | 4.9–6.6 ms median (about 240 flows/s) |
| Batches of 128 | 4,304 flows/s |
| Peak memory | 199 MB |
| Models on disk | 13.6 MB |

## 9. Tier 2 (LLM explanations of escalated alerts)

Retrieval on 500 real escalated alerts, no LLM (`tier2/retrieval_real_500.json`):

| Retrieval keyed on | Correct technique ranked first | Correct technique among those sent |
|---|---|---|
| Predicted class (original) | 92 | 163 |
| Flow behaviour (new) | 175 | 332 (66%) |
| Random (expected) | 86 | 243 |

LLM on 100 real escalated alerts, Gemini 3.1 Flash-Lite
(`tier2/h3_real_gemini_100.summary.json`):

| Condition | Correct ATT&CK technique |
|---|---|
| Class-keyed retrieval (original) | 0 / 100 |
| No retrieval | 12 / 100 |
| Behaviour-keyed retrieval | 34 / 97 (35%) |

- Behaviour-keyed vs class-keyed: p = 1.2×10⁻¹⁰. Behaviour-keyed vs none: p = 1.0×10⁻⁵.
- On synthetic alerts with correct classes, grounding gave 84% vs 55% (p = 1.1×10⁻⁵).
- Llama 3.2 1B (local, via Ollama), run stopped after 224 of the 500 alerts: correct 0 of 672 answers.
  With retrieval it almost never named a technique; without it, it guessed the retired ID T1050 in
  212 of 224 (`results/paper/tier2/h3_real_llama1b_partial_224.jsonl`). A 1B model is too small.
- Verdict: useful as an analyst aid with behaviour-keyed retrieval and a capable model, not as detection.

## 10. Live end-to-end tests (Docker)

| Test | Result |
|---|---|
| Live packet capture → ingestion → Kafka → ML → dashboard | Passed |
| Demo pcap replay end to end | Passed (alert with SHAP explanation) |
| Real-data model with a real LLM (Llama 3.2 1B through Ollama) | Passed: 5 real-LLM explanations, median 4.2 s, max 31.6 s |

The live-capture traffic was generated by a script against the project's own
service. It tests the pipeline, not detection of real attacks. See
`docs/live_capture_test.md`.

## Limitations

- The miss-rate guarantees cover known families only, under no drift.
- Adaptive miss control needs prompt labels.
- A new network needs its own calibration. The synthetic demo traffic was all escalated
  by the real-data model.
- Public datasets with known label problems, subsampled to fit 8 GB of RAM.

---

## Superseded earlier results (do not report)

Earlier versions of this file reported the numbers below. They do not hold with the
current code and cleaned data. They are kept here only so readers of old drafts know
what changed.

| Earlier claim | What changed |
|---|---|
| H1: OpenMax beats softmax, recall 0.166 vs 0.094, p = 0.00012 | Does not reproduce with the current code and data. The p-value counted 25 correlated (family, seed) runs as independent (pseudo-replication). Tested per held-out family, there is no difference (p = 0.31–0.95). kNN is the best gate for new families (section 3). |
| H2: static threshold escalated about 0.05%, budget error 0.09943 | Current code gives about 0.45% on the uncleaned data. On the cleaned data the static gate over-escalates instead (error 0.128). The conclusion still holds: the adaptive gate keeps the budget (section 4). |
| H3: retrieval grounding 10/10 vs 0/10, p = 0.0039 | The baseline was told not to guess. Against a baseline allowed to guess, grounding gave 84% vs 55% on synthetic alerts. On real escalated alerts class-keyed grounding gave 0/100 (section 9). |
| Isolation Forest is a useful Stage 1 pre-filter | AUROC 0.51 on real data. Replaced by the hybrid (section 2). |
| Synthetic-fixture benchmark (`results/model_comparison.csv`, `results/metrics.json`) | Measured on 185 flows of the synthetic fixture with the original Isolation Forest cascade. It shows the code runs. It is not evidence about real traffic. |

Sources: `real_data_findings.md` sections 2c, 4 and 7; `RESULTS_SUMMARY.md` section 10.
