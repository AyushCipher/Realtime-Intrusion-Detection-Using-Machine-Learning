# Model selection: what was chosen and why

This document explains each choice in the deployed Tier 1 detector and the measurements
behind it. Every number comes from `docs/RESULTS_SUMMARY.md`, `docs/real_data_findings.md`
(section numbers below refer to it) or `results/paper/`. All comparisons are on the cleaned
real datasets. Results from the synthetic fixture are not used as evidence.

---

## 1. The deployed configuration

```
Flow (35 features)
      |
      v
Stage 1: hybrid pre-filter ----------------- not flagged --> BENIGN (Stage 2 skipped)
  supervised XGBoost (depth 6) score  -> percentile vs held-out benign
  distance to nearest benign flows    -> percentile vs held-out benign
  flow score = max of the two percentiles
      | flagged
      v
Stage 2: XGBoost classifier (300 trees, depth 6) -> attack family or BENIGN
      |
      v
Escalation gate: kNN distance to training flows
  adaptive (ACI) threshold, 10% escalation budget
      |-- above threshold --> ESCALATE (Tier 2 + analyst)
      v
Known-attack alert, or BENIGN only if P(BENIGN) >= silence threshold

Stage 1 threshold and silence threshold: calibrated jointly so the
end-to-end known-attack miss rate is at most 5% (conformal risk control)
```

Training command (from `ml/docker-entrypoint.sh`):

```
python -m ids_ml.train --data site_train_combined.csv --model-dir <dir> --split random \
  --stage1-kind hybrid --joint-miss-budget 0.05 \
  --gate knn --adaptive-escalation --escalation-budget 0.1
```

`train.py`'s defaults (`--stage1-kind iforest`, `--gate none`) are kept for backward
compatibility, so these flags must be passed explicitly.

---

## 2. Stage 1: hybrid pre-filter instead of Isolation Forest

**What it does.** `ids_ml/stage1_hybrid.py` computes two scores per flow: a supervised
depth-6 XGBoost attack probability, and the distance to the 10th-nearest benign reference
flow. Each score is turned into a percentile against a held-out benign sample (20% of the
benign training flows), and the flow's score is the larger percentile (`fusion="max"`).

**Why not the Isolation Forest.** The original design used an unsupervised Isolation
Forest. On real data it did not work:

- Attack-vs-benign AUROC 0.51 (chronological split) and 0.40 (random split) on cleaned
  CSE-CIC-IDS2018.
- It flagged 91-100% of benign flows at any useful miss budget, so it filtered nothing.
- The premise "a cheap filter drops almost all benign traffic" held only on the synthetic
  fixture.

**How the hybrid was selected.** Leave-one-family-out selection (`stage1_selection.py`,
cleaned CSE-CIC-IDS2018, 2 seeds, no use of any test split; a 5-seed rerun, `cicids2018_dedup_5s`, gives the same values to two decimals). AUROC:

| Candidate | Unseen family | Known families |
|---|---|---|
| Isolation Forest (benign only) | 0.73 | 0.76 |
| Supervised XGBoost, depth 3 / depth 6 | 0.74 / 0.73 | 0.97 / 0.98 |
| Nearest-benign-neighbour distance (kNN) | 0.85 | 0.88 |
| Weighted hybrid, depth-6 XGBoost + kNN, equal weights | 0.84 | 0.96 |
| **Max-fusion hybrid (deployed)** | **0.835** | **0.975** |

The supervised model is best on known families and weak on unseen ones; the density view is
the reverse. Max fusion is near the best of each on both. Across all 17 candidates and three
datasets it stayed within about 0.01 AUROC of the best candidate on each protocol.

On LYCOS-IDS2017 with the CLOSR zero-day protocol (Wilkie et al.; `run_closr_protocol.py`,
3 seeds):

| Detector | AUROC known | AUROC zero-day | FPR at 95% TPR, zero-day |
|---|---|---|---|
| Isolation Forest (benign only) | 0.858 | 0.874 | 0.182 |
| Supervised depth-6 XGBoost | 1.000 | 0.990 | 0.015 |
| **Max-fusion hybrid** | **0.999** | **0.992** | **0.017** |

Here a plain depth-6 XGBoost is as good, because the CLOSR zero-days (SQL injection,
Heartbleed) are close to known web and DoS families. The hybrid is kept because it also
holds up on entirely new families (0.835 vs 0.73 on CSE-CIC-IDS2018).

**Compute saved.** At a 5% miss budget the hybrid leaves 21% of benign flows flagged on
CSE-CIC-IDS2018 and 0.3% on LYCOS-IDS2017; the Isolation Forest flagged 91-100% (it
filtered nothing). On CSE-CIC-IDS2018's chronological split no
filter removes much benign traffic (about 91%), because the validation attacks are 97%
Infiltration, which is close to inseparable from benign.

**Known weakness of max fusion.** With a one-time calibration on known families, max fusion
misses more new-family attacks than the weighted hybrid (29% vs 19% on CSE-CIC-IDS2018, 87%
vs 44% on LYCOS-IDS2017, at a 5% budget). Its high scores on known attacks push the
threshold up. `--stage1-fusion weighted` restores the older behaviour.

**Tried and not shipped:** per-host context features (learned the attacker host on
LYCOS-IDS2017); EFC as a third score (+0.013 on CSE unseen families, slightly worse
elsewhere); training on other networks (0.34-0.80 AUROC on an unseen network).

---

## 3. Stage 2: XGBoost classifier

`ids_ml/stage2_xgboost.py`: 300 trees, maximum depth 6, learning rate 0.1, multi-class.
Reasons:

- Gradient-boosted trees suit tabular flow features with heavy-tailed scales.
- TreeSHAP gives exact per-flow feature attributions, which go into every alert and drive
  Tier 2's behaviour-keyed retrieval.
- Its raw class margins feed the margin-based gates (OpenMax, max-logit, energy).

No comparison of other classifiers (Random Forest, logistic regression, a decision tree) was
run on the real data. `ml/scripts/evaluate_and_compare.py` and `results/model_comparison.csv`
compare them on the synthetic fixture only. Those numbers are demo output and do not
support any choice.

---

## 4. Escalation gate: kNN

The gate gives each flagged flow a novelty score. The conformal threshold turns it into an
escalation decision. Eight gates were compared: softmax, OpenMax (Bendale and Boult, on
XGBoost margins), max-logit, energy, Mahalanobis, kNN (Sun et al., on log-transformed,
standardised input features, k = 10), EFC, and a fused gate.

### 4.1 Entirely new families (the main threat model)

End to end through the cascade (`run_cascade_openset.py`, cleaned CSE-CIC-IDS2018,
one family withheld at a time, hybrid Stage 1 at a 5% miss budget, 5 families x 5 seeds,
10% escalation budget). Every gate escalates 4.4-4.7% of known traffic, so the analyst
cost is matched:

| Gate | Withheld-family flows escalated | Benign flows raising any alert |
|---|---|---|
| **kNN** | **0.634** | 4.8% |
| EFC | 0.623 | 4.0% |
| OpenMax | 0.342 | 4.4% |
| Energy | 0.328 | 4.5% |
| Mahalanobis | 0.322 | 3.9% |
| Max-logit | 0.322 | 4.2% |
| Softmax | 0.215 | 3.9% |

kNN escalates almost twice as many new-family flows as OpenMax, and is best or within 0.01
of the best on all five withheld families. EFC comes close overall but ties kNN only on
Botnet and Brute Force. Stage 1 passes 72% of unknown-family flows on average, which caps
every gate. Nothing catches Infiltration.

The Stage-2-only protocol agrees (cleaned data, 5 families x 5 seeds, recall at a matched
10% false-escalation rate): kNN 0.58, Mahalanobis 0.42, softmax 0.20, OpenMax 0.18, energy
0.17, max-logit 0.17.

### 4.2 Variants of known families (a different threat model)

Leave-one-attack-type-out (`run_paper_experiments.py --parts h1raw`, 9 raw labels withheld
in turn while sibling labels stay known, 3 seeds):

| Gate | AUROC | Recall at matched 10% |
|---|---|---|
| **Softmax** | **0.861** | **0.58** |
| OpenMax | 0.857 | 0.56 |
| Max-logit | 0.812 | 0.47 |
| Energy | 0.811 | 0.46 |
| kNN | 0.704 | 0.52 |
| EFC | 0.663 | 0.11 |
| Mahalanobis | 0.651 | 0.38 |

The ranking reverses. When the unknown attack is a variant of a known family, the
classifier's own confidence is the best signal. When it is a new family, distance from the
training data is. A VAEMax-style protocol with fixed known and unknown classes
(`run_vaemax_protocol.py`) also favoured softmax (unknown recall 0.64) over kNN (0.24). The
best gate depends on the threat model.

### 4.3 OpenMax is not better than softmax

OpenMax was the original headline contribution. Tested properly, it is never significantly
better than softmax:

- Leave-one-family-out, clustered by family: p = 0.63 (cleaned data, recall and AUROC);
  p = 0.31 and 0.63 on the uncleaned data.
- Leave-one-attack-type-out, clustered over 9 labels: AUROC p = 0.73, recall p = 0.95.

An earlier claim (OpenMax 0.166 vs softmax 0.094 recall, p = 0.00012) counted 25 correlated
seed-by-family runs as independent. It does not reproduce with the current code and data
and must not be reported. See `training_testing_evaluation.md` for the clustered test.

### 4.4 Why the fused gate was not deployed

`ood_gates.FusedGate` takes the larger of the kNN and softmax percentiles, to cover both
threat models. Rule fixed before running (`eval_fused_gate.py`): deploy fused only if its
AUROC is within 0.02 of the best gate in both protocols.

| Gate | AUROC new families | AUROC variants | Recall at matched 10% (new / variants) |
|---|---|---|---|
| kNN | **0.769** | 0.713 | **0.62** / 0.53 |
| Fused | 0.744 | 0.814 | 0.45 / **0.58** |
| Softmax | 0.629 | **0.861** | 0.19 / 0.58 |
| OpenMax | 0.639 | 0.855 | 0.19 / 0.56 |

Fused has the best worst-case AUROC but loses about a third of kNN's recall on new families,
and it fails the rule in both protocols. No fused-vs-kNN difference is significant
(clustered p = 0.44-1.0). kNN is deployed because escalation exists for genuinely new
families. `ML_GATE=fused` (or `--gate fused`) remains an option.

---

## 5. Escalation threshold: adaptive (ACI)

The escalation budget (here 10% of known traffic) needs a threshold. Three ways were
compared after drift, without labels (H2: cleaned CSE-CIC-IDS2018, 10 seeds,
`results/paper/cicids2018_dedup/h2.csv`):

| Threshold | Error from the 10% budget |
|---|---|
| Static split-conformal (calibrated once) | 0.128 (escalated 22-33% of known traffic) |
| Detect-then-recalibrate (KS test, `drift_recalibration.py`) | 0.017 |
| **Adaptive conformal inference (ACI, Gibbs and Candès)** | **0.0009** |

Adaptive beat both on every seed (Wilcoxon p = 0.002). The KS baseline is a FIRCE-style
detect-then-recalibrate method, not a reimplementation of FIRCE. On the uncleaned data the
static gate went the other way (about 0.45% escalated against the 10% budget); either way it
does not hold the budget under drift.

Caveat: the adaptive gate updates on every scored flow as if it were known traffic (a
ground-truth proxy; see `adaptive_conformal_gate.py`). Its guarantee is a long-run average.

---

## 6. Stage 1 miss budget under delayed labels: the union method

Adapting Stage 1's threshold needs confirmed attack labels from analysts, and those arrive
late. Time-ordered CSE-CIC-IDS2018 stream (37,195 attacks, 87,777 benign), 5% miss budget,
5 seeds (`results/paper/cicids2018_dedup_delay/`). Overall miss rate (benign flagged):

| Label delay (flows) | Static | Adaptive (delayed ACI) | Detect-then-recalibrate | **Union** |
|---|---|---|---|---|
| 0 | 25.2% (40%) | 4.8% (52%) | 2.5% (51%) | **1.8%** (54%) |
| 1,000 | 25.2% | 14.6% (48%) | 4.5% (51%) | **3.1%** (53%) |
| 10,000 | 25.2% | 22.2% (44%) | 17.6% (54%) | **7.6%** (57%) |
| 100,000 | **25.2%** | 47.3% (37%) | 43.7% (39%) | 43.7% (39%) |

- The static threshold breaks under drift (25.2% misses at a 5% budget).
- "Adaptive" is the published delayed-ACI method (El Halabi and Brandt, 2026); it fails at a
  1,000-flow delay.
- **Union** flags a flow if either ACI or KS flags it, so its miss rate is at most the
  smaller of the two. It holds the budget up to a 1,000-flow delay for 2-4 extra points of
  benign flagged.
- At 100,000 flows every adaptive method is worse than not adapting. No method holds the
  budget at 10,000 flows or more. Union is a mitigation, not a fix.

Union is evaluated in `evaluation.py` (`run_paper_experiments.py --parts stage1`). It is not
part of the `train.py` deployment, which uses the static joint calibration of section 7.

---

## 7. Joint end-to-end calibration instead of calibrating each stage

An attack is missed end to end if Stage 1 passes it, or if Stage 1 flags it and Stage 2
calls it BENIGN without escalating it. Calibrating Stage 1 alone bounds only the first part.
`ids_ml/cascade_crc.py` calibrates both thresholds together with conformal risk control
(Angelopoulos et al., ICLR 2024). The guarantee: expected end-to-end miss rate at most the
budget, for known-family attacks exchangeable with the calibration set.

`run_cascade_crc.py`, random split, 10 seeds. End-to-end miss rate (seeds over budget):

| Dataset, budget | Separate | Bonferroni | Joint (lockstep) | **Joint (cost-aware, deployed)** |
|---|---|---|---|---|
| CSE-CIC-IDS2018, 5% | **10.2%** (10/10) | 4.9% (2) | 4.9% (5) | 4.6% (2) |
| CSE-CIC-IDS2018, 10% | **11.1%** (10/10) | 9.7% (1) | 9.9% (5) | 9.4% (0) |
| UNSW-NB15, 5% | 5.07% (8) | 5.06% (5) | 5.05% (6) | 4.2% (1) |
| LYCOS-IDS2017, 5% | 3.8% (0) | 4.7% (1) | 4.9% (3) | 3.9% (0) |

- Separate calibration doubled the miss rate on CSE-CIC-IDS2018: Stage 2 silently passed
  5.5% of the attacks Stage 1 flagged.
- The cost-aware joint path kept the mean under budget on all three datasets.
- At a 10% budget on CSE-CIC-IDS2018 it raised half as many benign alerts as Bonferroni
  (4.8% vs 10.2%). At 5% they cost the same.
- Under drift (chronological split) no static calibration gave a useful operating point on
  CSE-CIC-IDS2018. That case is what the adaptive methods address.

`train.py --joint-miss-budget 0.05` applies the cost-aware path. On the deployed model's
own calibration half it gave 4.75% end-to-end miss and 4.4% benign alerts.

---

## 8. Result of these choices

Deployed model, held-out test split of `site_train_combined.csv`, known families only
(`results/paper/deployment/deployed_eval.json`, 52,987 flows, 25,922 attacks):

| Measure | Result |
|---|---|
| Attacks raising an alert | 95.0% (miss 4.98%, within the 5% budget) |
| Benign flows raising an alert | 4.3% |
| Benign flows escalated to an analyst | 2.4% |
| Families detected at >= 99% | 12 of 15 |
| Web Attack / PortScan | 94.5% / 93.5% |
| Infiltration | 33.8% |

For families never seen in training, the evidence is section 4.1: about 0.63 of their
flows escalated. Cost in a 1 CPU / 1 GB container (a proxy, not edge hardware): median
4.9-6.6 ms per flow, 4,304 flows/s in batches of 128, 199 MB peak memory, 13.6 MB of models.

---

## 9. Explaining the model at three levels

**Simple.** Most network traffic is normal. A fast first check (Stage 1) asks two questions:
does this look like attacks we have seen, and is it far from any normal traffic we know? If
neither, the flow passes. Otherwise a classifier (Stage 2) names the attack type. If the flow
is unlike anything in training, it is sent to an analyst instead of being forced into a known
category. All thresholds are set from data so that at most 5% of known attacks are missed.

**Technical.** Stage 1 is a max fusion of a depth-6 XGBoost score and a nearest-benign
distance, each converted to a percentile against held-out benign flows. Stage 2 is a
300-tree XGBoost classifier with TreeSHAP explanations. A kNN distance gate with an ACI
threshold has a 10% escalation budget on known traffic; end to end it escalated 0.63 of the
flows of withheld (new) families. The Stage 1 threshold and Stage 2's BENIGN-silence threshold are set
jointly by conformal risk control for a 5% end-to-end miss budget on known families.

**Code.**
- Cascade: `ml/src/ids_ml/pipeline.py` (`TwoStageDetector.score`)
- Stage 1: `ml/src/ids_ml/stage1_hybrid.py` (`HybridPreFilter`); old option `stage1_iforest.py`
- Stage 2: `ml/src/ids_ml/stage2_xgboost.py` (`AttackClassifier`)
- Gates: `ml/src/ids_ml/ood_gates.py` (`KNNGate`, `FusedGate`, `EFCGate`, others),
  `softmax_gate.py`, `openset_head.py`
- Thresholds: `conformal_gate.py` (static), `adaptive_conformal_gate.py` (ACI),
  `drift_recalibration.py` (KS), `conformal_stage1.py`, `adaptive_stage1.py`
- Joint calibration: `ml/src/ids_ml/cascade_crc.py`; wired into `train.py --joint-miss-budget`
- Explanations: `ml/src/ids_ml/explainability.py`

---

## 10. Likely review questions

**"Why not a single classifier?"** A closed-set classifier must put every flow into a known
class. On real escalated alerts from unseen families, 97.4% carried a wrong predicted class.
The gate is what lets those flows reach an analyst.

**"Your Isolation Forest was the original design. What happened?"** It scored AUROC 0.51 on
real data and flagged 91-100% of benign flows. It only worked on the synthetic fixture. The
hybrid replaced it.

**"Is OpenMax your contribution?"** No longer. With clustered tests it never beats softmax,
and kNN beats both on new families.

**"Do your guarantees cover zero-days?"** No. The miss-rate guarantees cover known families
under exchangeability. New families rely on the kNN gate, which caught about 63% of their
flows end to end. Infiltration is not caught by any gate.

**"Would this work on our campus network?"** Not without local calibration. Stage 1 did not
transfer between datasets, and the real-data model escalated every flow of the synthetic
demo pcap.
