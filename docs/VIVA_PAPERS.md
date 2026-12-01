# Research papers behind the project: viva guide

**Project title:** Real-Time Network Intrusion Detection with Open-Set Escalation, Adaptive Conformal Calibration and Tier-2 LLM Reasoning

The papers are grouped as follows:

- **Part A** – reference (foundation) papers: the methods and data the system is built on.
- **Part B** – existing research systems: work that already does part of what the title says.
- **Part C** – papers added during the later research.

Each entry gives what the paper does, what we learned from it, its gap, and how the project used it. Where our own experiments later changed the story, that is noted. An examiner may ask about it.

---

## Part A. Reference papers (the methods we built on)

### A1. Towards Open Set Deep Networks (OpenMax)
**A. Bendale, T. Boult. CVPR 2016**
- **What it does:** fits Weibull (extreme value) tails to each class's distances from its mean activation vector, then moves probability mass to an extra "unknown" class.
- **What we learned:** ordinary classifiers are confidently wrong on inputs they have never seen (softmax confidence above 0.99).
- **Gap:**
  - built for deep-network outputs;
  - needs many samples per class;
  - no way to control how many alerts reach an analyst.
- **Use in project:** adapted to XGBoost margins to produce `unknown_mass`, the open-set score.
- **What our results showed:** on real data OpenMax was **not better than plain softmax** (p = 0.31–0.95). kNN distance was better for entirely new attack families.

### A2. Adaptive Conformal Inference Under Distribution Shift (ACI)
**I. Gibbs, E. Candès. NeurIPS 2021**
- **What it does:** updates the error level online after each step: α(t+1) = α(t) + γ(α* − err(t)).
- **What we learned:** a threshold calibrated once fails when data drifts; ACI keeps the long-run error rate without assuming exchangeable data.
- **Gap:** tested on time series, not on intrusion detection or alert gating.
- **Use in project:** the adaptive escalation gate that holds the analyst budget.
- **What our results showed:** our strongest result. Error from a 10% budget was 0.0009 for ACI against 0.128 for a static threshold, on every seed.

### A3. Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks (RAG)
**P. Lewis et al. NeurIPS 2020**
- **What it does:** a retriever fetches documents from a knowledge base and a generator answers using them.
- **What we learned:** grounding reduces hallucination, and knowledge can be updated without retraining the model.
- **Gap:** dense neural retrievers are too heavy for a real-time path.
- **Use in project:** lightweight TF-IDF retrieval over MITRE ATT&CK, used only for escalated alerts.
- **What our results showed:** keying retrieval on the predicted class gave **0/100** correct on real escalated alerts, because their class is usually wrong. Keying it on the flow's behaviour gave **34/97**.

### A4. Toward Generating a New Intrusion Detection Dataset and Intrusion Traffic Characterization
**I. Sharafaldin, A. H. Lashkari, A. A. Ghorbani. ICISSP 2018**
- **What it does:** introduces CICFlowMeter (80+ bidirectional flow features) and the CICIDS2017 dataset.
- **What we learned:** a useful intrusion dataset needs realistic multi-day background traffic and many attack types.
- **Gap:**
  - class imbalance;
  - timestamp quirks;
  - duplicate flows that leak between train and test under random splits.
- **Use in project:** the source of our flow feature set.
- **Note:** this paper introduces **CICIDS2017 only**. CSE-CIC-IDS2018 is a separate release. In our CSE-CIC-IDS2018 sample, 31% of rows were duplicates and 26% of test rows also appeared in training.

### A5. XGBoost: A Scalable Tree Boosting System
**T. Chen, C. Guestrin. KDD 2016**
- **What it does:** regularised, scalable gradient-boosted trees.
- **What we learned:** very high accuracy on tabular data, and fast on a CPU.
- **Gap:** closed-set; every input is forced into a known class.
- **Use in project:** the Stage 2 attack classifier. Its margins feed the gates.

### A6. Isolation Forest
**F. T. Liu, K. M. Ting, Z.-H. Zhou. ICDM 2008**
- **What it does:** random splits isolate anomalies in few steps; anomalies have short paths.
- **What we learned:** linear time and low memory, a natural cheap first filter.
- **Gap:** gives only a score (no attack type) and needs its contamination parameter tuned.
- **Use in project:** the original Stage 1 pre-filter.
- **What our results showed:** AUROC 0.51 on real data, and it flagged 91–100% of normal traffic. Replaced by a hybrid pre-filter (AUROC 0.975 on known attacks, 0.835 on unseen ones).

### A7. A Unified Approach to Interpreting Model Predictions (SHAP / TreeSHAP)
**S. M. Lundberg, S.-I. Lee. NeurIPS 2017**
- **What it does:** feature attributions from cooperative game theory, computed exactly for tree models.
- **What we learned:** consistent, locally accurate explanations of each prediction.
- **Gap:** too costly to compute for every flow.
- **Use in project:** top-5 feature explanations, computed only for alerts. They also drive the behaviour-keyed retrieval.

### A8. Towards a Standard Feature Set for Network Intrusion Detection System Datasets
**M. Sarhan, S. Layeghy, M. Portmann. Mobile Networks and Applications 27(1), 2022**
- **What it does:** maps several datasets onto one shared NetFlow feature set (43 features).
- **What we learned:** detectors built on different feature sets cannot be compared across datasets.
- **Gap:** closed-set models only; no zero-day evaluation.
- **Use in project:** motivated the multi-dataset and cross-dataset work.
- **Note:** our earlier literature review lists the venue as IEEE TNSM. That is wrong. The correct venue is above.

### A9. OpenAUC: Towards AUC-Oriented Open-Set Recognition
**Z. Wang et al. NeurIPS 2022**
- **What it does:** an open-set metric that counts a known flow only if it is classified correctly and the unknown flow is ranked as more novel.
- **What we learned:** plain AUROC overstates open-set performance.
- **Gap:** tested on image datasets only.
- **Use in project:** an evaluation metric, including a score-based version for comparing gates.

### A10. Conformal prediction foundations
**V. Vovk, A. Gammerman, G. Shafer, *Algorithmic Learning in a Random World* (2005); A. Angelopoulos, S. Bates, *A Gentle Introduction to Conformal Prediction* (2021)**
- **What they do:** split-conformal prediction gives a guaranteed error rate from a calibration set, assuming exchangeable data.
- **What we learned:** how to turn a budget ("escalate at most 10%") into a threshold with a finite-sample guarantee.
- **Gap:** the guarantee breaks when data drifts. That is why A2 and Part C are needed.
- **Use in project:** every static threshold in the system (Stage 1 miss budget, escalation budget).

---

## Part B. Existing research systems related to the title

These systems already do part of what the project title promises. They define the gap the project addresses.

### B1. DQN-IDS: A Deep Reinforcement Learning Approach for Open Set-Enabled Intrusion Detection
**S. Tiwari, N. D. Bastian, G. Kul. NDSS SDIoTSec Workshop 2026**
- **What it does:** a CNN extracts features and a Deep Q-Network separates known from unknown traffic; reports 97.8% binary F1 on CICIDS2017 and UNSW-NB15.
- **What we learned:**
  - open-set intrusion detection is an active research area;
  - its latency protocol, which shows single-flow timing is dominated by per-call overhead. We reproduced this: 9.67 ms per flow against 7,116 flows/s in batches.
- **Gap:**
  - no operator escalation budget;
  - no adaptation to drift;
  - no per-alert explanations or analyst workflow.
- **Note:** our earlier literature review lists it as a "Working Group" paper and calls it closed-set. **It is open-set**, by the authors above.

### B2. CALIBURN: Operationally Calibrated Streaming Intrusion Detection
**M. A. Youssef. 2026 (preprint)**
- **What it does:** a streaming IDS with change-point detection, calibration, cost-sensitive thresholds and conformal risk control for an alert budget.
- **What we learned:** conformal risk control can turn an alert budget into a threshold, and behaviour depends on how common attacks are.
- **Gap:**
  - no attack-family classification;
  - no open-set escalation;
  - no continuously adapted escalation rate.
- **How we differ:** online ACI applied to an open-set score, feeding an LLM tier.

### B3. FIRCE / FADES
**S. Barrett, L. Li, G. Dorai, S. Rajaganapathy. arXiv 2605.01962 (2026); MDPI Electronics 15(10):2114 (2026)**
- **What they do:** use conformal-evaluation signals to detect drift in a supervised IDS, then adapt or recalibrate.
- **What we learned:** detect-then-recalibrate is the main alternative to continuous adaptation.
- **Gap:** no continuous control of an escalation rate; no LLM tier.
- **How we differ:** we track the budget continuously. We implemented a FIRCE-style baseline (KS-test detect-then-recalibrate):
  - it **lost** to ACI on the escalation budget;
  - it **won** on Stage 1 when labels arrive late;
  - combining the two (our union method) was best.

### B4. MA-IDS: Multi-Agent RAG Framework for IoT Network Intrusion Detection
**arXiv 2604.05458 (2026)**
- **What it does:** two LLM agents with retrieval over a library of past cases; reports macro-F1 of 89.75% (NF-BoT-IoT) and 85.22% (NF-ToN-IoT).
- **What we learned:** LLMs with retrieval can classify and explain intrusions.
- **Gap:** the LLM is in the classification step for every flow. With hosted calls taking seconds and rate limits applying, it cannot run in real time.
- **How we differ:** the LLM runs only on escalated alerts, off the main path.

### B5. VAEMax: Open-Set Intrusion Detection based on OpenMax and Variational Autoencoder
**Z. Qiu, D. Zhou, Y. Zhai, B. Liu, L. He, J. Cao. arXiv 2403.04193**
- **What it does:** combines OpenMax with per-class VAEs on CIC-IDS2017 and CSE-CIC-IDS2018; reports about 42% and 66% unknown-attack recall at under 5% false positives.
- **What we learned:** a published open-set protocol to compare against.
- **Gap:** deep-model based; no escalation budget or drift handling.
- **How we used it:** we ran its protocol. Unknown recall was softmax 0.64, OpenMax 0.62, kNN 0.24.

### B6. A Novel Contrastive Loss for Zero-Day Network Intrusion Detection (CLAD/CLOSR)
**J. Wilkie, H. Hindy, C. Michie, C. Tachtatzis, J. Irvine, R. Atkinson. arXiv 2601.09902; IEEE TNSM 2026**
- **What it does:** models benign traffic with a contrastive loss on LYCOS-IDS2017, with SQL injection and Heartbleed as zero-days.
- **What we learned:** a published zero-day protocol on a corrected dataset.
- **Gap:** no budgets, no drift handling, no explanation tier.
- **How we used it:** under its protocol our hybrid Stage 1 reached AUROC 0.999 on known attacks and 0.992 on zero-days.

### B7. A Novel Open Set Energy-based Flow Classifier for Network Intrusion Detection (EFC)
**M. M. C. Souza et al. arXiv 2109.11224**
- **What it does:** an energy-based flow classifier that flags unknown traffic.
- **What we learned:** a non-neural open-set baseline.
- **How we used it:** reimplemented it as one of our seven escalation gates (it ranked low on real data).

---

## Part C. Papers added during the later research

| Paper | Why it matters to the project |
|---|---|
| **Conformal Risk Control**: Angelopoulos, Bates, Fisch, Lei, Schuster, ICLR 2024 | Theorem behind our joint calibration of both stages, which holds the end-to-end miss rate (separate calibration doubled it on CSE-CIC-IDS2018) |
| **ACI Under Delayed Feedback**: El Halabi, Brandt, arXiv 2609.07251, 2026 | This is exactly what our adaptive Stage 1 already did. It failed at 1,000-flow label delays, which led to our union method |
| **CompCRC** (arXiv 2611.11114) and **PASC**: V. Kotte, arXiv 2605.18812 | Calibration of multi-stage pipelines; related work for the joint calibration (cited, not reproduced) |
| **Two-stage Risk Control for Ranked Retrieval** (arXiv 2404.17769) | Same idea, from information retrieval |
| **Error Prevalence in NIDS datasets**: Liu, Engelen, Lynar, Essam, Joosen, IEEE CNS 2022 | Documents the label errors we also found in CSE-CIC-IDS2018 |
| **LYCOS-IDS2017**: Rosay, Carlier, Cheval, Leroux, WI-IAT 2021 | The corrected CIC-IDS2017 we used as a second dataset |
| **UNSW-NB15**: Moustafa, Slay, MilCIS 2015 | Our third dataset |

---

## The three research gaps (one sentence each for the viva)

1. **Closed-set fallacy.** Classifiers silently force a new attack into a known class. We added an open-set escalation gate; kNN distance was best for new families.
2. **Calibration collapse under drift.** Thresholds set once fail as traffic changes. We added ACI for the analyst budget, the union method for delayed labels, and joint calibration of the whole cascade.
3. **LLM real-time bottleneck.** Calling an LLM on every flow is too slow. In our tiered design the LLM sees only escalated alerts, with retrieval keyed on flow behaviour.

## Likely viva questions

- **"Which paper is your base?"** OpenMax (A1) for the open-set idea, ACI (A2) for drift, RAG (A3) for the LLM tier, and CICFlowMeter/CICIDS (A4) for data. XGBoost, Isolation Forest and SHAP are the building blocks.
- **"Why did you use OpenMax if it didn't work?"** It was the established open-set method to start from. Testing it properly on real data showed no gain over softmax, and we report that honestly.
- **"What is new compared with CALIBURN, FIRCE and MA-IDS?"** The combination in one cascade, plus three findings none of them report:
  - calibrating stages separately breaks the end-to-end miss budget;
  - delayed analyst labels break adaptive calibration, and the union method helps;
  - behaviour-keyed retrieval fixes LLM triage for unknown attacks.
- **"Why not deep learning?"** Flow features are tabular. XGBoost is fast on a CPU, and TreeSHAP gives exact explanations; on CIC benchmarks deep models add little.
- **"What are the limits?"**
  - The guarantees cover known families only.
  - Unknown families are caught about 63% of the time.
  - Infiltration is close to invisible.
  - Adaptive miss control needs prompt labels.
  - A new network needs its own calibration.
