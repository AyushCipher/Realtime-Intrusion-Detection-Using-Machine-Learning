# Project Overview: Real-Time Network Intrusion Detection System (NIDS)

## 1. Project Title & Executive Summary
- **Project Title:** Real-Time Network Intrusion Detection Using a Two-Stage Machine Learning Cascade and Conformal Open-Set Triage
- **Academic Context:** UROP (Undergraduate Research Opportunities Programme) - Group 1
- **Team:** Ayush Verma (AP23110010854), Harsh Raj (AP23110010885), K Abhinay Chowdary (AP23110010873)
- **Guide:** Mr. Nilin Prabhaker
- **Assigned Module:** **Module 1 (Lead: Ayush)** — Machine Learning Architecture, Training, Testing, Evaluation, Model Selection, and End-to-End Pipeline Integration.

### Executive Summary
Most network intrusion detection systems (NIDS) are trained on a fixed set of known attack classes. In practice, new attack families keep appearing. A closed-set classifier has no way to say "I have not seen this before". It puts the new traffic into whichever known class looks closest, often with high confidence.

This project builds an end-to-end intrusion detection pipeline around a **two-stage cascade** with an open-set escalation step:

1. **Stage 1 (hybrid pre-filter):** Two scores per flow. One is a small supervised XGBoost model (depth 6) trained to separate attacks from benign traffic. The other is the distance to the nearest benign flows. Each score is turned into a percentile against held-out benign traffic, and the two are combined by taking the maximum. Flows that look normal on both views stop here.
2. **Stage 2 (multi-class classifier):** An XGBoost classifier runs only on flows Stage 1 flags and names the attack family.
3. **Escalation gate (kNN):** A k-nearest-neighbour distance to the training flows scores how unfamiliar a flagged flow is. Unfamiliar flows are escalated to an analyst and to Tier 2. Other gates (softmax, OpenMax, max-logit, energy, Mahalanobis, EFC, fused) are implemented and were compared.
4. **Adaptive escalation threshold:** The escalation threshold is set with adaptive conformal inference (ACI) so that about 10% of traffic is escalated (the analyst budget), and it keeps updating as traffic changes.
5. **Joint calibration of both stages:** Stage 1's threshold and Stage 2's "silence" threshold for BENIGN predictions are calibrated together with conformal risk control. This holds the end-to-end miss rate on known attack families at a chosen budget (5% in deployment).
6. **Explanations:** Every alert carries its top TreeSHAP feature attributions. Escalated alerts also go to a Tier 2 reasoner, which retrieves likely MITRE ATT&CK techniques based on the flow's behaviour and asks an LLM for a short explanation. Tier 2 is an analyst aid. It never changes a detection decision.

The original design used an Isolation Forest for Stage 1 and OpenMax for the gate. Both were tested on real traffic and replaced as defaults (see objectives 2 and 3 in Section 2). Both are still in the code as options.

---

## 2. Problem Statement & Why It Matters
- **The threat landscape:** Networks face volumetric attacks (DoS/DDoS), reconnaissance (port scans), credential attacks (brute force), botnets, web attacks and infiltration.
- **The flaw in prior work:** Standard classifiers assume test traffic comes from the same distribution as training traffic. When a new attack family appears, they give confident but wrong labels.
- **The operational problem:** Running a full classifier and an LLM on every flow is slow and expensive. Analysts also have limited time, so the number of escalated alerts must be controlled.
- **Calibration under drift:** A threshold set once on old traffic stops meeting its budget when traffic changes.

### Project Objectives and What Was Achieved
All results below are on cleaned real datasets (exact duplicates and conflicting labels removed). Details are in `docs/RESULTS_SUMMARY.md` and `docs/real_data_findings.md`.

1. **Detect known attack families with a controlled miss rate.**
   The deployed model (trained on 353,238 flows from CSE-CIC-IDS2018, UNSW-NB15 and LYCOS-IDS2017, 15 attack families (plus a single Heartbleed flow)) alerted on **95.0%** of attacks from known families in the held-out test split (miss rate 4.98% against a 5% budget). 4.3% of benign flows raised an alert and 2.4% were escalated to an analyst. 12 of 15 families were detected at 99% or more. Infiltration was detected only 33.8% of the time.
2. **Filter benign traffic cheaply before Stage 2.**
   The original Isolation Forest scored AUROC 0.51 on cleaned CSE-CIC-IDS2018 (chronological split) and flagged 91-100% of benign flows, so it filtered almost nothing. The hybrid Stage 1 scored AUROC 0.975 on known families and 0.835 on unseen families (CSE-CIC-IDS2018). At a 5% miss budget it flagged 21% of benign flows on CSE-CIC-IDS2018 and 0.3% on LYCOS-IDS2017.
3. **Escalate unfamiliar attacks.**
   With one attack family withheld from training at a time, and all gates at the same analyst cost, the kNN gate escalated 0.634 of the withheld-family flows end to end (5 families x 5 seeds). EFC came close (0.623); OpenMax escalated 0.342, energy 0.328, Mahalanobis and max-logit 0.322, and softmax 0.215. OpenMax was not significantly better than softmax (p = 0.31-0.95). For new variants of known families the ranking reverses: softmax (AUROC 0.861) and OpenMax (0.857) beat kNN (0.704).
4. **Keep the analyst budget under drift.**
   At a 10% escalation budget, after drift, the adaptive (ACI) threshold missed the budget by 0.0009 on average. A static threshold missed it by 0.128 and escalated 22-33% of normal traffic.
5. **Hold the end-to-end miss rate for the whole cascade.**
   Calibrating the two stages separately doubled the miss rate on CSE-CIC-IDS2018 (10.2% at a 5% budget), because Stage 2 called 5.5% of the attacks Stage 1 flagged BENIGN. Cost-aware joint calibration stayed under budget on all three datasets (4.6%, 4.2% and 3.9% at a 5% budget).
6. **Explain alerts.**
   Every alert carries TreeSHAP feature attributions. For Tier 2, behaviour-keyed retrieval put the correct ATT&CK technique among its suggestions for 332 of 500 real escalated alerts (66%). With it, Gemini 3.1 Flash-Lite named the correct technique for 34 of 97 alerts (35%), against 0 of 100 with retrieval keyed on the predicted class.
7. **Run the whole system live.**
   Three live Docker tests passed: live packet capture through to the dashboard, demo pcap replay end to end, and the real-data stack with a local LLM (Llama 3.2 1B through Ollama; median 4.2 s per explanation, worst 31.6 s).

On speed: in a container limited to 1 CPU and 1 GB, Tier 1 took a median of 4.9-6.6 ms per flow (about 240 flows/s) and 4,304 flows/s in batches of 128, with 199 MB peak memory. This is a constrained-container proxy, not edge hardware.

---

## 3. ML Task Formulation
- **Task type:** Stage 1 binary pre-filter (supervised score plus benign-density score), Stage 2 supervised multi-class classification, and an open-set escalation gate with a conformal threshold.
- **Input:** 35 canonical flow features from bidirectional packet streams (duration, packet and byte counts, packet length statistics, inter-arrival time statistics, TCP flag counts).
- **Target classes (real-data deployment model):** `BENIGN` plus 15 attack families from the three datasets (and one Heartbleed flow from LYCOS-IDS2017, too few to learn from):
  - From CSE-CIC-IDS2018 and LYCOS-IDS2017: `DoS/DDoS`, `PortScan`, `Brute Force`, `Botnet`, `Web Attack`, `Infiltration`.
  - From UNSW-NB15: `Analysis`, `Backdoor`, `DoS`, `Exploits`, `Fuzzers`, `Generic`, `Reconnaissance`, `Shellcode`, `Worms`.
- **Demo model:** the default Docker image trains on a small synthetic fixture with CIC-IDS-style labels (DoS, PortScan, Brute Force, Botnet, Web Attack, Infiltration, Heartbleed). It is for demonstrating the pipeline, not for measuring detection.
- **Output:** A structured alert with `stage1_anomaly_score`, `stage1_flagged`, `stage2_predicted_class`, `stage2_confidence`, `stage2_class_probabilities`, `unknown_mass`, `escalated`, `escalation_trigger`, `severity` (`info`/`low`/`medium`/`high`/`critical`), and the top TreeSHAP feature contributions (`explanation`). Escalated alerts get a separate Tier 2 explanation event.

---

## 4. Scope and Limitations
| Aspect | In Scope (Implemented & Tested) | Out of Scope / Future Work |
|---|---|---|
| **Data** | 35-feature bidirectional flow extraction; cleaned CSE-CIC-IDS2018, UNSW-NB15 and LYCOS-IDS2017 (duplicates and conflicting labels removed) | Deep packet inspection; full-size datasets (subsampled to fit 8 GB of RAM); campus traffic capture |
| **Model** | Hybrid Stage 1 (Isolation Forest kept as an option, `--stage1-kind iforest`) + XGBoost Stage 2 + kNN escalation gate (other gates selectable) | Online retraining of the models |
| **Calibration** | Adaptive (ACI) escalation threshold at a 10% budget; joint calibration of both stages for a 5% end-to-end miss budget | Guarantees for attack families never seen in training |
| **Explainability** | TreeSHAP attributions per alert; Tier 2 behaviour-keyed ATT&CK retrieval with a selectable LLM (stub, Gemini, Anthropic, Ollama) | Using Tier 2 output for detection |
| **Evaluation** | Chronological and random splits, leave-one-family-out and leave-one-attack-type-out, drift, delayed labels, feature-space evasion probes | Gradient-based or query-based adversarial attacks; packet-level evasion |
| **System** | Docker Compose services over Apache Kafka, FastAPI + React dashboard; pcap replay and live capture | Edge hardware (only a 1 CPU / 1 GB container was measured) |

### Limitations
- **Guarantees cover known families only.** The miss-rate guarantees assume the attack family was in training and that calibration and test data are exchangeable (no drift). They do not hold for new families.
- **Unknown families are caught about 63% of the time.** Through the full cascade, the kNN gate escalated 0.634 of withheld-family flows.
- **Infiltration is close to invisible.** Many Infiltration flows have feature vectors identical to benign flows. Every gate scored AUROC 0.47 on it, and the deployed model detected 33.8%.
- **Adaptive miss control needs prompt labels.** It depends on analyst-confirmed labels. No method held the miss budget when labels arrived 10,000 or more flows late.
- **A new network needs its own calibration.** Stage 1 did not transfer between networks. The escalation threshold must be calibrated on the new network's own benign traffic; the synthetic demo traffic was all escalated by the real-data model.
- **Tier 2 is slow and limited.** Explanations take seconds and arrive asynchronously, so only Tier 1 is real-time. A 1B local model is reliable but weak; real use needs a stronger model.
- **Data limits.** Public datasets with known label problems, subsampled to fit 8 GB of RAM.
