# Guide Meeting: Presentation Outline and Talking Points

**Project:** Real-Time Network Intrusion Detection with Open-Set Escalation, Adaptive Conformal Calibration and Tier-2 LLM Reasoning

**Team:** Ayush Verma (AP23110010854), Harsh Raj (AP23110010885), K Abhinay Chowdary (AP23110010873)
**Guide:** Mr. Nilin Prabhaker

Each slide below has: what to show, what to say (in plain spoken language), where the numbers come from, and a question Sir may ask with a short answer.

All numbers are from real-traffic runs on cleaned data. Sources: [`docs/RESULTS_SUMMARY.md`](RESULTS_SUMMARY.md) (short tables) and [`docs/real_data_findings.md`](real_data_findings.md) (full details). Papers: [`docs/VIVA_PAPERS.md`](VIVA_PAPERS.md).

**Important:** earlier versions of this project reported results on a small synthetic fixture (">98% accuracy") and some claims that did not hold up on real data. Do not present those. They are listed on Slide 9 so you can answer if asked.

---

## Slide 1: Title and one-line summary

- **Show:** title, team, guide.
- **Say:**
  > "Sir, our project is a network intrusion detection system with two tiers. Tier 1 is a fast machine-learning cascade that scores every network flow. It sends flows it cannot explain to an analyst, and it controls how many attacks it misses and how many alerts the analyst gets. Tier 2 uses a language model to suggest which ATT&CK technique an escalated alert might be. We built it, tested it on three public real-traffic datasets, and we will show both what worked and what did not."

---

## Slide 2: The problem

- **Show:** three bullet points (the three gaps).
- **Say:**
  > "There are three problems we looked at.
  > First, normal classifiers are closed-set: when a new kind of attack arrives they still force it into a known class, often with high confidence.
  > Second, thresholds set once go wrong when traffic changes. Then either the analyst is flooded, or attacks are missed.
  > Third, language models can help explain alerts, but they take seconds per call, so they cannot sit on every flow."
- **Source:** VIVA_PAPERS.md, "The three research gaps".
- **Likely question:** *"Why not run the LLM on every flow, like MA-IDS?"*
  > "Hosted LLM calls took 1.5 to 20 seconds each in our tests and hit daily quotas. Tier 1 scores one flow in about 5 to 7 ms. So the LLM only sees escalated alerts, off the detection path."

---

## Slide 3: The system

- **Show:** the pipeline diagram (README.md architecture): ingestion -> Kafka -> ML -> dashboard, with Tier 2 on the side.
- **Say:**
  > "Flows are extracted from packets and sent over Kafka. Each flow goes through:
  > 1. **Stage 1, a hybrid pre-filter.** It combines a supervised XGBoost score with the distance to the nearest normal flow, and takes the larger of the two. Flows it does not flag are treated as normal.
  > 2. **Stage 2, an XGBoost classifier** that names the attack family.
  > 3. **An escalation gate** using kNN distance. If a flow looks unlike anything seen in training, it goes to the analyst. Its threshold adapts online so escalations stay near the budget.
  > 4. **Joint calibration** of Stage 1 and Stage 2 so the end-to-end miss rate on known families stays at the budget, here 5%.
  > 5. **Tier 2**: for escalated alerts only, retrieval over MITRE ATT&CK keyed on the flow's behaviour, and a language model writes a short explanation.
  > Everything runs in Docker, and the dashboard shows alerts, SHAP explanations and the Tier 2 text."
- **Source:** README.md ("Real-data mode with a real LLM"), RESULTS_SUMMARY.md section 7.

---

## Slide 4: Data, and what we found in it

- **Show:** the dataset table and the data-quality table (RESULTS_SUMMARY.md sections at the top and 1).
- **Say:**
  > "We used CSE-CIC-IDS2018, UNSW-NB15 and LYCOS-IDS2017, which is a corrected relabelling of CIC-IDS2017.
  > The first thing we found is that the data has problems. In our CSE-CIC-IDS2018 sample, 31% of rows were exact duplicates, 75% for Brute Force. 2,410 feature vectors appear with conflicting labels. And 26% of test rows under a time split also appear in training, 43% of the test attacks.
  > So results on the raw data are inflated. We removed duplicates and conflicting rows, and every result after this slide is on the cleaned data."
- **Likely question:** *"How much did cleaning change the data?"*
  > "CSE-CIC-IDS2018 went to 227,219 rows. Some attack types almost vanished: FTP-BruteForce fell from 20,000 rows to 29."

---

## Slide 5: What did not work on real data (negative findings)

- **Show:** a simple two-column table: "what we expected" / "what we found".
- **Say:**
  > "We want to be open about what changed when we moved to real data.
  > - **Isolation Forest as Stage 1 did not work.** Its AUROC was 0.51 on the chronological split, and at a useful miss budget it flagged 91 to 100% of normal traffic, so it filtered nothing. We replaced it with the hybrid pre-filter.
  > - **OpenMax was not better than plain softmax.** An earlier result said it was, with p = 0.00012, but that p-value treated 25 correlated runs as independent. Tested properly, over held-out families, there was no difference: p between 0.31 and 0.95.
  > - **A kNN gate was better for new families**, so the deployed gate is kNN, not OpenMax.
  > - **Infiltration is close to undetectable.** 29% of its flows have feature vectors identical to normal flows. Every gate had AUROC 0.47 on it."
- **Source:** RESULTS_SUMMARY.md sections 2, 3 and 10; real_data_findings.md sections 2, 2a, 4.

---

## Slide 6: Stage 1 and the escalation gate

- **Show:** RESULTS_SUMMARY.md tables in sections 2 and 3.
- **Say:**
  > "The hybrid Stage 1 reaches AUROC 0.975 on known attack families and 0.835 on families it never saw. At a 5% miss budget it still flags about 21% of normal flows on CSE-CIC-IDS2018, and 0.3% on LYCOS-IDS2017. On a published zero-day protocol on LYCOS it got 0.999 on known attacks and 0.992 on the zero-days.
  > For the gate, we compared seven gates end to end at the same analyst cost, holding out one attack family at a time. kNN escalated 63% of the new family's flows, EFC 62%, OpenMax 34%, energy 33%, Mahalanobis and max-logit 32%, softmax 22%.
  > But when the unknown is a variant of a known family, the order flips: softmax is best at AUROC 0.861 and kNN only 0.704. So the best gate depends on what kind of unknown you expect.
  > We tried a fused gate that combines kNN and softmax. It was a compromise, 0.744 on new families and 0.814 on variants, and it failed the rule we set before running it, so we kept kNN."

---

## Slide 7: Main results (the four strongest findings)

- **Show:** one small table per result, from RESULTS_SUMMARY.md sections 4, 5, 6 and 8.
- **Say:**
  > "These are our four main results.
  >
  > **1. Holding the analyst budget under drift, without labels.** With a 10% escalation budget after drift, a static threshold was off by 0.128; on cleaned data it escalated 22 to 33% of normal traffic. Detect-then-recalibrate was off by 0.017. Adaptive conformal inference was off by 0.0009. Adaptive won on every one of 10 seeds.
  >
  > **2. The end-to-end miss budget.** If you calibrate Stage 1 and Stage 2 separately at a 5% budget, the real end-to-end miss rate on CSE-CIC-IDS2018 was 10.2%, over budget on all 10 seeds. That is because Stage 2 silently passed 5.5% of the attacks Stage 1 flagged. Calibrating both stages together with conformal risk control fixed this: the cost-aware joint version stayed under budget on all three datasets.
  >
  > **3. Late analyst labels.** Adaptive miss control needs confirmed labels. When labels arrive 1,000 flows late, the published delayed-ACI method missed 14.6% against a 5% budget. Our union method, which flags a flow if either ACI or detect-then-recalibrate flags it, missed 3.1%, at a cost of 2 to 4 extra points of normal traffic flagged. Beyond about 100,000 flows of delay, every adaptive method was worse than not adapting at all: 44 to 47% misses against 25% for a static threshold.
  >
  > **4. Retrieval for Tier 2.** For escalated alerts the predicted class is usually wrong, 97.4% of the time in our 500 real alerts. So keying retrieval on the class gave 0 out of 100 correct techniques with Gemini. Keying it on the flow's behaviour, from its top SHAP features, gave 34 out of 97, against 12 out of 100 with no retrieval. Even without any LLM, behaviour-keyed retrieval puts the right technique among its suggestions 332 out of 500 times."
- **Likely question:** *"Is result 2 a guarantee?"*
  > "It is a guarantee in expectation, for known attack families, when calibration and test data are exchangeable, which means no drift. Single seeds can still go over. Under drift it does not apply; that is where the adaptive methods come in."

---

## Slide 8: The deployed system

- **Show:** RESULTS_SUMMARY.md section 7 and 9 tables.
- **Say:**
  > "The deployed configuration is trained on 353,238 flows from all three datasets, 15 attack families plus a single Heartbleed flow. It uses the hybrid Stage 1, the kNN gate with an adaptive threshold, and joint calibration at a 5% end-to-end miss budget.
  > On the held-out test split, for known families, it alerted on 95.0% of attacks, which is the 5% budget. 4.3% of normal flows raised an alert and 2.4% were sent to an analyst. 12 of 15 families were detected at 99% or more. The weak one is Infiltration, at 33.8%.
  > For families never seen in training, the evidence is the end-to-end test: the kNN gate escalated about 63% of their flows.
  > In a container limited to 1 CPU and 1 GB, one flow takes about 5 to 7 ms, batches of 128 reach 4,304 flows per second, and peak memory is 199 MB. That is a container proxy, not real edge hardware.
  > We also ran the whole system live in Docker with a local Llama 3.2 1B model through Ollama. Escalated alerts were explained with a median of 4.2 seconds and a worst case of 31.6 seconds. The plumbing works, but a 1B model is too small to be useful: on 224 real alerts it got 0 of 672 answers right."
- **Likely question:** *"So is Tier 2 useful?"*
  > "As an aid for the analyst, yes, modestly, with behaviour-keyed retrieval. As detection, no; it never changes a detection decision. The retrieval suggestions alone are the most reliable part. The 1B local model was reliable but weak: it named no technique in its structured answer. Real use needs a stronger model."

---

## Slide 9: Claims we no longer make

- **Show:** RESULTS_SUMMARY.md section 10.
- **Say:**
  > "Some earlier claims did not hold up, and we have dropped them:
  > - OpenMax beating softmax (0.166 vs 0.094 recall, p = 0.00012): does not reproduce; the p-value counted 25 correlated runs as independent.
  > - Isolation Forest filtering almost all normal traffic: true only on the synthetic fixture. On real data it flags 91 to 100% of normal flows.
  > - The static escalation threshold collapsing to about 0.05%: the current code gives about 0.45% on the uncleaned data, and on cleaned data the static gate goes the other way and over-escalates 22 to 33%. The conclusion, that a static threshold fails under drift, still holds.
  > - 'Real-time' for the whole system: Tier 1 is real-time, but LLM explanations take seconds and arrive later.
  > - High accuracy figures from the synthetic fixture: that fixture only tests that the code runs; it says nothing about detection on real traffic."

---

## Slide 10: Limitations

- **Say:**
  > "These are the limits we would state in the report:
  > - **Guarantees cover known families only.** The miss-rate guarantees need known attack families and no drift. New families rely on the kNN gate, which caught about 63%.
  > - **Adaptive miss control needs prompt labels.** No method held the budget with labels 10,000 or more flows late.
  > - **A new network needs its own calibration.** Our model, applied to traffic from a different network, escalated everything. Training on other networks did not transfer.
  > - **Data limits.** Public datasets with known label problems, subsampled to fit 8 GB of RAM. Infiltration is close to inseparable from normal traffic.
  > - **No real-network validation.** The live-capture test used traffic we generated ourselves. It tests the pipeline, not detection of real attacks.
  > - **Adversarial testing was limited.** A feature-space mimicry attacker pushed misses to 7 to 11% against a 5% budget. Gradient-based, query-based and packet-level attacks were not tested."

---

## Slide 11: Next steps

- **Say:**
  > "Next steps, Sir:
  > 1. Re-run the 500-alert Tier 2 test with a stronger model. The local Llama 3.2 1B model got 0 of 672 answers right on 224 real alerts: with retrieval it declined to name a technique, and without it, it guessed the same wrong one almost every time.
  > 2. Try a stronger model for Tier 2, a 7 to 8B local model on a GPU or a paid hosted model.
  > 3. Run on full-size datasets, which need more than 8 GB of RAM, and on CIC-IoT2023, which needs registration.
  > 4. With IT and ethics approval, capture campus traffic to test on a real network with its own calibration.
  > 5. Measure latency on actual edge hardware such as an ARM board."
- **Source:** real_data_findings.md sections 9, 12 and 16.

---

## Slide 12: Closing

- **Say:**
  > "To sum up, Sir: on real data some of our original ideas did not hold up, and we replaced them. What did hold up is controlling the analyst budget under drift, calibrating the whole cascade together so the miss budget is actually met, handling late labels with the union method, and keying Tier 2's retrieval on behaviour instead of the predicted class. The results, scripts and seeds are in the repository. Thank you."

---

## If Sir asks for a demo

- Default demo stack (synthetic model, only shows the pipeline works): `docker compose up -d --build`, then open http://localhost:5173.
- Real-data stack with the local LLM:
  ```
  ollama pull llama3.2:1b
  docker compose -f docker-compose.yml -f docker-compose.realdata.yml up -d --build
  python integration/test_tier2_live.py
  ```
- Say clearly that the default demo's model is trained on a synthetic fixture, and that the demo pcap is unlike the real training traffic, so the real-data model escalates every replayed demo flow.
