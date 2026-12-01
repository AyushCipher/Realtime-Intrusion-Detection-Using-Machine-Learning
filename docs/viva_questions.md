# Viva Questions and Answers

Short, honest answers to questions the panel is likely to ask. All numbers come from real-traffic runs on cleaned data; see [`RESULTS_SUMMARY.md`](RESULTS_SUMMARY.md) and [`real_data_findings.md`](real_data_findings.md). Papers are in [`VIVA_PAPERS.md`](VIVA_PAPERS.md).

Do not quote accuracy figures from the synthetic test fixture as results. That fixture only checks that the code runs.

---

## A. The system

### Q1: What does the system do, in one minute?
"It scores every network flow with a fast two-stage cascade. Stage 1 is a pre-filter, Stage 2 is an XGBoost classifier that names the attack family, and an escalation gate sends flows that look unlike the training data to an analyst. Stage 1 and Stage 2 are calibrated together so the end-to-end miss rate on known families stays at a set budget, and the escalation threshold adapts so the analyst gets about the number of alerts they asked for. Escalated alerts go to Tier 2, where ATT&CK retrieval and a language model suggest which technique it might be."

### Q2: Why a cascade instead of one classifier?
"Two reasons. A cheap first stage can drop normal traffic before the classifier runs, and the cascade gives separate places to control misses and analyst load. On real data the first reason only partly holds: at a 5% miss budget our Stage 1 still flags about 21% of normal flows on CSE-CIC-IDS2018, but only 0.3% on LYCOS-IDS2017. How much it saves depends on the dataset."

### Q3: What goes in and what comes out?
"In: 35 canonical flow features (durations, packet and byte counts, packet-length and inter-arrival statistics, TCP flag counts). Out: a JSON alert with the Stage 1 score, predicted class, confidence, whether it was escalated, and top TreeSHAP feature attributions."

### Q4: Why XGBoost and not deep learning?
"Flow features are tabular. XGBoost is fast on a CPU, and TreeSHAP gives exact explanations for tree models. Its SHAP values also drive the behaviour-keyed retrieval in Tier 2."

### Q5: How does XGBoost learn its trees?
"It adds trees one at a time. Each new tree fits the gradient of the loss of the current model, using first and second derivatives, with a penalty on the number of leaves and on leaf weights. The best leaf weight has a closed form from those derivatives, and splits are chosen to maximise the gain."

### Q6: What is the role of Kafka?
"It is the message bus between the services. Ingestion publishes flow features, the ML service publishes alerts, Tier 2 publishes explanations, and the dashboard consumes alerts and explanations. The services share no code, only the message schemas, and Kafka buffers messages if a consumer is briefly slow."

### Q7: Is the whole system real-time?
"Tier 1 is. In a container limited to 1 CPU and 1 GB, one flow per call took a median of 4.9 to 6.6 ms, and batches of 128 reached 4,304 flows per second. Tier 2 is not: LLM explanations take seconds and arrive asynchronously. That is a container proxy, not real edge hardware; we did not measure on an ARM board."

---

## B. Data

### Q8: Which datasets did you use?
"Three, all cleaned: CSE-CIC-IDS2018 (227,219 flows), UNSW-NB15 (280,345 flows) and LYCOS-IDS2017 (1,540,331 flows, a corrected relabelling of CIC-IDS2017; 300,000 sampled where memory required). The deployed model is trained on 353,238 flows from all three: 15 attack families, plus a single Heartbleed flow."

### Q9: What problems did you find in the data?
"In our CSE-CIC-IDS2018 sample, 31% of rows were exact duplicates, 75% for Brute Force. 2,410 feature vectors appeared with conflicting labels, covering 83,753 rows. And under a time split, 26% of test rows also appeared in training, 43% of the test attacks. So results on the raw data are inflated."

### Q10: How did you handle duplicates and leakage?
"We removed exact duplicates, keeping the first copy, and dropped feature vectors with conflicting labels. Everything we report uses the cleaned data. Some attack types nearly disappear after cleaning: FTP-BruteForce fell from 20,000 rows to 29. Note that a time split alone does not prevent leakage here, because identical flows occur on different days."

### Q11: Does cleaning change the conclusions?
"Some. For example, on the uncleaned data a static escalation threshold escalated too little, about 0.45%. On cleaned data it went the other way and escalated 22 to 33% against a 10% budget. In both cases the static threshold fails under drift and the adaptive one holds about 10%, so that conclusion did not change."

### Q12: Why is Infiltration so hard?
"29% of Infiltration flows have feature vectors identical to normal flows, and even a model trained on Infiltration only reaches AUROC 0.88 against normal traffic. Every escalation gate had AUROC 0.47 on it, and the deployed system detects 33.8% of it. Label problems in CSE-CIC-IDS2018 are documented by Liu et al. (IEEE CNS 2022), but we did not confirm their Infiltration-specific findings."

---

## C. Stage 1

### Q13: Why did you drop Isolation Forest?
"On real data it did not separate attacks from normal traffic. Its AUROC was 0.51 on the chronological split, and at a useful miss budget it flagged 91 to 100% of normal flows, so it filtered nothing. The idea that it drops almost all normal traffic held only on the synthetic fixture."

### Q14: What is the hybrid Stage 1?
"It combines two scores per flow: a supervised XGBoost score, and the distance to the nearest normal flow (kNN). Each is turned into a percentile against held-out normal flows, and we take the maximum. The supervised part is good on known attacks, the distance part on new ones. AUROC is 0.975 on known families and 0.835 on families it never saw. On the CLOSR zero-day protocol on LYCOS-IDS2017 it got 0.999 known and 0.992 zero-day."

### Q15: What does the Stage 1 miss guarantee mean?
"Using conformal calibration, Stage 1 is set so that it misses at most the budget, say 5%, of known-family attacks on average, if calibration and test data are exchangeable, which means no drift. We checked this with 1,000 random splits: the observed miss rate was 5.0%, 10.0% and 17.9% at budgets of 5%, 10% and 20%. It does not cover new families or drifting traffic."

### Q16: What else did you try for Stage 1 that did not work?
"Per-host context features: on LYCOS most families come from one attacker host, so the model learned the host, not the attack. A third detector (EFC) in the fusion changed AUROC by about 0.01 either way. And training on other networks did not transfer: AUROC on an unseen network was 0.34 to 0.80. None of these were shipped."

---

## D. Detecting unknown attacks

### Q17: What happens when the model sees a new kind of attack?
"Stage 2 has no class for it, so it usually predicts a known class or BENIGN. The escalation gate measures how far the flow is from the training data with kNN distance. If that is above the calibrated threshold, the flow is escalated to the analyst. End to end, holding out one family at a time, the kNN gate escalated about 63% of the new family's flows."

### Q18: Why kNN for the gate?
"We compared seven gates end to end at the same analyst cost. On entirely new families, kNN escalated 0.634 of their flows; EFC 0.623; OpenMax 0.342; energy 0.328; Mahalanobis and max-logit 0.322; softmax 0.215. kNN measures distance in the input features, while the others rely on the classifier's confidence, which is often high for a new family. Stage 1 passes only 71% of new-family flows on average, which limits every gate."

### Q19: Is kNN always the best gate?
"No. When the unknown is a variant of a known family (one attack type withheld while its siblings stay known), softmax was best at AUROC 0.861, OpenMax 0.857, and kNN only 0.704. So the best gate depends on the kind of unknown attack. We chose kNN because Tier 2 and the analyst exist for genuinely new families."

### Q20: Why did OpenMax not win?
"We started from OpenMax because it is the established open-set method, adapted to XGBoost margins. On real data it was not better than plain softmax in any properly done test, p between 0.31 and 0.95. It relies on the classifier's margins, and a new attack can still look confident to the classifier. An earlier result said OpenMax beat softmax, 0.166 vs 0.094 recall with p = 0.00012, but that did not reproduce, and the p-value treated 25 correlated seed-and-family runs as independent. We now test significance over held-out families."

### Q21: What is pseudo-replication and how did you fix it?
"Treating repeated runs on the same held-out family as independent samples. Seeds within one family are correlated, so counting 25 runs from 5 families as 25 samples makes the p-value far too small. We now average the seeds within each held-out family and run the Wilcoxon test over families."

### Q22: What was the fused gate?
"It takes the larger of two percentiles, kNN distance and softmax uncertainty, so it should handle both kinds of unknown. Before running it, we set a rule: deploy it only if its AUROC is within 0.02 of the best gate in both protocols. It got 0.744 on new families against kNN's 0.769, and 0.814 on variants against softmax's 0.861. It failed the rule, so we kept kNN. It remains an option in the deployment."

---

## E. Calibration and budgets

### Q23: How does conformal prediction set the escalation threshold?
"You score held-out known flows, then take a quantile so that at most the budget, say 10%, would be above the threshold. If future known flows are exchangeable with the calibration flows, the chance that one is escalated is at most the budget. That guarantee breaks when traffic drifts."

### Q24: What happens under drift?
"A threshold calibrated once goes wrong. With a 10% escalation budget after drift, the static threshold was off by 0.128 (it escalated 22 to 33% of normal traffic). Detect-then-recalibrate, a FIRCE-style KS test, was off by 0.017. Adaptive conformal inference (ACI) was off by 0.0009, and it beat both on every one of 10 seeds (Wilcoxon p = 0.002). ACI does not need labels for this, because escalation is decided from the score alone."

### Q25: How does ACI work?
"After each flow it nudges the error level: if it has been escalating more than the budget, the threshold goes up; if less, it goes down. The update is α(t+1) = α(t) + γ(α* − err(t)), from Gibbs and Candès (NeurIPS 2021). This keeps the long-run rate near the budget without assuming the data is exchangeable."

### Q26: What is joint calibration of the cascade, and why was it needed?
"An attack is missed end to end if Stage 1 passes it, or if Stage 1 flags it and Stage 2 calls it BENIGN without escalating it. Calibrating Stage 1 alone only controls the first part. On CSE-CIC-IDS2018 at a 5% budget, calibrating the stages separately gave a 10.2% end-to-end miss rate, over budget on all 10 seeds, because Stage 2 silently passed 5.5% of the attacks Stage 1 flagged. We calibrate both together with conformal risk control (Angelopoulos et al., ICLR 2024): one parameter moves both thresholds, and we pick the largest value whose corrected calibration risk is under the budget."

### Q27: Did joint calibration work on all datasets?
"The cost-aware version kept the mean under budget on all three datasets, and was over budget in at most 1 of 10 seeds per setting. On UNSW-NB15 and LYCOS-IDS2017 separate calibration had little or no gap, because Stage 2 rarely calls a flagged attack BENIGN there. So the problem is real but dataset-dependent. At a 10% budget on CSE-CIC-IDS2018, joint calibration raised half as many benign alerts as the Bonferroni split (4.8% vs 10.2%); at 5% they cost the same."

### Q28: Is this "guaranteed"?
"Only in expectation, only for known attack families, and only when calibration and test data are exchangeable. Single runs can go over the budget. Under drift (our chronological split), no static calibration gave a useful operating point on CSE-CIC-IDS2018. That is the case the adaptive methods address."

---

## F. Delayed labels

### Q29: Why do delayed labels matter?
"Adaptive control of the miss rate needs to know which flows were attacks, and that comes from analysts confirming alerts, which takes time. With a 5% budget and no delay, ACI missed 4.8%. With labels 1,000 flows late it missed 14.6%; at 10,000 flows, 22.2%. The ACI we use is the same as the published delayed-feedback method (El Halabi and Brandt, 2026)."

### Q30: What is the union method?
"It flags a flow if either ACI or the detect-then-recalibrate method flags it. An attack is missed only if both miss it, so its miss rate is never worse than the better of the two. With a 5% budget it missed 3.1% at a 1,000-flow delay, against 14.6% for delayed ACI, and 7.6% at 10,000 flows. The cost is 2 to 4 extra points of normal traffic flagged."

### Q31: Does it always help to adapt?
"No. At a 100,000-flow delay every adaptive method was worse than a static threshold: 44 to 47% misses against 25%. Labels that old describe earlier attack families, so adapting to them moves the threshold the wrong way. The practical rule is: past some delay, freeze the threshold instead of adapting. No method held the 5% budget with labels 10,000 or more flows late, so union is a mitigation, not a fix."

---

## G. Tier 2 (LLM)

### Q32: What does Tier 2 do?
"It only sees escalated alerts. It retrieves likely MITRE ATT&CK techniques from a small knowledge base using TF-IDF, builds a prompt with the alert and those techniques, and asks a language model for a short explanation. It never changes a detection decision."

### Q33: What is behaviour-keyed retrieval, and why was it needed?
"Originally retrieval was keyed on the predicted class. But escalated alerts are mostly unknown attacks, so their predicted class is usually wrong: 97.4% of our 500 real escalated alerts, 413 of them predicted BENIGN. With class-keyed retrieval Gemini got 0 of 100 right. Behaviour-keyed retrieval maps each alert's top SHAP features to phrases like 'very short connection' or 'reset flag' and matches them against a description of each technique's observable behaviour. With it Gemini got 34 of 97 right, against 12 of 100 with no retrieval (p = 1.0×10⁻⁵ vs none, p = 1.2×10⁻¹⁰ vs class-keyed)."

### Q34: How good is retrieval alone, without the LLM?
"On 500 real escalated alerts, behaviour-keyed retrieval put the correct technique among its 2 to 3 suggestions 332 times (66%), against 163 for class-keyed and about 243 expected by chance. It ranks the correct one first 175 times. It is instant, deterministic and free, so showing these suggestions to the analyst is arguably worth more than a small model's sentence."

### Q35: Is Tier 2 useful, then?
"As an aid to the analyst, yes, modestly, with behaviour-keyed retrieval. As detection, no. It still failed on Brute Force and Infiltration (0 of 20 each). On synthetic alerts where the class is correct, grounding gave 84% vs 55% without it (p = 1.1×10⁻⁵), but that only holds when the classifier's label is right. An earlier small result of 9/9 vs 0/9 compared against a baseline told not to guess, so it overstated the gain."

### Q36: Tell us about the live test with a local LLM.
"We ran the full real-data system in Docker with Llama 3.2 1B through Ollama on the laptop, so no API key or quota. The demo pcap was replayed, ML escalated alerts, Tier 2 explained them, and the explanations reached the dashboard API. It passed: 5 real-LLM explanations, median 4.2 s, worst 31.6 s. Two findings: the 1B model named no technique in its structured answer, only in free text; and every replayed demo flow was escalated (6 of 6), because the synthetic demo traffic is unlike the real training traffic. On 224 real escalated alerts the same model then got 0 of 672 answers right: with retrieval it declined to name a technique, and without it, it guessed the retired ID T1050 almost every time. The live chain works; a 1B model is too small for the task."

### Q37: Why TF-IDF and not a neural retriever?
"It has no heavy dependencies and is fast enough to run per alert. The knowledge base is small, a set of ATT&CK techniques, so a neural retriever is not needed. The bigger issue was what retrieval is keyed on, not how it matches."

### Q38: Why a local model instead of a hosted one?
"Hosted free tiers returned 503 errors, hit daily quotas after a few hundred calls, and took 1.5 to 20 s per call. A local 1B model is reliable and free but weak. For real use, a stronger model is needed: a 7 to 8B local model on a GPU, or a paid hosted model."

---

## H. The deployed system and testing

### Q39: How well does the deployed system detect attacks?
"On the held-out test split, for known families: 95.0% of attacks raised an alert (miss rate 4.98%, the 5% budget), 4.3% of normal flows raised an alert, and 2.4% were sent to an analyst. 12 of 15 families were detected at 99% or more; Web Attack 94.5%, PortScan 93.5%, Infiltration 33.8%. For families never seen in training, about 63% of their flows were escalated by the kNN gate."

### Q40: Why report the miss rate instead of accuracy?
"With mostly normal traffic, accuracy hides missed attacks. The operator cares about two things: how many attacks are missed, and how many alerts the analyst must handle. We set budgets for both and check whether they are met."

### Q41: What did the end-to-end tests check?
"Live packet capture through ingestion, Kafka, ML and the dashboard passed; the demo pcap replay produced an alert with a SHAP explanation; and the real-data system with a real LLM passed. The live-capture traffic was generated by our own script, so it tests the pipeline, not detection of real attacks."

### Q42: What happens on a network the model was not trained on?
"It needs its own calibration. In a small case study on traffic we generated, the model with thresholds from the CSE-CIC-IDS2018 lab flagged and escalated every flow, including normal ones. After calibrating on a separate normal-only capture from that network, false alarms were 5% flagged and 0.5% escalated, but the burst and probe flows were not detected either. Suricata with the Emerging Threats Open rules raised 0 alerts on the same capture. It is one short capture, not a benchmark."

### Q43: How robust is it to an attacker trying to evade it?
"We tested feature-space changes. Padding and slowing did not evade the hybrid Stage 1; they often made attacks easier to catch. An attacker who moves a flow 90% of the way towards a real normal flow pushed misses to 7.3% against a 5% budget (10.8% with traffic-aware calibration): worse, but not a collapse. We did not test gradient-based, query-based or packet-level attacks."

---

## I. Novelty and limits

### Q44: What is new compared with CALIBURN, FIRCE and MA-IDS?
"CALIBURN uses conformal risk control for an alert budget, but has no attack-family classification and no open-set escalation. FIRCE detects drift and then recalibrates; we implemented that as a baseline, and ACI beat it on the escalation budget. MA-IDS puts an LLM in the classification step for every flow, which cannot run in real time. Our contribution is the combination in one cascade, plus three findings none of them report: calibrating the stages separately breaks the end-to-end miss budget; delayed analyst labels break adaptive calibration, and the union method helps; and behaviour-keyed retrieval makes LLM triage work for unknown attacks where class-keyed retrieval fails."

### Q45: What are the main limitations?
"- The guarantees cover known families only; new families rely on the kNN gate, which caught about 63%.
- Adaptive miss control needs prompt labels; nothing held the budget with labels 10,000 or more flows late.
- A new network needs its own calibration; Stage 1 did not transfer between datasets.
- Public datasets with known label problems, subsampled to fit 8 GB of RAM; Infiltration is close to inseparable from normal traffic.
- No validation on a real network."

### Q46: Which claims did you drop, and why?
"OpenMax beating softmax, because it did not reproduce and its p-value was inflated. Isolation Forest as a useful pre-filter, because it had AUROC 0.51 on real data. The static threshold collapsing to about 0.05%, because the current code gives about 0.45% on the uncleaned data (the conclusion still holds). 'Real-time' for the whole system, because only Tier 1 is. And high accuracy on the synthetic fixture, because that fixture is not real traffic."

### Q47: What would you do next?
"Finish the 500-alert local-LLM run; try a stronger Tier 2 model; run on full-size datasets and CIC-IoT2023; with IT and ethics approval, test on campus traffic with its own calibration; and measure latency on real edge hardware."
