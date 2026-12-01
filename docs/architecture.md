# System Architecture & Component Interaction

## 1. End-to-End System Architecture Diagram

```mermaid
flowchart TD
    subgraph INGESTION ["INGESTION MODULE (ingestion/)"]
        Pcap["PCAP Replay or Live Capture<br/>(Scapy)"] --> WinFlow["Bidirectional Flow Aggregator<br/>(35 statistical features)"]
        WinFlow --> PubFlow["Kafka Flow Producer<br/>(ids_ingestion.producer)"]
    end

    PubFlow -->|"Topic: network.flow.features"| KafkaBus[("Apache Kafka<br/>(single broker, KRaft mode)")]

    subgraph ML_DETECTION ["MODULE 1: ML DETECTION ENGINE (ml/)"]
        KafkaBus --> Consumer["Flow Consumer and Schema Check<br/>(features.py: 35 canonical features)"]
        Consumer --> Stage1["STAGE 1: Hybrid Pre-Filter<br/>depth-6 XGBoost score + distance to nearest benign flows<br/>each a percentile vs held-out benign, fused by max"]
        Stage1 -->|"Score below jointly calibrated threshold"| PassBenign["Not flagged: no alert"]
        Stage1 -->|"Score at or above threshold"| Stage2["STAGE 2: XGBoost Multi-Class Classifier<br/>(names the attack family)"]
        Stage2 --> Gate{"kNN Escalation Gate<br/>distance to training flows vs<br/>adaptive (ACI) threshold, 10% budget"}
        Gate -->|"Unfamiliar"| EscTrue["escalated = true"]
        Gate -->|"Familiar"| Silence{"Predicted BENIGN?<br/>BENIGN probability below<br/>jointly calibrated silence threshold?"}
        Silence -->|"Yes: re-label as most likely attack"| KnownAttack["Known attack alert"]
        Silence -->|"No"| KnownOut["Known-benign or known-attack<br/>as predicted"]
        Stage2 --> TreeSHAP["TreeSHAP<br/>(XGBoost pred_contribs)"]
        EscTrue --> AlertBuild["Alert Event Builder<br/>(schema.py: ALERT_EVENT_FIELDS)"]
        KnownAttack --> AlertBuild
        KnownOut --> AlertBuild
        TreeSHAP --> AlertBuild
        AlertBuild --> PubAlert["Kafka Alert Producer"]
    end

    PubAlert -->|"Topic: network.ids.alerts"| KafkaBus

    subgraph TIER2_REASONING ["TIER 2 REASONER (tier2_reasoner/) - analyst aid, off the detection path"]
        KafkaBus --> Tier2Filter{"escalated == true ?"}
        Tier2Filter -->|"Yes"| Behaviour["Describe flow behaviour<br/>from top SHAP features (behaviour.py)"]
        Behaviour --> RAG["Behaviour-keyed TF-IDF retrieval<br/>(MITRE ATT&CK knowledge base)"]
        RAG --> LLM["Selectable LLM client<br/>stub / Gemini / Anthropic / Ollama (Llama 3.2 1B)"]
        LLM --> Tier2Pub["Publish explanation event"]
        Tier2Filter -->|"No"| DropTier2["Ignored"]
    end

    Tier2Pub -->|"Topic: network.ids.explanations"| KafkaBus

    subgraph DASHBOARD_BACKEND ["DASHBOARD API (dashboard-api/)"]
        KafkaBus --> DashAlertCons["Alert Consumer"]
        KafkaBus --> DashExpCons["Explanation Consumer"]
        DashAlertCons --> SQLite[("SQLite store<br/>(alerts and explanations)")]
        DashExpCons --> SQLite
        SQLite --> FastAPI["FastAPI REST and WebSocket<br/>(port 8000)"]
    end

    subgraph FRONTEND ["ANALYST DASHBOARD (dashboard-api/frontend/)"]
        FastAPI -->|"WebSocket live stream and REST"| ReactApp["React UI<br/>(port 5173)"]
        ReactApp --> LiveFeed["Live triage feed"]
        ReactApp --> ShapView["TreeSHAP attributions"]
        ReactApp --> Tier2View["Tier 2 explanation panel"]
    end
```

How the thresholds are set (at training time, `ml/src/ids_ml/train.py`):
- **Escalation threshold:** the kNN gate's threshold starts from the validation split at a 10% escalation budget (`--escalation-budget 0.1`). With `--adaptive-escalation` it is then updated online by adaptive conformal inference (ACI).
- **Joint calibration:** `--joint-miss-budget 0.05` calibrates the Stage 1 threshold and Stage 2's BENIGN silence threshold together (`cascade_crc.py`, conformal risk control along a cost-aware path). This holds the expected end-to-end miss rate on known attack families at 5%, assuming calibration and live attacks are exchangeable.

Two ways to train the ml service:
- **Default image (demo):** `ml/Dockerfile` trains this configuration on the bundled synthetic fixture. It shows the pipeline working; it is not a real-traffic model.
- **Real-data mode:** `docker-compose.realdata.yml` trains the same configuration on 353,238 cleaned real flows (CSE-CIC-IDS2018, UNSW-NB15, LYCOS-IDS2017; 15 attack families (plus a single Heartbleed flow)) on first start, and runs Tier 2 with Llama 3.2 1B through Ollama on the host.

---

## 2. Two-Minute Oral Architecture Pitch (Script for Sir)

> "Good morning, Sir. I am Ayush, from Group 1, with Harsh Raj and K Abhinay Chowdary. I am responsible for **Module 1: the machine learning detection pipeline**.
>
> "The problem we address is that normal intrusion detectors are closed-set. When a new kind of attack appears, they put it into a known class, often with high confidence.
>
> "Our system is a set of services connected through Apache Kafka:
>
> 1. **Ingestion:** Captures traffic live or replays a pcap, groups packets into bidirectional flows, and computes 35 flow features.
> 2. **Stage 1, a hybrid pre-filter:** We first tried an Isolation Forest. On real data it scored an AUROC of 0.51 and flagged almost all benign traffic, so we replaced it. The hybrid combines a small supervised XGBoost score with the distance to the nearest benign flows. It scored 0.975 AUROC on known families and 0.835 on unseen ones.
> 3. **Stage 2:** An XGBoost classifier names the attack family for flows Stage 1 flags.
> 4. **Escalation gate:** A kNN distance gate decides if a flow looks unfamiliar. On attack families held out of training, it escalated 63% of their flows, against 34% for OpenMax at the same cost. OpenMax was not better than softmax on real data. The escalation threshold is adaptive, so it keeps to a 10% analyst budget when traffic drifts.
> 5. **Joint calibration:** We calibrate both stages together. When we calibrated them separately, the miss rate doubled on CSE-CIC-IDS2018. The deployed model detected 95% of known-family attacks, at a 5% miss budget, with 4.3% of benign flows raising an alert. This guarantee assumes the attack family was seen in training and there is no drift.
> 6. **Tier 2 and the dashboard:** Escalated alerts go to a Tier 2 reasoner. It finds likely ATT&CK techniques from the flow's behaviour and asks an LLM, for example a local Llama model, for a short explanation. This is an aid for the analyst and never changes a detection. Alerts, SHAP explanations and Tier 2 notes appear on a React dashboard.
>
> "Everything runs in Docker Compose. We tested live capture, pcap replay, and the real-data system with a local LLM. The main limits are that unknown families are caught about 63% of the time, Infiltration is almost invisible, and a new network needs its own calibration. I am ready to show the code and results."

---

## 3. Current Implementation vs. Intended Future Architecture

| Dimension | Current Tested Implementation | Intended Future Architecture |
|---|---|---|
| **Packet Capture** | PCAP replay and live capture with Scapy (`docker-compose.live.yml`) | Kernel-bypass capture (DPDK / eBPF / AF_XDP) for high-speed links |
| **Kafka** | Single-broker KRaft Kafka container | Multi-broker cluster with replication |
| **Tier 1 Speed** | Measured in a 1 CPU / 1 GB container: median 4.9-6.6 ms per flow (about 240 flows/s), 4,304 flows/s in batches of 128 | Measurement on real edge hardware |
| **Stage 1 Adaptation** | Jointly calibrated static threshold; label-driven adaptive Stage 1 control and the union method evaluated offline only | Live adaptation from analyst-confirmed labels, with a rule to freeze the threshold when labels arrive too late |
| **Escalation Threshold** | Adaptive (ACI) kNN-gate threshold at a 10% budget | Per-site calibration on each network's own benign traffic |
| **Tier 2 Reasoner** | Behaviour-keyed retrieval; LLM client selectable (stub, Gemini, Anthropic, Ollama with Llama 3.2 1B) | A stronger model (a paid hosted model, or a 7-8B local model on a GPU) |
| **Storage** | SQLite alert and explanation store | A database built for larger time-series volumes |
