# Demo runbook

How to run the system for a live demonstration, and how to check it works.
There are three ways to run it:

1. **Default demo stack.** No data or keys needed.
2. **Real-data mode.** The model trained on real traffic, with a local LLM.
3. **Live-capture override.** Real packets sniffed on an interface instead of a pcap replay.

Results to show alongside the demo are in `docs/RESULTS_SUMMARY.md`.

---

## 0. Before you start

- **Copy the repo outside OneDrive.** Docker Desktop cannot reliably build from a
  OneDrive-synced folder. The build fails with `ERROR: invalid file request Dockerfile`
  (or the same error on another file). Copy the project to a plain folder (for example
  `C:\nids_demo`) and run every command below from there. See README.md, "What
  integration found", item 3.
- **Ports 8000 and 5173 must be free.** The dashboard API uses 8000 and the dashboard
  uses 5173.
- **Old stacks can come back.** A stack from an earlier run (for example an older copy of
  the repo) can start again with Docker Desktop and hold those ports. Check with
  `docker ps` and stop it with `docker compose down` in the folder it was started from.
- **Memory.** The full stack is heavy for an 8 GB machine. Docker Desktop's backend has
  crashed when free memory dropped under 1 GB. Close other programs before the demo.

## 1. Default demo stack

```powershell
docker compose up -d --build
```

What it runs (six containers: kafka, ingestion, ml, tier2-reasoner, dashboard-api,
dashboard-frontend):

- **ingestion** replays the bundled demo pcap (`ingestion/tests/fixtures/sample_tcp.pcap`)
  on a loop.
- **ml** serves a demo model trained at image build time on the **synthetic** fixture
  (`ml/tests/fixtures/synthetic_cicids_sample.csv`). It uses the deployment
  configuration: hybrid Stage 1, kNN escalation gate, adaptive escalation threshold
  (10% budget), and joint calibration of both stages (5% end-to-end miss budget).
  The model is a demo. It says nothing about detection quality on real traffic.
- **tier2-reasoner** uses the deterministic stub LLM unless `TIER2_LLM` is set or a
  `GEMINI_API_KEY` / `ANTHROPIC_API_KEY` is available (for example in a gitignored `.env`
  file at the repo root).

Open the dashboard:

| | |
|---|---|
| Dashboard | http://localhost:5173 |
| API | http://localhost:8000 (docs at `/docs`) |
| Login | `analyst` / `changeme123` |

Check the pipeline:

```powershell
python integration/test_e2e.py
```

It passes when an alert from the demo pcap's flows reaches the dashboard API with a SHAP
explanation and can be fetched by its id.

Stop the stack with `docker compose down` (add `-v` to also drop the Kafka and alert
history volumes).

## 2. Real-data mode with a local LLM

This runs the configuration the real-traffic experiments support.

Prerequisites:

- The cleaned, combined training CSV `site_train_combined.csv` in `C:/nids_data`, or in
  the folder named by the `NIDS_DATA_DIR` environment variable. The datasets are not in
  the repository. Build the file with the scripts in `ml/scripts/` (see
  `docs/real_data_findings.md`).
- Ollama running on the host, with the model pulled:

```powershell
ollama pull llama3.2:1b
```

Run:

```powershell
docker compose -f docker-compose.yml -f docker-compose.realdata.yml up -d --build
python integration/test_tier2_live.py
```

- **ml** trains the deployment configuration on the real data on first start. In the
  recorded run, training took 16 minutes in the container. The model is cached in the
  `ml_site_models` volume, so restarts do not retrain. Set `ML_RETRAIN=1` to force it.
- `ML_GATE=fused` swaps in the fused gate (better on variants of known families, worse on
  new families). The default is `knn`.
- **tier2-reasoner** uses Llama 3.2 1B through Ollama on the host, with behaviour-keyed
  retrieval for escalated alerts.
- `test_tier2_live.py` passes only if real-LLM explanations of escalated alerts reach the
  dashboard API. It waits up to 900 s by default.

What to expect: in the recorded run every replayed demo flow was escalated (6 of 6). The
demo pcap's synthetic traffic is unlike the real training traffic. On a real network the
escalation threshold must be calibrated on that network's own benign traffic.

## 3. Live-capture override

```powershell
docker compose -f docker-compose.yml -f docker-compose.live.yml up -d --build
python integration/test_live_capture.py
```

- ingestion sniffs its container's `eth0` instead of replaying the pcap.
- A `traffic-gen` container (`integration/live_traffic_gen.py`) generates TCP traffic
  against the project's own dashboard-api container.
- The test passes when alerts appear whose endpoints are not in the demo pcap.

The override can be combined with the real-data override. Details and results:
`docs/live_capture_test.md`.

## 4. Verification scripts

| Script | Stack | Passes when |
|---|---|---|
| `integration/test_e2e.py` | default | a demo-pcap alert with a SHAP explanation reaches the API |
| `integration/test_live_capture.py` | live override | alerts from live-sniffed flows reach the API |
| `integration/test_tier2_live.py` | real-data override (or any real LLM) | real-LLM explanations of escalated alerts reach the API |

All three use `http://localhost:8000` and `analyst` / `changeme123` by default.

## 5. Suggested demo order

1. Show the architecture (`docs/architecture.md`) and the repository layout
   (`docs/repository_guide.md`).
2. Start the default stack and open the dashboard. Show the live feed, the Triage view,
   an escalated alert, its SHAP panel and its Tier 2 section.
3. Run `python integration/test_e2e.py`.
4. Show the results in `docs/RESULTS_SUMMARY.md`. Say that the demo model is trained on
   synthetic data and that the real-data results come from the experiments.
5. If time and memory allow, show real-data mode and `test_tier2_live.py`.

## 6. Fallback

If Docker will not start or build:

- Show `docs/RESULTS_SUMMARY.md` and the result files in `results/paper/`.
- Show the recorded live run: `results/paper/deployment/tier2_live_run.log`.
- Run a module's unit tests, for example:

```powershell
python -m pytest ml/tests -q
```
