# Glass Onion — guide for Claude Code

## What this is
A backend prototype for **Problem Statement #2 (mule-account detection)** of the
BOI × IIT-Hyderabad hackathon, by **Team Neos**. The headline novelty is
**federated, privacy-preserving cross-bank detection**: banks collaboratively
train one detector (FedAvg) where only model weights — never customer data —
cross bank boundaries. It also runs a **hybrid rules + ML** scorer and produces
an explainable, regulator-ready **STR**.

## Run it
```bash
pip install -r requirements.txt
uvicorn app.main:app --reload --port 8000
# dashboard: http://localhost:8000   ·   API docs: http://localhost:8000/docs
pytest -q                      # tests
```

## Architecture (where things live)
- `app/data.py`    — synthetic multi-bank generator: per-account features + a
  transaction edge list + a planted cross-bank ring. Non-IID by design (each
  bank mostly sees ONE typology) so federation demonstrably helps.
- `app/ml.py`      — logistic-regression detector + **real FedAvg** (weight
  averaging across banks). `metrics()` for recall/precision.
- `app/graph.py`   — NetworkX money-flow graph, Louvain communities,
  **cycle-based ring detection**, dashboard payload + PNG render.
- `app/rules.py`   — transparent typology rules (rapid-in-out, fan-out,
  structuring, dormancy-burst, night-activity) → fired rules + reasons.
- `app/jube_client.py` — optional integration with a running **Jube** instance;
  falls back to `rules.py` if Jube isn't configured/reachable.
- `app/fusion.py`  — fuse rule score + ML prob → final score + Tier 1/2/3
  (+ hard-rule override).
- `app/explain.py` — plain-English case narrative (rules + ML drivers).
- `app/report.py`  — STR PDF (ReportLab).
- `app/main.py`    — FastAPI endpoints + serves `frontend/index.html`.
- `frontend/index.html` — vis-network dashboard (live graph, metrics, STR).

## Key API
`GET /api/compare?rounds=8` · `GET /api/graph?mode=fed|silo&rounds=8` ·
`GET /api/accounts` · `GET /api/account/{id}` · `GET /api/str/{id}` ·
`POST /api/score` · `POST /api/regenerate`

## Conventions
- Features are a length-6 vector (see `app/data.FEATURES`); keep that contract.
- The FedAvg contract: each bank returns a weight vector; the server averages
  (size-weighted). Don't move raw data across the bank boundary in any new code.
- Keep every component runnable with NO external services (graceful fallbacks).

## Task backlog (good next steps — tackle in order)
1. **Real dataset adapter** — implement `app/loader.py` to read the hackathon CSV
   (anonymised F-features, target `F3924`); add a config flag to train the ML
   branch on it while keeping the synthetic graph/federation demo.
2. **Stronger ML branch** — swap the linear model for XGBoost/LightGBM + SMOTE
   for the per-bank "novel pattern" detector (keep FedAvg on a linear head, or
   use federated gradient boosting).
3. **Wire Jube for real** — bring up Jube (README §Jube), configure the five
   typologies as Activation Rules, set `JUBE_URL`, confirm `/health` shows
   `rules_engine: jube`.
4. **SHAP** — add real SHAP attributions in `app/explain.py` (optional import).
5. **Flower** — replace the in-process FedAvg with **Flower (flwr)** clients to
   show true multi-process/multi-machine federation.
6. **Self-evolving rules** — mine the trained model (RuleFit/skope-rules) to
   propose new typologies; add drift detection (River/ADWIN).
7. **Graph features into ML** — feed pagerank/community/degree from `graph.py`
   into the classifier (graph + behavioural fusion).

## Honesty notes (keep these true in the pitch)
- Data is synthetic (cleanly separable → precision looks high). The point proven
  is the **coverage gap**: federation catches what a single bank structurally
  cannot. On real F-features the precision/recall trade-off is harder — that's
  why we keep the rules layer + a cost-optimal threshold.
- The provided hackathon dataset is tabular (no edges); the graph/federation
  demo uses synthetic transactions until task #1 is done.
