# 🧅 Glass Onion — Federated Mule-Account Detection
**Team Neos · PSB Cybersecurity, Fraud & AI Hackathon 2026 (Bank of India × IIT Hyderabad) · Problem Statement #2**

> The mule detector that gets smarter **across banks** — sharing model weights, **never customer data**.

A mule ring is split across banks, so each bank sees a fragment and misses it.
Every other approach trains **one model on one bank's data**. Glass Onion trains
**across banks with federated learning**, detecting coordinated rings invisible
to any single institution — by *information*, not tuning.

## Why it stands out (the novelty)
1. **Federated, privacy-preserving cross-bank detection** — FedAvg over per-bank
   models; only weights cross boundaries. In the demo, siloed banks catch ~26% of
   mules; federated catches ~93%, surfacing a cross-bank ring that was 0/5 → ~3-4/5.
   This is the privacy-preserving form of the direction the **I4C–RBIH MoU (May 2026)**
   already points to — extending single-bank tools like RBIH's MuleHunter.AI across banks.
2. **Hybrid rules + ML** — a transparent typology rules engine (Jube) runs
   alongside the model; scores fuse with a hard-rule override.
3. **Decision-grade output** — risk tiers + a regulator-ready **STR PDF** with
   auditable, plain-English grounds for suspicion.

## Quickstart
```bash
pip install -r requirements.txt
uvicorn app.main:app --reload --port 8000
```
- Dashboard: <http://localhost:8000> — toggle **Banks alone ⟷ Federated**, drag
  the **rounds** slider, click any node for its case file + STR.
- API docs: <http://localhost:8000/docs> · Tests: `pytest -q`

## The demo (40 seconds that wins the room)
1. Start in **Banks alone** — red hollow nodes + a dim, broken ring.
2. Switch to **Federated** — the ring lights up (amber cycle), recall jumps.
3. Click a ring node → read the plain-English case file → **Generate STR**.
4. Drag **rounds** 1→8 — recall climbs as banks collaborate. Privacy card: **0 records shared**.

## Jube (rules engine) — optional, recommended
Glass Onion uses **Jube** (open-source AML/fraud transaction monitoring) for the
rules layer. It runs from its own repo:
```bash
git clone https://github.com/jube-home/aml-fraud-transaction-monitoring.git jube
cd jube
export DockerComposePostgresPassword="ChangeMe" DockerComposeJWTKey="ChangeMeLong"
docker compose up        # Jube UI/API on http://localhost:5001
```
In the Jube UI configure an Entity Model + the five typologies as Activation
Rules, then set `JUBE_URL` (and `JUBE_TOKEN`) in `.env`. Until then the backend
uses the built-in Python rules engine automatically. *(Tazama can be swapped in
via the same adapter shape in `app/jube_client.py`.)*

## Data note (read before pitching)
The official dataset is anonymised **tabular** F-features (target `F3924`) with no
transaction edges, so the graph + federation demo runs on a **synthetic** multi-bank
transaction generator (`app/data.py`) with a planted cross-bank ring. The classifier
can train on the real CSV via the `app/loader.py` adapter (see CLAUDE.md task #1).
Synthetic data is cleanly separable, so precision reads high — the result we claim
is the **coverage gap** federation closes.

## License / references
Reference papers and tools are listed in the submission deck. Built on open-source:
FastAPI, scikit-learn, NetworkX, python-louvain, ReportLab, vis-network, Jube.
