"""Glass Onion backend — FastAPI.

Run:  uvicorn app.main:app --reload --port 8000
Open: http://localhost:8000  (dashboard with the live money-flow graph)
API docs: http://localhost:8000/docs
"""
import os
import numpy as np
from functools import lru_cache
from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse, FileResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from app import data, ml, rules as rules_mod, fusion, explain, report, graph as graph_mod
from app import jube_client

MULE_VALUE_LAKH = float(os.getenv("MULE_VALUE_LAKH", "3.5"))

app = FastAPI(title="Glass Onion — Federated Mule Detection", version="0.1.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

STATE = {}


def rebuild(seed: int = 2026):
    accts, ring_ids, txns = data.generate(seed)
    trXY = data.banks_Xy(accts, test=False)
    local = [ml.train_lr(X, y, 400, 0.8) for (X, y) in trXY]
    STATE.update(seed=seed, accts=accts, ring_ids=ring_ids, txns=txns, trXY=trXY, local=local)
    _fed_cache.cache_clear()


@lru_cache(maxsize=32)
def _fed(rounds: int):
    return ml.fedavg(STATE["trXY"], rounds=rounds)


_fed_cache = _fed


def silo_score(a):
    return float(ml.predict(STATE["local"][a["bank"]], a["f"][None, :])[0])


def fed_score(a, rounds=8):
    return float(ml.predict(_fed(rounds), a["f"][None, :])[0])


def scorer(mode, rounds):
    return (lambda a: silo_score(a)) if mode == "silo" else (lambda a: fed_score(a, rounds))


rebuild()


@app.get("/health")
def health():
    return {"status": "ok", "accounts": len(STATE["accts"]), "transactions": len(STATE["txns"]),
            "rules_engine": jube_client.evaluate(STATE["accts"][0]).get("engine")}


@app.get("/api/compare")
def compare(rounds: int = 8):
    accts = STATE["accts"]
    Xte, yte, rows = data.split_Xy(accts, test=True)
    sS = np.array([silo_score(r) for r in rows])
    fS = ml.predict(_fed(rounds), Xte)
    mS, mF = ml.metrics(yte, sS), ml.metrics(yte, fS)
    ring_rows = [r for r in rows if r["ring"]]
    rs = int(sum(silo_score(r) >= 0.5 for r in ring_rows))
    rf = int(sum(fed_score(r, rounds) >= 0.5 for r in ring_rows))
    extra = max(0, mF["TP"] - mS["TP"])
    return {"n_test": len(rows), "total_mules": int(yte.sum()), "rounds": rounds,
            "siloed": mS, "federated": mF, "extra_mules_caught": extra,
            "ring": {"total": len(ring_rows), "siloed": rs, "federated": rf},
            "fraud_intercepted_lakh": round(extra * MULE_VALUE_LAKH, 1)}


@app.get("/api/graph")
def get_graph(mode: str = "fed", rounds: int = 8):
    return graph_mod.display_payload(STATE["accts"], STATE["txns"], scorer(mode, rounds))


@app.get("/api/accounts")
def accounts(mode: str = "fed", rounds: int = 8):
    out = []
    for a in STATE["accts"]:
        if not a["test"]:
            continue
        out.append({"id": a["id"], "bank": data.BANKS[a["bank"]]["name"], "is_mule": int(a["label"]),
                    "ring": bool(a["ring"]), "score": round(scorer(mode, rounds)(a), 3)})
    return sorted(out, key=lambda r: -r["score"])


def _detail(a, rounds):
    a = {**a, "bankName": data.BANKS[a["bank"]]["name"]}
    rule_out = jube_client.evaluate(a)
    ml_prob = fed_score(a, rounds)
    decision = fusion.fuse(rule_out, ml_prob)
    narr = explain.narrative(a, rule_out, decision, model_weights=_fed(rounds))
    return a, rule_out, decision, narr


@app.get("/api/account/{acct_id}")
def account_detail(acct_id: int, rounds: int = 8):
    a = next((x for x in STATE["accts"] if x["id"] == acct_id), None)
    if a is None:
        raise HTTPException(404, "account not found")
    a, rule_out, decision, narr = _detail(a, rounds)
    return {"id": acct_id, "bank": a["bankName"], "features": dict(zip(data.FEATURES, [round(float(v), 3) for v in a["f"]])),
            "rules": rule_out, "decision": decision, "narrative": narr}


@app.get("/api/str/{acct_id}")
def str_report(acct_id: int, rounds: int = 8):
    a = next((x for x in STATE["accts"] if x["id"] == acct_id), None)
    if a is None:
        raise HTTPException(404, "account not found")
    a, rule_out, decision, narr = _detail(a, rounds)
    payload = graph_mod.display_payload(STATE["accts"], STATE["txns"], scorer("fed", rounds))
    ring_info = next((r for r in payload["rings"] if acct_id in r["accounts"]), None)
    pdf = report.build_str_pdf(a, rule_out, decision, narr, ring_info)
    return StreamingResponse(pdf, media_type="application/pdf",
                             headers={"Content-Disposition": f'inline; filename="STR_account_{acct_id}.pdf"'})


class ScoreIn(BaseModel):
    velocity: float = 0.1; fan_out: float = 0.1; night_ratio: float = 0.1
    dormancy_burst: float = 0.1; round_amount: float = 0.1; out_in_ratio: float = 0.1
    bank: int = 0; rounds: int = 8


@app.post("/api/score")
def score(inp: ScoreIn):
    a = {"id": -1, "bank": inp.bank, "ring": False, "label": 0,
         "f": np.array([inp.velocity, inp.fan_out, inp.night_ratio, inp.dormancy_burst,
                        inp.round_amount, inp.out_in_ratio])}
    a, rule_out, decision, narr = _detail(a, inp.rounds)
    return {"decision": decision, "rules": rule_out, "narrative": narr}


@app.post("/api/regenerate")
def regenerate(seed: int = 0):
    import random
    rebuild(seed or random.randint(1, 10 ** 6))
    return {"status": "ok", "seed": STATE["seed"]}


_FRONTEND = os.path.join(os.path.dirname(__file__), "..", "frontend", "index.html")


@app.get("/")
def index():
    if os.path.exists(_FRONTEND):
        return FileResponse(_FRONTEND)
    return JSONResponse({"msg": "Glass Onion API running. See /docs"})
