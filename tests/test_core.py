import numpy as np
from app import data, ml, graph as G, rules
from app.main import app, STATE, scorer
from fastapi.testclient import TestClient

c = TestClient(app)

def test_federation_beats_siloed():
    accts = STATE["accts"]; Xte, yte, rows = data.split_Xy(accts, test=True)
    sS = np.array([scorer("silo", 8)(r) for r in rows])
    fS = ml.predict(ml.fedavg(STATE["trXY"], rounds=8), Xte)
    assert ml.metrics(yte, fS)["recall"] > ml.metrics(yte, sS)["recall"] + 0.3

def test_ring_is_a_cycle_across_banks():
    payload = G.display_payload(STATE["accts"], STATE["txns"], scorer("fed", 8))
    assert any(len(r["banks"]) >= 2 and r["size"] >= 3 for r in payload["rings"])

def test_rules_fire_on_clear_mule():
    out = rules.evaluate([0.8, 0.8, 0.1, 0.1, 0.1, 0.8])
    assert out["rule_score"] > 0 and out["fired"]

def test_endpoints_ok():
    assert c.get("/health").status_code == 200
    assert c.get("/api/compare").status_code == 200
    assert c.get("/api/graph").status_code == 200
    rid = STATE["ring_ids"][0]
    assert c.get(f"/api/account/{rid}").status_code == 200
    assert c.get(f"/api/str/{rid}").headers["content-type"] == "application/pdf"
