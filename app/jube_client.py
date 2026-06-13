"""Optional integration with a running Jube instance (the chosen rules engine).

Jube (https://github.com/jube-home/aml-fraud-transaction-monitoring) is brought
up via its own docker-compose (API+UI on :5001). Configure an Entity Model and
Activation Rules in the Jube UI, then point JUBE_URL / JUBE_MODEL at the invoke
endpoint. We POST the account payload and map activated rules into the same
structure app/rules.py returns, so fusion code is identical either way.

If Jube is not configured or unreachable, we transparently fall back to the
local Python rules engine — so the backend always runs. (Tazama can be swapped
here instead; same adapter shape.)
"""
import os
import requests
from app import rules

JUBE_URL = os.getenv("JUBE_URL", "")          # e.g. http://localhost:5001/api/invoke/EntityModel/<guid>
JUBE_TOKEN = os.getenv("JUBE_TOKEN", "")
TIMEOUT = float(os.getenv("JUBE_TIMEOUT", "2.0"))


def _to_jube_payload(account):
    f = account["f"]
    return {
        "AccountId": str(account["id"]),
        "Velocity": float(f[0]), "FanOut": float(f[1]), "NightRatio": float(f[2]),
        "DormancyBurst": float(f[3]), "RoundAmount": float(f[4]), "OutInRatio": float(f[5]),
    }


def evaluate(account):
    """Return the same shape as rules.evaluate(); use Jube if configured, else local."""
    if not JUBE_URL:
        return {**rules.evaluate(account["f"]), "engine": "local"}
    try:
        headers = {"Content-Type": "application/json"}
        if JUBE_TOKEN:
            headers["Authorization"] = f"Bearer {JUBE_TOKEN}"
        r = requests.post(JUBE_URL, json=_to_jube_payload(account), headers=headers, timeout=TIMEOUT)
        r.raise_for_status()
        data = r.json()
        # Jube returns activation rules; map them. Field names depend on your model config.
        activated = data.get("ResponseElevation", data.get("ActivationRuleActivations", []))
        fired, score = [], 0.0
        for a in (activated or []):
            name = a.get("Name") or a.get("ActivationRuleName") or "jube_rule"
            w = float(a.get("Weight", 0.2))
            fired.append({"name": name, "typology": a.get("Typology", "jube"),
                          "weight": w, "reason": a.get("Reason", f"Jube rule '{name}' activated")})
            score += w
        return {"rule_score": min(score, 1.0), "fired": fired,
                "reasons": [x["reason"] for x in fired],
                "typologies": sorted({x["typology"] for x in fired}), "engine": "jube"}
    except Exception as e:
        return {**rules.evaluate(account["f"]), "engine": f"local (jube unreachable: {e.__class__.__name__})"}
