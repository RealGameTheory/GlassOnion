"""Transparent rules engine (Tazama/Jube-style typologies).

Each rule is a self-contained, explainable check over an account's features.
Feature index map: 0 velocity, 1 fan_out, 2 night_ratio, 3 dormancy_burst,
4 round_amount, 5 out_in_ratio. Rules fire with a weight and a plain-English
reason; reasons feed the case file and STR. In production these same typologies
are configured in Jube (see app/jube_client.py) for live, auditable scoring.
"""

def _r(name, typ, w, cond, reason):
    return dict(name=name, typology=typ, weight=w, cond=cond, reason=reason)

RULES = [
    _r("rapid_in_out", "layering", 0.30,
       lambda f: f[5] > 0.45 and f[0] > 0.40,
       lambda f: f"{f[5]*100:.0f}% of inflow forwarded out almost immediately"),
    _r("high_fan_out", "distribution", 0.25,
       lambda f: f[1] > 0.50,
       lambda f: "funds split across many unique counterparties (high fan-out)"),
    _r("structuring", "structuring", 0.25,
       lambda f: f[4] > 0.45 and f[0] > 0.35,
       lambda f: "repeated round-value transfers just under reporting thresholds"),
    _r("dormancy_burst", "dormant_mule", 0.22,
       lambda f: f[3] > 0.50,
       lambda f: "long-dormant account with a sudden burst of throughput"),
    _r("night_activity", "transit", 0.18,
       lambda f: f[2] > 0.50,
       lambda f: "majority of activity concentrated in odd/overnight hours"),
]


def evaluate(features):
    fired, reasons, score = [], [], 0.0
    for r in RULES:
        try:
            if r["cond"](features):
                fired.append({"name": r["name"], "typology": r["typology"], "weight": r["weight"],
                              "reason": r["reason"](features)})
                reasons.append(r["reason"](features)); score += r["weight"]
        except Exception:
            pass
    return {"rule_score": min(score, 1.0), "fired": fired, "reasons": reasons,
            "typologies": sorted({x["typology"] for x in fired})}
