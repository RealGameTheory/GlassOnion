"""Score fusion: combine the transparent rule score with the ML probability.

Strategies (all defensible, used together):
  - weighted blend           final = WR*rule + WM*ml
  - hard-rule override        certain typologies escalate to Tier 1 regardless
"""
WR, WM = 0.45, 0.55
HARD = {"structuring"}                      # typologies that auto-escalate


def fuse(rule_out, ml_prob):
    final = WR * rule_out["rule_score"] + WM * float(ml_prob)
    hard = bool(set(rule_out["typologies"]) & HARD)
    if hard:
        tier = "Tier 1 — block & report"
    elif final >= 0.6:
        tier = "Tier 1 — block & report"
    elif final >= 0.35:
        tier = "Tier 2 — hold & investigate"
    elif final >= 0.18:
        tier = "Tier 3 — monitor"
    else:
        tier = "clear"
    return {"final_score": round(float(final), 3), "tier": tier,
            "ml_prob": round(float(ml_prob), 3), "rule_score": round(rule_out["rule_score"], 3),
            "hard_override": hard}
