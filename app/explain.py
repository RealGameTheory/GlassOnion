"""Plain-English case narrative: fuses fired-rule reasons + ML signal.

If `shap` is installed it can be wired for per-feature attributions; we keep a
deterministic, dependency-free narrative so the backend always runs.
"""
from app.data import FEATURES


def narrative(account, rule_out, decision, model_weights=None):
    bank = account.get("bankName", f"Bank {account['bank']}")
    lines = [f"Account #{account['id']} at {bank} was scored {decision['final_score']} "
             f"({decision['tier']})."]
    if rule_out["fired"]:
        lines.append("Rule-based evidence (auditable):")
        for fr in rule_out["fired"]:
            lines.append(f"  • [{fr['typology']}] {fr['reason']}.")
    else:
        lines.append("No hard typology rule fired; flagged on learned (ML) behaviour.")
    lines.append(f"ML model probability of being a mule: {decision['ml_prob']:.0%}.")
    if model_weights is not None:
        f = account["f"]
        contrib = sorted(
            [(FEATURES[i], float(model_weights[i]) * float(f[i])) for i in range(len(FEATURES))],
            key=lambda t: -t[1])[:3]
        top = ", ".join(f"{name} ({val:+.2f})" for name, val in contrib)
        lines.append(f"Top model drivers: {top}.")
    if decision.get("hard_override"):
        lines.append("Escalated to Tier 1 by a hard typology rule (e.g. structuring).")
    return "\n".join(lines)
