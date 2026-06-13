"""Synthetic multi-bank dataset generator for Glass Onion.

Produces (a) per-account behavioural features and (b) a transaction edge list,
with a planted CROSS-BANK mule ring. This lets us demonstrate the federated
detection story AND a real money-flow graph.

NOTE: the official hackathon dataset is anonymised *tabular* F-features
(target = F3924) with no transaction edges. Use app/loader.py to plug that CSV
into the classifier. This synthetic generator exists so the graph + federated
demo has relational data to work with. It is clearly labelled synthetic.
"""
import numpy as np

NF = 6
FEATURES = ["velocity", "fan_out", "night_ratio", "dormancy_burst", "round_amount", "out_in_ratio"]
TYP = {"fanout": [0, 1], "dormancy": [3, 5], "structuring": [4, 0], "nighttransit": [2, 5]}
TN = list(TYP)
TYPLABEL = {"fanout": "fan-out", "dormancy": "dormancy-burst",
            "structuring": "structuring", "nighttransit": "night-transit"}

# Each bank mostly trains on the ONE typology it sees most (non-IID) -> a bank
# alone is blind to typologies common at other banks. Federation fixes this.
BANKS = [
    {"name": "Bank A", "main": "fanout",       "trL": 18, "trM": 9, "teL": 8, "teM": 6},
    {"name": "Bank B", "main": "dormancy",     "trL": 16, "trM": 8, "teL": 7, "teM": 6},
    {"name": "Bank C", "main": "structuring",  "trL": 14, "trM": 7, "teL": 6, "teM": 5},
    {"name": "Bank D", "main": "nighttransit", "trL": 12, "trM": 6, "teL": 6, "teM": 5},
]


def _acct_features(rng, typ=None, ring_elev=None):
    f = 0.06 + 0.10 * rng.random(NF)
    if ring_elev is not None:                      # borderline ring node: off-typology, moderate
        for i in ring_elev:
            f[i] = 0.52 + 0.12 * rng.random()
        return f, 1
    if typ is not None:                            # clear mule of a given typology
        for i in TYP[typ]:
            f[i] = 0.64 + 0.28 * rng.random()
        return f, 1
    return f, 0                                    # legit


def generate(seed=2026):
    rng = np.random.default_rng(seed)
    accts, _id = [], 0
    for bi, b in enumerate(BANKS):
        for _ in range(b["trL"]):
            f, l = _acct_features(rng);            accts.append(dict(id=_id, bank=bi, f=f, label=l, typ=None,      ring=False, test=False)); _id += 1
        for _ in range(b["trM"]):
            f, l = _acct_features(rng, b["main"]); accts.append(dict(id=_id, bank=bi, f=f, label=l, typ=b["main"], ring=False, test=False)); _id += 1
        for _ in range(b["teL"]):
            f, l = _acct_features(rng);            accts.append(dict(id=_id, bank=bi, f=f, label=l, typ=None,      ring=False, test=True));  _id += 1
        for k in range(b["teM"]):
            t = TN[k % 4]; f, l = _acct_features(rng, t); accts.append(dict(id=_id, bank=bi, f=f, label=l, typ=t,  ring=False, test=True));  _id += 1
    # planted cross-bank ring (each node looks like a DIFFERENT bank's typology)
    plan = [(0, [2, 3]), (1, [0, 2]), (2, [2, 5]), (3, [0, 1]), (0, [4, 5])]
    ring_ids = []
    for bk, e in plan:
        f, l = _acct_features(rng, ring_elev=e)
        accts.append(dict(id=_id, bank=bk, f=f, label=1, typ="ring", ring=True, test=True))
        ring_ids.append(_id); _id += 1
    txns = _generate_txns(rng, accts, ring_ids)
    return accts, ring_ids, txns


def _generate_txns(rng, accts, ring_ids):
    txns, ids = [], [a["id"] for a in accts]
    bank_of = {a["id"]: a["bank"] for a in accts}
    base = round(float(80000 + 40000 * rng.random()))
    for i in range(len(ring_ids)):                 # the ring = a cash cycle across banks
        s, t = ring_ids[i], ring_ids[(i + 1) % len(ring_ids)]
        txns.append(dict(src=s, dst=t, amount=round(base * (0.9 + 0.2 * rng.random())),
                         cross=bank_of[s] != bank_of[t], ring=True))
    for a in accts:                                # mule behavioural edges
        if a["label"] == 1 and not a["ring"]:
            if a["typ"] in ("fanout", "structuring"):
                for _ in range(int(rng.integers(3, 7))):
                    t = int(rng.choice(ids))
                    if t != a["id"]:
                        txns.append(dict(src=a["id"], dst=t, amount=round(float(5000 + 20000 * rng.random())),
                                         cross=bank_of[a["id"]] != bank_of[t], ring=False))
            else:
                src = int(rng.choice(ids)); t = int(rng.choice(ids))
                txns.append(dict(src=src, dst=a["id"], amount=round(float(60000 + 50000 * rng.random())),
                                 cross=bank_of[src] != a["bank"], ring=False))
                txns.append(dict(src=a["id"], dst=t, amount=round(float(55000 + 50000 * rng.random())),
                                 cross=a["bank"] != bank_of[t], ring=False))
    for a in accts:                                # sparse legit traffic
        if a["label"] == 0 and rng.random() < 0.45:
            t = int(rng.choice(ids))
            if t != a["id"]:
                txns.append(dict(src=a["id"], dst=t, amount=round(float(500 + 8000 * rng.random())),
                                 cross=bank_of[a["id"]] != bank_of[t], ring=False))
    return txns


def banks_Xy(accts, test=False):
    """Return [(X, y)] per bank for the given split."""
    out = []
    for bi in range(len(BANKS)):
        rows = [a for a in accts if a["bank"] == bi and a["test"] == test]
        X = np.array([a["f"] for a in rows]) if rows else np.empty((0, NF))
        y = np.array([a["label"] for a in rows]) if rows else np.empty((0,))
        out.append((X, y))
    return out


def split_Xy(accts, test=False):
    rows = [a for a in accts if a["test"] == test]
    X = np.array([a["f"] for a in rows]); y = np.array([a["label"] for a in rows])
    return X, y, rows
