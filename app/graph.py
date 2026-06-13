"""Real money-flow graph: NetworkX + Louvain communities + ring detection.

Builds a directed transaction graph, computes centrality, detects communities
(Louvain), and surfaces cross-bank rings via cycle/component search over the
accounts the model flags. Also exports a layout for the dashboard and renders a
PNG preview.
"""
import networkx as nx
from app.data import BANKS, TYPLABEL

try:
    import community as community_louvain   # python-louvain
    _HAS_LOUVAIN = True
except Exception:
    _HAS_LOUVAIN = False

BANK_COLORS = ["#22D3EE", "#2DD4BF", "#FBBF24", "#A78BFA"]


def build_graph(accts, txns):
    G = nx.DiGraph()
    for a in accts:
        G.add_node(a["id"], bank=a["bank"], label=int(a["label"]),
                   ring=bool(a["ring"]), typ=a["typ"])
    for t in txns:
        if G.has_edge(t["src"], t["dst"]):
            G[t["src"]][t["dst"]]["amount"] += t["amount"]
        else:
            G.add_edge(t["src"], t["dst"], amount=t["amount"],
                       cross=bool(t.get("cross")), ring=bool(t.get("ring")))
    return G


def analyse(G):
    und = G.to_undirected()
    pr = nx.pagerank(G) if G.number_of_edges() else {n: 0 for n in G}
    if _HAS_LOUVAIN and und.number_of_edges():
        comm = community_louvain.best_partition(und)
    else:
        comm = {n: i for i, cc in enumerate(nx.connected_components(und)) for n in cc}
    nx.set_node_attributes(G, pr, "pagerank")
    nx.set_node_attributes(G, comm, "community")
    return G


def detect_rings(G, candidate_ids, cap=200):
    """A laundering ring is a *cycle* of fund flow across banks — not just any
    connected group. We search for directed simple cycles (len>=3) among the
    candidate accounts that span >=2 banks. Random fan-out edges are acyclic, so
    this surfaces genuine rings and ignores noise."""
    sub = G.subgraph(candidate_ids)
    rings, seen, n = [], set(), 0
    try:
        for cyc in nx.simple_cycles(sub):
            n += 1
            if n > cap:
                break
            if len(cyc) < 3:
                continue
            banks = {G.nodes[v]["bank"] for v in cyc}
            if len(banks) < 2:
                continue
            key = frozenset(cyc)
            if key in seen:
                continue
            seen.add(key)
            rings.append({"accounts": sorted(cyc), "banks": sorted(banks), "size": len(cyc)})
    except Exception:
        pass
    rings.sort(key=lambda r: (-len(r["banks"]), -r["size"]))
    return rings[:5]


def display_payload(accts, txns, score_of, threshold=0.5):
    """Curated, legible subgraph for the dashboard: the ring + a small sample of
    other caught mules (with a couple of their hops) + a few legit accounts."""
    G = analyse(build_graph(accts, txns))
    by_id = {a["id"]: a for a in accts}
    score = {a["id"]: float(score_of(a)) for a in accts}
    ring_set = {a["id"] for a in accts if a["ring"]}
    keep = set(ring_set)
    caught = [a["id"] for a in accts if a["label"] == 1 and not a["ring"] and score[a["id"]] >= threshold]
    for m in caught[:8]:
        keep.add(m)
        for t in list(G.successors(m))[:2]:
            keep.add(t)
    keep.update([a["id"] for a in accts if a["label"] == 0][:6])
    H = G.subgraph(keep)
    pos = nx.spring_layout(H.to_undirected(), seed=7, k=1.15)
    flagged = {i for i in keep if score.get(i, 0) >= threshold}
    rings = detect_rings(G, flagged | ring_set)
    ring_accounts = set().union(*[set(r["accounts"]) for r in rings]) if rings else set(ring_set)
    nodes = []
    for n in H.nodes():
        a = by_id[n]
        nodes.append(dict(
            id=n, bank=a["bank"], bankName=BANKS[a["bank"]]["name"],
            label=int(a["label"]), ring=bool(a["ring"]),
            typ=TYPLABEL.get(a["typ"], a["typ"] or "legit"),
            detected=bool(score.get(n, 0) >= threshold), score=round(score.get(n, 0), 3),
            inRing=n in ring_accounts,
            x=round(float(pos[n][0]), 4), y=round(float(pos[n][1]), 4),
            color=BANK_COLORS[a["bank"]]))
    edges = [dict(src=u, dst=v, amount=int(d["amount"]),
                  cross=bool(d.get("cross")), ring=bool(d.get("ring")))
             for u, v, d in H.edges(data=True)]
    return dict(nodes=nodes, edges=edges, rings=rings)


def render_png(path, accts, txns, score_of, threshold=0.5):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    payload = display_payload(accts, txns, score_of, threshold)
    pos = {n["id"]: (n["x"], n["y"]) for n in payload["nodes"]}
    fig, ax = plt.subplots(figsize=(11, 7.2)); fig.patch.set_facecolor("#0B142E"); ax.set_facecolor("#0B142E")
    for e in payload["edges"]:
        if e["src"] in pos and e["dst"] in pos:
            x1, y1 = pos[e["src"]]; x2, y2 = pos[e["dst"]]
            col = "#FBBF24" if e["ring"] else ("#3a4f86" if not e["cross"] else "#5774c0")
            ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                        arrowprops=dict(arrowstyle="-|>", color=col, lw=2 if e["ring"] else 0.7,
                                        alpha=0.95 if e["ring"] else 0.5, shrinkA=7, shrinkB=7))
    for n in payload["nodes"]:
        x, y = pos[n["id"]]
        if n["label"] == 0:
            ax.scatter(x, y, s=70, c="#5C6E9C", zorder=3, edgecolors="none")
        elif n["inRing"]:
            ax.scatter(x, y, s=230, marker="D", c=("#22D3EE" if n["detected"] else "none"),
                       edgecolors=("#22D3EE" if n["detected"] else "#F87171"), linewidths=2.4, zorder=5)
        else:
            ax.scatter(x, y, s=150, c=("#2DD4BF" if n["detected"] else "none"),
                       edgecolors=("#2DD4BF" if n["detected"] else "#F87171"), linewidths=2.2, zorder=4)
    # legend + bank key
    from matplotlib.lines import Line2D
    leg = [Line2D([0],[0],marker='o',color='w',label='legit',markerfacecolor='#5C6E9C',markersize=9,lw=0),
           Line2D([0],[0],marker='o',color='w',label='mule caught',markerfacecolor='#2DD4BF',markersize=10,lw=0),
           Line2D([0],[0],marker='o',color='w',label='mule missed',markerfacecolor='none',markeredgecolor='#F87171',markersize=10,lw=0),
           Line2D([0],[0],marker='D',color='w',label='cross-bank ring',markerfacecolor='#22D3EE',markersize=10,lw=0)]
    lg = ax.legend(handles=leg, loc="lower left", facecolor="#14224A", edgecolor="#2A3C70", labelcolor="#EAF0FB", fontsize=10)
    nrings = len(payload["rings"])
    ax.set_title(f"Glass Onion — money-flow network  ·  {nrings} cross-bank ring(s) surfaced",
                 color="#EAF0FB", fontsize=15, fontweight="bold", pad=14)
    ax.axis("off"); plt.tight_layout(); plt.savefig(path, dpi=130, facecolor=fig.get_facecolor()); plt.close()
    return path, payload["rings"]
