"""
pipeline/stress_test.py

Network ablation stress testing on the healed topological graph.

Responsibilities:
    1. Identify "Gatekeeper Nodes" -- the highest-betweenness-centrality
       junctions whose removal most severely fragments the network.
    2. Simulate localized collapse (node ablation) and recompute global
       efficiency, connectivity, and travel-time multipliers.
    3. Aggregate these signals into a single 0-100 "Resilience Index".
"""

from __future__ import annotations

import numpy as np
import networkx as nx

from config import (
    GATEKEEPER_TOP_N,
    DEFAULT_TRAVEL_SPEED_KMPH,
    ABLATION_DETOUR_PENALTY_CAP,
    RESILIENCE_INDEX_WEIGHTS,
)


# ------------------------------------------------------------------------------
# Gatekeeper identification
# ------------------------------------------------------------------------------
def identify_gatekeeper_nodes(graph: nx.Graph, top_n: int = GATEKEEPER_TOP_N) -> list:
    """
    Ranks nodes by betweenness centrality and returns the top-N as
    "Gatekeeper Nodes" -- structurally critical junctions whose loss is
    expected to disproportionately impair network-wide mobility.
    """
    if graph.number_of_nodes() == 0:
        return []

    bc = nx.get_node_attributes(graph, "betweenness")
    if not bc:
        bc = nx.betweenness_centrality(graph, weight="weight", normalized=True)

    ranked = sorted(bc.items(), key=lambda kv: kv[1], reverse=True)
    gatekeepers = []
    for node, score in ranked[:top_n]:
        data = graph.nodes[node]
        gatekeepers.append({
            "node_id": node,
            "label": f"Node {node} (lat={data.get('lat', 0):.5f}, lon={data.get('lon', 0):.5f})",
            "betweenness": score,
            "degree": graph.degree[node],
            "lat": data.get("lat"),
            "lon": data.get("lon"),
        })
    return gatekeepers


# ------------------------------------------------------------------------------
# Global efficiency / connectivity metrics
# ------------------------------------------------------------------------------
def _global_efficiency(graph: nx.Graph) -> float:
    """Standard NetworkX global efficiency: average of 1/shortest_path_length over all pairs."""
    if graph.number_of_nodes() < 2:
        return 0.0
    return nx.global_efficiency(graph)


def _largest_component_fraction(graph: nx.Graph) -> float:
    if graph.number_of_nodes() == 0:
        return 0.0
    largest = max((len(c) for c in nx.connected_components(graph)), default=0)
    return largest / graph.number_of_nodes()


def _avg_travel_time_multiplier(baseline_graph: nx.Graph, ablated_graph: nx.Graph,
                                 sample_pairs: int = 40, seed: int = 7) -> float:
    """
    Estimates the average detour penalty caused by ablation: for a sample of
    origin-destination node pairs (using physical edge length as a proxy for
    distance at `DEFAULT_TRAVEL_SPEED_KMPH`), compares shortest-path travel
    time before vs. after ablation. Pairs disconnected by the ablation are
    capped at `ABLATION_DETOUR_PENALTY_CAP` to represent a "no route" penalty
    without producing infinities.
    """
    nodes = list(baseline_graph.nodes)
    if len(nodes) < 2:
        return 1.0

    rng = np.random.default_rng(seed)
    n_pairs = min(sample_pairs, len(nodes) * (len(nodes) - 1) // 2)
    if n_pairs <= 0:
        return 1.0

    multipliers = []
    attempts = 0
    while len(multipliers) < n_pairs and attempts < n_pairs * 5:
        attempts += 1
        u, v = rng.choice(nodes, size=2, replace=False)
        try:
            base_len = nx.shortest_path_length(baseline_graph, u, v, weight="weight")
        except (nx.NetworkXNoPath, nx.NodeNotFound):
            continue
        if base_len <= 0:
            continue

        if u not in ablated_graph or v not in ablated_graph:
            multipliers.append(ABLATION_DETOUR_PENALTY_CAP)
            continue

        try:
            new_len = nx.shortest_path_length(ablated_graph, u, v, weight="weight")
            multipliers.append(min(new_len / base_len, ABLATION_DETOUR_PENALTY_CAP))
        except nx.NetworkXNoPath:
            multipliers.append(ABLATION_DETOUR_PENALTY_CAP)

    return float(np.mean(multipliers)) if multipliers else 1.0


# ------------------------------------------------------------------------------
# Ablation simulation
# ------------------------------------------------------------------------------
def simulate_node_ablation(graph: nx.Graph, node_ids: list) -> dict:
    """
    Removes `node_ids` from a copy of `graph` (simulating localized collapse,
    e.g. flooding/landslide/infrastructure failure at those junctions) and
    measures the resulting impact on network performance.

    Returns a dict of pre/post metrics plus the ablated graph itself (for
    visualization).
    """
    baseline_efficiency = _global_efficiency(graph)
    baseline_connectivity = _largest_component_fraction(graph)

    ablated = graph.copy()
    valid_nodes = [n for n in node_ids if n in ablated]
    ablated.remove_nodes_from(valid_nodes)

    post_efficiency = _global_efficiency(ablated)
    post_connectivity = _largest_component_fraction(ablated)
    travel_time_multiplier = _avg_travel_time_multiplier(graph, ablated)

    efficiency_drop_pct = (
        100.0 * (baseline_efficiency - post_efficiency) / baseline_efficiency
        if baseline_efficiency > 0 else 0.0
    )
    connectivity_drop_pct = (
        100.0 * (baseline_connectivity - post_connectivity) / baseline_connectivity
        if baseline_connectivity > 0 else 0.0
    )

    return {
        "ablated_graph": ablated,
        "removed_nodes": valid_nodes,
        "baseline_efficiency": baseline_efficiency,
        "post_efficiency": post_efficiency,
        "efficiency_drop_pct": efficiency_drop_pct,
        "baseline_connectivity": baseline_connectivity,
        "post_connectivity": post_connectivity,
        "connectivity_drop_pct": connectivity_drop_pct,
        "travel_time_multiplier": travel_time_multiplier,
    }


# ------------------------------------------------------------------------------
# Resilience Index
# ------------------------------------------------------------------------------
def compute_resilience_index(graph: nx.Graph, gatekeepers: list) -> dict:
    """
    Computes a composite 0-100 Resilience Index by ablating each gatekeeper
    node individually (worst-case single-point-of-failure sweep) and
    combining:
        - efficiency_retention   : how much global efficiency survives the
                                    worst single-node ablation
        - connectivity_retention : how much of the network stays in the
                                    largest connected component
        - gatekeeper_redundancy  : how "flat" the centrality distribution is
                                    across gatekeepers (low redundancy if a
                                    single super-hub dominates)

    Returns the index plus the per-gatekeeper worst-case breakdown so the UI
    can chart it.
    """
    if graph.number_of_nodes() == 0 or not gatekeepers:
        return {
            "resilience_index": 0.0,
            "worst_case_node": None,
            "per_gatekeeper_impact": [],
        }

    baseline_efficiency = _global_efficiency(graph)
    baseline_connectivity = _largest_component_fraction(graph)

    impacts = []
    for gk in gatekeepers:
        result = simulate_node_ablation(graph, [gk["node_id"]])
        impacts.append({
            "node_id": gk["node_id"],
            "label": gk["label"],
            "efficiency_drop_pct": result["efficiency_drop_pct"],
            "connectivity_drop_pct": result["connectivity_drop_pct"],
            "travel_time_multiplier": result["travel_time_multiplier"],
            "post_efficiency": result["post_efficiency"],
            "post_connectivity": result["post_connectivity"],
        })

    worst = max(impacts, key=lambda x: x["efficiency_drop_pct"]) if impacts else None

    eff_retention = 1.0 - (worst["efficiency_drop_pct"] / 100.0 if worst else 0.0)
    eff_retention = max(0.0, min(1.0, eff_retention))

    conn_retention = 1.0 - (worst["connectivity_drop_pct"] / 100.0 if worst else 0.0)
    conn_retention = max(0.0, min(1.0, conn_retention))

    centrality_scores = np.array([gk["betweenness"] for gk in gatekeepers])
    if centrality_scores.sum() > 0:
        normalized = centrality_scores / centrality_scores.sum()
        entropy = -np.sum(normalized * np.log(normalized + 1e-12))
        max_entropy = np.log(len(normalized)) if len(normalized) > 1 else 1.0
        redundancy = entropy / max_entropy if max_entropy > 0 else 1.0
    else:
        redundancy = 1.0

    weights = RESILIENCE_INDEX_WEIGHTS
    composite = (
        weights["efficiency_retention"] * eff_retention +
        weights["connectivity_retention"] * conn_retention +
        weights["gatekeeper_redundancy"] * redundancy
    )
    resilience_index = round(100 * composite, 1)

    return {
        "resilience_index": resilience_index,
        "worst_case_node": worst,
        "per_gatekeeper_impact": impacts,
        "baseline_efficiency": baseline_efficiency,
        "baseline_connectivity": baseline_connectivity,
        "gatekeeper_redundancy": round(redundancy, 3),
    }


def compute_network_diagnostics(graph: nx.Graph, resilience: dict | None = None) -> dict:
    """Calculates graph resilience diagnostics shown in the topology tab."""
    if graph.number_of_nodes() == 0:
        return {
            "max_betweenness": 0.0,
            "avg_betweenness": 0.0,
            "bridge_count": 0,
            "bridge_ratio": 0.0,
            "articulation_point_count": 0,
            "single_point_failure": False,
            "shortest_path_importance": 1.0,
            "baseline_efficiency": 0.0,
            "post_efficiency": 0.0,
            "efficiency_drop_pct": 0.0,
            "connectivity_ratio": 0.0,
            "average_shortest_path_increase_pct": 0.0,
            "resilience_index": 0.0,
            "criticality_score": 0.0,
        }

    betweenness = nx.get_node_attributes(graph, "betweenness")
    if not betweenness:
        betweenness = nx.betweenness_centrality(graph, weight="weight", normalized=True)

    bridges = list(nx.bridges(graph)) if graph.number_of_edges() else []
    articulation_points = list(nx.articulation_points(graph))

    resilience = resilience or {}
    baseline_efficiency = resilience.get("baseline_efficiency", _global_efficiency(graph))
    baseline_connectivity = resilience.get(
        "baseline_connectivity", _largest_component_fraction(graph)
    )
    worst = resilience.get("worst_case_node") or {}

    efficiency_drop_pct = float(worst.get("efficiency_drop_pct", 0.0))
    connectivity_drop_pct = float(worst.get("connectivity_drop_pct", 0.0))
    shortest_path_importance = float(worst.get("travel_time_multiplier", 1.0))

    post_efficiency = float(
        worst.get(
            "post_efficiency",
            baseline_efficiency * max(0.0, 1.0 - efficiency_drop_pct / 100.0),
        )
    )
    post_connectivity = float(
        worst.get(
            "post_connectivity",
            baseline_connectivity * max(0.0, 1.0 - connectivity_drop_pct / 100.0),
        )
    )

    bridge_ratio = len(bridges) / graph.number_of_edges() if graph.number_of_edges() else 0.0
    articulation_ratio = (
        len(articulation_points) / graph.number_of_nodes()
        if graph.number_of_nodes()
        else 0.0
    )
    connectivity_ratio = (
        post_connectivity / baseline_connectivity if baseline_connectivity > 0 else 0.0
    )
    shortest_path_increase_pct = max(0.0, (shortest_path_importance - 1.0) * 100.0)

    max_betweenness = max(betweenness.values(), default=0.0)
    avg_betweenness = float(np.mean(list(betweenness.values()))) if betweenness else 0.0

    criticality_score = 100.0 * (
        0.30 * max_betweenness
        + 0.20 * bridge_ratio
        + 0.20 * articulation_ratio
        + 0.20 * min(1.0, efficiency_drop_pct / 100.0)
        + 0.10 * min(1.0, shortest_path_increase_pct / 100.0)
    )
    criticality_score = round(min(100.0, criticality_score), 1)

    single_point_failure = (
        efficiency_drop_pct >= 15.0
        or connectivity_drop_pct >= 15.0
        or shortest_path_increase_pct >= 25.0
        or len(articulation_points) > 0
    )

    return {
        "max_betweenness": max_betweenness,
        "avg_betweenness": avg_betweenness,
        "bridge_count": len(bridges),
        "bridge_ratio": bridge_ratio,
        "articulation_point_count": len(articulation_points),
        "single_point_failure": single_point_failure,
        "shortest_path_importance": shortest_path_importance,
        "baseline_efficiency": baseline_efficiency,
        "post_efficiency": post_efficiency,
        "efficiency_drop_pct": efficiency_drop_pct,
        "connectivity_ratio": connectivity_ratio,
        "average_shortest_path_increase_pct": shortest_path_increase_pct,
        "resilience_index": float(resilience.get("resilience_index", 0.0)),
        "criticality_score": criticality_score,
    }
