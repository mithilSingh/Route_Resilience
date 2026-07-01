"""
pipeline/topology.py

Stage 2 of the backend pipeline: Graph-Theoretic Topological Healing.

Converts the (possibly fragmented, occlusion-damaged) binary road mask
produced by the segmentation stage into a clean, *connected* spatial graph:

    1. Skeletonize the binary mask to a 1-pixel-wide centerline network.
    2. Vectorize the skeleton into a NetworkX graph (nodes = pixel junctions
       / endpoints, edges = centerline segments).
    3. Identify "dangling" endpoints (stubs) created by occlusion gaps.
    4. Heal the topology by bridging compatible stub pairs (within a max
       distance and angular-deviation tolerance) with synthetic edges,
       restoring full network connectivity.
    5. Compute edge-level Betweenness Centrality for downstream
       visualization and Gatekeeper Node identification.
"""

from __future__ import annotations

import itertools
import numpy as np
import networkx as nx
from skimage.morphology import skeletonize

from config import (
    SKELETONIZE_METHOD,
    GAP_HEALING_MAX_DIST_PX,
    GAP_HEALING_MAX_ANGLE_DEG,
    MIN_COMPONENT_LENGTH_PX,
)
from pipeline.imagery import pixel_to_geo


# ------------------------------------------------------------------------------
# Step 1-2: Raster -> Graph
# ------------------------------------------------------------------------------
def _neighbors8(r: int, c: int):
    for dr in (-1, 0, 1):
        for dc in (-1, 0, 1):
            if dr == 0 and dc == 0:
                continue
            yield r + dr, c + dc


def skeleton_to_graph(skeleton: np.ndarray) -> nx.Graph:
    """
    Converts a binary skeleton image into a NetworkX graph where every
    foreground pixel is a node, connected to its 8-neighborhood foreground
    pixels. This pixel-level graph is later simplified to junction/endpoint
    nodes for efficient analysis.
    """
    g = nx.Graph()
    rows, cols = np.nonzero(skeleton)
    pixel_set = set(zip(rows.tolist(), cols.tolist()))

    for r, c in pixel_set:
        g.add_node((r, c))
        for nr, nc in _neighbors8(r, c):
            if (nr, nc) in pixel_set:
                dist = np.hypot(nr - r, nc - c)
                g.add_edge((r, c), (nr, nc), weight=dist)

    return g


def simplify_to_topology_graph(pixel_graph: nx.Graph) -> nx.Graph:
    """
    Reduces a dense pixel-adjacency graph down to a topological graph whose
    nodes are only junctions (degree >= 3) and endpoints (degree == 1),
    connected by edges whose weight is the cumulative centerline length of
    the simplified pixel chain between them. This produces a graph suitable
    for routing / centrality analysis (analogous to OSMnx-style simplified
    street graphs).
    """
    topo = nx.Graph()
    keep_nodes = {n for n in pixel_graph.nodes if pixel_graph.degree[n] != 2}

    visited_edges = set()
    for start in keep_nodes:
        for neighbor in pixel_graph.neighbors(start):
            edge_key = frozenset((start, neighbor))
            if edge_key in visited_edges:
                continue

            path = [start, neighbor]
            visited_edges.add(edge_key)
            prev, curr = start, neighbor

            # Walk along degree-2 chain until hitting another junction/endpoint
            while curr not in keep_nodes:
                nbrs = [n for n in pixel_graph.neighbors(curr) if n != prev]
                if not nbrs:
                    break
                nxt = nbrs[0]
                step_key = frozenset((curr, nxt))
                if step_key in visited_edges:
                    break
                visited_edges.add(step_key)
                path.append(nxt)
                prev, curr = curr, nxt

            if curr in keep_nodes and curr != start:
                length = sum(
                    np.hypot(path[i + 1][0] - path[i][0], path[i + 1][1] - path[i][1])
                    for i in range(len(path) - 1)
                )
                topo.add_node(start, pixel=start)
                topo.add_node(curr, pixel=curr)
                topo.add_edge(start, curr, weight=length, geometry=path, healed=False)

    return topo


# ------------------------------------------------------------------------------
# Step 3-4: Gap detection & healing
# ------------------------------------------------------------------------------
def _endpoint_direction(topo: nx.Graph, node) -> np.ndarray:
    """Approximates the local heading vector at a degree-1 endpoint node."""
    if topo.degree[node] != 1:
        return np.array([0.0, 0.0])
    neighbor = next(iter(topo.neighbors(node)))
    geom = topo.edges[node, neighbor].get("geometry", [node, neighbor])
    # use a few pixels back along the path to estimate direction robustly
    ref_idx = min(5, len(geom) - 1)
    far_point = geom[ref_idx] if geom[0] == node else geom[-1 - ref_idx]
    vec = np.array(node, dtype=float) - np.array(far_point, dtype=float)
    norm = np.linalg.norm(vec)
    return vec / norm if norm > 0 else vec


def heal_topology(topo: nx.Graph,
                   max_dist_px: float = GAP_HEALING_MAX_DIST_PX,
                   max_angle_deg: float = GAP_HEALING_MAX_ANGLE_DEG) -> nx.Graph:
    """
    Bridges occlusion-induced gaps between road stub endpoints.

    Two dangling endpoints (degree == 1) are connected with a synthetic
    'healed' edge if:
        (a) their Euclidean pixel distance is within `max_dist_px`, AND
        (b) their respective local headings point roughly toward one
            another (within `max_angle_deg`), preventing spurious links
            between unrelated, non-collinear road stubs.

    This directly addresses the disconnection artifacts introduced by
    cloud/shadow/canopy occlusion in the segmentation stage.
    """
    healed = topo.copy()
    endpoints = [n for n in healed.nodes if healed.degree[n] == 1]

    candidate_pairs = []
    for a, b in itertools.combinations(endpoints, 2):
        if healed.has_edge(a, b):
            continue
        dist = np.hypot(a[0] - b[0], a[1] - b[1])
        if dist > max_dist_px or dist < 1e-6:
            continue

        dir_a = _endpoint_direction(healed, a)
        dir_b = _endpoint_direction(healed, b)
        connector = (np.array(b, dtype=float) - np.array(a, dtype=float))
        connector_norm = connector / (np.linalg.norm(connector) + 1e-9)

        # angle between a's outward heading and the connector should be small,
        # and similarly from b's perspective (pointing back at a)
        cos_a = np.clip(np.dot(dir_a, connector_norm), -1, 1)
        cos_b = np.clip(np.dot(dir_b, -connector_norm), -1, 1)
        angle_a = np.degrees(np.arccos(cos_a))
        angle_b = np.degrees(np.arccos(cos_b))

        if angle_a <= max_angle_deg and angle_b <= max_angle_deg:
            candidate_pairs.append((dist, a, b))

    # Greedily heal shortest, most-aligned gaps first to avoid overlapping bridges
    candidate_pairs.sort(key=lambda x: x[0])
    healed_count = 0
    for dist, a, b in candidate_pairs:
        if healed.degree[a] == 1 and healed.degree[b] == 1:
            healed.add_edge(a, b, weight=dist, geometry=[a, b], healed=True)
            healed_count += 1

    healed.graph["healed_edge_count"] = healed_count
    return healed


def prune_short_spurs(topo: nx.Graph, min_length_px: float = MIN_COMPONENT_LENGTH_PX) -> nx.Graph:
    """Removes tiny disconnected spur segments likely caused by segmentation noise."""
    pruned = topo.copy()
    for component in list(nx.connected_components(pruned)):
        sub = pruned.subgraph(component)
        total_len = sum(d.get("weight", 0) for _, _, d in sub.edges(data=True))
        if total_len < min_length_px and len(component) > 1:
            pruned.remove_nodes_from(component)
    return pruned


# ------------------------------------------------------------------------------
# Step 5: Centrality & geo-referencing
# ------------------------------------------------------------------------------
def compute_betweenness_centrality(graph: nx.Graph) -> nx.Graph:
    """Annotates each node and edge with (normalized) betweenness centrality."""
    g = graph.copy()
    if g.number_of_nodes() < 2:
        nx.set_node_attributes(g, 0.0, "betweenness")
        return g

    node_bc = nx.betweenness_centrality(g, weight="weight", normalized=True)
    nx.set_node_attributes(g, node_bc, "betweenness")

    for u, v, data in g.edges(data=True):
        data["betweenness"] = (node_bc.get(u, 0) + node_bc.get(v, 0)) / 2.0

    return g


def georeference_graph(graph: nx.Graph, transform: dict) -> nx.Graph:
    """Attaches lat/lon coordinates to every node based on the AOI affine transform."""
    g = graph.copy()
    for node in g.nodes:
        r, c = node
        lat, lon = pixel_to_geo(r, c, transform)
        g.nodes[node]["lat"] = lat
        g.nodes[node]["lon"] = lon
    return g


def run_topological_healing_pipeline(binary_mask: np.ndarray, transform: dict) -> nx.Graph:
    """
    Full Stage-2 orchestration: raster mask -> skeleton -> topology graph ->
    healed graph -> pruned graph -> centrality-annotated, geo-referenced graph.
    """
    skeleton = skeletonize(binary_mask > 0, method=SKELETONIZE_METHOD)
    pixel_graph = skeleton_to_graph(skeleton)
    topo = simplify_to_topology_graph(pixel_graph)
    healed = heal_topology(topo)
    pruned = prune_short_spurs(healed)
    centrality_graph = compute_betweenness_centrality(pruned)
    geo_graph = georeference_graph(centrality_graph, transform)
    return geo_graph
