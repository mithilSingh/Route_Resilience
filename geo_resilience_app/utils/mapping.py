"""
utils/mapping.py

Folium (Leaflet.js wrapper) helpers for the dashboard's interactive map
components: AOI bounding-box drawing, the healed topological road network
colored by betweenness centrality, and gatekeeper / ablation overlays.
"""

from __future__ import annotations

import folium
from folium.plugins import Draw
import networkx as nx

from config import MAP_DEFAULT_ZOOM, MAP_TILE_LAYER, CENTRALITY_COLORMAP


def _bbox_center(bbox: tuple):
    min_lat, min_lon, max_lat, max_lon = bbox
    return [(min_lat + max_lat) / 2.0, (min_lon + max_lon) / 2.0]


def build_aoi_selector_map(bbox: tuple) -> folium.Map:
    """
    Builds a Folium map centered on `bbox` with a Leaflet.Draw control so the
    user can interactively redraw the Area of Interest rectangle instead of
    (or in addition to) typing coordinates in the sidebar.
    """
    m = folium.Map(location=_bbox_center(bbox), zoom_start=MAP_DEFAULT_ZOOM,
                    tiles=MAP_TILE_LAYER, control_scale=True)

    min_lat, min_lon, max_lat, max_lon = bbox
    folium.Rectangle(
        bounds=[[min_lat, min_lon], [max_lat, max_lon]],
        color="#2b6cb0",
        weight=2,
        fill=True,
        fill_opacity=0.08,
        tooltip="Current Area of Interest (AOI)",
    ).add_to(m)

    Draw(
        export=False,
        draw_options={
            "rectangle": True,
            "polygon": False,
            "circle": False,
            "marker": False,
            "circlemarker": False,
            "polyline": False,
        },
        edit_options={"edit": True, "remove": True},
    ).add_to(m)

    return m


def _centrality_color(value: float, vmax: float) -> str:
    """Maps a betweenness-centrality value to a YlOrRd-style hex color."""
    if vmax <= 0:
        t = 0.0
    else:
        t = max(0.0, min(1.0, value / vmax))

    # simple 3-stop interpolation: pale yellow -> orange -> deep red
    stops = [(255, 255, 178), (253, 141, 60), (189, 0, 38)]
    if t < 0.5:
        local_t = t / 0.5
        c0, c1 = stops[0], stops[1]
    else:
        local_t = (t - 0.5) / 0.5
        c0, c1 = stops[1], stops[2]

    r = int(c0[0] + (c1[0] - c0[0]) * local_t)
    g = int(c0[1] + (c1[1] - c0[1]) * local_t)
    b = int(c0[2] + (c1[2] - c0[2]) * local_t)
    return f"#{r:02x}{g:02x}{b:02x}"


def build_topology_map(graph: nx.Graph, bbox: tuple,
                        gatekeeper_node_ids: list | None = None,
                        ablated_node_ids: list | None = None) -> folium.Map:
    """
    Renders the healed topological road graph on a Leaflet map. Edges are
    colored by betweenness centrality (YlOrRd ramp); healed (synthetic)
    edges are drawn dashed to visually distinguish them from native
    segments recovered directly from the segmentation mask. Gatekeeper
    nodes are highlighted as markers; ablated nodes (if any) are shown as
    red "X" style markers to indicate simulated collapse.
    """
    gatekeeper_node_ids = set(gatekeeper_node_ids or [])
    ablated_node_ids = set(ablated_node_ids or [])

    m = folium.Map(location=_bbox_center(bbox), zoom_start=MAP_DEFAULT_ZOOM,
                    tiles=MAP_TILE_LAYER, control_scale=True)

    if graph.number_of_edges() == 0:
        folium.Marker(
            _bbox_center(bbox),
            tooltip="No edges to display -- run the pipeline first.",
        ).add_to(m)
        return m

    centrality_values = [d.get("betweenness", 0.0) for _, _, d in graph.edges(data=True)]
    vmax = max(centrality_values) if centrality_values else 1.0

    for u, v, data in graph.edges(data=True):
        if u in ablated_node_ids or v in ablated_node_ids:
            continue  # don't render edges touching an ablated node

        lat_u, lon_u = graph.nodes[u].get("lat"), graph.nodes[u].get("lon")
        lat_v, lon_v = graph.nodes[v].get("lat"), graph.nodes[v].get("lon")
        if None in (lat_u, lon_u, lat_v, lon_v):
            continue

        color = _centrality_color(data.get("betweenness", 0.0), vmax)
        is_healed = data.get("healed", False)

        folium.PolyLine(
            locations=[[lat_u, lon_u], [lat_v, lon_v]],
            color=color,
            weight=4 if not is_healed else 3,
            opacity=0.9,
            dash_array="6, 6" if is_healed else None,
            tooltip=(
                f"Betweenness: {data.get('betweenness', 0):.4f}"
                f"{'  (HEALED LINK)' if is_healed else ''}"
            ),
        ).add_to(m)

    for node_id in gatekeeper_node_ids:
        if node_id not in graph:
            continue
        lat, lon = graph.nodes[node_id].get("lat"), graph.nodes[node_id].get("lon")
        if lat is None or lon is None:
            continue
        is_ablated = node_id in ablated_node_ids
        folium.CircleMarker(
            location=[lat, lon],
            radius=8,
            color="#000000" if not is_ablated else "#7f1d1d",
            fill=True,
            fill_color="#dc2626" if is_ablated else "#fbbf24",
            fill_opacity=0.9,
            weight=2,
            tooltip=f"{'ABLATED ' if is_ablated else ''}Gatekeeper Node {node_id}",
        ).add_to(m)

    legend_html = """
    <div style="position: fixed; bottom: 30px; left: 30px; z-index: 9999;
                background: white; padding: 10px 14px; border-radius: 6px;
                box-shadow: 0 1px 4px rgba(0,0,0,0.3); font-size: 12px;">
        <b>Betweenness Centrality</b><br>
        <span style="color:#ffffb2;">&#9632;</span> Low &nbsp;
        <span style="color:#fd8d3c;">&#9632;</span> Med &nbsp;
        <span style="color:#bd0026;">&#9632;</span> High<br>
        <span style="color:#fbbf24;">&#9679;</span> Gatekeeper Node<br>
        <span style="color:#dc2626;">&#9679;</span> Ablated (collapsed) Node<br>
        <span>– – –</span> Healed (synthetic) link
    </div>
    """
    m.get_root().html.add_child(folium.Element(legend_html))

    return m
