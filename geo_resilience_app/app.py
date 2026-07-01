"""
app.py

Spatial Modeling & Disaster Resilience Dashboard
--------------------------------------------------
Streamlit front-end orchestrating the full backend pipeline:

    AOI bbox -> imagery (fetch/simulate) -> occlusion-aware DL road
    segmentation -> graph-theoretic topological healing -> betweenness
    centrality -> gatekeeper identification -> network ablation stress
    testing -> composite Resilience Index.

Run with:  streamlit run app.py
"""

from __future__ import annotations

import streamlit as st
from streamlit_folium import st_folium

from config import (
    APP_TITLE,
    DEFAULT_BBOX,
    GATEKEEPER_TOP_N,
    SAMPLE_IMAGE_PATH,
    SAMPLE_PREDICTION_PATH,
    SAMPLE_SKELETON_PATH,
    SAMPLE_NODE_SKELETON_PATH,
)
from pipeline.imagery import load_sample_aoi_imagery
from pipeline.segmentation import load_precomputed_prediction_mask
from pipeline.topology import run_topological_healing_pipeline
from pipeline.stress_test import (
    identify_gatekeeper_nodes,
    simulate_node_ablation,
    compute_resilience_index,
    compute_network_diagnostics,
)
from utils.mapping import build_aoi_selector_map
from utils.viz import (
    gatekeeper_impact_dataframe,
    build_efficiency_drop_chart,
    build_travel_time_chart,
    build_resilience_gauge,
    build_live_ablation_summary_chart,
    build_segmentation_flowchart_image,
    build_topology_overlay_image,
)

st.set_page_config(page_title=APP_TITLE, layout="wide", page_icon="🛰️")


def _inject_fixed_font_css():
    st.markdown(
        """
        <style>
        html, body, [class*="css"], .stApp {
            font-size: 7.8px !important;
        }
        h1 {
            font-size: 1.45rem !important;
            line-height: 1.2 !important;
        }
        h2, h3 {
            font-size: 1.05rem !important;
            line-height: 1.25 !important;
        }
        p, li, label, input, textarea, button,
        div[data-testid="stMarkdownContainer"],
        section[data-testid="stSidebar"] * {
            font-size: 7.5px !important;
        }
        div[data-testid="stMetricLabel"] {
            font-size: 0.78rem !important;
        }
        div[data-testid="stMetricValue"] {
            font-size: 1.08rem !important;
        }
        div[data-testid="stMetricDelta"] {
            font-size: 0.74rem !important;
        }
        .stTabs [data-baseweb="tab"] {
            font-size: 7.5px !important;
            padding-top: 0.55rem !important;
            padding-bottom: 0.55rem !important;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


_inject_fixed_font_css()


# ==============================================================================
# Session State Initialization
# ==============================================================================
def _init_state():
    defaults = {
        "bbox": (
            DEFAULT_BBOX["min_lat"], DEFAULT_BBOX["min_lon"],
            DEFAULT_BBOX["max_lat"], DEFAULT_BBOX["max_lon"],
        ),
        "pipeline_ran": False,
        "imagery": None,
        "raw_mask": None,
        "graph": None,
        "gatekeepers": [],
        "resilience": None,
        "ablation_result": None,
        "selected_gatekeeper_ids": [],
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


_init_state()


# ==============================================================================
# Pipeline Orchestration
# ==============================================================================
def run_full_pipeline(bbox: tuple):
    """
    Executes the dual-stage backend pipeline end-to-end for the given AOI
    bounding box and stores all intermediate + final artifacts in
    `st.session_state` for the UI tabs to render.
    """
    with st.spinner("Stage 0/3 — Loading satellite imagery for AOI..."):
        imagery = load_sample_aoi_imagery(bbox)

    with st.spinner("Stage 1/3 — Loading saved road prediction mask..."):
        raw_mask = load_precomputed_prediction_mask()

    with st.spinner("Stage 2/3 — Graph-theoretic topological healing..."):
        graph = run_topological_healing_pipeline(raw_mask, imagery.transform)

    with st.spinner("Stage 3/3 — Identifying gatekeeper nodes & computing resilience..."):
        gatekeepers = identify_gatekeeper_nodes(graph, top_n=GATEKEEPER_TOP_N)
        resilience = compute_resilience_index(graph, gatekeepers)

    st.session_state.bbox = bbox
    st.session_state.imagery = imagery
    st.session_state.raw_mask = raw_mask
    st.session_state.graph = graph
    st.session_state.gatekeepers = gatekeepers
    st.session_state.resilience = resilience
    st.session_state.ablation_result = None
    st.session_state.selected_gatekeeper_ids = []
    st.session_state.pipeline_ran = True


# ==============================================================================
# Sidebar
# ==============================================================================
def render_sidebar():
    st.sidebar.title("🛰️ Control Panel")
    st.sidebar.markdown("**1. Define Area of Interest (AOI)**")

    bbox = st.session_state.bbox
    col1, col2 = st.sidebar.columns(2)
    with col1:
        min_lat = st.number_input("Min Lat", value=float(bbox[0]), format="%.5f")
        min_lon = st.number_input("Min Lon", value=float(bbox[1]), format="%.5f")
    with col2:
        max_lat = st.number_input("Max Lat", value=float(bbox[2]), format="%.5f")
        max_lon = st.number_input("Max Lon", value=float(bbox[3]), format="%.5f")

    new_bbox = (min_lat, min_lon, max_lat, max_lon)

    st.sidebar.image(
        SAMPLE_IMAGE_PATH,
        caption="SELECT AOI ON MAP OR ENTER COORDINATES ABOVE",
        use_container_width=True,
    )

    with st.sidebar.expander("Or draw AOI on map", expanded=False):
        draw_map = build_aoi_selector_map(new_bbox)
        draw_result = st_folium(draw_map, height=280, width=None, key="aoi_draw_map")
        if draw_result and draw_result.get("last_active_drawing"):
            try:
                coords = draw_result["last_active_drawing"]["geometry"]["coordinates"][0]
                lons = [c[0] for c in coords]
                lats = [c[1] for c in coords]
                new_bbox = (min(lats), min(lons), max(lats), max(lons))
                st.caption(f"Drawn AOI: {tuple(round(v, 5) for v in new_bbox)}")
            except (KeyError, IndexError, TypeError):
                pass

    run_clicked = st.sidebar.button("▶ Run Pipeline", type="primary", use_container_width=True)

    if run_clicked:
        if new_bbox[0] >= new_bbox[2] or new_bbox[1] >= new_bbox[3]:
            st.sidebar.error("Invalid bbox: min values must be less than max values.")
        else:
            run_full_pipeline(new_bbox)

    st.sidebar.divider()
    st.sidebar.markdown("**2. Localized Collapse Simulation**")

    if not st.session_state.pipeline_ran:
        st.sidebar.info("Run the pipeline first to unlock simulation controls.")
        return

    gatekeepers = st.session_state.gatekeepers
    if not gatekeepers:
        st.sidebar.warning("No gatekeeper nodes identified for this AOI.")
        return

    options = {gk["label"]: gk["node_id"] for gk in gatekeepers}
    selected_labels = st.sidebar.multiselect(
        "Select Gatekeeper Node(s) to ablate",
        options=list(options.keys()),
        default=[],
        help="Simulates localized collapse (e.g. flood/landslide/infrastructure "
             "failure) at the chosen junction(s) and measures network-wide impact.",
    )
    severity = st.sidebar.slider(
        "Collapse Radius (extra neighboring nodes ablated)", 0, 5, 0,
        help="Extends the simulated collapse to N topologically nearest nodes "
             "around each selected gatekeeper, approximating a wider disaster footprint.",
    )

    if st.sidebar.button("💥 Simulate Localized Collapse", use_container_width=True):
        selected_ids = [options[label] for label in selected_labels]
        graph = st.session_state.graph

        expanded_ids = set(selected_ids)
        if severity > 0:
            import networkx as nx
            for nid in selected_ids:
                if nid in graph:
                    bfs_nodes = list(nx.bfs_tree(graph, nid, depth_limit=severity).nodes)
                    expanded_ids.update(bfs_nodes)

        if expanded_ids:
            result = simulate_node_ablation(graph, list(expanded_ids))
            st.session_state.ablation_result = result
            st.session_state.selected_gatekeeper_ids = list(expanded_ids)
        else:
            st.sidebar.warning("Select at least one gatekeeper node to simulate.")


# ==============================================================================
# Tab 1 — Remote Sensing & Segmentation
# ==============================================================================
def render_tab_segmentation():
    st.subheader("Remote Sensing Imagery & Occlusion-Aware Road Segmentation")
    if not st.session_state.pipeline_ran:
        st.info("Configure an AOI and click **Run Pipeline** in the sidebar to begin.")
        return

    flowchart = build_segmentation_flowchart_image(
        SAMPLE_IMAGE_PATH,
        SAMPLE_PREDICTION_PATH,
        SAMPLE_SKELETON_PATH,
        SAMPLE_NODE_SKELETON_PATH,
    )
    st.image(flowchart, use_container_width=True)


# ==============================================================================
# Tab 2 — Topological Graph
# ==============================================================================
def render_tab_topology():
    st.subheader("Healed Topological Road Network")
    if not st.session_state.pipeline_ran:
        st.info("Configure an AOI and click **Run Pipeline** in the sidebar to begin.")
        return

    graph = st.session_state.graph
    gatekeepers = st.session_state.gatekeepers
    resilience = st.session_state.resilience
    diagnostics = compute_network_diagnostics(graph, resilience)

    n_nodes, n_edges = graph.number_of_nodes(), graph.number_of_edges()
    healed_count = graph.graph.get("healed_edge_count", 0)

    m1, m2, m3 = st.columns(3)
    m1.metric("Network Nodes", n_nodes)
    m2.metric("Network Edges", n_edges)
    m3.metric("Healed (synthetic) Links", healed_count)

    overlay = build_topology_overlay_image(
        st.session_state.imagery.image,
        graph,
        gatekeeper_node_ids=[gk["node_id"] for gk in gatekeepers],
        ablated_node_ids=st.session_state.selected_gatekeeper_ids,
    )
    original_col, graph_col = st.columns(2)
    with original_col:
        st.image(
            st.session_state.imagery.image,
            caption="Original satellite image",
            use_container_width=True,
        )
    with graph_col:
        st.image(
            overlay,
            caption="Healed skeleton and extracted nodes, colorized from the corresponding graph",
            use_container_width=True,
        )

    st.markdown("### Network Criticality Metrics")
    metric_cards = [
        (
            "Betweenness Centrality",
            f"{diagnostics['max_betweenness']:.4f}",
            f"avg {diagnostics['avg_betweenness']:.4f}",
        ),
        (
            "Bridge / Cut-edge Detection",
            f"{diagnostics['bridge_count']}",
            f"{diagnostics['bridge_ratio']:.1%} of edges",
        ),
        (
            "Articulation Points",
            f"{diagnostics['articulation_point_count']}",
            "node removals that split flow",
        ),
        (
            "Shortest-path Importance",
            f"{diagnostics['shortest_path_importance']:.2f}x",
            "worst gatekeeper detour",
        ),
        (
            "Single-point-of-failure Detection",
            "Yes" if diagnostics["single_point_failure"] else "No",
            "based on ablation impact",
        ),
        (
            "Network Efficiency Before Damage",
            f"{diagnostics['baseline_efficiency']:.3f}",
            "global efficiency",
        ),
        (
            "Network Efficiency After Damage",
            f"{diagnostics['post_efficiency']:.3f}",
            f"-{diagnostics['efficiency_drop_pct']:.1f}%",
        ),
        (
            "Resilience Index",
            f"{diagnostics['resilience_index']:.1f}",
            "0-100 score",
        ),
        (
            "Criticality Score",
            f"{diagnostics['criticality_score']:.1f}",
            "higher means more fragile",
        ),
        (
            "Connectivity Ratio",
            f"{diagnostics['connectivity_ratio']:.3f}",
            "after / before damage",
        ),
        (
            "Average Shortest-path Increase",
            f"{diagnostics['average_shortest_path_increase_pct']:.1f}%",
            "worst single-node loss",
        ),
    ]
    for start in range(0, len(metric_cards), 4):
        cols = st.columns(4)
        for col, (label, value, delta) in zip(cols, metric_cards[start:start + 4]):
            col.metric(label, value, delta)

    with st.expander("Gatekeeper Node Details"):
        if gatekeepers:
            st.dataframe(
                [{"Label": gk["label"], "Betweenness": round(gk["betweenness"], 5),
                  "Degree": gk["degree"]} for gk in gatekeepers],
                use_container_width=True,
            )
        else:
            st.write("No gatekeeper nodes identified.")


# ==============================================================================
# Tab 3 — Stress Testing Dashboard
# ==============================================================================
def render_tab_stress_test():
    st.subheader("Network Ablation Stress Testing & Resilience Index")
    if not st.session_state.pipeline_ran:
        st.info("Configure an AOI and click **Run Pipeline** in the sidebar to begin.")
        return

    resilience = st.session_state.resilience
    ablation = st.session_state.ablation_result

    g1, g2 = st.columns([1, 2])
    with g1:
        st.plotly_chart(build_resilience_gauge(resilience["resilience_index"]),
                         use_container_width=True)
        worst = resilience.get("worst_case_node")
        if worst:
            st.metric("Worst-Case Single Point of Failure",
                       worst["label"].split(" (")[0],
                       f"-{worst['efficiency_drop_pct']:.1f}% efficiency")
        st.caption(
            f"Gatekeeper redundancy score: "
            f"{resilience.get('gatekeeper_redundancy', 0):.3f} "
            f"(1.0 = evenly distributed criticality, 0.0 = single super-hub dependency)"
        )

    df = gatekeeper_impact_dataframe(resilience.get("per_gatekeeper_impact", []))
    with g2:
        st.plotly_chart(build_efficiency_drop_chart(df), use_container_width=True)

    st.plotly_chart(build_travel_time_chart(df), use_container_width=True)

    st.divider()
    st.markdown("### Live Localized Collapse Simulation Result")
    if ablation is None:
        st.info(
            "Use the **Simulation Panel** in the sidebar to select gatekeeper "
            "node(s) and click **Simulate Localized Collapse** to see a live "
            "before/after impact comparison here."
        )
        return

    a1, a2, a3 = st.columns(3)
    a1.metric("Efficiency Drop", f"{ablation['efficiency_drop_pct']:.1f}%")
    a2.metric("Connectivity Drop", f"{ablation['connectivity_drop_pct']:.1f}%")
    a3.metric("Travel Time Multiplier", f"{ablation['travel_time_multiplier']:.2f}x")

    st.plotly_chart(
        build_live_ablation_summary_chart(
            ablation["baseline_efficiency"], ablation["post_efficiency"],
            ablation["baseline_connectivity"], ablation["post_connectivity"],
        ),
        use_container_width=True,
    )
    st.caption(
        f"Simulated collapse removed {len(ablation['removed_nodes'])} node(s) "
        f"from the network. Affected edges are hidden from the Tab 2 map overlay."
    )


# ==============================================================================
# Main Layout
# ==============================================================================
def main():
    st.title(APP_TITLE)

    render_sidebar()

    tab1, tab2, tab3 = st.tabs([
        "🛰️ Remote Sensing & Segmentation",
        "🕸️ Topological Graph",
        "📊 Stress Testing Dashboard",
    ])
    with tab1:
        render_tab_segmentation()
    with tab2:
        render_tab_topology()
    with tab3:
        render_tab_stress_test()


if __name__ == "__main__":
    main()
