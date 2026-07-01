"""
utils/viz.py

Plotly chart builders for the Stress Testing Dashboard tab: network
efficiency drop, travel-time multipliers per gatekeeper, and the
composite Resilience Index gauge.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import networkx as nx
from PIL import Image, ImageDraw, ImageFilter, ImageFont


def _font(size: int) -> ImageFont.ImageFont:
    try:
        return ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial.ttf", size)
    except OSError:
        return ImageFont.load_default()


def _resize_panel(path: str, panel_size: int, thicken: bool = False) -> Image.Image:
    resampling = Image.Resampling.NEAREST if thicken else Image.Resampling.LANCZOS
    with Image.open(path) as src:
        panel = src.convert("RGB")
        if thicken:
            panel = panel.filter(ImageFilter.MaxFilter(5))
        return panel.resize((panel_size, panel_size), resampling)


def _as_rgb_image(source: str | Image.Image | np.ndarray) -> Image.Image:
    if isinstance(source, Image.Image):
        return source.convert("RGB")
    if isinstance(source, np.ndarray):
        return Image.fromarray(source.astype(np.uint8)).convert("RGB")
    with Image.open(source) as src:
        return src.convert("RGB")


def _add_tile_grid(image: Image.Image, grid_cells: int = 3) -> Image.Image:
    tiled = image.copy()
    draw = ImageDraw.Draw(tiled, "RGBA")
    step = max(1, image.width // grid_cells)
    for offset in range(step, image.width, step):
        draw.line([(offset, 0), (offset, image.height)], fill=(6, 182, 212, 185), width=3)
        draw.line([(0, offset), (image.width, offset)], fill=(6, 182, 212, 185), width=3)
    return tiled


def _centered_label(draw: ImageDraw.ImageDraw, xy: tuple, text: str,
                    font: ImageFont.ImageFont, fill: str = "#0f172a") -> None:
    x, y, width = xy
    bbox = draw.textbbox((0, 0), text, font=font)
    draw.text((x + (width - (bbox[2] - bbox[0])) / 2, y), text, font=font, fill=fill)


def _centered_multiline_label(draw: ImageDraw.ImageDraw, xy: tuple, text: str,
                              font: ImageFont.ImageFont, fill: str = "#334155") -> None:
    x, y, width = xy
    line_height = 16
    for line_no, line in enumerate(text.splitlines()):
        bbox = draw.textbbox((0, 0), line, font=font)
        draw.text(
            (x + (width - (bbox[2] - bbox[0])) / 2, y + line_no * line_height),
            line,
            font=font,
            fill=fill,
        )


def _centrality_rgb(value: float, vmax: float) -> tuple[int, int, int]:
    if vmax <= 0:
        t = 0.0
    else:
        t = max(0.0, min(1.0, value / vmax))

    stops = [(37, 99, 235), (34, 211, 238), (190, 242, 100), (250, 204, 21), (220, 38, 38)]
    scaled = t * (len(stops) - 1)
    idx = min(int(scaled), len(stops) - 2)
    local_t = scaled - idx
    c0, c1 = stops[idx], stops[idx + 1]
    return tuple(int(c0[i] + (c1[i] - c0[i]) * local_t) for i in range(3))


def _pixel_xy(pixel: tuple, size: tuple[int, int]) -> tuple[int, int]:
    row, col = pixel
    width, height = size
    x = int(round(max(0, min(width - 1, col))))
    y = int(round(max(0, min(height - 1, row))))
    return x, y


def _draw_dashed_line(
    draw: ImageDraw.ImageDraw,
    points: list[tuple[int, int]],
    fill: tuple[int, int, int, int],
    width: int,
    dash_px: int = 14,
    gap_px: int = 9,
) -> None:
    for start, end in zip(points, points[1:]):
        x0, y0 = start
        x1, y1 = end
        dx, dy = x1 - x0, y1 - y0
        dist = float(np.hypot(dx, dy))
        if dist <= 0:
            continue

        ux, uy = dx / dist, dy / dist
        cursor = 0.0
        while cursor < dist:
            dash_end = min(cursor + dash_px, dist)
            segment = [
                (x0 + ux * cursor, y0 + uy * cursor),
                (x0 + ux * dash_end, y0 + uy * dash_end),
            ]
            draw.line(segment, fill=fill, width=width)
            cursor += dash_px + gap_px


def build_segmentation_flowchart_image(
    original_path: str,
    prediction_path: str,
    skeleton_path: str,
    node_skeleton_path: str,
    panel_size: int = 400,
) -> Image.Image:
    """Composes the four-stage sample processing flow into one stable visual."""
    original = _add_tile_grid(_resize_panel(original_path, panel_size))
    prediction = _resize_panel(prediction_path, panel_size)
    skeleton = _resize_panel(skeleton_path, panel_size, thicken=True)
    nodes = _resize_panel(node_skeleton_path, panel_size, thicken=True)

    panels = [original, prediction, skeleton, nodes]
    labels = [
        "Original image",
        "Prediction mask",
        "Skeleton output",
        "Road nodes",
    ]
    arrow_labels = [
        "road \n segmentation \n predictions \n obtained by\n  dividing the \n map into tiles\nand stitching \n the results",
        "mask\nthinning\n (skeletonization)",
        "junction\nextraction \n (node detection)",
    ]

    padding = 18
    header_h = 64
    arrow_w = 118
    row_gap = 116
    card_pad = 8
    
    card_w = int((panel_size + card_pad * 2))
    card_h = int((header_h + panel_size + card_pad))
    width = int(((padding * 2 + card_w * 2 + arrow_w)))
    height = int((padding * 2 + card_h * 2 + row_gap))
    canvas = Image.new("RGB", (width, height), "#f8fafc")
    draw = ImageDraw.Draw(canvas)
    label_font = _font(18)
    arrow_font = _font(18)

    positions = [
        (padding, padding),
        (padding + card_w + arrow_w, padding),
        (padding, padding + card_h + row_gap),
        (padding + card_w + arrow_w, padding + card_h + row_gap),
    ]

    for idx, ((card_x, y0), panel, label) in enumerate(zip(positions, panels, labels)):
        image_y = y0 + header_h
        draw.rounded_rectangle(
            [card_x, y0, card_x + card_w, y0 + card_h],
            radius=10,
            fill="#ffffff",
            outline="#cbd5e1",
            width=2,
        )
        _centered_label(draw, (card_x, y0 + 12, card_w), label, label_font)
        canvas.paste(panel, (card_x + card_pad, image_y))

        if idx == 0:
            start_x = card_x + card_w + 12
            end_x = card_x + card_w + arrow_w - 12
            center_y = image_y + panel_size // 2
            _centered_multiline_label(
                draw,
                (card_x + card_w, y0 + 12, arrow_w),
                arrow_labels[0],
                arrow_font,
            )
            draw.line([(start_x, center_y), (end_x, center_y)], fill="#334155", width=6)
            draw.polygon(
                [
                    (end_x, center_y),
                    (end_x - 18, center_y - 12),
                    (end_x - 18, center_y + 12),
                ],
                fill="#334155",
            )

    top_right_x, top_right_y = positions[1]
    bottom_left_x, bottom_left_y = positions[2]
    bottom_right_x, bottom_right_y = positions[3]

    down_x = top_right_x + card_w // 2
    down_start_y = top_right_y + card_h + 12
    down_end_y = bottom_left_y - 12
    elbow_x = bottom_left_x + card_w // 2
    mid_y = down_start_y + (down_end_y - down_start_y) // 2
    _centered_multiline_label(
        draw,
        (padding, top_right_y + card_h + 20, width - padding * 2),
        arrow_labels[1],
        arrow_font,
    )
    draw.line([(down_x, down_start_y), (down_x, mid_y), (elbow_x, mid_y), (elbow_x, down_end_y)],
              fill="#334155", width=6)
    draw.polygon(
        [
            (elbow_x, down_end_y),
            (elbow_x - 12, down_end_y - 18),
            (elbow_x + 12, down_end_y - 18),
        ],
        fill="#334155",
    )

    start_x = bottom_left_x + card_w + 12
    end_x = bottom_right_x - 12
    center_y = bottom_left_y + header_h + panel_size // 2
    _centered_multiline_label(
        draw,
        (bottom_left_x + card_w, bottom_left_y + 12, arrow_w),
        arrow_labels[2],
        arrow_font,
    )
    draw.line([(start_x, center_y), (end_x, center_y)], fill="#334155", width=6)
    draw.polygon(
        [
            (end_x, center_y),
            (end_x - 18, center_y - 12),
            (end_x - 18, center_y + 12),
        ],
        fill="#334155",
    )

    return canvas


def build_topology_overlay_image(
    original_source: str | Image.Image | np.ndarray,
    graph: nx.Graph,
    gatekeeper_node_ids: list | None = None,
    ablated_node_ids: list | None = None,
    road_width: int = 4,
    node_radius: int = 4,
) -> Image.Image:
    """Draws the healed, colorized topology graph over the native satellite image."""
    original = _as_rgb_image(original_source)
    size = original.size
    overlay = original.convert("RGBA")
    edge_layer = Image.new("RGBA", size, (0, 0, 0, 0))
    edge_draw = ImageDraw.Draw(edge_layer)

    centrality_values = [data.get("betweenness", 0.0) for _, _, data in graph.edges(data=True)]
    vmax = max(centrality_values) if centrality_values else 1.0

    for u, v, data in graph.edges(data=True):
        if u in (ablated_node_ids or []) or v in (ablated_node_ids or []):
            continue

        geometry = data.get("geometry") or [u, v]
        points = [_pixel_xy(pixel, size) for pixel in geometry]
        if len(points) < 2:
            points = [_pixel_xy(u, size), _pixel_xy(v, size)]

        color = _centrality_rgb(data.get("betweenness", 0.0), vmax)
        main_fill = (*color, 245)
        outline_fill = (15, 23, 42, 150)
        width = max(1, road_width - 1) if data.get("healed", False) else road_width

        if data.get("healed", False):
            _draw_dashed_line(edge_draw, points, outline_fill, width + 4)
            _draw_dashed_line(edge_draw, points, main_fill, width)
        else:
            edge_draw.line(points, fill=outline_fill, width=width + 4, joint="curve")
            edge_draw.line(points, fill=main_fill, width=width, joint="curve")

    overlay.alpha_composite(edge_layer)

    node_layer = Image.new("RGBA", size, (0, 0, 0, 0))
    node_draw = ImageDraw.Draw(node_layer)
    gatekeeper_node_ids = set(gatekeeper_node_ids or [])
    ablated_node_ids = set(ablated_node_ids or [])

    for node in graph.nodes:
        x, y = _pixel_xy(node, size)
        if node in ablated_node_ids:
            fill = (220, 38, 38, 255)
            radius = node_radius + 3
        elif node in gatekeeper_node_ids:
            fill = (250, 204, 21, 255)
            radius = node_radius + 2
        else:
            fill = (37, 99, 235, 235)
            radius = node_radius

        node_draw.ellipse(
            [x - radius - 1, y - radius - 1, x + radius + 1, y + radius + 1],
            fill=(255, 255, 255, 230),
        )
        node_draw.ellipse([x - radius, y - radius, x + radius, y + radius], fill=fill)

    overlay.alpha_composite(node_layer)
    return overlay.convert("RGB")


def build_graph_overlay_image(
    original_path: str,
    skeleton_path: str,
    node_skeleton_path: str,
    image_opacity: float = 1.0,
) -> Image.Image:
    """Overlays roads and nodes on a faded satellite image without black background."""
    with Image.open(original_path) as src:
        original = src.convert("RGB")

    size = original.size
    white = Image.new("RGB", size, "#f8fafc")
    faded = Image.blend(white, original, max(0.0, min(1.0, image_opacity))).convert("RGBA")

    with Image.open(skeleton_path) as src:
        road_mask = src.convert("L").resize(size, Image.Resampling.NEAREST)
    road_mask = road_mask.point(lambda px: 255 if px > 20 else 0).filter(ImageFilter.MaxFilter(5))
    road_layer = Image.new("RGBA", size, (255, 210, 48, 235))
    faded.alpha_composite(Image.composite(road_layer, Image.new("RGBA", size), road_mask))

    with Image.open(node_skeleton_path) as src:
        node_rgb = np.asarray(src.convert("RGB").resize(size, Image.Resampling.NEAREST))
    node_mask_arr = (
        (node_rgb[:, :, 2] > 120)
        & (node_rgb[:, :, 0] < 90)
        & (node_rgb[:, :, 1] < 120)
    )
    node_mask = Image.fromarray((node_mask_arr * 255).astype(np.uint8)).filter(
        ImageFilter.MaxFilter(7)
    )
    node_layer = Image.new("RGBA", size, (37, 99, 235, 250))
    faded.alpha_composite(Image.composite(node_layer, Image.new("RGBA", size), node_mask))

    return faded.convert("RGB")


def gatekeeper_impact_dataframe(per_gatekeeper_impact: list) -> pd.DataFrame:
    """Converts the per-gatekeeper ablation impact list into a tidy DataFrame for charting."""
    if not per_gatekeeper_impact:
        return pd.DataFrame(columns=[
            "node_id", "label", "efficiency_drop_pct",
            "connectivity_drop_pct", "travel_time_multiplier",
        ])
    return pd.DataFrame(per_gatekeeper_impact)


def build_efficiency_drop_chart(df: pd.DataFrame) -> go.Figure:
    """Bar chart: % global efficiency drop caused by ablating each gatekeeper node."""
    if df.empty:
        return go.Figure().update_layout(title="No gatekeeper data -- run the pipeline first.")

    fig = px.bar(
        df.sort_values("efficiency_drop_pct", ascending=False),
        x="label", y="efficiency_drop_pct",
        color="efficiency_drop_pct",
        color_continuous_scale="OrRd",
        labels={"label": "Gatekeeper Node", "efficiency_drop_pct": "Efficiency Drop (%)"},
        title="Network Efficiency Drop per Gatekeeper Ablation",
    )
    fig.update_layout(xaxis_tickangle=-35, coloraxis_showscale=False, height=420)
    return fig


def build_travel_time_chart(df: pd.DataFrame) -> go.Figure:
    """Bar chart: average travel-time multiplier (detour penalty) per gatekeeper ablation."""
    if df.empty:
        return go.Figure().update_layout(title="No gatekeeper data -- run the pipeline first.")

    fig = px.bar(
        df.sort_values("travel_time_multiplier", ascending=False),
        x="label", y="travel_time_multiplier",
        color="travel_time_multiplier",
        color_continuous_scale="Blues",
        labels={"label": "Gatekeeper Node", "travel_time_multiplier": "Travel Time Multiplier (x)"},
        title="Average Travel Time Multiplier per Gatekeeper Ablation",
    )
    fig.add_hline(y=1.0, line_dash="dot", annotation_text="Baseline (no detour)")
    fig.update_layout(xaxis_tickangle=-35, coloraxis_showscale=False, height=420)
    return fig


def build_resilience_gauge(resilience_index: float) -> go.Figure:
    """Gauge chart for the composite 0-100 city Resilience Index."""
    if resilience_index >= 70:
        bar_color = "#16a34a"
    elif resilience_index >= 40:
        bar_color = "#f59e0b"
    else:
        bar_color = "#dc2626"

    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=resilience_index,
        title={"text": "City Resilience Index"},
        gauge={
            "axis": {"range": [0, 100]},
            "bar": {"color": bar_color},
            "steps": [
                {"range": [0, 40], "color": "#fee2e2"},
                {"range": [40, 70], "color": "#fef3c7"},
                {"range": [70, 100], "color": "#dcfce7"},
            ],
        },
    ))
    fig.update_layout(height=320, margin=dict(t=60, b=10, l=20, r=20))
    return fig


def build_live_ablation_summary_chart(baseline_efficiency: float, post_efficiency: float,
                                       baseline_connectivity: float, post_connectivity: float) -> go.Figure:
    """Grouped bar chart comparing baseline vs. post-ablation efficiency & connectivity."""
    df = pd.DataFrame({
        "Metric": ["Global Efficiency", "Global Efficiency",
                   "Largest Component Fraction", "Largest Component Fraction"],
        "State": ["Baseline", "Post-Ablation", "Baseline", "Post-Ablation"],
        "Value": [baseline_efficiency, post_efficiency, baseline_connectivity, post_connectivity],
    })
    fig = px.bar(
        df, x="Metric", y="Value", color="State", barmode="group",
        color_discrete_map={"Baseline": "#2b6cb0", "Post-Ablation": "#dc2626"},
        title="Live Simulated Collapse: Before vs. After",
    )
    fig.update_layout(height=380, yaxis_range=[0, 1.05])
    return fig
