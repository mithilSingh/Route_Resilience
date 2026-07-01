# Spatial Modeling & Disaster Resilience Dashboard

A Streamlit + Leaflet (Folium) dashboard that takes a user-defined geographic
bounding box and runs a dual-stage backend pipeline:

1. **Occlusion-Aware Deep Learning Road Segmentation** — extracts a binary
   road mask from (simulated/fetched) remote sensing imagery, robust to
   cloud/shadow/canopy occlusion.
2. **Graph-Theoretic Topological Healing** — skeletonizes the mask into a
   routable NetworkX graph and bridges occlusion-induced gaps between road
   stubs, restoring connectivity.

It then runs **network ablation stress testing** to identify "Gatekeeper
Nodes" (highest betweenness centrality) and compute a composite **City
Resilience Index** (0–100).

## Architecture

```
app.py                      Streamlit entrypoint, UI orchestration
config.py                   Centralized constants (paths, thresholds, weights)
pipeline/
  imagery.py                 Stage 0: fetch/simulate AOI imagery
  segmentation.py             Stage 1: DL model load + inference (PyTorch stub)
  topology.py                  Stage 2: skeletonize -> graph -> heal -> centrality
  stress_test.py                Stage 3: gatekeepers, ablation, resilience index
utils/
  mapping.py                  Folium/Leaflet map builders (AOI draw, topology map)
  viz.py                       Plotly charts (efficiency drop, travel time, gauge)
models/                      Place trained .pth weights here
requirements.txt
```

## Running

```bash
pip install -r requirements.txt
streamlit run app.py
```

> Note: `rasterio`, `gdal`, `osmnx`, and `torch` are heavy geospatial/DL
> dependencies referenced in the architecture. The simulation paths in
> `pipeline/imagery.py` and `pipeline/segmentation.py` run without them
> (pure NumPy/scikit-image fallbacks) so the full UI is demoable without a
> GDAL toolchain or GPU. Swap in the real implementations following the
> inline `# TODO` / `PLACEHOLDER` comments.

## Plugging in a trained model

Edit `pipeline/segmentation.py`:

- Replace `OcclusionAwareRoadSegmenter` with your real architecture (or
  import from `segmentation_models_pytorch`).
- Uncomment and complete the `torch.load(...)` block in
  `load_deep_learning_model()`.
- Drop your `.pth` weights into `models/transformer_road_seg.pth`.

`run_inference()` already handles Albumentations-style ImageNet
normalization, batching, and thresholding — no other call sites need to
change.

## Plugging in real imagery

Edit `pipeline/imagery.py` → `fetch_or_simulate_imagery()`. The production
path (commented inline) outlines using a STAC API (e.g. Microsoft Planetary
Computer) + `rasterio.windows.from_bounds` to clip a Sentinel-2 scene to the
AOI, returning the same `AOIImagery` dataclass contract the rest of the
pipeline expects.

## Key UI features

- **Sidebar**: numeric bbox inputs *or* Leaflet.Draw rectangle on an
  embedded map; "Run Pipeline" button; gatekeeper multiselect + collapse
  radius slider + "Simulate Localized Collapse" button.
- **Tab 1 — Remote Sensing & Segmentation**: clean vs. occluded imagery vs.
  predicted (pre-healing) road mask, side by side.
- **Tab 2 — Topological Graph**: Leaflet map of the healed network, edges
  colored by betweenness centrality, healed links dashed, gatekeeper nodes
  highlighted; ablated nodes/edges hidden live after a simulation.
- **Tab 3 — Stress Testing Dashboard**: Resilience Index gauge, per-gatekeeper
  efficiency-drop and travel-time-multiplier bar charts, and a live
  before/after comparison chart for the current ablation simulation.
