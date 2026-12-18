# Traffic Video Annotation & Trajectory Pipeline

An end-to-end Jupyter notebook pipeline for **automated traffic video annotation, multi-object tracking, and structured trajectory export** using **YOLOv8** and **ByteTrack / BoT-SORT**. It processes raw traffic footage into labeled trajectory tables (**CSV**), **CVAT-ready XML** annotation files, annotated preview videos, and QA sample frames.

---

## Repository Contents

Only the source notebooks and project configuration are tracked in this repository. Raw videos, model weights, and generated outputs are excluded via `.gitignore` (see [Excluded Large Files](#excluded-large-files)).

| File | Description |
| --- | --- |
| `traffic_annotation_pipeline_v2.ipynb` | **Recommended.** Refactored 31-cell pipeline with class stabilization, ghost-track suppression, unified class mapping, improved Windows video opening/codec handling, CVAT XML export, diagnostics, and QA frame extraction. |
| `main_project.ipynb` | Original 15-cell exploration and workflow notebook including multi-model comparison (YOLOv8n/s/m), smart pedestrian-on-vehicle filtering, QA preview grids, side-by-side original vs. annotated comparison, and structured sample organization. |
| `.gitignore` | Excludes videos, `.pt` model weights, `Runs/` outputs, checkpoints, and local environment files. |

---

## Pipeline Overview

```text
Raw Traffic Video (raw_data/videos/)
        │
        ▼
YOLOv8m Detection + ByteTrack / BoT-SORT Tracking
        │
        ├──► Unified Class Mapping (7 traffic classes; non-traffic COCO labels ignored)
        ├──► Pedestrian-on-Vehicle Filtering (IoU / overlap / containment checks)
        ├──► TrackClassStabilizer (locks majority class after 5 observations)
        └──► GhostTrackFilter (emits tracks only after 3+ frames)
        │
        ├──► Trajectories CSV        (Runs/trajectories/*.csv)
        ├──► CVAT Video XML          (Runs/trajectories/*.xml)
        ├──► Annotated Video         (Runs/annotated_videos/*.mp4)
        └──► QA Sample Frames        (Runs/sample_frames/)
```

### Supported Classes & Colors

Unrecognized or non-traffic COCO labels (e.g. `traffic light`, `stop sign`, `bench`, animals, bags) are ignored rather than defaulting to `Car`.

| Class | Mapped From (examples) | Overlay Color (BGR) |
| --- | --- | --- |
| `Car` | `car`, `sedan`, `hatchback`, `suv`, `muv` | Green `(0, 255, 0)` |
| `HCV` | `truck`, `goods`, `lorry`, `hcv` | Red `(0, 0, 255)` |
| `Bus` | `bus`, `coach` | Blue `(255, 0, 0)` |
| `Three-wheeler` | `auto-rickshaw`, `autorickshaw`, `tuktuk`, `three-wheeler`, `3-wheeler`, `auto`, `rickshaw` | Orange `(0, 165, 255)` |
| `Two-wheeler` | `motorcycle`, `bike`, `scooter`, `moped`, `motorbike` | Magenta `(255, 0, 255)` |
| `LCV` | `lcv`, `light commercial`, `pickup`, `delivery`, `cargo`, `minibus`, `mini truck`, `van` | Cyan `(255, 255, 0)` |
| `Pedestrian` | `person`, `pedestrian` (excluding riders on vehicles) | Yellow `(0, 255, 255)` |

### Key Improvements in v2 (`traffic_annotation_pipeline_v2.ipynb`)

- **Single source of truth class mapping:** Unified aliases across the pipeline and returns `None` for non-traffic COCO labels instead of falling back to `Car`.
- **Per-track class stabilization (`TrackClassStabilizer`):** Uses a rolling vote window (`HISTORY_LEN = 15`) and locks a track's class after `MIN_VOTES = 5` frames to prevent frame-to-frame class flipping.
- **Ghost track suppression (`GhostTrackFilter`):** Buffers new detections and only emits a track once it appears in at least `MIN_FRAMES = 3` frames, flushing buffered rows on confirmation.
- **Pedestrian-on-vehicle filtering:** Filters out person detections overlapping vehicles using IoU (`0.40`), area (`0.30`), and containment (`0.35`) thresholds so riders are not double-counted as pedestrians.
- **Windows-safe video I/O:** Uses `cap.grab()` and resets to frame `0` across MSMF/DSHOW backends, and attempts H.264 (`avc1`) encoding with fallback to `mp4v`.
- **Safer CVAT XML generation:** Bounds termination (`outside="1"`) boxes within `task_size` and validates generated XML and track statistics.

---

## Output Formats

### 1. Trajectories CSV
One row per confirmed detection per frame with columns:
- `frame` — 0-based frame index
- `track_id` — Persistent tracker ID
- `class` — Stabilized traffic class label
- `confidence` — Detection confidence score (rounded to 4 decimals)
- `bbox` — Bounding box `[x1, y1, x2, y2]` (rounded to 2 decimals)
- `cx`, `cy` — Bounding box center coordinates

### 2. CVAT XML Annotations
CVAT for Video compatible XML (`<annotations>` with `<meta><task>`, `<labels>`, `<segments>`, `<original_size>`, and `<track source="auto">` elements containing `<box>` entries with `frame`, `xtl`, `ytl`, `xbr`, `ybr`, `outside`, `occluded`, and `keyframe`).

### 3. Annotated Video & QA Samples
- Rendered `.mp4` video with color-coded bounding boxes and motion trails (`trail_duration = 2.0` s by default).
- Sampled frames and per-frame CSVs extracted every `sample_rate` seconds (default `30`) for manual quality assurance.

---

## Getting Started

### Prerequisites

- Python 3.9+ (recommended; `ET.indent` falls back gracefully on older versions)
- Jupyter Notebook or JupyterLab / VS Code Jupyter extension

Install dependencies:

```bash
pip install ultralytics opencv-python pandas numpy tqdm matplotlib
```

*(Ultralytics automatically downloads `yolov8m.pt` on first run if it is not already in the project root.)*

### Workspace Directory Layout

Running `initialize_workspace()` inside the notebook creates the expected local folder structure automatically:

```text
TRAFFIC/
├── raw_data/
│   └── videos/              # Place input .mp4 / .avi videos here
├── models/                  # Optional local YOLO weights
├── Runs/
│   ├── trajectories/        # Generated CSV & CVAT XML files
│   ├── annotated_videos/    # Generated annotated .mp4 renders
│   └── sample_frames/       # Extracted QA sample frames
├── main_project.ipynb
├── traffic_annotation_pipeline_v2.ipynb
├── .gitignore
└── README.md
```

### How to Run

1. Place your input traffic video(s) inside `raw_data/videos/`.
2. Open `traffic_annotation_pipeline_v2.ipynb`.
3. In **Block 10 (Configuration & Pipeline Execution)**, update `VIDEO_IN` (and optionally `VIDEO_OUT`, `CSV_OUT`, `XML_OUT`) to match your video path:

   ```python
   CONFIG = {
       "start_frame":    0,
       "end_frame":      None,       # automatically set from video metadata
       "conf":           0.40,
       "iou":            0.50,
       "tracker_mode":   "bytetrack", # or "botsort"
       "line_thickness": 2,
       "trail_duration": 2.0,
   }

   VIDEO_IN = PROJ_PATHS["videos"] / "your_video.mp4"
   ```

4. Run all cells from top to bottom. Outputs will be written to `Runs/trajectories/`, `Runs/annotated_videos/`, and `Runs/sample_frames/`.
5. Inspect the printed CVAT XML validation checks, track diagnostics, and QA sample frames to verify annotation quality.

---

## Default Notebook Settings (`v2`)

| Parameter | Default | Notes |
| --- | --- | --- |
| Model | `yolov8m.pt` | Confirmed best balance in `main_project.ipynb` experiments |
| Tracker | `bytetrack` | Supports `bytetrack` and `botsort` |
| `conf` | `0.40` | Detection confidence threshold |
| `iou` | `0.50` | Lowered from `0.70` to improve ByteTrack second-pass association |
| `MIN_VOTES` | `5` | Frames before `TrackClassStabilizer` locks a track's class |
| `HISTORY_LEN` | `15` | Rolling vote window prior to locking |
| `MIN_FRAMES` | `3` | Frames required by `GhostTrackFilter` before emitting a track |
| `sample_rate` | `30` | QA frame extraction interval (seconds) |

---

## Excluded Large Files

The following assets live locally during runs and are intentionally excluded from Git because they exceed GitHub's file-size limits (100 MB per file for standard Git; 2 GB per file on GitHub Free/Pro LFS):

- **Raw videos (`raw_data/videos/`)** — Source footage (~1.7 GB across 3 videos).
- **Annotated videos (`Runs/annotated_videos/*.mp4`)** — Rendered outputs (~15.4 GB).
- **Model weights (`*.pt`, `models/`)** — Downloaded automatically by `ultralytics`.
- **Trajectories & QA frames (`Runs/`)** — Regenerated by running the notebook.

> **Tip:** To share raw videos or generated datasets with collaborators, host them on external storage (e.g., Google Drive, OneDrive, Hugging Face Datasets, or Kaggle) and add the link here.
