# AI Data Auditor — Phase 1: Automated PCB Dataset Collection & Zero-Shot Annotation

## 1. Project Overview

**AI Data Auditor** is a modular Python computer vision data pipeline for automated web image collection, zero-shot foundation-model annotation, strict COCO dataset validation, and geometry-preserving OpenCV preprocessing. Phase 1 targets the **Circuit Boards (PCB)** object category and produces a validated dataset ready for downstream PyTorch object detection and segmentation training in Phase 2.

---

## 2. Phase 1 Objectives

- Collect at least **150 unique, valid, high-resolution** PCB images via Playwright browser automation.
- Enforce automated quality checks (minimum resolution `600×450`, aspect ratio, corruption/blank/diagram filtering, and `SHA-256` + perceptual `dHash` deduplication).
- Preserve per-image source URL, source website, license, and creator metadata without inventing missing fields.
- Generate zero-shot bounding boxes (and optional segmentation masks) using open-source foundation vision models (`IDEA-Research/grounding-dino-tiny` and optional `facebook/sam-vit-base`).
- Export strictly formatted COCO JSON annotations (`data/annotations/instances.json`).
- Validate dataset integrity, dimensions, uniqueness, metadata, and coordinate invariants.
- Implement OpenCV resizing, normalization, and affine augmentation that transform bounding boxes and masks consistently.

---

## 3. Technologies and Libraries Used

- **Python:** `3.11.3` (Windows, CPU-only PyTorch environment)
- **Browser Automation:** `playwright==1.65.3` (headless Chromium)
- **Foundation Vision Models:** `transformers==5.9.0`, `torch==2.12.0` (CPU), `huggingface-hub==1.16.4`, `safetensors==0.7.0`, `tokenizers==0.22.2`
  - Detector: `IDEA-Research/grounding-dino-tiny`
  - Optional Segmenter (`--with-sam`): `facebook/sam-vit-base`
- **Image Processing & Augmentation:** `opencv-python==4.12.0.88`, `pillow==12.0.0`, `numpy==2.2.6`

---

## 4. Project Folder Structure

```text
AI_Data_Auditor/
├── collect_and_annotate.py       # Phase 1: Playwright collection, metadata manifest & Grounding DINO/SAM annotation
├── preprocessing.py              # Phase 1: OpenCV resizing, normalization & affine bbox/mask augmentation
├── validate_dataset.py           # Phase 1: Strict COCO JSON, disk & metadata validation report
├── dataset.py                    # Phase 2: Custom PyTorch Dataset, BGR->RGB tensor prep & DataLoader collate_fn
├── model.py                      # Phase 2: Custom PCBCNNDetector (2,125,853 params, initialized from scratch)
├── loss.py                       # Phase 2: Collision-aware 13x13 grid target assignment & PCBDetectionLoss
├── train.py                      # Phase 2: Manual training loop, scheduler, early stopping, metrics & TensorBoard
├── inference.py                  # Phase 2: Checkpoint loading, NMS inference & validation comparison grids
├── rag_ingestion.py              # Phase 3: COCO/training/TensorBoard chunking, CPU embeddings & ChromaDB store
├── rag_query.py                  # Phase 3: Hybrid ChromaDB retrieval, exact verification & Ollama query CLI
├── auditor_tools.py              # Phase 3: 5 exact Python dataset & training analysis tools
├── agent.py                      # Phase 3: Agentic RAG Data Auditor (LLM router + deterministic fallback)
├── llm_auditor.py                # Assignment-compatible entry point for the Phase 3 agent
├── requirements.txt              # Pinned Python 3.11.3 CPU-only dependencies
├── README.md                     # Project documentation
├── models/                       # Saved best/last checkpoints & training_history.json
├── runs/                         # TensorBoard event logs
└── data/
    ├── raw_images/               # 155 unique high-res PCB images (image_001.jpg ... image_155.jpg) + metadata.json
    ├── annotated_images/         # Phase 1 visual detection overlays for audit inspection
    ├── annotations/
    │   ├── instances.json        # Validated COCO JSON dataset
    │   └── manual_overrides.json # Reviewed false positives reapplied on annotation runs
    ├── preprocessed_previews/    # Side-by-side Original | Resized | Affine visual verification grids
    ├── inference_outputs/        # Single-image prediction outputs
    ├── inference_comparisons/    # 3-panel Original | Ground Truth | Predicted validation grids
    ├── vector_db/                # Phase 3 persistent ChromaDB vector database
    └── backup_v1/                # Preserved backup of initial v1 annotations & overlays
```

---

## 5. Environment Setup

Tested on **Windows** with **Python 3.11.3** (`torch 2.12.0+cpu`, 8 CPU cores, no CUDA GPU):

```powershell
python --version
# Python 3.11.3
```

*(Optional)* Create and activate a virtual environment before installing packages:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

---

## 6. Dependency Installation

Install CPU-only PyTorch and all pinned dependencies from `requirements.txt`:

```powershell
pip install torch==2.12.0 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

---

## 7. Playwright Browser Setup

Playwright browser binaries are installed separately from the Python package:

```powershell
python -m playwright install chromium
```

---

## 8. Image Collection Instructions

`collect_and_annotate.py` automates headless Chromium across public image sources (Wikimedia Commons MediaSearch & Category galleries, Openverse, Flickr, and Bing Large Images) with scrolling/pagination, HTTP `429` backoff/circuit-breaking, watermarked stock domain filtering, image decoding checks, minimum size filtering (`>= 600×450`), white-background schematic filtering, and `SHA-256` + perceptual `dHash` deduplication.

Per-image source metadata (`source_url`, `landing_url`, `source_website`, `license_name`, `license_url`, `creator`) is written to `data/raw_images/metadata.json`. Unavailable metadata is recorded explicitly as `"unknown"`.

Run image collection only:

```powershell
python -u collect_and_annotate.py --collect-only --target-count 155
```

---

## 9. Grounding DINO Annotation Process

Zero-shot detection uses **`IDEA-Research/grounding-dino-tiny`** (`512×800` input sizing, CPU thread-tuned) with a focused whole-board prompt:

- **Text prompt:** `["printed circuit board"]`
- **Thresholds:** `box_threshold=0.33`, `text_threshold=0.25`
- **Post-processing:**
  1. Clamp coordinates to image boundaries and filter tiny fragments (`< 1.5%` of image area unless score `>= 0.50`).
  2. Apply Non-Maximum Suppression (`iou_threshold=0.45`).
  3. Apply `suppress_nested_boxes` (`min_containment=0.75`, `min_area_ratio=2.2`) to remove mounted sub-components (e.g., individual ICs, USB ports, headers, barrel jacks) nested inside whole-board detections while preserving distinct adjacent boards.
- **Optional SAM masks:** Pass `--with-sam` to refine boxes with `facebook/sam-vit-base` polygon masks (recommended on GPU; ~5 min/image on CPU).

Run annotation on existing `data/raw_images/`:

```powershell
python -u collect_and_annotate.py --annotate-only
```

---

## 10. COCO JSON Format Explanation

Annotations are saved to `data/annotations/instances.json` following the standard COCO schema (compatible with `pycocotools` and PyTorch Phase 2 datasets):

- `info`: Dataset description, model identifiers, prompts, and thresholds.
- `licenses`: Dynamic license registry built from actual image metadata (uses `{"id": 1, "name": "unknown", "url": "unknown"}` when source license metadata is unavailable, rather than assuming a single shared license).
- `categories`: Single category (`id=1`, `name="circuit_board"`, `supercategory="electronics"`).
- `images`: Each record stores `id`, `file_name`, `width`, `height`, `license`, plus `source_url`, `landing_url`, `source_website`, `license_name`, `license_url`, and `creator`.
- `annotations`: Each record stores `id`, `image_id`, `category_id`, `bbox` (`[x, y, width, height]`), `area`, `iscrowd` (`0`), and `segmentation` (when `--with-sam` is used).

---

## 11. Dataset Validation Instructions

Run `validate_dataset.py` to verify minimum dataset size (`>= 150`), image file existence, exact pixel dimensions, `SHA-256` / `dHash` uniqueness, license/source metadata completeness, category/image references, and bounding-box bounds/area:

```powershell
python validate_dataset.py
```

The validator checks structural/data integrity and reports unknown attribution separately as a warning; it exits with code `1` for structural errors and `0` when those checks pass. Use `python validate_dataset.py --require-known-licenses` to make unknown license metadata a failing condition. The current historic image set does not pass that stricter provenance policy.

---

## 12. OpenCV Preprocessing Explanation

`preprocessing.py` implements three synchronized stages:

1. **Resizing (`resize_image_and_annotations`):** Resizes images to a consistent `(width, height)` target (default `640×640` using `INTER_AREA` downsampling / `INTER_LINEAR` upsampling) and rescales bounding boxes, polygons, and binary masks (`INTER_NEAREST`) proportionally.
2. **Normalization (`normalize_image`):** Converts `uint8` `[0, 255]` images to `float32` `[0.0, 1.0]` RGB and standardizes channels with ImageNet mean `(0.485, 0.456, 0.406)` and std `(0.229, 0.224, 0.225)` to stabilize gradients and match pretrained vision backbones.
3. **Affine Augmentation (`apply_affine_augmentation`):** Builds a `2×3` OpenCV affine matrix combining rotation, scaling, and translation (`cv2.getRotationMatrix2D` + translation offset) and applies the **exact same matrix** to the image, binary masks (`cv2.warpAffine` with `INTER_NEAREST`), polygon vertices, and bounding-box corners, clipping strictly to image boundaries and pruning out-of-bounds/empty boxes.

---

## 13. Sample Execution Commands

```powershell
# Full collection + annotation pipeline
python -u collect_and_annotate.py --target-count 155

# Validate COCO JSON and raw images
python validate_dataset.py

# Test OpenCV preprocessing and generate comparison previews
python preprocessing.py --samples 4

# Optional: display OpenCV comparison windows interactively
python preprocessing.py --samples 3 --show
```

---

## 14. Actual Dataset Statistics

Verified directly from `data/annotations/instances.json` and `validate_dataset.py` after the Phase 1 review corrections (COCO version 1.2):

| Metric | v1 (Before Audit Fixes) | v1.2 (Current Verified) |
| :--- | :---: | :---: |
| Total unique valid images | 155 | **155** |
| Resolution range (`W × H`) | `600×450` to `6983×4675` | **`600×450` to `6983×4675`** |
| Total annotations | 402 | **173** |
| Images with annotations | 155 | **155** |
| Images without detections | 0 | **0** |
| Boxes per image (min / median / max) | 1 / 3 / 5 | **1 / 1 / 5** |
| Single-box images (`1` bbox) | — | **145 / 155** |
| Small boxes (`< 5%` of image area) | 102 | **5** |
| Very small boxes (`< 2%` of image area) | 29 | **1** |
| Invalid or missing image files | 0 | **0** |
| Duplicate images detected | 0 | **0** |
| COCO validation status | PASSED | **PASSED WITH WARNINGS** |

---

## 15. Known Limitations

- **Historical image attribution limitations:** A local audit recovered two source records from visible marks and matching source pages. The other 153 images still have unknown source URLs; all 155 image creators remain unknown; 154 image licenses remain unknown. Preserve the original source page and asset URL, creator, license name, and license URL at collection time for future images, and verify these records before reuse.
- **Recovered historical source records:** A local visual/OCR review identified `image_083.jpg` as the WellPCB “PCB Manufacturing Process Steps” infographic ([source page](https://www.wellpcb.com/blog/pcb-manufacturing/pcb-manufacturing-process-guide/)); its license and individual creator remain unknown. `image_131.jpg` contains the CircuitState logo and short URL and matches the [CircuitState microcontroller tutorial](https://www.circuitstate.com/tutorials/what-is-a-microcontroller-learn-microcontroller-with-stm8s-tutorial-part-1/). CircuitState's [terms](https://www.circuitstate.com/terms-of-service/) state most original site materials use CC BY-SA 4.0 unless specified otherwise; the image creator is not separately credited. The manifest records this as the site's default license and leaves the creator unknown. Current totals: 2 source records recovered, 153 source URLs still unknown, 1 license recorded, 154 licenses still unknown, and 155 creators unknown.
- **CPU-only SAM runtime:** Generating pixel-level SAM polygons (`--with-sam`, `facebook/sam-vit-base`) took ~5 minutes per image on CPU, so bulk Phase 1 annotation across 155 images was executed with Grounding DINO bounding boxes (`~8s/image`). `preprocessing.py` tests mask affine transforms using box-derived masks when polygon segmentations are absent.
- **Reviewed annotation exclusion:** `image_004.jpg` is an exploded computer illustration. Visual review identified one false-positive box over the computer case; it is removed from the active COCO annotations and recorded in `data/annotations/manual_overrides.json`, so future annotation runs apply the same exclusion. The separate motherboard box remains. `image_105.jpg` is a PCB manufacturing photograph and remains included.
- **Remaining zero-shot noise:** Other partial-crop or background detections may remain; all 155 overlays are available for visual review and the training split is small. The review exclusion mechanism is filename and box-IoU based so it can preserve additional documented corrections.

---

# Phase 2 — Custom PyTorch Object Detection & Experiment Tracking

## 16. Custom CNN Architecture & Parameter Count (`model.py`)

`PCBCNNDetector` is a lightweight, single-stage, grid-based CNN object detector built entirely from scratch using `torch.nn.Module` (no pretrained backbones or external detection libraries), designed for CPU-only PyTorch (`torch 2.12.0+cpu`).

- **Total / Trainable Parameters:** `2,125,853` (`38` parameter tensors; Kaiming Normal initialization with `ReLU`, `BatchNorm2d` `1/0`, and objectness bias initialized to `-2.0`).
- **Backbone (`(B, 3, 416, 416)`):**
  - **Stage 1:** `ConvBNReLU(3 → 24, k=3)` + `MaxPool2d(2, 2)` $\to$ `(B, 24, 208, 208)`
  - **Stage 2:** `ConvBNReLU(24 → 48, k=3)` + `MaxPool2d(2, 2)` $\to$ `(B, 48, 104, 104)`
  - **Stage 3:** `2 × ConvBNReLU(48 → 96 → 96, k=3)` + `MaxPool2d(2, 2)` $\to$ `(B, 96, 52, 52)`
  - **Stage 4:** `2 × ConvBNReLU(96 → 160 → 160, k=3)` + `MaxPool2d(2, 2)` $\to$ `(B, 160, 26, 26)` (stride 16)
  - **Stage 5:** `2 × ConvBNReLU(160 → 256 → 256, k=3)` + `MaxPool2d(2, 2)` $\to$ `(B, 256, 13, 13)` (stride 32)
- **Multi-Scale Fusion Neck:** `ConvBNReLU(160 → 128, k=3, stride=2)` on Stage 4 concatenated with `ConvBNReLU(256 → 128, k=1)` on Stage 5, refined via `ConvBNReLU(256 → 128, k=3)` $\to$ `(B, 128, 13, 13)`.
- **Detection Head (`13 × 13` Grid):** `ConvBNReLU(128 → 128, k=3)` + `Conv2d(128 → 5, k=1)` $\to$ `(B, 13, 13, 5)`. Each of the `169` grid cells predicts `[conf_logit, cx, cy, w, h]`; center coordinates use global normalized sigmoid outputs so collision-reassigned positive cells retain original object centers. Width and height use positive bounded sigmoid outputs.
- **Architecture rationale:** Five stride-2 pooling stages reduce the 416-pixel input to a 13 × 13 grid. Repeated 3 × 3 convolutions build local trace and component patterns before deeper layers combine board-level context. The neck fuses stride-16 and stride-32 features so board edges and whole-board context both reach the head. A single class and one box per cell keep the model and CPU training cost small.

---

## 17. PyTorch Dataset & DataLoader (`dataset.py`)

- **`PCBDetectionDataset`:** Loads `data/annotations/instances.json` and reads images with OpenCV (`cv2.imread`), validates non-empty 3-channel BGR arrays, resizes images and COCO boxes together to `416×416` via `preprocessing.resize_image_and_annotations`, applies optional random affine augmentation (`train_augment=True` on the training split only), converts `BGR → RGB` and normalizes via `preprocessing.normalize_image`, and returns `(3, 416, 416)` `float32` tensors alongside `[x1, y1, x2, y2]` and normalized `[cx, cy, w, h]` target boxes.
- **Reproducible Split & Custom Collate:** `create_train_val_splits` (`seed=42`, `val_ratio=0.2`) produces **`124` training images (`140` boxes)** and **`31` validation images (`33` boxes)** with zero overlap. `detection_collate_fn` stacks images into `(B, 3, 416, 416)` while keeping targets as a `list[dict]` to handle variable object counts per image (`batch_size=4`, `num_workers=0`).

---

## 18. Target Assignment & Custom Detection Loss (`loss.py`)

- **Collision-Aware Grid Assignment (`assign_targets_to_grid`):**
  - Maps each normalized ground-truth box center `(cx, cy)` to grid cell `(gy, gx)` in `13 × 13`, sorting boxes in each image by descending area so primary boards claim their center cell first.
  - If two objects map to the same cell, the collision is recorded and the colliding box is reassigned to the nearest unoccupied neighbor cell (`_find_closest_free_cell`). Global center decoding retains the original center coordinates after reassignment.
- **`PCBDetectionLoss`:**
  - **Confidence Loss:** Separate positive/negative `binary_cross_entropy_with_logits` normalized over `num_pos` (`lambda_obj=1.0`) and `num_neg` (`lambda_noobj=0.5`) cells.
  - **Bounding-Box Regression (object cells only):** `lambda_coord=5.0` × `SmoothL1([cx, cy, sqrt(w), sqrt(h)], beta=0.05)` + `lambda_giou=2.0` × `(1 - GIoU)`.

---

## 19. Training Loop, Scheduler, Early Stopping & TensorBoard (`train.py`)

- **Manual Training Loop:** Pure PyTorch batch iteration with `AdamW(lr=1e-3, weight_decay=1e-4)`, gradient clipping (`max_norm=5.0`), and `model.eval()` + `torch.no_grad()` validation.
- **Learning Rate Scheduler:** `ReduceLROnPlateau(mode="min", factor=0.5, patience=3, min_lr=1e-5)` monitors `val_loss`; it reduced the learning rate from `1.0e-03` to `5.0e-04` at Epoch 11.
- **Early Stopping & Checkpointing:** With `patience=6`, training reached the configured 15 epochs without triggering early stopping. The best weights were saved at **Epoch 14** (`models/best_pcb_detector.pt`); the last checkpoint is Epoch 15 (`models/last_pcb_detector.pt`). Both checkpoints record the global center decoder version.
- **TensorBoard Tracking (`runs/pcb_detector_reviewed_v3/`):** Logs `Loss/*`, `LR/learning_rate`, `Metrics/*`, validation comparisons, and `Visuals/augmented_train_sample_*` images with transformed ground-truth boxes.

---

## 20. Evaluation Methodology & Actual Training Results

- **Methodology:** Predictions from `169` grid cells are filtered by confidence threshold, converted to `[x1, y1, x2, y2]`, deduplicated per image with NMS (`iou_threshold=0.45`), and matched **one-to-one** greedily by descending confidence against ground-truth boxes at **`IoU >= 0.50`** (`AP@0.50` / `mAP@0.50`).
- **Best Checkpoint Summary (`models/best_pcb_detector.pt`, Epoch 14 on 31 validation images / 33 GT boxes):**
  - `val_loss`: **`1.4972`**
  - `Precision` (`conf >= 0.25`): **`0.3514`** (`TP=26`, `FP=48`, `FN=7`)
  - `Recall` (`conf >= 0.25`): **`0.7879`**
  - `F1-score` (`conf >= 0.25`): **`0.4860`**
  - `mAP@0.50`: **`0.6424`** (highest logged at Epoch 14)
  - `Mean IoU` (matched TPs): **`0.8314`**
- **Confidence Threshold Tradeoff (Verified on Validation Set):**

| `conf_threshold` | `TP` | `FP` | `FN` | Precision | Recall | F1 | Mean IoU |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `0.25` | 26 | 48 | 7 | 0.351 | 0.788 | 0.486 | 0.831 |
| `0.45` | 25 | 33 | 8 | 0.431 | 0.758 | 0.550 | 0.840 |
| `0.65` | 25 | 14 | 8 | 0.641 | 0.758 | 0.694 | 0.840 |
| `0.75` | 25 | 9 | 8 | 0.735 | 0.758 | 0.746 | 0.840 |

---

## 21. Inference Usage (`inference.py`) & Phase 2 Limitations

```powershell
# Evaluate and save 3-panel Original | Ground Truth | Predicted validation comparisons
python inference.py --eval-val-samples 8 --conf-threshold 0.75

# Run single-image inference and save annotated image
python inference.py --image data\raw_images\image_001.jpg --output data\inference_outputs\pred_image_001.jpg
```

**Phase 2 Known Limitations:**

- **Remaining false positives:** The reviewed-label checkpoint has `48` false positives at confidence `0.25`; raising the threshold to `0.75` reduces this to `9` while recall remains `0.7576` on the 31-image validation split. The threshold is tuned on this small validation set and should be checked on a separate holdout set.
- **Small Scratch-Trained Dataset:** Training `2.13M` parameters from scratch on `124` images limits generalization and background rejection compared to larger datasets or focal/hard-negative loss weighting.

---

# Phase 3 — Step 1: RAG Data Ingestion, Chunking & Vector Store

## 22. Ingestion Pipeline & Persistent Vector Store (`rag_ingestion.py`)

`rag_ingestion.py` builds the local CPU-based RAG knowledge store from Phase 1 annotations and Phase 2 training telemetry:

- **Ingested Sources:**
  - `data/annotations/instances.json` (`155` images, `173` reviewed bounding-box annotations, 2 recovered source records, 1 recorded CC BY-SA 4.0 license, and unresolved attribution for the remaining historical records).
  - `models/training_history.json` (`15` logged epochs, `best_epoch=14`, restored metrics) + `models/best_pcb_detector.pt` metadata.
  - TensorBoard logs from the run directory recorded in `training_history.json` (`14` scalar tags via `EventAccumulator`, enriching each epoch chunk with `train_box_loss`, `train_obj_conf_loss`, `train_noobj_conf_loss`, and `val_noobj_conf_loss` without duplicating epoch records).
- **Structured Chunks (`173` total):**
  - `dataset_summary` (`1`), `multi_object_summary` (`1`), `image_annotation` (`155` — one cohesive chunk per image), `training_summary` (`1`), and `training_epoch` (`15`).
- **CPU Embeddings & Vector Store:**
  - Embedding model: `sentence-transformers/all-MiniLM-L6-v2` on CPU (`384`-dimensional normalized embeddings).
  - Vector database: `ChromaDB` (`chromadb==1.5.9`) persisted locally at `data/vector_db/` (collection `ai_data_auditor_rag`, cosine distance) using `upsert` with stable IDs to prevent duplicate records.

```powershell
# Run full RAG ingestion (use --rebuild to recreate collection from scratch)
python -u rag_ingestion.py
python -u rag_ingestion.py --rebuild

# Run Step 1 verification tests (idempotency, restart persistence & semantic retrieval)
python -u rag_ingestion.py --test
```

---

# Phase 3 — Step 2: RAG Retrieval & LLM Query Interface

## 23. Hybrid Retrieval & Grounded Query CLI (`rag_query.py`)

`rag_query.py` connects read-only to `data/vector_db/` (`ai_data_auditor_rag`), embeds queries with `sentence-transformers/all-MiniLM-L6-v2` on CPU, and answers questions strictly from retrieved evidence:

  - **Hybrid Retrieval & Exact Verification:** Combines ChromaDB cosine-similarity search (`top_k` configurable) and metadata filtering (`--chunk-type`, `--image-id`, `--epoch`) with exact record verification against `models/training_history.json` and `data/annotations/instances.json` so exact metric/epoch questions are never misled by cosine drift.
- **Local Ollama LLM Integration (`OllamaConfig`):** Configured for CPU-friendly local models (`qwen2.5:1.5b` default via `http://localhost:11434/api/chat`, zero paid APIs or keys) with strict grounded prompting and an insufficient-evidence guard. When Ollama is not installed or unreachable, `rag_query.py` automatically falls back to retrieval-only evidence display.

```powershell
# Interactive CLI (type 'exit' to quit)
python rag_query.py

# One-shot query
python rag_query.py --query "Which epoch achieved the lowest validation loss?"

# Metadata-filtered or retrieval-only query
python rag_query.py --query "learning rate" --chunk-type training_epoch --epoch 11 --no-llm

# Run Step 2 verification suite
python -u rag_query.py --test
```

#### Optional live Ollama setup (Windows PowerShell)

The default model is `qwen2.5:1.5b`. Ollama is optional; the mocked integration tests and deterministic offline agent do not require it. To enable the real local LLM path:

```powershell
# Install once using Ollama's documented Windows PowerShell installer
irm https://ollama.com/install.ps1 | iex

# Open a new PowerShell window after installation, then download the configured model
ollama pull qwen2.5:1.5b

# If the Ollama desktop app has not already started its local service
ollama serve

# In another PowerShell window, run the separate live integration test
python -u llm_auditor.py --live-test
```

`--live-test` clearly skips if the Ollama CLI, server, or configured model is unavailable. On Windows it also checks Ollama's standard per-user install path when the CLI is missing from the launcher PATH. If available, it exercises both required scenarios through real LLM routing and synthesis with bounded output and a longer CPU-test timeout, then verifies that ChromaDB's record count is unchanged. `python -u llm_auditor.py --test` remains the separate offline/mocked suite.

---

# Phase 3 — Step 3: Custom Python Tools & Agentic RAG Data Auditor

## 24. Auditor Tools & Agent Loop (`auditor_tools.py`, `agent.py`)

`auditor_tools.py` provides five exact Python analysis tools over `data/annotations/instances.json` and `models/training_history.json`:

1. `get_dataset_statistics()` — Total images (`155`), annotations (`173`), objects per category, `10` multi-object images, `0` unannotated images, and `1.1161` average objects/image.
2. `analyze_bounding_boxes()` — Per-box area and image-coverage % (`min=21542.86 px²`, `avg=1599827.60 px²`, `max=17531565.75 px²`); identifies **`5` boxes `< 5%`** of image area (`image_ids=[35, 83, 119, 143]`) and **`1` box `< 2%`** (`image_id=[83]`).
3. `analyze_class_distribution()` — Category counts (`{'circuit_board': 173}`), percentages (`100.0%`), and foreground/grid imbalance summary.
4. `analyze_training_metrics()` — Reads `models/training_history.json` (`best_epoch=14`, `lowest_val_loss=1.4972`, `Precision=0.3514`, `Recall=0.7879`, `F1=0.4860`, `mAP@0.50=0.6424`, `MeanIoU=0.8314`, highest per-epoch metrics, `final_learning_rate=0.0005`, 15 epochs completed).
5. `get_image_annotations(image_id)` — Exact per-image lookup returning filename, `W×H`, boxes, areas, and metadata, with explicit error reporting for invalid IDs.

`agent.py` orchestrates retrieval (`rag_query.py`), tool selection (via local Ollama JSON router when available, or an explicit `deterministic_fallback` when Ollama is unavailable), tool execution, refusal on unsupported out-of-domain queries, and grounded answer formatting. `llm_auditor.py` is the assignment-compatible CLI entry point:

```powershell
# Run standalone auditor tools tests
python -u auditor_tools.py

# Run required Scenario A (bounding-box <5%) & Scenario B (best epoch) demos
python -u llm_auditor.py --demo

# Interactive Agentic RAG CLI (type 'exit' to quit)
python agent.py

# Single-query agent run or full Step 3 verification suite
python -u llm_auditor.py --query "How many bounding boxes are smaller than 5% of their image area, and which images contain them?"
python -u llm_auditor.py --test
```

<img width="467" height="222" alt="image" src="https://github.com/user-attachments/assets/e21fb202-4414-44ee-89d2-ab97cf4e99fa" />

<img width="438" height="201" alt="Screenshot 2026-12-04 152113" src="https://github.com/user-attachments/assets/8aefbfa7-4e51-4518-9c58-a21c790b7a42" />


