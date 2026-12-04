"""
Phase 3 — Step 1: RAG Data Ingestion, Structured Chunking & ChromaDB Vector Store (`rag_ingestion.py`).

Ingests Phase 1 COCO annotations (`data/annotations/instances.json`), Phase 2 training
history (`models/training_history.json`), and TensorBoard scalar logs from the run directory
recorded in the training history,
converts them into cohesive structured text chunks with metadata, generates CPU embeddings
using `sentence-transformers/all-MiniLM-L6-v2`, and stores them in a persistent local
ChromaDB vector database (`data/vector_db/`).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import statistics
from pathlib import Path
from typing import Any

# Prevent TensorBoard's optional TensorFlow probe from writing outside workspace
BASE_DIR = Path(__file__).resolve().parent
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("KERAS_HOME", str(BASE_DIR / ".keras_cache"))
os.environ.setdefault("ANONYMIZED_TELEMETRY", "False")

DEFAULT_COCO_JSON = BASE_DIR / "data" / "annotations" / "instances.json"
DEFAULT_HISTORY_JSON = BASE_DIR / "models" / "training_history.json"
DEFAULT_TENSORBOARD_DIR = BASE_DIR / "runs" / "pcb_detector_full"
DEFAULT_CHECKPOINT_PATH = BASE_DIR / "models" / "best_pcb_detector.pt"
DEFAULT_VECTOR_DB_DIR = BASE_DIR / "data" / "vector_db"
DEFAULT_COLLECTION_NAME = "ai_data_auditor_rag"
DEFAULT_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


# ---------------------------------------------------------------------------
# 1. Data Loading (COCO JSON, Training History, TensorBoard)
# ---------------------------------------------------------------------------
def load_coco_annotations(coco_path: Path | str = DEFAULT_COCO_JSON) -> dict[str, Any]:
    """Load and index COCO annotations, categories, licenses, and image records."""
    path = Path(coco_path)
    if not path.exists():
        raise FileNotFoundError(f"COCO JSON file not found: {path}")

    with open(path, "r", encoding="utf-8") as f:
        coco = json.load(f)

    categories = {int(c["id"]): c for c in coco.get("categories", [])}
    licenses = {int(lic["id"]): lic for lic in coco.get("licenses", [])}
    anns_by_image: dict[int, list[dict[str, Any]]] = {}
    for ann in coco.get("annotations", []):
        img_id = int(ann["image_id"])
        anns_by_image.setdefault(img_id, []).append(ann)

    images = sorted(coco.get("images", []), key=lambda im: int(im["id"]))
    return {
        "source_path": str(path),
        "info": coco.get("info", {}),
        "categories": categories,
        "licenses": licenses,
        "images": images,
        "annotations": coco.get("annotations", []),
        "anns_by_image": anns_by_image,
    }


def load_training_metrics(
    history_path: Path | str = DEFAULT_HISTORY_JSON,
    checkpoint_path: Path | str | None = DEFAULT_CHECKPOINT_PATH,
) -> dict[str, Any]:
    """Load Phase 2 training history JSON and verify checkpoint metadata if present."""
    path = Path(history_path)
    if not path.exists():
        raise FileNotFoundError(f"Training history JSON not found: {path}")

    with open(path, "r", encoding="utf-8") as f:
        history_data = json.load(f)

    ckpt_summary: dict[str, Any] = {}
    if checkpoint_path is not None:
        ckpt_p = Path(checkpoint_path)
        if ckpt_p.exists():
            import torch

            ckpt = torch.load(ckpt_p, map_location="cpu", weights_only=False)
            ckpt_summary = {
                "checkpoint_path": str(ckpt_p),
                "checkpoint_epoch": int(ckpt.get("epoch", -1)),
                "checkpoint_best_val_loss": float(ckpt.get("best_val_loss", 0.0)),
                "model_config": ckpt.get("model_config", {}),
            }

    history_data["source_path"] = str(path)
    history_data["checkpoint_summary"] = ckpt_summary
    return history_data


def extract_tensorboard_metrics(
    tb_dir: Path | str = DEFAULT_TENSORBOARD_DIR,
) -> dict[str, Any]:
    """
    Extract per-epoch scalar metrics from TensorBoard event files if available.
    Returns empty scalars safely if TensorBoard logs are absent.
    """
    path = Path(tb_dir)
    if not path.exists():
        return {"source_path": str(path), "available": False, "tags": [], "by_epoch": {}}

    event_files = list(path.glob("events.out.tfevents.*"))
    if not event_files:
        return {"source_path": str(path), "available": False, "tags": [], "by_epoch": {}}

    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    accumulator = EventAccumulator(str(path))
    accumulator.Reload()
    scalar_tags = list(accumulator.Tags().get("scalars", []))

    by_epoch: dict[int, dict[str, float]] = {}
    for tag in scalar_tags:
        for ev in accumulator.Scalars(tag):
            epoch = int(ev.step)
            by_epoch.setdefault(epoch, {})[tag] = float(ev.value)

    return {
        "source_path": str(path),
        "available": True,
        "tags": scalar_tags,
        "by_epoch": by_epoch,
    }


# ---------------------------------------------------------------------------
# 2. Structured Text Chunking
# ---------------------------------------------------------------------------
def _clean_metadata(meta: dict[str, Any]) -> dict[str, str | int | float | bool]:
    """Ensure all ChromaDB metadata values are primitive non-None scalar types."""
    cleaned: dict[str, str | int | float | bool] = {}
    for k, v in meta.items():
        if v is None:
            cleaned[k] = "unknown"
        elif isinstance(v, (str, int, float, bool)):
            cleaned[k] = v
        else:
            cleaned[k] = str(v)
    return cleaned


def _chunk_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def create_chunks(
    coco_data: dict[str, Any],
    training_data: dict[str, Any],
    tb_data: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """
    Convert COCO dataset annotations, training history, and TensorBoard metrics
    into cohesive, structured text chunks with stable unique IDs and rich metadata.
    """
    chunks: list[dict[str, Any]] = []
    images = coco_data["images"]
    anns_by_image = coco_data["anns_by_image"]
    categories = coco_data["categories"]
    licenses = coco_data["licenses"]
    total_images = len(images)
    total_anns = len(coco_data["annotations"])

    widths = [int(im["width"]) for im in images]
    heights = [int(im["height"]) for im in images]
    box_counts = [len(anns_by_image.get(int(im["id"]), [])) for im in images]
    multi_images = [im for im in images if len(anns_by_image.get(int(im["id"]), [])) > 1]
    zero_det_images = [im for im in images if len(anns_by_image.get(int(im["id"]), [])) == 0]
    known_lic_count = sum(
        1 for im in images if str(im.get("license_name", "unknown")).lower() != "unknown"
    )

    # Chunk 1: Dataset-level summary
    cat_desc = ", ".join(
        f"{c['name']} (id={c['id']}, supercategory={c['supercategory']})"
        for c in categories.values()
    )
    dataset_text = (
        f"Dataset Overview (COCO JSON: {coco_data['source_path']})\n"
        f"Description: {coco_data['info'].get('description', 'PCB Object Detection Dataset')}\n"
        f"Categories: {cat_desc}\n"
        f"Total Images: {total_images} | Total Annotations: {total_anns}\n"
        f"Images with Annotations: {total_images - len(zero_det_images)} | "
        f"Images without Detections: {len(zero_det_images)}\n"
        f"Single-Object Images: {sum(1 for c in box_counts if c == 1)} | "
        f"Multi-Object Images (>1 PCB): {len(multi_images)} | "
        f"Max Boxes in One Image: {max(box_counts) if box_counts else 0}\n"
        f"Resolution Range: min={min(widths)}x{min(heights)}, "
        f"median={int(statistics.median(widths))}x{int(statistics.median(heights))}, "
        f"max={max(widths)}x{max(heights)}\n"
        f"License Metadata: {known_lic_count} images with verified license, "
        f"{total_images - known_lic_count} images marked 'unknown'."
    )
    chunks.append(
        {
            "id": "dataset_summary",
            "text": dataset_text,
            "metadata": _clean_metadata(
                {
                    "chunk_type": "dataset_summary",
                    "source_file": "data/annotations/instances.json",
                    "total_images": total_images,
                    "total_annotations": total_anns,
                    "category": "circuit_board",
                    "content_hash": _chunk_hash(dataset_text),
                }
            ),
        }
    )

    # Chunk 2: Multi-object images summary
    multi_lines = []
    for im in multi_images:
        im_id = int(im["id"])
        im_anns = anns_by_image.get(im_id, [])
        multi_lines.append(
            f"- {im['file_name']} (image_id={im_id}, {im['width']}x{im['height']}): "
            f"{len(im_anns)} circuit_board annotations"
        )
    multi_text = (
        f"Multi-Object Images Summary ({len(multi_images)} images with multiple PCBs):\n"
        + ("\n".join(multi_lines) if multi_lines else "None.")
    )
    chunks.append(
        {
            "id": "coco_multi_object_summary",
            "text": multi_text,
            "metadata": _clean_metadata(
                {
                    "chunk_type": "multi_object_summary",
                    "source_file": "data/annotations/instances.json",
                    "multi_object_image_count": len(multi_images),
                    "category": "circuit_board",
                    "content_hash": _chunk_hash(multi_text),
                }
            ),
        }
    )

    # Chunk 3..N: Individual image annotation chunks (complete details kept together)
    for im in images:
        im_id = int(im["id"])
        fname = str(im["file_name"])
        w = int(im["width"])
        h = int(im["height"])
        img_area = float(max(w * h, 1))
        im_anns = anns_by_image.get(im_id, [])

        lic_rec = licenses.get(int(im.get("license", 1)), {})
        lic_name = str(im.get("license_name") or lic_rec.get("name") or "unknown")
        src_site = str(im.get("source_website") or "unknown")
        src_url = str(im.get("source_url") or "unknown")
        creator = str(im.get("creator") or "unknown")

        box_lines: list[str] = []
        total_box_area = 0.0
        for idx, ann in enumerate(im_anns, start=1):
            bx, by, bw, bh = [float(v) for v in ann["bbox"]]
            area = float(ann.get("area", bw * bh))
            total_box_area += area
            coverage_pct = (area / img_area) * 100.0
            cat_name = categories.get(int(ann["category_id"]), {}).get("name", "unknown")
            box_lines.append(
                f"  Object {idx} (ann_id={ann['id']}): category={cat_name}, "
                f"bbox=[x={bx:.2f}, y={by:.2f}, w={bw:.2f}, h={bh:.2f}], "
                f"area={area:.2f} px^2 ({coverage_pct:.1f}% of image)"
            )

        img_text = (
            f"COCO Image Annotation Record — {fname} (image_id={im_id})\n"
            f"Dimensions: {w}x{h} px (total_area={int(img_area)} px^2)\n"
            f"Source Website: {src_site} | Source URL: {src_url} | "
            f"License: {lic_name} | Creator: {creator}\n"
            f"Object Count: {len(im_anns)} annotated object(s)\n"
            + ("\n".join(box_lines) if box_lines else "  No objects detected.")
        )

        chunks.append(
            {
                "id": f"coco_image_{im_id:04d}",
                "text": img_text,
                "metadata": _clean_metadata(
                    {
                        "chunk_type": "image_annotation",
                        "source_file": "data/annotations/instances.json",
                        "image_id": im_id,
                        "file_name": fname,
                        "width": w,
                        "height": h,
                        "num_annotations": len(im_anns),
                        "category": "circuit_board",
                        "license_name": lic_name,
                        "source_website": src_site,
                        "total_box_area": round(total_box_area, 2),
                        "content_hash": _chunk_hash(img_text),
                    }
                ),
            }
        )

    # Training Summary Chunk
    cfg = training_data.get("training_config", {})
    final_m = training_data.get("final_val_metrics", {})
    history = training_data.get("history", [])
    stopped_epoch = history[-1]["epoch"] if history else 0
    ckpt_info = training_data.get("checkpoint_summary", {})
    tb_tags = tb_data.get("tags", []) if tb_data else []

    train_summary_text = (
        f"Training Performance Summary (Experiment: {training_data.get('experiment_name', 'unknown')})\n"
        f"Model: PCBCNNDetector (total_params={cfg.get('total_params', 'unknown')}, "
        f"device={cfg.get('device', 'cpu')}, seed={cfg.get('seed', 42)})\n"
        f"Dataset Split: {cfg.get('train_images', 'unknown')} train images / "
        f"{cfg.get('val_images', 'unknown')} validation images (batch_size={cfg.get('batch_size', 4)})\n"
        f"Optimization: optimizer={cfg.get('optimizer', 'AdamW')}, initial_lr={cfg.get('lr', 0.001)}, "
        f"weight_decay={cfg.get('weight_decay', 0.0001)}, scheduler={cfg.get('scheduler', 'unknown')}\n"
        f"Early Stopping: configured_epochs={cfg.get('epochs', 'unknown')}, "
        f"patience={cfg.get('patience', 'unknown')}, stopped_at_epoch={stopped_epoch}, "
        f"best_epoch={training_data.get('best_epoch', 'unknown')}, "
        f"best_val_loss={float(training_data.get('best_val_loss', 0.0)):.4f}\n"
        f"Restored Best Checkpoint Metrics (eval_conf_threshold={cfg.get('eval_conf_threshold', 0.25)}, "
        f"iou_threshold={cfg.get('iou_threshold', 0.5)}):\n"
        f"  Precision={float(final_m.get('precision', 0.0)):.4f}, "
        f"Recall={float(final_m.get('recall', 0.0)):.4f}, "
        f"F1={float(final_m.get('f1', 0.0)):.4f}, "
        f"mAP@0.50={float(final_m.get('map50', 0.0)):.4f}, "
        f"MeanIoU={float(final_m.get('mean_iou', 0.0)):.4f}, "
        f"TP={final_m.get('tp', 0)}, FP={final_m.get('fp', 0)}, FN={final_m.get('fn', 0)} "
        f"(total_gt={final_m.get('total_gt', 0)})\n"
        f"Best Checkpoint: {ckpt_info.get('checkpoint_path', training_data.get('best_checkpoint', 'unknown'))}\n"
        f"TensorBoard Scalar Tags ({len(tb_tags)}): {', '.join(tb_tags) if tb_tags else 'none'}"
    )
    chunks.append(
        {
            "id": "training_summary",
            "text": train_summary_text,
            "metadata": _clean_metadata(
                {
                    "chunk_type": "training_summary",
                    "source_file": "models/training_history.json",
                    "experiment_name": training_data.get("experiment_name", "unknown"),
                    "best_epoch": int(training_data.get("best_epoch", 0)),
                    "stopped_epoch": int(stopped_epoch),
                    "best_val_loss": round(float(training_data.get("best_val_loss", 0.0)), 4),
                    "map50": round(float(final_m.get("map50", 0.0)), 4),
                    "content_hash": _chunk_hash(train_summary_text),
                }
            ),
        }
    )

    # Per-Epoch Training Chunks (enriched with non-duplicated TensorBoard scalars)
    tb_by_epoch = tb_data.get("by_epoch", {}) if tb_data else {}
    for ep_rec in history:
        ep = int(ep_rec["epoch"])
        tb_ep = tb_by_epoch.get(ep, {})
        extra_tb_parts: list[str] = []
        for tag_key, label in (
            ("Loss/train_box", "train_box_loss"),
            ("Loss/train_obj_conf", "train_obj_conf_loss"),
            ("Loss/train_noobj_conf", "train_noobj_conf_loss"),
            ("Loss/val_noobj_conf", "val_noobj_conf_loss"),
        ):
            if tag_key in tb_ep:
                extra_tb_parts.append(f"{label}={tb_ep[tag_key]:.4f}")

        tb_line = (
            f"TensorBoard Breakdown: {', '.join(extra_tb_parts)}\n" if extra_tb_parts else ""
        )
        best_flag = "YES (New Best Checkpoint)" if ep_rec.get("is_best") else "No"
        ep_text = (
            f"Training Epoch {ep} Summary (Experiment: {training_data.get('experiment_name', 'unknown')})\n"
            f"Learning Rate: {ep_rec['lr']} | Elapsed: {ep_rec.get('elapsed_sec', 0)}s | Is Best: {best_flag}\n"
            f"Losses: train_loss={ep_rec['train_loss']:.4f}, val_loss={ep_rec['val_loss']:.4f}, "
            f"val_box_loss={ep_rec['val_box_loss']:.4f}, val_obj_conf_loss={ep_rec['val_obj_conf_loss']:.4f}\n"
            f"{tb_line}"
            f"Validation Detection Metrics: Precision={ep_rec['precision']:.4f}, "
            f"Recall={ep_rec['recall']:.4f}, F1={ep_rec['f1']:.4f}, "
            f"mAP@0.50={ep_rec['map50']:.4f}, MeanIoU={ep_rec['mean_iou']:.4f}"
        )
        chunks.append(
            {
                "id": f"training_epoch_{ep:03d}",
                "text": ep_text,
                "metadata": _clean_metadata(
                    {
                        "chunk_type": "training_epoch",
                        "source_file": "models/training_history.json",
                        "tensorboard_source": str((tb_data or {}).get("source_path", DEFAULT_TENSORBOARD_DIR)),
                        "epoch": ep,
                        "is_best": bool(ep_rec.get("is_best", False)),
                        "train_loss": float(ep_rec["train_loss"]),
                        "val_loss": float(ep_rec["val_loss"]),
                        "map50": float(ep_rec["map50"]),
                        "content_hash": _chunk_hash(ep_text),
                    }
                ),
            }
        )

    return chunks


# ---------------------------------------------------------------------------
# 3. CPU Embeddings & Persistent ChromaDB Storage
# ---------------------------------------------------------------------------
def load_embedding_model(model_name: str = DEFAULT_EMBEDDING_MODEL) -> Any:
    """Load a lightweight CPU SentenceTransformer model with clear offline/error handling."""
    from sentence_transformers import SentenceTransformer

    try:
        return SentenceTransformer(model_name, device="cpu", local_files_only=True)
    except Exception:
        try:
            return SentenceTransformer(model_name, device="cpu")
        except Exception as exc:
            raise RuntimeError(
                f"Failed to load SentenceTransformer embedding model '{model_name}' on CPU: {exc}"
            ) from exc


def generate_embeddings(
    model: Any,
    texts: list[str],
    batch_size: int = 32,
) -> tuple[list[list[float]], int]:
    """Encode text chunks into normalized float32 CPU embeddings."""
    if not texts:
        return [], 0
    emb_array = model.encode(
        texts,
        batch_size=batch_size,
        show_progress_bar=False,
        convert_to_numpy=True,
        normalize_embeddings=True,
    )
    emb_dim = int(emb_array.shape[1]) if emb_array.ndim == 2 else 0
    return emb_array.tolist(), emb_dim


def store_in_chromadb(
    chunks: list[dict[str, Any]],
    embeddings: list[list[float]],
    db_dir: Path | str = DEFAULT_VECTOR_DB_DIR,
    collection_name: str = DEFAULT_COLLECTION_NAME,
    rebuild: bool = False,
) -> dict[str, Any]:
    """
    Persist embeddings, documents, and metadata into a local ChromaDB collection
    using stable unique IDs (upsert prevents duplicate records on repeated runs).
    """
    import chromadb

    db_path = Path(db_dir)
    db_path.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=str(db_path))

    if rebuild:
        try:
            client.delete_collection(name=collection_name)
        except Exception:
            pass

    collection = client.get_or_create_collection(
        name=collection_name,
        metadata={"hnsw:space": "cosine", "description": "AI Data Auditor Phase 3 RAG Store"},
    )

    ids = [c["id"] for c in chunks]
    documents = [c["text"] for c in chunks]
    metadatas = [c["metadata"] for c in chunks]

    # Upsert in batches to stay well within SQLite parameter limits
    batch_size = 100
    for start in range(0, len(chunks), batch_size):
        end = start + batch_size
        collection.upsert(
            ids=ids[start:end],
            documents=documents[start:end],
            embeddings=embeddings[start:end],
            metadatas=metadatas[start:end],
        )

    return {
        "db_dir": str(db_path),
        "collection_name": collection_name,
        "stored_count": int(collection.count()),
    }


def run_ingestion(
    coco_path: Path | str = DEFAULT_COCO_JSON,
    history_path: Path | str = DEFAULT_HISTORY_JSON,
    tb_dir: Path | str = DEFAULT_TENSORBOARD_DIR,
    checkpoint_path: Path | str = DEFAULT_CHECKPOINT_PATH,
    db_dir: Path | str = DEFAULT_VECTOR_DB_DIR,
    collection_name: str = DEFAULT_COLLECTION_NAME,
    embedding_model_name: str = DEFAULT_EMBEDDING_MODEL,
    rebuild: bool = False,
) -> dict[str, Any]:
    """Execute end-to-end Phase 3 Step 1 ingestion pipeline and return summary stats."""
    print(f"[RAG Ingestion] Loading COCO annotations from {coco_path}...")
    coco_data = load_coco_annotations(coco_path)

    print(f"[RAG Ingestion] Loading training history from {history_path}...")
    training_data = load_training_metrics(history_path, checkpoint_path=checkpoint_path)

    resolved_tb_dir = Path(tb_dir)
    history_tb_dir = training_data.get("tensorboard_dir")
    if resolved_tb_dir == DEFAULT_TENSORBOARD_DIR and history_tb_dir:
        candidate = Path(history_tb_dir)
        if not candidate.is_absolute():
            candidate = BASE_DIR / candidate
        if candidate.exists():
            resolved_tb_dir = candidate
    print(f"[RAG Ingestion] Extracting TensorBoard scalars from {resolved_tb_dir}...")
    tb_data = extract_tensorboard_metrics(resolved_tb_dir)

    chunks = create_chunks(coco_data, training_data, tb_data)
    print(f"[RAG Ingestion] Created {len(chunks)} structured text chunks.")

    print(f"[RAG Ingestion] Loading CPU embedding model ({embedding_model_name})...")
    emb_model = load_embedding_model(embedding_model_name)
    embeddings, emb_dim = generate_embeddings(emb_model, [c["text"] for c in chunks])
    print(f"[RAG Ingestion] Generated {len(embeddings)} embeddings (dim={emb_dim}).")

    store_info = store_in_chromadb(
        chunks=chunks,
        embeddings=embeddings,
        db_dir=db_dir,
        collection_name=collection_name,
        rebuild=rebuild,
    )
    print(
        f"[RAG Ingestion] Stored in ChromaDB at {store_info['db_dir']} "
        f"(collection='{store_info['collection_name']}', count={store_info['stored_count']})."
    )

    chunk_type_counts: dict[str, int] = {}
    for c in chunks:
        ct = str(c["metadata"]["chunk_type"])
        chunk_type_counts[ct] = chunk_type_counts.get(ct, 0) + 1

    return {
        "coco_images": len(coco_data["images"]),
        "coco_annotations": len(coco_data["annotations"]),
        "training_epochs": len(training_data.get("history", [])),
        "tensorboard_tags": len(tb_data.get("tags", [])),
        "total_chunks": len(chunks),
        "chunk_type_counts": chunk_type_counts,
        "embedding_model": embedding_model_name,
        "embedding_dim": emb_dim,
        **store_info,
    }


# ---------------------------------------------------------------------------
# Verification Tests (Requirement 7)
# ---------------------------------------------------------------------------
def run_ingestion_tests(
    db_dir: Path | str = DEFAULT_VECTOR_DB_DIR,
    collection_name: str = DEFAULT_COLLECTION_NAME,
    embedding_model_name: str = DEFAULT_EMBEDDING_MODEL,
) -> None:
    """
    Verify loading, chunking, embedding dimensions, idempotency (running twice
    produces zero duplicates), persistence across fresh client restart, and retrieval.
    """
    import chromadb

    print("=" * 72)
    print("PHASE 3 — STEP 1: RAG INGESTION & VECTOR STORE TESTS")
    print("=" * 72)

    # First run (clean rebuild)
    report1 = run_ingestion(
        db_dir=db_dir,
        collection_name=collection_name,
        embedding_model_name=embedding_model_name,
        rebuild=True,
    )
    assert report1["coco_images"] == 155
    assert report1["coco_annotations"] == len(load_coco_annotations()["annotations"])
    expected_training = load_training_metrics()
    assert report1["training_epochs"] == len(expected_training.get("history", []))
    assert report1["embedding_dim"] == 384
    assert report1["stored_count"] == report1["total_chunks"]

    # Second run without rebuild (must NOT create duplicate records)
    report2 = run_ingestion(
        db_dir=db_dir,
        collection_name=collection_name,
        embedding_model_name=embedding_model_name,
        rebuild=False,
    )
    assert report2["stored_count"] == report1["total_chunks"], (
        f"Duplicate records detected: {report2['stored_count']} != {report1['total_chunks']}"
    )
    print(
        f"[Test] Idempotency passed: run1={report1['stored_count']}, "
        f"run2={report2['stored_count']} (0 duplicates)"
    )

    # Persistence & semantic retrieval check via fresh PersistentClient
    fresh_client = chromadb.PersistentClient(path=str(db_dir))
    col = fresh_client.get_collection(name=collection_name)
    assert col.count() == report1["total_chunks"]
    print(f"[Test] Persistence verified via fresh client: count={col.count()}")

    emb_model = load_embedding_model(embedding_model_name)
    for query_text in [
        "Which training epoch achieved the best validation loss and what were its metrics?",
        "Which images contain multiple printed circuit boards like 5 boards?",
    ]:
        q_emb, _ = generate_embeddings(emb_model, [query_text])
        results = col.query(query_embeddings=q_emb, n_results=2)
        top_id = results["ids"][0][0]
        top_meta = results["metadatas"][0][0]
        top_doc = results["documents"][0][0].splitlines()[0]
        print(f"[Test] Query: '{query_text}'")
        print(f"       Top Match ID={top_id} | type={top_meta.get('chunk_type')} | '{top_doc}'")

    print("=" * 72)
    print("ALL PHASE 3 STEP 1 INGESTION TESTS PASSED.")
    print("=" * 72)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Phase 3 Step 1: RAG Ingestion & Vector Store")
    parser.add_argument("--rebuild", action="store_true", help="Rebuild ChromaDB collection from scratch.")
    parser.add_argument("--test", action="store_true", help="Run full Step 1 ingestion & persistence tests.")
    parser.add_argument("--db-dir", type=Path, default=DEFAULT_VECTOR_DB_DIR)
    parser.add_argument("--collection", type=str, default=DEFAULT_COLLECTION_NAME)
    parser.add_argument("--embedding-model", type=str, default=DEFAULT_EMBEDDING_MODEL)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.test:
        run_ingestion_tests(
            db_dir=args.db_dir,
            collection_name=args.collection,
            embedding_model_name=args.embedding_model,
        )
        return

    report = run_ingestion(
        db_dir=args.db_dir,
        collection_name=args.collection,
        embedding_model_name=args.embedding_model,
        rebuild=args.rebuild,
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
