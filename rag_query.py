"""
Phase 3 — Step 2: RAG Retrieval & Grounded LLM Query Interface (`rag_query.py`).

Connects read-only to the persistent ChromaDB vector database (`data/vector_db/`),
encodes natural-language questions with `sentence-transformers/all-MiniLM-L6-v2`,
combines cosine-similarity retrieval with metadata filtering and exact training/COCO
record verification, and generates grounded answers via a local Ollama CPU LLM
(falling back cleanly to retrieval-only evidence display when Ollama is unavailable).
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import requests

from rag_ingestion import (
    DEFAULT_COCO_JSON,
    DEFAULT_COLLECTION_NAME,
    DEFAULT_EMBEDDING_MODEL,
    DEFAULT_HISTORY_JSON,
    DEFAULT_VECTOR_DB_DIR,
    generate_embeddings,
    load_embedding_model,
)

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_OLLAMA_URL = os.environ.get("OLLAMA_HOST", "http://localhost:11434").rstrip("/")
DEFAULT_OLLAMA_MODEL = "qwen2.5:1.5b"
MIN_RELEVANCE_SIMILARITY = 0.28


# ---------------------------------------------------------------------------
# 1. Read-Only Vector Store Connection
# ---------------------------------------------------------------------------
def connect_vector_store(
    db_dir: Path | str = DEFAULT_VECTOR_DB_DIR,
    collection_name: str = DEFAULT_COLLECTION_NAME,
) -> Any:
    """Open an existing ChromaDB collection in read-only fashion (never overwrites)."""
    import chromadb

    db_path = Path(db_dir)
    if not db_path.exists():
        raise FileNotFoundError(
            f"Vector database directory not found at {db_path}. "
            "Run `python rag_ingestion.py` first to build it."
        )
    client = chromadb.PersistentClient(path=str(db_path))
    try:
        collection = client.get_collection(name=collection_name)
    except Exception as exc:
        raise RuntimeError(
            f"ChromaDB collection '{collection_name}' not found in {db_path}. "
            "Run `python rag_ingestion.py` first."
        ) from exc
    return collection


def _build_where_filter(
    chunk_type: str | None = None,
    image_id: int | None = None,
    epoch: int | None = None,
) -> dict[str, Any] | None:
    """Build a ChromaDB `where` metadata filter dictionary if any filter is specified."""
    clauses: list[dict[str, Any]] = []
    if chunk_type is not None:
        clauses.append({"chunk_type": str(chunk_type)})
    if image_id is not None:
        clauses.append({"image_id": int(image_id)})
    if epoch is not None:
        clauses.append({"epoch": int(epoch)})

    if not clauses:
        return None
    if len(clauses) == 1:
        return clauses[0]
    return {"$and": clauses}


# ---------------------------------------------------------------------------
# 2. Exact Record Helpers (Prevent Semantic Drift on Exact Epochs/Counts)
# ---------------------------------------------------------------------------
def _load_json_safe(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _detect_query_targets(
    question: str,
    history_path: Path = DEFAULT_HISTORY_JSON,
    coco_path: Path = DEFAULT_COCO_JSON,
) -> dict[str, Any]:
    """
    Inspect the natural-language question for explicit IDs or exact-metric intents
    so retrieval verifies against stored JSON records rather than relying solely
    on approximate cosine similarity.
    """
    q_lower = question.lower()
    explicit_epochs = [int(m) for m in re.findall(r"\bepoch\s*#?\s*(\d+)\b", q_lower)]
    explicit_images = [int(m) for m in re.findall(r"\bimage[_\s#]*0*(\d+)\b", q_lower)]

    wants_best_epoch = any(
        kw in q_lower
        for kw in (
            "best epoch",
            "best training",
            "lowest val",
            "lowest validation",
            "minimum val",
            "best checkpoint",
            "early stopping",
            "stopped",
        )
    )
    wants_training_metrics = wants_best_epoch or any(
        kw in q_lower
        for kw in (
            "precision",
            "recall",
            "f1",
            "map",
            "iou",
            "learning rate",
            "scheduler",
            "lr",
            "loss",
            "limitation",
            "false positive",
            "training",
        )
    )
    wants_lr_transition = any(
        kw in q_lower for kw in ("learning rate", "scheduler", "decrease", "halved", "lr")
    )
    wants_dataset_stats = any(
        kw in q_lower
        for kw in (
            "how many",
            "total number",
            "dataset",
            "pcb images",
            "bounding-box",
            "bounding box",
            "annotations",
            "category",
            "categories",
            "license",
        )
    )
    wants_multi_or_max = any(
        kw in q_lower
        for kw in ("multiple", "multi-object", "maximum", "most circuit", "max boxes", "largest number")
    )

    verified_chunk_ids: list[str] = []
    verification_notes: list[str] = []

    if explicit_epochs:
        for ep in explicit_epochs:
            verified_chunk_ids.append(f"training_epoch_{ep:03d}")

    if explicit_images:
        for img_id in explicit_images:
            verified_chunk_ids.append(f"coco_image_{img_id:04d}")

    if wants_training_metrics:
        history_data = _load_json_safe(history_path)
        if history_data:
            verified_chunk_ids.append("training_summary")
            hist = history_data.get("history", [])
            if hist:
                best_rec = min(hist, key=lambda r: float(r["val_loss"]))
                best_ep = int(best_rec["epoch"])
                verified_chunk_ids.append(f"training_epoch_{best_ep:03d}")
                verification_notes.append(
                    f"Verified from {history_path.name}: lowest val_loss={best_rec['val_loss']:.4f} "
                    f"occurred at epoch {best_ep} (is_best={best_rec.get('is_best')})."
                )
                if wants_lr_transition:
                    for idx in range(1, len(hist)):
                        if float(hist[idx]["lr"]) != float(hist[idx - 1]["lr"]):
                            prev_ep = int(hist[idx - 1]["epoch"])
                            curr_ep = int(hist[idx]["epoch"])
                            verified_chunk_ids.append(f"training_epoch_{prev_ep:03d}")
                            verified_chunk_ids.append(f"training_epoch_{curr_ep:03d}")
                            verification_notes.append(
                                f"Verified LR change: epoch {prev_ep} lr={hist[idx - 1]['lr']} -> "
                                f"epoch {curr_ep} lr={hist[idx]['lr']}."
                            )

    if wants_dataset_stats:
        verified_chunk_ids.append("dataset_summary")

    if wants_multi_or_max:
        verified_chunk_ids.append("coco_multi_object_summary")
        coco_data = _load_json_safe(coco_path)
        if coco_data:
            counts: dict[int, int] = {}
            for ann in coco_data.get("annotations", []):
                im_id = int(ann["image_id"])
                counts[im_id] = counts.get(im_id, 0) + 1
            if counts:
                max_cnt = max(counts.values())
                max_ids = sorted(k for k, v in counts.items() if v == max_cnt)
                for im_id in max_ids[:3]:
                    verified_chunk_ids.append(f"coco_image_{im_id:04d}")
                verification_notes.append(
                    f"Verified from {coco_path.name}: maximum annotations per image = {max_cnt} "
                    f"(image_id={max_ids})."
                )

    # Deduplicate preserving order
    dedup_ids: list[str] = []
    for cid in verified_chunk_ids:
        if cid not in dedup_ids:
            dedup_ids.append(cid)

    return {
        "verified_chunk_ids": dedup_ids,
        "verification_notes": verification_notes,
        "explicit_epochs": explicit_epochs,
        "explicit_images": explicit_images,
        "wants_best_epoch": wants_best_epoch,
    }


def retrieve_context(
    collection: Any,
    embed_model: Any,
    question: str,
    top_k: int = 5,
    chunk_type: str | None = None,
    image_id: int | None = None,
    epoch: int | None = None,
    history_path: Path = DEFAULT_HISTORY_JSON,
    coco_path: Path = DEFAULT_COCO_JSON,
) -> dict[str, Any]:
    """
    Retrieve relevant chunks from ChromaDB using cosine similarity + optional metadata
    filters + exact record verification for metric/ID queries.
    """
    if top_k < 1:
        raise ValueError(f"top_k must be >= 1, got {top_k}")

    where_filter = _build_where_filter(chunk_type=chunk_type, image_id=image_id, epoch=epoch)
    total_in_col = int(collection.count())
    n_results = min(top_k, max(total_in_col, 1))

    q_emb, _ = generate_embeddings(embed_model, [question])
    query_kwargs: dict[str, Any] = {
        "query_embeddings": q_emb,
        "n_results": n_results,
        "include": ["documents", "metadatas", "distances"],
    }
    if where_filter is not None:
        query_kwargs["where"] = where_filter

    raw_res = collection.query(**query_kwargs)
    sem_ids = raw_res.get("ids", [[]])[0]
    sem_docs = raw_res.get("documents", [[]])[0]
    sem_metas = raw_res.get("metadatas", [[]])[0]
    sem_dists = raw_res.get("distances", [[]])[0]

    semantic_items: list[dict[str, Any]] = []
    for cid, doc, meta, dist in zip(sem_ids, sem_docs, sem_metas, sem_dists):
        sim = 1.0 - float(dist)
        semantic_items.append(
            {
                "id": cid,
                "document": doc,
                "metadata": meta,
                "distance": float(dist),
                "similarity": sim,
                "retrieval_source": "cosine_similarity",
            }
        )

    # Exact verification lookup (skipped when user explicitly forces a conflicting filter)
    verified_items: list[dict[str, Any]] = []
    intent = _detect_query_targets(question, history_path=history_path, coco_path=coco_path)
    if where_filter is None and intent["verified_chunk_ids"]:
        got = collection.get(
            ids=intent["verified_chunk_ids"],
            include=["documents", "metadatas"],
        )
        got_map = {
            cid: (doc, meta)
            for cid, doc, meta in zip(
                got.get("ids", []), got.get("documents", []), got.get("metadatas", [])
            )
        }
        sem_sim_map = {it["id"]: it["similarity"] for it in semantic_items}
        sem_dist_map = {it["id"]: it["distance"] for it in semantic_items}

        for cid in intent["verified_chunk_ids"]:
            if cid in got_map:
                doc, meta = got_map[cid]
                verified_items.append(
                    {
                        "id": cid,
                        "document": doc,
                        "metadata": meta,
                        "distance": sem_dist_map.get(cid, 0.0),
                        "similarity": sem_sim_map.get(cid, 1.0),
                        "retrieval_source": "exact_record_verified",
                    }
                )

    # Merge exact-verified items first, then remaining semantic cosine matches
    merged: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for item in verified_items + semantic_items:
        if item["id"] not in seen_ids:
            seen_ids.add(item["id"])
            merged.append(item)

    max_sem_sim = max((it["similarity"] for it in semantic_items), default=0.0)
    insufficient_evidence = (len(merged) == 0) or (
        len(verified_items) == 0 and max_sem_sim < MIN_RELEVANCE_SIMILARITY
    )

    return {
        "question": question,
        "where_filter": where_filter,
        "results": merged,
        "max_cosine_similarity": max_sem_sim,
        "has_exact_verification": len(verified_items) > 0,
        "verification_notes": intent["verification_notes"],
        "insufficient_evidence": insufficient_evidence,
    }


# ---------------------------------------------------------------------------
# 3. Modular Ollama LLM Integration & Grounded Prompting
# ---------------------------------------------------------------------------
@dataclass
class OllamaConfig:
    base_url: str = DEFAULT_OLLAMA_URL
    model: str = DEFAULT_OLLAMA_MODEL
    timeout_sec: int = 60
    temperature: float = 0.0


def check_ollama_status(config: OllamaConfig) -> dict[str, Any]:
    """
    Check whether local Ollama daemon is reachable and whether `config.model` is pulled.
    Never raises; returns structured availability & diagnostic message.
    """
    cli_path = shutil.which("ollama")
    if cli_path is None and os.name == "nt":
        # Ollama's Windows installer uses this per-user path. Some isolated
        # Python launchers provide a sanitized PATH that omits the install dir.
        installed_cli = Path.home() / "AppData" / "Local" / "Programs" / "Ollama" / "ollama.exe"
        if installed_cli.is_file():
            cli_path = str(installed_cli)
    try:
        resp = requests.get(f"{config.base_url}/api/tags", timeout=3)
        if resp.status_code != 200:
            return {
                "available": False,
                "reason": "http_error",
                "message": f"Ollama endpoint returned HTTP {resp.status_code} at {config.base_url}.",
            }
        models = [m.get("name", "") for m in resp.json().get("models", [])]
        model_present = any(
            m == config.model or m.split(":")[0] == config.model.split(":")[0] and config.model in m
            for m in models
        )
        if not model_present:
            return {
                "available": False,
                "reason": "model_not_downloaded",
                "installed_models": models,
                "message": (
                    f"Ollama is running at {config.base_url}, but model '{config.model}' is not "
                    f"downloaded (available: {models}). Run: ollama pull {config.model}"
                ),
            }
        return {"available": True, "reason": "ok", "installed_models": models, "message": "ok"}
    except (requests.ConnectionError, requests.Timeout):
        if cli_path is None:
            return {
                "available": False,
                "reason": "ollama_not_installed",
                "message": (
                    "Ollama is not installed or running on this system. "
                    f"Install Ollama and pull a CPU-friendly model (e.g. `ollama pull {config.model}`) "
                    "to enable LLM answer synthesis."
                ),
            }
        return {
            "available": False,
            "reason": "connection_error",
            "message": (
                f"Ollama CLI found at {cli_path}, but server is not reachable at {config.base_url}. "
                "Start Ollama (`ollama serve`) to enable LLM answer synthesis."
            ),
        }
    except Exception as exc:
        return {
            "available": False,
            "reason": "unexpected_error",
            "message": f"Unable to query Ollama at {config.base_url}: {exc}",
        }


def build_grounded_prompt(question: str, retrieval: dict[str, Any]) -> tuple[str, str]:
    """Construct strict grounded system and user prompts from retrieved evidence blocks."""
    system_prompt = (
        "You are a factual AI Data & Model Auditor assistant.\n"
        "Answer the user's question using ONLY the Retrieved Evidence provided below.\n"
        "Strict rules:\n"
        "1. Do NOT invent image IDs, annotation counts, metrics, epochs, or claims.\n"
        "2. If the Retrieved Evidence does not contain enough information, state explicitly: "
        "'The available data does not contain enough information to answer this question.'\n"
        "3. Include exact source references (chunk ID, source_file, image_id, or epoch) for every fact.\n"
        "4. Clearly separate 'Retrieved Facts' from any 'Interpretation / Calculation'."
    )

    evidence_blocks: list[str] = []
    for idx, item in enumerate(retrieval["results"], start=1):
        meta_str = ", ".join(f"{k}={v}" for k, v in sorted(item["metadata"].items()))
        evidence_blocks.append(
            f"[Evidence {idx} | id={item['id']} | source={item['retrieval_source']} | "
            f"sim={item['similarity']:.3f} | {meta_str}]\n{item['document']}"
        )

    notes_block = ""
    if retrieval.get("verification_notes"):
        notes_block = "\n[Exact Record Verification Notes]\n" + "\n".join(
            f"- {n}" for n in retrieval["verification_notes"]
        )

    user_prompt = (
        f"Question: {question}\n\n"
        f"Retrieved Evidence:\n"
        + ("\n\n".join(evidence_blocks) if evidence_blocks else "No matching evidence retrieved.")
        + f"{notes_block}\n\n"
        "Provide a concise, strictly grounded answer citing the evidence IDs and source metadata."
    )
    return system_prompt, user_prompt


def generate_ollama_answer(
    question: str,
    retrieval: dict[str, Any],
    config: OllamaConfig,
) -> dict[str, Any]:
    """
    Call local Ollama `/api/chat` to generate a grounded answer.
    Returns structured status + answer or clear fallback error details.
    """
    if retrieval.get("insufficient_evidence"):
        return {
            "ok": True,
            "mode": "insufficient_evidence_guard",
            "answer": (
                "The available data in the vector store does not contain enough information "
                "to answer this question reliably (no exact record match and low semantic similarity)."
            ),
        }

    status = check_ollama_status(config)
    if not status["available"]:
        return {
            "ok": False,
            "mode": "retrieval_only_fallback",
            "error_reason": status["reason"],
            "error_message": status["message"],
            "answer": None,
        }

    system_prompt, user_prompt = build_grounded_prompt(question, retrieval)
    payload = {
        "model": config.model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "stream": False,
        "options": {"temperature": config.temperature, "num_predict": 384},
    }

    try:
        resp = requests.post(
            f"{config.base_url}/api/chat",
            json=payload,
            timeout=config.timeout_sec,
        )
        if resp.status_code == 404:
            return {
                "ok": False,
                "mode": "retrieval_only_fallback",
                "error_reason": "model_not_downloaded",
                "error_message": (
                    f"Ollama model '{config.model}' not found (HTTP 404). "
                    f"Run: ollama pull {config.model}"
                ),
                "answer": None,
            }
        resp.raise_for_status()
        data = resp.json()
        content = data.get("message", {}).get("content", "").strip()
        if not content:
            return {
                "ok": False,
                "mode": "retrieval_only_fallback",
                "error_reason": "empty_response",
                "error_message": "Ollama returned an empty response.",
                "answer": None,
            }
        return {
            "ok": True,
            "mode": "ollama_llm",
            "model": config.model,
            "answer": content,
        }
    except (requests.ConnectionError, requests.Timeout) as exc:
        return {
            "ok": False,
            "mode": "retrieval_only_fallback",
            "error_reason": "connection_error",
            "error_message": f"Failed to reach Ollama at {config.base_url}: {exc}",
            "answer": None,
        }
    except Exception as exc:
        return {
            "ok": False,
            "mode": "retrieval_only_fallback",
            "error_reason": "llm_error",
            "error_message": f"Ollama inference failed: {exc}",
            "answer": None,
        }


# ---------------------------------------------------------------------------
# 4. Query Runner & Interactive CLI
# ---------------------------------------------------------------------------
def answer_question(
    collection: Any,
    embed_model: Any,
    question: str,
    top_k: int = 5,
    chunk_type: str | None = None,
    image_id: int | None = None,
    epoch: int | None = None,
    ollama_config: OllamaConfig | None = None,
    use_llm: bool = True,
) -> dict[str, Any]:
    """Retrieve grounded evidence and optionally synthesize an answer via Ollama."""
    retrieval = retrieve_context(
        collection=collection,
        embed_model=embed_model,
        question=question,
        top_k=top_k,
        chunk_type=chunk_type,
        image_id=image_id,
        epoch=epoch,
    )

    if use_llm:
        llm_res = generate_ollama_answer(
            question=question,
            retrieval=retrieval,
            config=ollama_config or OllamaConfig(),
        )
    else:
        llm_res = {
            "ok": False,
            "mode": "retrieval_only",
            "error_reason": "disabled_by_flag",
            "error_message": "LLM generation skipped (--no-llm).",
            "answer": None,
        }

    return {"retrieval": retrieval, "llm": llm_res}


def display_query_result(result: dict[str, Any], show_full_evidence: bool = True) -> None:
    """Pretty-print retrieved evidence and grounded answer (or retrieval-only fallback)."""
    retrieval = result["retrieval"]
    llm = result["llm"]

    print("-" * 72)
    print(f"Question: {retrieval['question']}")
    if retrieval["where_filter"]:
        print(f"Metadata Filter: {retrieval['where_filter']}")

    print(f"\nRetrieved Evidence ({len(retrieval['results'])} chunks):")
    for idx, item in enumerate(retrieval["results"], start=1):
        meta = item["metadata"]
        tag = "EXACT+VERIFIED" if item["retrieval_source"] == "exact_record_verified" else "COSINE"
        print(
            f"  [{idx}] id={item['id']} | {tag} | sim={item['similarity']:.4f} | "
            f"type={meta.get('chunk_type')} | src={meta.get('source_file')}"
        )
        if show_full_evidence:
            for line in item["document"].splitlines():
                print(f"      {line}")

    if retrieval.get("verification_notes"):
        print("\nVerification Notes:")
        for note in retrieval["verification_notes"]:
            print(f"  * {note}")

    print("\nAnswer:")
    if llm.get("ok") and llm.get("answer"):
        print(llm["answer"])
    else:
        print(f"[Retrieval-Only Fallback | {llm.get('error_reason')}] {llm.get('error_message')}")
        if retrieval.get("insufficient_evidence"):
            print(
                "Insufficient evidence in the vector database to answer this question."
            )
        elif retrieval["results"]:
            print("Grounded Evidence Summary (from top retrieved record):")
            print(retrieval["results"][0]["document"])
    print("-" * 72)


def interactive_cli(
    collection: Any,
    embed_model: Any,
    top_k: int = 5,
    ollama_config: OllamaConfig | None = None,
    use_llm: bool = True,
) -> None:
    """Run an interactive question-answering loop until the user types `exit`."""
    print("=" * 72)
    print("AI DATA AUDITOR — PHASE 3 RAG QUERY INTERFACE")
    print(f"Collection: {collection.name} ({collection.count()} chunks) | Model: {(ollama_config or OllamaConfig()).model}")
    print("Type a natural-language question, or type 'exit' to quit.")
    print("=" * 72)

    while True:
        try:
            user_input = input("\nQuery> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting RAG Query Interface.")
            break

        if not user_input:
            continue
        if user_input.lower() in {"exit", "quit"}:
            print("Closing RAG Query Interface.")
            break

        res = answer_question(
            collection=collection,
            embed_model=embed_model,
            question=user_input,
            top_k=top_k,
            ollama_config=ollama_config,
            use_llm=use_llm,
        )
        display_query_result(res)


# ---------------------------------------------------------------------------
# 5. Step 2 Verification Suite (`--test`)
# ---------------------------------------------------------------------------
def run_query_tests(
    db_dir: Path = DEFAULT_VECTOR_DB_DIR,
    collection_name: str = DEFAULT_COLLECTION_NAME,
    embedding_model_name: str = DEFAULT_EMBEDDING_MODEL,
) -> None:
    """Verify ChromaDB connection, metadata filters, best-epoch accuracy, fallback & mocked LLM."""
    from unittest.mock import MagicMock, patch

    print("=" * 72)
    print("PHASE 3 — STEP 2: RAG RETRIEVAL & QUERY VERIFICATION TESTS")
    print("=" * 72)

    col = connect_vector_store(db_dir=db_dir, collection_name=collection_name)
    initial_count = col.count()
    current_history = json.loads(DEFAULT_HISTORY_JSON.read_text(encoding="utf-8"))
    expected_count = 158 + len(current_history.get("history", []))
    assert initial_count == expected_count, f"Expected {expected_count} chunks, got {initial_count}"
    print(f"[Test 1] ChromaDB connected (read-only): count={initial_count}")

    embed_model = load_embedding_model(embedding_model_name)

    # Test 2: Exact best-epoch retrieval (must not drift to a semantically similar epoch)
    q_best = "Which epoch achieved the lowest validation loss and what were its metrics?"
    res_best = retrieve_context(col, embed_model, q_best, top_k=4)
    retrieved_ids = [r["id"] for r in res_best["results"]]
    best_record = min(current_history["history"], key=lambda row: float(row["val_loss"]))
    best_epoch_id = f"training_epoch_{int(best_record['epoch']):03d}"
    assert best_epoch_id in retrieved_ids, f"Best epoch {best_epoch_id} missing: {retrieved_ids}"
    assert "training_summary" in retrieved_ids, f"training_summary missing: {retrieved_ids}"
    assert retrieved_ids[0] in {"training_summary", best_epoch_id}, (
        f"Top result should be training_summary or {best_epoch_id}, got {retrieved_ids[0]}"
    )
    print(f"[Test 2] Best epoch retrieval passed: top_ids={retrieved_ids[:3]}")

    # Test 3: Explicit metadata filtering (chunk_type, image_id, epoch)
    res_ep11 = retrieve_context(col, embed_model, "learning rate", top_k=3, chunk_type="training_epoch", epoch=11)
    assert len(res_ep11["results"]) == 1 and res_ep11["results"][0]["id"] == "training_epoch_011"
    res_img143 = retrieve_context(col, embed_model, "circuit board boxes", top_k=3, chunk_type="image_annotation", image_id=143)
    assert len(res_img143["results"]) == 1 and res_img143["results"][0]["id"] == "coco_image_0143"
    print("[Test 3] Metadata filtering passed (epoch=11 -> training_epoch_011, image_id=143 -> coco_image_0143).")

    # Test 4: All 9 sample questions retrieval verification
    sample_questions = [
        "How many PCB images are present in the dataset?",
        "Which images contain multiple circuit boards?",
        "Which image contains the maximum number of circuit boards?",
        "What is the total number of bounding-box annotations?",
        "What was the best training epoch?",
        "Which epoch achieved the lowest validation loss?",
        "What were the precision, recall, and F1-score?",
        "Why did the learning rate decrease?",
        "What are the main limitations of the trained detector?",
    ]
    for q in sample_questions:
        r = retrieve_context(col, embed_model, q, top_k=4)
        assert not r["insufficient_evidence"] and len(r["results"]) > 0
        print(f"  Q: '{q}' -> top={r['results'][0]['id']} ({r['results'][0]['retrieval_source']})")

    # Test 5: Insufficient evidence handling on out-of-domain query
    res_ood = answer_question(
        col,
        embed_model,
        "What was the stock market closing price in Tokyo yesterday?",
        top_k=3,
        use_llm=True,
    )
    assert res_ood["retrieval"]["insufficient_evidence"] is True
    assert res_ood["llm"]["mode"] == "insufficient_evidence_guard"
    print(f"[Test 5] Insufficient-evidence guard passed: '{res_ood['llm']['answer']}'")

    # Test 6: Live Ollama unavailability fallback (no crash, evidence preserved)
    res_fallback = answer_question(
        col,
        embed_model,
        "Which epoch achieved the lowest validation loss?",
        top_k=3,
        ollama_config=OllamaConfig(base_url="http://127.0.0.1:59999", model=DEFAULT_OLLAMA_MODEL),
        use_llm=True,
    )
    assert res_fallback["llm"]["ok"] is False
    assert res_fallback["llm"]["mode"] == "retrieval_only_fallback"
    assert len(res_fallback["retrieval"]["results"]) > 0
    print(f"[Test 6] Retrieval-only fallback passed: reason={res_fallback['llm']['error_reason']}")

    # Test 7: Ollama LLM integration & model-not-downloaded handling (mocked HTTP)
    mock_tags = MagicMock(status_code=200)
    mock_tags.json.return_value = {"models": [{"name": "qwen2.5:1.5b"}]}
    mock_chat = MagicMock(status_code=200)
    current_history = json.loads(DEFAULT_HISTORY_JSON.read_text(encoding="utf-8"))
    expected_best = min(current_history["history"], key=lambda row: float(row["val_loss"]))
    expected_epoch = int(expected_best["epoch"])
    expected_loss = float(expected_best["val_loss"])
    mock_chat.json.return_value = {
        "message": {
            "content": (
                f"Retrieved Facts: Epoch {expected_epoch} achieved the lowest validation loss of {expected_loss:.4f} "
                f"(source: training_epoch_{expected_epoch:03d}, training_summary)."
            )
        }
    }
    with patch("rag_query.requests.get", return_value=mock_tags), patch(
        "rag_query.requests.post", return_value=mock_chat
    ):
        res_mock_llm = answer_question(
            col,
            embed_model,
            "Which epoch achieved the lowest validation loss?",
            top_k=3,
            use_llm=True,
        )
        assert res_mock_llm["llm"]["ok"] is True
        assert res_mock_llm["llm"]["mode"] == "ollama_llm"
        assert f"{expected_loss:.4f}" in res_mock_llm["llm"]["answer"]
        assert f"Epoch {expected_epoch}" in res_mock_llm["llm"]["answer"]
    print("[Test 7] Ollama grounded answer path (mocked HTTP) passed.")

    # Verify DB was NOT modified during queries
    assert col.count() == initial_count
    print(f"[Test 8] Vector DB untouched after queries: count={col.count()}")
    print("=" * 72)
    print("ALL PHASE 3 STEP 2 QUERY & RETRIEVAL TESTS PASSED.")
    print("=" * 72)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Phase 3 Step 2: RAG Retrieval & LLM Query CLI")
    parser.add_argument("--query", type=str, default=None, help="Run a single one-shot query.")
    parser.add_argument("--top-k", type=int, default=5, help="Number of semantic chunks to retrieve.")
    parser.add_argument("--chunk-type", type=str, default=None, help="Optional metadata chunk_type filter.")
    parser.add_argument("--image-id", type=int, default=None, help="Optional metadata image_id filter.")
    parser.add_argument("--epoch", type=int, default=None, help="Optional metadata epoch filter.")
    parser.add_argument("--model", type=str, default=DEFAULT_OLLAMA_MODEL, help="Local Ollama model name.")
    parser.add_argument("--ollama-url", type=str, default=DEFAULT_OLLAMA_URL, help="Ollama server URL.")
    parser.add_argument("--no-llm", action="store_true", help="Skip Ollama LLM and display retrieved evidence only.")
    parser.add_argument("--db-dir", type=Path, default=DEFAULT_VECTOR_DB_DIR)
    parser.add_argument("--collection", type=str, default=DEFAULT_COLLECTION_NAME)
    parser.add_argument("--test", action="store_true", help="Run Step 2 verification tests.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.test:
        run_query_tests(db_dir=args.db_dir, collection_name=args.collection)
        return

    collection = connect_vector_store(db_dir=args.db_dir, collection_name=args.collection)
    embed_model = load_embedding_model(DEFAULT_EMBEDDING_MODEL)
    ollama_cfg = OllamaConfig(base_url=args.ollama_url.rstrip("/"), model=args.model)

    if args.query is not None:
        res = answer_question(
            collection=collection,
            embed_model=embed_model,
            question=args.query,
            top_k=args.top_k,
            chunk_type=args.chunk_type,
            image_id=args.image_id,
            epoch=args.epoch,
            ollama_config=ollama_cfg,
            use_llm=not args.no_llm,
        )
        display_query_result(res)
        return

    interactive_cli(
        collection=collection,
        embed_model=embed_model,
        top_k=args.top_k,
        ollama_config=ollama_cfg,
        use_llm=not args.no_llm,
    )


if __name__ == "__main__":
    main()
