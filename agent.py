"""
Phase 3 — Step 3: Agentic RAG Data Auditor (`agent.py`).

Combines ChromaDB semantic retrieval (`rag_query.py`) with exact custom Python
auditor tools (`auditor_tools.py`). When local Ollama is available, an LLM
selects between RAG retrieval, tool invocation, or refusal and synthesizes a
grounded answer from both tool outputs and RAG evidence. When Ollama is
unavailable, a transparent deterministic fallback selects and executes the
appropriate Python tool without claiming autonomous LLM reasoning.
"""

from __future__ import annotations

import argparse
import json
import re
from typing import Any

import requests

from auditor_tools import TOOL_REGISTRY, execute_tool
from rag_ingestion import (
    DEFAULT_COLLECTION_NAME,
    DEFAULT_EMBEDDING_MODEL,
    DEFAULT_HISTORY_JSON,
    DEFAULT_VECTOR_DB_DIR,
    load_embedding_model,
)
from rag_query import (
    DEFAULT_OLLAMA_MODEL,
    DEFAULT_OLLAMA_URL,
    OllamaConfig,
    check_ollama_status,
    connect_vector_store,
    retrieve_context,
)


# ---------------------------------------------------------------------------
# 1. Deterministic Routing Fallback & Out-of-Domain Guard
# ---------------------------------------------------------------------------
def select_action_deterministic(
    question: str,
    retrieval: dict[str, Any],
) -> dict[str, Any]:
    """
    Deterministically select a custom Python tool, RAG-only answer, or refusal
    when local Ollama LLM reasoning is unavailable.
    """
    q = question.lower()

    # Check specific image lookup first (e.g., "image_143.jpg", "image 143", "image_id 5")
    img_match = re.search(r"\b(?:image_id\s*=?\s*|image[_\s#]+)0*(\d+)\b", q)
    if img_match and any(
        kw in q
        for kw in ("lookup", "look up", "details", "metadata", "dimensions", "boxes", "annotations", "show", "about", "what is in", "tell me")
    ):
        img_id = int(img_match.group(1))
        return {
            "action": "call_tool",
            "tool_name": "get_image_annotations",
            "arguments": {"image_id": img_id},
            "reason": f"Question requests exact annotation/metadata details for image_id={img_id}.",
        }

    # Bounding-box area / percentage / small-box questions -> analyze_bounding_boxes
    if any(
        kw in q
        for kw in (
            "smaller than",
            "below 5%",
            "below 2%",
            "5%",
            "2%",
            "small box",
            "small boxes",
            "bounding box area",
            "bounding-box area",
            "box area",
            "image area",
            "average box",
            "minimum box",
            "maximum box",
        )
    ):
        return {
            "action": "call_tool",
            "tool_name": "analyze_bounding_boxes",
            "arguments": {},
            "reason": "Question requires exact bounding-box area and percentage calculations.",
        }

    # Class distribution / imbalance -> analyze_class_distribution
    if any(
        kw in q
        for kw in ("class distribution", "imbalance", "percentage distribution", "per category", "categories distribution")
    ):
        return {
            "action": "call_tool",
            "tool_name": "analyze_class_distribution",
            "arguments": {},
            "reason": "Question asks about class counts, distribution percentages, or class imbalance.",
        }

    # Training metrics / best epoch / lowest val loss / LR / early stopping -> analyze_training_metrics
    if any(
        kw in q
        for kw in (
            "lowest validation",
            "lowest val",
            "best epoch",
            "best validation",
            "training metric",
            "precision",
            "recall",
            "f1",
            "map",
            "learning rate",
            "early stopping",
            "stopped",
            "highest precision",
            "highest recall",
            "highest map",
        )
    ):
        return {
            "action": "call_tool",
            "tool_name": "analyze_training_metrics",
            "arguments": {},
            "reason": "Question requires exact training history metrics and best-epoch statistics.",
        }

    # Dataset statistics -> get_dataset_statistics
    if any(
        kw in q
        for kw in (
            "dataset statistics",
            "how many pcb",
            "how many images",
            "total images",
            "total annotations",
            "average objects",
            "multiple circuit",
            "multiple objects",
            "without annotations",
            "maximum number of circuit",
        )
    ):
        return {
            "action": "call_tool",
            "tool_name": "get_dataset_statistics",
            "arguments": {},
            "reason": "Question requires exact dataset-level counts from instances.json.",
        }

    if img_match:
        img_id = int(img_match.group(1))
        return {
            "action": "call_tool",
            "tool_name": "get_image_annotations",
            "arguments": {"image_id": img_id},
            "reason": f"Question references image_id={img_id}.",
        }

    # Refuse unsupported out-of-domain queries when RAG evidence is insufficient
    if retrieval.get("insufficient_evidence"):
        return {
            "action": "refuse",
            "tool_name": None,
            "arguments": {},
            "reason": "No applicable auditor tool and retrieved RAG similarity is below relevance threshold.",
        }

    return {
        "action": "rag_only",
        "tool_name": None,
        "arguments": {},
        "reason": "General dataset/training query answerable directly from retrieved RAG context.",
    }


# ---------------------------------------------------------------------------
# 2. Ollama LLM Tool Router & Grounded Answer Synthesis
# ---------------------------------------------------------------------------
def _build_tool_catalog_text() -> str:
    lines = []
    for name, info in TOOL_REGISTRY.items():
        params = info["parameters"] if info["parameters"] else "none"
        lines.append(f"- {name}(params={params}): {info['description']}")
    return "\n".join(lines)


def decide_action_with_ollama(
    question: str,
    retrieval: dict[str, Any],
    config: OllamaConfig,
) -> dict[str, Any] | None:
    """
    Ask local Ollama to decide between calling one of the 5 Python tools,
    using RAG evidence directly, or refusing unsupported questions.
    Returns None if LLM output cannot be parsed so caller can fall back cleanly.
    """
    system_prompt = (
        "You are an AI Data & Model Auditor router.\n"
        "Decide whether the user's question requires calling a Python tool, can be answered "
        "from RAG context alone, or must be refused because the project data cannot answer it.\n"
        "Available Python tools:\n"
        f"{_build_tool_catalog_text()}\n\n"
        "Respond with ONLY valid JSON matching:\n"
        '{"action": "call_tool" | "rag_only" | "refuse", '
        '"tool_name": "<tool_name or null>", '
        '"arguments": {"image_id": 123} or {}, '
        '"reason": "<short reason>"}'
    )
    rag_preview = "\n".join(
        f"- {r['id']} (sim={r['similarity']:.3f}): {r['document'].splitlines()[0]}"
        for r in retrieval.get("results", [])[:3]
    )
    user_prompt = f"Question: {question}\n\nTop RAG Hits:\n{rag_preview or 'None'}"

    try:
        resp = requests.post(
            f"{config.base_url}/api/chat",
            json={
                "model": config.model,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                "stream": False,
                "options": {"temperature": 0.0, "num_predict": 128},
            },
            timeout=config.timeout_sec,
        )
        resp.raise_for_status()
        raw_text = resp.json().get("message", {}).get("content", "").strip()
        json_match = re.search(r"\{.*\}", raw_text, re.DOTALL)
        if not json_match:
            return None
        parsed = json.loads(json_match.group(0))
        action = parsed.get("action")
        if action not in {"call_tool", "rag_only", "refuse"}:
            return None
        tool_name = parsed.get("tool_name")
        arguments = parsed.get("arguments") or {}
        if not isinstance(arguments, dict):
            return None
        if action == "call_tool":
            if tool_name not in TOOL_REGISTRY:
                return None
            allowed_arguments = set(TOOL_REGISTRY[tool_name]["parameters"])
            if set(arguments) - allowed_arguments or allowed_arguments - set(arguments):
                return None
            if tool_name == "get_image_annotations":
                image_id = arguments.get("image_id")
                if isinstance(image_id, bool) or not isinstance(image_id, int):
                    return None
        elif tool_name is not None or arguments:
            return None
        return {
            "action": action,
            "tool_name": tool_name,
            "arguments": arguments,
            "reason": parsed.get("reason") or "Selected by Ollama router.",
        }
    except Exception:
        return None


def synthesize_answer_with_ollama(
    question: str,
    decision: dict[str, Any],
    tool_result: dict[str, Any] | None,
    retrieval: dict[str, Any],
    config: OllamaConfig,
    error_details: list[str] | None = None,
) -> str | None:
    """Use local Ollama to produce a concise grounded explanation from tool + RAG evidence."""
    system_prompt = (
        "You are a factual AI Data & Model Auditor assistant.\n"
        "Answer using ONLY the Python Tool Output and Retrieved RAG Evidence below.\n"
        "Never invent numbers, image IDs, epochs, or metrics. Cite exact sources and tool names."
    )
    rag_text = "\n\n".join(
        f"[{r['id']} | {r['metadata'].get('source_file')}]\n{r['document']}"
        for r in retrieval.get("results", [])[:3]
    )
    tool_text = json.dumps(tool_result, indent=2) if tool_result is not None else "No tool executed."
    user_prompt = (
        f"Question: {question}\n\n"
        f"Tool Called: {decision.get('tool_name')}\n"
        f"Tool Output:\n{tool_text}\n\n"
        f"Retrieved RAG Evidence:\n{rag_text}"
    )

    try:
        resp = requests.post(
            f"{config.base_url}/api/chat",
            json={
                "model": config.model,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                "stream": False,
                "options": {"temperature": config.temperature, "num_predict": 192},
            },
            timeout=config.timeout_sec,
        )
        resp.raise_for_status()
        content = resp.json().get("message", {}).get("content", "").strip()
        return content or None
    except Exception as exc:
        if error_details is not None:
            error_details.append(f"{type(exc).__name__}: {exc}")
        return None


# ---------------------------------------------------------------------------
# 3. Deterministic Grounded Formatter (Fallback when Ollama is Unavailable)
# ---------------------------------------------------------------------------
def format_deterministic_tool_answer(
    tool_name: str,
    tool_result: dict[str, Any],
) -> str:
    """Format exact Python tool outputs clearly when LLM synthesis is unavailable."""
    if tool_name == "analyze_bounding_boxes":
        return (
            f"From `analyze_bounding_boxes()` (source: {tool_result['source_file']}):\n"
            f"- Total boxes analyzed: {tool_result['total_boxes_analyzed']}\n"
            f"- Box area (px^2): min={tool_result['min_box_area_px']:.2f}, "
            f"avg={tool_result['avg_box_area_px']:.2f}, max={tool_result['max_box_area_px']:.2f}\n"
            f"- Bounding boxes < 5% of image area: {tool_result['small_boxes_below_5pct_count']} "
            f"(in image_ids={tool_result['small_boxes_below_5pct_image_ids']})\n"
            f"- Bounding boxes < 2% of image area: {tool_result['very_small_boxes_below_2pct_count']} "
            f"(in image_ids={tool_result['very_small_boxes_below_2pct_image_ids']})"
        )

    if tool_name == "analyze_training_metrics":
        bm = tool_result["best_epoch_metrics"]
        es = tool_result["early_stopping"]
        return (
            f"From `analyze_training_metrics()` (source: {tool_result['source_file']}):\n"
            f"- Best validation epoch: Epoch {tool_result['best_epoch']} "
            f"(lowest val_loss={tool_result['lowest_val_loss']:.4f})\n"
            f"- Epoch {bm['epoch']} metrics: Precision={bm['precision']:.4f}, "
            f"Recall={bm['recall']:.4f}, F1={bm['f1']:.4f}, mAP@0.50={bm['map50']:.4f}, "
            f"MeanIoU={bm['mean_iou']:.4f}\n"
            f"- Highest metrics across all epochs: Precision={tool_result['highest_precision']}, "
            f"Recall={tool_result['highest_recall']}, F1={tool_result['highest_f1']}, "
            f"mAP@0.50={tool_result['highest_map50']}\n"
            f"- Learning rate: initial={tool_result['initial_learning_rate']}, "
            f"final={tool_result['final_learning_rate']} ({tool_result['scheduler']})\n"
            f"- Early stopping: triggered={es['triggered']}, stopped_at_epoch={es['stopped_at_epoch']}, "
            f"patience={es['patience']}"
        )

    if tool_name == "get_dataset_statistics":
        return (
            f"From `get_dataset_statistics()` (source: {tool_result['source_file']}):\n"
            f"- Total images: {tool_result['total_images']} | Total annotations: {tool_result['total_annotations']}\n"
            f"- Objects per category: {tool_result['objects_per_category']}\n"
            f"- Multi-object images: {tool_result['multi_object_image_count']} | "
            f"Unannotated images: {tool_result['images_without_annotations_count']} | "
            f"Average objects/image: {tool_result['average_objects_per_image']}"
        )

    if tool_name == "analyze_class_distribution":
        return (
            f"From `analyze_class_distribution()` (source: {tool_result['source_file']}):\n"
            f"- Counts: {tool_result['counts_per_category']} | "
            f"Percentages: {tool_result['percentage_distribution']}\n"
            f"- Imbalance: {tool_result['imbalance_summary']}"
        )

    if tool_name == "get_image_annotations":
        if not tool_result.get("found"):
            return f"From `get_image_annotations()`: {tool_result.get('error')}"
        return (
            f"From `get_image_annotations(image_id={tool_result['image_id']})`:\n"
            f"- Filename: {tool_result['file_name']} ({tool_result['width']}x{tool_result['height']} px)\n"
            f"- Objects: {tool_result['num_objects']} | Annotations: {tool_result['annotations']}\n"
            f"- Metadata: {tool_result['metadata']}"
        )

    return json.dumps(tool_result, indent=2)


# ---------------------------------------------------------------------------
# 4. Agent Turn Execution Loop
# ---------------------------------------------------------------------------
def run_agent_turn(
    collection: Any,
    embed_model: Any,
    question: str,
    top_k: int = 5,
    ollama_config: OllamaConfig | None = None,
    use_llm: bool = True,
) -> dict[str, Any]:
    """Execute one complete Agentic RAG turn: retrieve -> route -> tool -> synthesize."""
    cfg = ollama_config or OllamaConfig()
    retrieval = retrieve_context(
        collection=collection,
        embed_model=embed_model,
        question=question,
        top_k=top_k,
    )

    ollama_status = check_ollama_status(cfg) if use_llm else {"available": False, "reason": "disabled_by_flag", "message": "LLM disabled (--no-llm)."}
    llm_available = bool(ollama_status["available"])

    if llm_available:
        decision = decide_action_with_ollama(question, retrieval, cfg)
        if decision is None:
            decision = select_action_deterministic(question, retrieval)
            routing_mode = "llm_available_deterministic_route_fallback"
        else:
            routing_mode = "ollama_llm_agent"
    else:
        decision = select_action_deterministic(question, retrieval)
        routing_mode = "deterministic_fallback"

    tool_name = decision.get("tool_name")
    tool_args = decision.get("arguments") or {}
    tool_result: dict[str, Any] | None = None

    if decision["action"] == "call_tool" and tool_name:
        tool_result = execute_tool(tool_name, tool_args)

    synthesis_errors: list[str] = []
    if decision["action"] == "refuse":
        answer = (
            "Refused (Insufficient Evidence): The available COCO dataset, training records, "
            "and ChromaDB vector store do not contain enough information to answer this question."
        )
        answer_mode = "refused_insufficient_evidence"
    elif llm_available:
        llm_answer = synthesize_answer_with_ollama(
            question, decision, tool_result, retrieval, cfg, error_details=synthesis_errors
        )
        if llm_answer:
            answer = llm_answer
            answer_mode = "ollama_llm_synthesized"
        else:
            answer_mode = "deterministic_fallback"
            answer = (
                format_deterministic_tool_answer(tool_name, tool_result)
                if tool_result is not None and tool_name
                else (retrieval["results"][0]["document"] if retrieval["results"] else "No evidence found.")
            )
    else:
        answer_mode = "deterministic_fallback"
        fallback_notice = (
            f"[Deterministic Fallback — LLM Reasoning Unavailable ({ollama_status['reason']}): "
            f"{ollama_status['message']}]"
        )
        if tool_result is not None and tool_name:
            answer = f"{fallback_notice}\n{format_deterministic_tool_answer(tool_name, tool_result)}"
        elif retrieval["results"]:
            answer = f"{fallback_notice}\nTop Retrieved RAG Record ({retrieval['results'][0]['id']}):\n{retrieval['results'][0]['document']}"
        else:
            answer = f"{fallback_notice}\nNo relevant evidence found."

    return {
        "question": question,
        "routing_mode": routing_mode,
        "answer_mode": answer_mode,
        "decision": decision,
        "tool_result": tool_result,
        "rag_ids": [r["id"] for r in retrieval["results"]],
        "retrieval": retrieval,
        "answer": answer,
        "llm_synthesis_error": synthesis_errors[0] if synthesis_errors else None,
    }


def display_agent_result(res: dict[str, Any]) -> None:
    """Print structured trace of routing mode, tool called, tool result, RAG IDs, and answer."""
    dec = res["decision"]
    print("=" * 72)
    print(f"Question      : {res['question']}")
    print(f"Routing Mode  : {res['routing_mode']} | Answer Mode: {res['answer_mode']}")
    print(f"Action        : {dec['action']} | Reason: {dec.get('reason')}")
    if dec.get("tool_name"):
        print(f"Tool Called   : {dec['tool_name']}(arguments={dec.get('arguments', {})})")
        print("Tool Output   :")
        print(json.dumps(res["tool_result"], indent=2))
    else:
        print("Tool Called   : None")
    print(f"RAG Evidence  : {res['rag_ids']}")
    print("\nFinal Answer  :")
    print(res["answer"])
    print("=" * 72)


# ---------------------------------------------------------------------------
# 5. Required Demonstrations & Step 3 Verification Tests
# ---------------------------------------------------------------------------
def run_required_demos(
    collection: Any,
    embed_model: Any,
    ollama_config: OllamaConfig | None = None,
    use_llm: bool = True,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run Scenario A (Bounding-box analysis) and Scenario B (Training analysis)."""
    scenario_a_q = (
        "How many bounding boxes are smaller than 5% of their image area, "
        "and which images contain them?"
    )
    scenario_b_q = (
        "Which epoch achieved the lowest validation loss, and what were its "
        "precision, recall, F1-score, and mAP?"
    )

    print("\n>>> SCENARIO A: BOUNDING-BOX ANALYSIS")
    res_a = run_agent_turn(collection, embed_model, scenario_a_q, ollama_config=ollama_config, use_llm=use_llm)
    display_agent_result(res_a)

    print("\n>>> SCENARIO B: TRAINING ANALYSIS")
    res_b = run_agent_turn(collection, embed_model, scenario_b_q, ollama_config=ollama_config, use_llm=use_llm)
    display_agent_result(res_b)
    return res_a, res_b


def run_agent_tests() -> None:
    """Run full Step 3 test suite: tools, scenarios A & B, fallback, mocked LLM, refusal."""
    from unittest.mock import MagicMock, patch
    from auditor_tools import run_tool_tests

    run_tool_tests()

    col = connect_vector_store(DEFAULT_VECTOR_DB_DIR, DEFAULT_COLLECTION_NAME)
    initial_db_count = col.count()
    embed_model = load_embedding_model(DEFAULT_EMBEDDING_MODEL)

    # 1. Both required scenarios under live fallback (Ollama unavailable)
    offline_cfg = OllamaConfig(base_url="http://127.0.0.1:59999", model=DEFAULT_OLLAMA_MODEL)
    res_a, res_b = run_required_demos(col, embed_model, ollama_config=offline_cfg, use_llm=True)
    assert res_a["routing_mode"] == "deterministic_fallback"
    assert res_a["decision"]["tool_name"] == "analyze_bounding_boxes"
    assert res_a["tool_result"]["small_boxes_below_5pct_count"] == 5
    assert res_b["decision"]["tool_name"] == "analyze_training_metrics"
    with open(DEFAULT_HISTORY_JSON, "r", encoding="utf-8") as f:
        expected_history = json.load(f)
    expected_best = min(expected_history["history"], key=lambda row: float(row["val_loss"]))
    assert res_b["tool_result"]["best_epoch"] == int(expected_best["epoch"])
    assert abs(res_b["tool_result"]["lowest_val_loss"] - float(expected_best["val_loss"])) < 1e-6

    # 2. Additional tool routing checks (dataset stats, class dist, image lookup, invalid ID)
    res_ds = run_agent_turn(col, embed_model, "Show overall dataset statistics and average objects per image.", ollama_config=offline_cfg)
    assert res_ds["decision"]["tool_name"] == "get_dataset_statistics"
    res_cls = run_agent_turn(col, embed_model, "Analyze the class distribution and class imbalance.", ollama_config=offline_cfg)
    assert res_cls["decision"]["tool_name"] == "analyze_class_distribution"
    res_img = run_agent_turn(col, embed_model, "Look up annotations for image 143.", ollama_config=offline_cfg)
    assert res_img["decision"]["tool_name"] == "get_image_annotations"
    assert res_img["tool_result"]["num_objects"] == 5
    res_bad_img = run_agent_turn(col, embed_model, "Look up annotations for image 9999.", ollama_config=offline_cfg)
    assert res_bad_img["tool_result"]["found"] is False

    # 3. Insufficient-evidence refusal check
    res_ood = run_agent_turn(col, embed_model, "Who won the World Cup in 1998?", ollama_config=offline_cfg)
    assert res_ood["decision"]["action"] == "refuse"
    assert res_ood["answer_mode"] == "refused_insufficient_evidence"
    print(f"[Test] Out-of-domain refusal passed: {res_ood['answer']}")

    # 4. Malformed Ollama tool arguments must fall back to deterministic routing.
    mock_bad_route = MagicMock(status_code=200)
    mock_bad_route.json.return_value = {
        "message": {
            "content": json.dumps(
                {
                    "action": "call_tool",
                    "tool_name": "get_image_annotations",
                    "arguments": {"image_id": [143]},
                }
            )
        }
    }
    with patch("agent.requests.post", return_value=mock_bad_route):
        assert decide_action_with_ollama("Look up image 143.", {}, offline_cfg) is None
    print("[Test] Malformed Ollama tool arguments rejected safely.")

    # 5. Mocked Ollama autonomous LLM tool routing + grounded synthesis
    mock_tags = MagicMock(status_code=200)
    mock_tags.json.return_value = {"models": [{"name": "qwen2.5:1.5b"}]}
    mock_route = MagicMock(status_code=200)
    mock_route.json.return_value = {
        "message": {
            "content": '{"action": "call_tool", "tool_name": "analyze_bounding_boxes", "arguments": {}, "reason": "Requires exact box area percentage counts."}'
        }
    }
    mock_synth = MagicMock(status_code=200)
    mock_synth.json.return_value = {
        "message": {
            "content": "Using `analyze_bounding_boxes()`, 5 bounding boxes (out of 173) cover less than 5% of image area, found in image_ids=[35, 83, 119, 143]."
        }
    }
    with patch("rag_query.requests.get", return_value=mock_tags), patch(
        "agent.requests.post", side_effect=[mock_route, mock_synth]
    ):
        res_llm = run_agent_turn(
            col,
            embed_model,
            "How many bounding boxes are smaller than 5% of their image area, and which images contain them?",
            use_llm=True,
        )
        assert res_llm["routing_mode"] == "ollama_llm_agent"
        assert res_llm["answer_mode"] == "ollama_llm_synthesized"
        assert res_llm["decision"]["tool_name"] == "analyze_bounding_boxes"
        assert "5 bounding boxes" in res_llm["answer"]
    print("[Test] Mocked Ollama LLM tool-calling & synthesis passed.")

    assert col.count() == initial_db_count
    print(f"[Test] Vector DB untouched: count={col.count()}")
    print("=" * 72)
    print("ALL PHASE 3 STEP 3 AGENT & TOOL TESTS PASSED.")
    print("=" * 72)


def run_live_agent_test(ollama_config: OllamaConfig | None = None) -> str:
    """Run the required agent scenarios against a real local Ollama server, or skip."""
    cfg = ollama_config or OllamaConfig()
    # Live test prompts include retrieved records and tool output; give small CPU
    # models extra time without changing the normal interactive timeout.
    cfg.timeout_sec = max(cfg.timeout_sec, 180)
    status = check_ollama_status(cfg)
    if not status.get("available"):
        print(f"[SKIP] Live Ollama test: {status.get('message', status.get('reason'))}")
        return "skipped"

    print(f"[LIVE] Ollama reachable; model available: {cfg.model}")
    col = connect_vector_store(DEFAULT_VECTOR_DB_DIR, DEFAULT_COLLECTION_NAME)
    initial_count = col.count()
    embed_model = load_embedding_model(DEFAULT_EMBEDDING_MODEL)

    scenarios = [
        (
            "How many bounding boxes are smaller than 5% of their image area, and which images contain them?",
            "analyze_bounding_boxes",
        ),
        (
            "Which epoch achieved the lowest validation loss, and what were precision, recall, F1-score, and mAP?",
            "analyze_training_metrics",
        ),
    ]
    for index, (question, expected_tool) in enumerate(scenarios, start=1):
        result = run_agent_turn(
            col, embed_model, question, ollama_config=cfg, use_llm=True
        )
        actual_tool = result["decision"].get("tool_name")
        if result["routing_mode"] != "ollama_llm_agent" or actual_tool != expected_tool:
            raise AssertionError(
                f"Live scenario {index} expected Ollama to route to {expected_tool}; "
                f"got routing={result['routing_mode']}, tool={actual_tool}."
            )
        if result["tool_result"] is None:
            raise AssertionError(f"Live scenario {index} did not execute its selected tool.")
        if result["answer_mode"] != "ollama_llm_synthesized":
            raise AssertionError(
                f"Live scenario {index} did not complete Ollama synthesis: "
                f"{result['answer_mode']} ({result.get('llm_synthesis_error') or 'no response detail'})"
            )
        print(
            f"[PASS] Live scenario {index}: routed to {actual_tool}, tool executed, "
            "Ollama synthesized an answer."
        )

    if col.count() != initial_count:
        raise AssertionError(
            f"Live agent query changed ChromaDB count: {initial_count} -> {col.count()}"
        )
    print(f"[PASS] ChromaDB remained unchanged at {initial_count} records.")
    return "passed"


def interactive_agent_cli(
    collection: Any,
    embed_model: Any,
    ollama_config: OllamaConfig,
    use_llm: bool = True,
) -> None:
    """Interactive Agentic RAG Data Auditor REPL (`exit` to close)."""
    print("=" * 72)
    print("AI DATA AUDITOR — PHASE 3 AGENTIC RAG INTERFACE")
    print(f"Vector Store: {collection.name} ({collection.count()} chunks) | Tools: {len(TOOL_REGISTRY)}")
    print("Type a question, or type 'exit' to quit.")
    print("=" * 72)

    while True:
        try:
            q = input("\nAgent> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting Agentic RAG Auditor.")
            break
        if not q:
            continue
        if q.lower() in {"exit", "quit"}:
            print("Closing Agentic RAG Auditor.")
            break
        res = run_agent_turn(collection, embed_model, q, ollama_config=ollama_config, use_llm=use_llm)
        display_agent_result(res)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Phase 3 Step 3: Agentic RAG Data Auditor")
    parser.add_argument("--query", type=str, default=None, help="Run a single question through the agent.")
    parser.add_argument("--demo", action="store_true", help="Run Scenario A and Scenario B tool demonstrations.")
    parser.add_argument("--test", action="store_true", help="Run all Step 3 tool and agent tests.")
    parser.add_argument("--live-test", action="store_true", help="Run real Ollama scenarios, or skip if unavailable.")
    parser.add_argument("--model", type=str, default=DEFAULT_OLLAMA_MODEL)
    parser.add_argument("--ollama-url", type=str, default=DEFAULT_OLLAMA_URL)
    parser.add_argument("--no-llm", action="store_true", help="Force deterministic fallback mode.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.test:
        run_agent_tests()
        return

    cfg = OllamaConfig(base_url=args.ollama_url.rstrip("/"), model=args.model)
    if args.live_test:
        run_live_agent_test(ollama_config=cfg)
        return

    col = connect_vector_store(DEFAULT_VECTOR_DB_DIR, DEFAULT_COLLECTION_NAME)
    embed_model = load_embedding_model(DEFAULT_EMBEDDING_MODEL)

    if args.demo:
        run_required_demos(col, embed_model, ollama_config=cfg, use_llm=not args.no_llm)
        return

    if args.query is not None:
        res = run_agent_turn(col, embed_model, args.query, ollama_config=cfg, use_llm=not args.no_llm)
        display_agent_result(res)
        return

    interactive_agent_cli(col, embed_model, ollama_config=cfg, use_llm=not args.no_llm)


if __name__ == "__main__":
    main()
