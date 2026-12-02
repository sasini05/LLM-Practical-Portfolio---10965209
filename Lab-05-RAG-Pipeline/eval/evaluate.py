"""Group 1 RAG evaluation: retrieval metrics and optional answer generation.

Run from your RAG_Project folder:
    python eval/evaluate.py --limit 5 --modes vector hybrid_rerank --retrieval-only
    python eval/evaluate.py --limit 5 --modes vector hybrid_rerank
    python eval/evaluate.py
"""

import argparse
import csv
import json
import sys
from pathlib import Path
from statistics import mean

# Make the main project files importable when this script is inside eval/.
PROJECT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_DIR))

from hybrid_retrieval import MODES, retrieve
from ingest import collection_count
from rag_pipeline import generate_answer

EVAL_DIR = Path(__file__).resolve().parent


def normalize(value):
    """Use consistent case, spaces and underscores when comparing names."""
    return " ".join(str(value).lower().replace("_", " ").split())


def relevant(chunk, question):
    """A hit must match both the source PDF and its expected PDF page."""
    document = normalize(chunk.metadata.get("filename", ""))
    expected_document = normalize(question["gold_document_contains"])
    return (expected_document in document and chunk.page in question["gold_pages"])


def answer_has_keywords(answer, keyword_groups):
    """Simple approximate answer check; always inspect sample answers manually."""
    answer = normalize(answer)
    return all(any(normalize(term) in answer for term in group)
               for group in keyword_groups)


def evaluate_one(question, mode, top_k, answer_k, retrieval_only):
    chunks, retrieval_timing = retrieve(
        question["question"],
        mode=mode,
        top_n=top_k,
    )

    # Retrieval metrics: page-based relevance among the top K chunks.
    matched_pages = {c.page for c in chunks if relevant(c, question)}
    gold_pages = set(question["gold_pages"])
    recall = len(matched_pages) / len(gold_pages)
    hit = 1 if matched_pages else 0
    first_relevant_rank = next(
        (rank for rank, chunk in enumerate(chunks, start=1)
         if relevant(chunk, question)),
        None,
    )
    reciprocal_rank = 1 / first_relevant_rank if first_relevant_rank else 0

    answer = ""
    generation_ms = 0.0
    correctness = None
    if not retrieval_only:
        generated = generate_answer(question["question"], chunks[:answer_k])
        answer = str(generated["answer"])
        generation_ms = generated["timings"]["generation_ms"]
        correctness = int(answer_has_keywords(answer, question["keywords"]))

    return {
        "id": question["id"],
        "mode": mode,
        "question": question["question"],
        "reference_answer": question["reference_answer"],
        "gold_pages": sorted(gold_pages),
        "retrieved_pages": [c.page for c in chunks],
        "retrieved_sources": [
            {
                "filename": c.metadata.get("filename", "Unknown"),
                "page": c.page,
                "preview": c.text[:180].replace("\n", " "),
            }
            for c in chunks
        ],
        "hit_at_5": hit,
        "recall_at_5": recall,
        "reciprocal_rank_at_5": reciprocal_rank,
        "answer": answer,
        "keyword_correct": correctness,
        "retrieval_ms": round(retrieval_timing["total_ms"], 1),
        "generation_ms": round(generation_ms, 1),
        "total_ms": round(retrieval_timing["total_ms"] + generation_ms, 1),
    }


def main():
    parser = argparse.ArgumentParser(description="Evaluate Group 1 RAG retrieval modes")
    parser.add_argument("--limit", type=int, default=25, help="Number of questions")
    parser.add_argument("--modes", nargs="+", choices=MODES, default=list(MODES))
    parser.add_argument("--top-k", type=int, default=5, help="Retrieved chunks to score")
    parser.add_argument("--answer-k", type=int, default=3, help="Chunks used in LLM prompt")
    parser.add_argument("--retrieval-only", action="store_true", help="Skip LLM generation")
    args = parser.parse_args()

    if args.top_k != 5:
        parser.error("Use --top-k 5 so reported Recall@5 and MRR@5 are accurate")
    if args.answer_k < 1 or args.answer_k > args.top_k:
        parser.error("--answer-k must be between 1 and --top-k")
    if args.limit < 1:
        parser.error("--limit must be greater than zero")

    if collection_count() == 0:
        parser.error("Chroma is empty. Start Streamlit and index the handbook PDF first")

    questions = json.loads((EVAL_DIR / "questions.json").read_text(encoding="utf-8"))
    questions = questions[:args.limit]
    details = []
    summary = []

    for mode in args.modes:
        print(f"\n=== {mode} ({len(questions)} questions) ===", flush=True)
        mode_rows = []
        for index, question in enumerate(questions, start=1):
            print(f"{index}/{len(questions)} {question['id']} ", end="", flush=True)
            record = evaluate_one(
                question, mode, args.top_k, args.answer_k, args.retrieval_only
            )
            mode_rows.append(record)
            details.append(record)
            print(f"Recall@5={record['recall_at_5']:.0f}  MRR contribution={record['reciprocal_rank_at_5']:.2f}", flush=True)

        row = {
            "mode": mode,
            "questions": len(mode_rows),
            "recall_at_5": round(mean(r["recall_at_5"] for r in mode_rows), 4),
            "hit_at_5": round(mean(r["hit_at_5"] for r in mode_rows), 4),
            "mrr_at_5": round(mean(r["reciprocal_rank_at_5"] for r in mode_rows), 4),
            "keyword_correctness": (
                "N/A" if args.retrieval_only
                else round(mean(r["keyword_correct"] for r in mode_rows), 4)
            ),
            "retrieval_ms": round(mean(r["retrieval_ms"] for r in mode_rows), 1),
            "generation_ms": round(mean(r["generation_ms"] for r in mode_rows), 1),
            "total_ms": round(mean(r["total_ms"] for r in mode_rows), 1),
        }
        summary.append(row)

    suffix = "_retrieval_only" if args.retrieval_only else ""
    (EVAL_DIR / f"results{suffix}.json").write_text(
        json.dumps(details, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    with (EVAL_DIR / f"summary{suffix}.csv").open(
        "w", newline="", encoding="utf-8"
    ) as file:
        writer = csv.DictWriter(file, fieldnames=summary[0].keys())
        writer.writeheader()
        writer.writerows(summary)

    print("\n--- SUMMARY ---")
    for row in summary:
        print(
            f"{row['mode']:16} Recall@5={row['recall_at_5']:.3f} "
            f"MRR@5={row['mrr_at_5']:.3f} "
            f"Correctness={row['keyword_correctness']} "
            f"Total={row['total_ms']:.0f}ms"
        )
    print(f"\nSaved results in: {EVAL_DIR}")
    print("Important: keyword correctness is approximate; manually check answers.")


if __name__ == "__main__":
    main()
