"""Retrieval quality metrics for manually verified TE evidence queries."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .retrieval import BM25Index, SearchHit


@dataclass(frozen=True)
class QueryCase:
    id: str
    split: str
    query: str
    relevant_docs: tuple[str, ...]


def load_queries(path: Path) -> list[QueryCase]:
    rows = json.loads(path.read_text(encoding="utf-8"))
    return [
        QueryCase(
            id=row["id"],
            split=row["split"],
            query=row["query"],
            relevant_docs=tuple(row["relevant_docs"]),
        )
        for row in rows
    ]


def evaluate_query(
    case: QueryCase,
    hits: list[SearchHit],
    *,
    cutoffs: tuple[int, ...] = (1, 3, 5),
) -> dict[str, Any]:
    """Compute document-level hit, recall and reciprocal rank."""

    relevant = set(case.relevant_docs)
    retrieved_docs: list[str] = []
    first_relevant_rank = None
    for rank, hit in enumerate(hits, start=1):
        doc = hit.chunk.source_path
        if doc not in retrieved_docs:
            retrieved_docs.append(doc)
        if first_relevant_rank is None and doc in relevant:
            first_relevant_rank = rank

    result: dict[str, Any] = {
        "id": case.id,
        "split": case.split,
        "query": case.query,
        "first_relevant_rank": first_relevant_rank,
        "mrr": 1.0 / first_relevant_rank if first_relevant_rank else 0.0,
        "retrieved_docs": retrieved_docs,
    }
    for cutoff in cutoffs:
        found = {doc for doc in retrieved_docs[:cutoff] if doc in relevant}
        result[f"hit@{cutoff}"] = float(bool(found))
        result[f"recall@{cutoff}"] = len(found) / len(relevant)
    return result


def run_benchmark(
    index: BM25Index,
    cases: list[QueryCase],
    *,
    top_k: int = 5,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    rows: list[dict[str, Any]] = []
    hits_by_query: dict[str, dict[str, list[SearchHit]]] = {}
    for case in cases:
        hits_by_query[case.id] = {}
        for mode, hybrid in (("bm25", False), ("hybrid", True)):
            hits = index.search(case.query, top_k=top_k, hybrid=hybrid)
            hits_by_query[case.id][mode] = hits
            rows.append(
                {
                    "mode": mode,
                    **evaluate_query(case, hits),
                }
            )

    summary = []
    for mode in ("bm25", "hybrid"):
        for split in ("development", "test", "all"):
            selected = [
                row
                for row in rows
                if row["mode"] == mode and (split == "all" or row["split"] == split)
            ]
            summary.append(
                {
                    "mode": mode,
                    "split": split,
                    "n_queries": len(selected),
                    "hit@1": sum(row["hit@1"] for row in selected) / len(selected),
                    "hit@3": sum(row["hit@3"] for row in selected) / len(selected),
                    "hit@5": sum(row["hit@5"] for row in selected) / len(selected),
                    "recall@3": sum(row["recall@3"] for row in selected) / len(selected),
                    "recall@5": sum(row["recall@5"] for row in selected) / len(selected),
                    "mrr": sum(row["mrr"] for row in selected) / len(selected),
                }
            )

    details = []
    for case in cases:
        for mode in ("bm25", "hybrid"):
            hits = hits_by_query[case.id][mode]
            details.append(
                {
                    "id": case.id,
                    "mode": mode,
                    "hits": [
                        {
                            "rank": rank,
                            "source": hit.chunk.source_path,
                            "locator": hit.chunk.locator,
                            "score": hit.score,
                        }
                        for rank, hit in enumerate(hits, start=1)
                    ],
                }
            )
    return summary, details
