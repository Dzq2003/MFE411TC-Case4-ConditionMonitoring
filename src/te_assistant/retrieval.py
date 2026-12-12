"""BM25 baseline and metadata-aware hybrid evidence retrieval."""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass
from typing import Iterable

from .corpus import SourceChunk


TOKEN_RE = re.compile(r"[A-Za-z][A-Za-z0-9]*(?:[_\-/][A-Za-z0-9]+)*")
STOPWORDS = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "by",
    "can",
    "for",
    "from",
    "how",
    "in",
    "is",
    "it",
    "of",
    "on",
    "or",
    "that",
    "the",
    "their",
    "this",
    "to",
    "what",
    "when",
    "which",
    "with",
}


EXPANSIONS = {
    "reactor cooling": (
        "reactor cooling water inlet temperature IDV(4) XMEAS_9 XMV_10 "
        "temperature flow loop compensation"
    ),
    "condenser cooling": (
        "condenser cooling water inlet temperature IDV(5) control compensation"
    ),
    "feed loss": "A feed loss stream 1 IDV(6)",
    "pressure loss": "C header pressure loss stream 4 IDV(7)",
    "kinetics": "reaction kinetics slow drift IDV(8) IDV(13)",
    "valve": "cooling water valve sticking sticking fault actuator",
    "knowledge graph": "PlantGraphExpert ontology OntoCAPE graph traversal",
    "operator assistance": "operator support diagnostic explanation guidance",
    "safe llm": "safety validation verification P&ID deterministic constraints",
    "retrieval-augmented": "RAG retrieval evaluation evidence citation",
}


def tokenize(text: str) -> list[str]:
    """Tokenise technical text and apply light deterministic stemming."""

    tokens = []
    for raw in TOKEN_RE.findall(text.lower()):
        token = raw.replace("-", "_").replace("/", "_")
        if token in STOPWORDS:
            continue
        if len(token) > 4 and token.endswith("ing"):
            token = token[:-3]
        elif len(token) > 4 and token.endswith("ed"):
            token = token[:-2]
        elif len(token) > 4 and token.endswith("es"):
            token = token[:-2]
        elif len(token) > 3 and token.endswith("s"):
            token = token[:-1]
        tokens.append(token)
    return tokens


def _query_concepts(query: str) -> set[str]:
    lowered = query.lower()
    concepts: set[str] = set()
    concepts.update(
        f"IDV({int(number)})"
        for number in re.findall(r"\bIDV\s*\(?\s*(\d{1,2})\s*\)?", query, flags=re.I)
    )
    concepts.update(
        f"{kind.upper()}_{int(number)}"
        for kind, number in re.findall(
            r"\b(XMEAS|XMV)[ _]?\(?(\d{1,2})\)?", query, flags=re.I
        )
    )
    for phrase in EXPANSIONS:
        if phrase in lowered:
            concepts.add(phrase)
    if re.search(r"\bX(M(EAS|V))[ _]\d+|\bIDV", query, flags=re.I):
        concepts.add("te_entities")
    if "pca" in lowered or "principal component" in lowered:
        concepts.add("monitoring")
    if "deep" in lowered or "temporal" in lowered:
        concepts.add("deep_learning")
    if "rag" in lowered or "retrieval" in lowered:
        concepts.add("rag")
    if "knowledge graph" in lowered:
        concepts.add("knowledge_graph")
    if "llm" in lowered or "large language" in lowered:
        concepts.add("llm")
    if "safe" in lowered or "validation" in lowered:
        concepts.add("safety")
    if "event" in lowered or "query" in lowered:
        concepts.add("workflow")
    if "evaluat" in lowered or "metric" in lowered:
        concepts.add("evaluation")
    return concepts


def expand_query(query: str) -> str:
    """Append a small, fixed TE vocabulary to the original query."""

    additions = [
        text for phrase, text in EXPANSIONS.items() if phrase in query.lower()
    ]
    return " ".join([query, *additions])


@dataclass
class SearchHit:
    chunk: SourceChunk
    score: float
    bm25_score: float
    metadata_score: float


class BM25Index:
    """Small dependency-light BM25 index with optional metadata reranking."""

    def __init__(self, chunks: Iterable[SourceChunk], k1: float = 1.5, b: float = 0.75):
        self.chunks = list(chunks)
        self.k1 = k1
        self.b = b
        self.tokens = [tokenize(chunk.text) for chunk in self.chunks]
        self.lengths = [len(tokens) for tokens in self.tokens]
        self.avg_length = sum(self.lengths) / max(1, len(self.lengths))
        self.term_frequencies = [Counter(tokens) for tokens in self.tokens]
        document_frequency: Counter[str] = Counter()
        for frequencies in self.term_frequencies:
            document_frequency.update(frequencies.keys())
        total = len(self.chunks)
        self.idf = {
            term: math.log(1 + (total - frequency + 0.5) / (frequency + 0.5))
            for term, frequency in document_frequency.items()
        }

    def _bm25(self, query_tokens: list[str], index: int) -> float:
        frequencies = self.term_frequencies[index]
        length = self.lengths[index]
        score = 0.0
        for term in query_tokens:
            frequency = frequencies.get(term, 0)
            if not frequency:
                continue
            denominator = frequency + self.k1 * (
                1 - self.b + self.b * length / self.avg_length
            )
            score += self.idf.get(term, 0.0) * frequency * (self.k1 + 1) / denominator
        return score

    def _metadata(self, query_concepts: set[str], chunk: SourceChunk) -> float:
        score = 0.0
        if "monitoring" in query_concepts and "monitoring" in chunk.concepts:
            score += 1.5
        if "deep_learning" in query_concepts and "deep_learning" in chunk.concepts:
            score += 2.0
        if "rag" in query_concepts and "rag" in chunk.concepts:
            score += 2.0
        if "knowledge_graph" in query_concepts and "knowledge_graph" in chunk.concepts:
            score += 2.5
        if "llm" in query_concepts and "llm" in chunk.concepts:
            score += 1.5
        if "safety" in query_concepts and "safety" in chunk.concepts:
            score += 2.0
        if "workflow" in query_concepts and "workflow" in chunk.concepts:
            score += 1.5
        if "evaluation" in query_concepts and "evaluation" in chunk.concepts:
            score += 1.5

        lowered = chunk.text.lower()
        for concept in query_concepts:
            if concept == "te_entities":
                entity_bonus = sum(
                    0.35 * lowered.count(value.lower().replace("_", "_"))
                    for value in (*chunk.variables, *chunk.fault_ids)
                )
                score += min(entity_bonus, 2.5)
            elif concept.startswith("IDV("):
                if concept in chunk.fault_ids:
                    score += 4.0
            elif concept.startswith("XMEAS_") or concept.startswith("XMV_"):
                if concept in chunk.variables:
                    score += 0.8
            elif concept in EXPANSIONS:
                # The concept phrase already receives a strong tag bonus above
                # when it maps to a controlled concept. This small lexical bonus
                # keeps a directly named fault or variable visible in the ranking.
                score += min(lowered.count(concept), 2) * 0.15
        return score

    def search(
        self,
        query: str,
        top_k: int = 5,
        *,
        hybrid: bool = False,
        diverse_sources: bool = False,
    ) -> list[SearchHit]:
        query_text = expand_query(query) if hybrid else query
        query_tokens = tokenize(query_text)
        query_concepts = _query_concepts(query) if hybrid else set()
        raw: list[SearchHit] = []
        for index, chunk in enumerate(self.chunks):
            bm25_score = self._bm25(query_tokens, index)
            metadata_score = (
                self._metadata(query_concepts, chunk) if hybrid else 0.0
            )
            raw.append(
                SearchHit(
                    chunk=chunk,
                    score=bm25_score,
                    bm25_score=bm25_score,
                    metadata_score=metadata_score,
                )
            )

        if hybrid:
            maximum = max((hit.bm25_score for hit in raw), default=0.0) or 1.0
            for hit in raw:
                hit.score = 0.80 * hit.bm25_score / maximum + 0.20 * hit.metadata_score
        ranked = sorted(raw, key=lambda hit: hit.score, reverse=True)
        if not diverse_sources:
            return ranked[:top_k]

        selected: list[SearchHit] = []
        seen_sources: set[str] = set()
        for hit in ranked:
            if hit.chunk.source_path in seen_sources:
                continue
            selected.append(hit)
            seen_sources.add(hit.chunk.source_path)
            if len(selected) == top_k:
                break
        return selected
