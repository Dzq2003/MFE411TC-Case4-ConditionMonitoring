"""Evidence-grounded Tennessee Eastman monitoring assistant."""

from .corpus import SourceChunk, build_corpus
from .event import build_fault4_event, generate_diagnosis
from .retrieval import BM25Index

__all__ = [
    "BM25Index",
    "SourceChunk",
    "build_corpus",
    "build_fault4_event",
    "generate_diagnosis",
]
