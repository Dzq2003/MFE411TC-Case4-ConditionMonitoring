"""Smoke tests for corpus, retrieval, event generation, and metric computation."""

from __future__ import annotations

import tempfile
import unittest
import json
from pathlib import Path

from src.te_assistant.corpus import SourceChunk
from src.te_assistant.event import build_fault4_event
from src.te_assistant.retrieval import BM25Index


class AssistantSmokeTest(unittest.TestCase):
    def test_bm25_ranks_relevant_chunk(self) -> None:
        chunks = [
            SourceChunk(
                "a",
                "reactor.md",
                "Reactor guide",
                "markdown",
                "section reactor",
                "Reactor cooling water flow XMV_10 compensates reactor temperature.",
            ),
            SourceChunk(
                "b",
                "rag.md",
                "RAG guide",
                "markdown",
                "section rag",
                "Retrieval augmented generation cites evidence.",
            ),
        ]
        hits = BM25Index(chunks).search("reactor cooling water", top_k=2)
        self.assertEqual(hits[0].chunk.chunk_id, "a")

    def test_fault4_event_uses_supplied_artifacts(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            payload = {
                "dataset_version": "test",
                "fdr": 0.9988,
                "far": 0.025,
                "t2_threshold": 70.825,
                "q_threshold": 12.258,
                "peak_q_sample": 665,
                "peak_q_value": 55.22,
                "detection_delay_samples": 1,
                "first_alarm_sample": 161,
                "top_contributors": [
                    {
                        "variable_id": "XMV_10",
                        "name": "Reactor cooling-water flow",
                        "score": 22.304,
                        "direction": "increase",
                        "timing": "immediate",
                    }
                ],
            }
            (root / "fault4_run_summary.json").write_text(
                json.dumps(payload), encoding="utf-8"
            )
            event = build_fault4_event(root)
            self.assertEqual(event["top_abnormal_variables"][0]["variable_id"], "XMV_10")
            self.assertAlmostEqual(event["alarm_score"]["combined_detection_rate"], 0.9988)


if __name__ == "__main__":
    unittest.main()
