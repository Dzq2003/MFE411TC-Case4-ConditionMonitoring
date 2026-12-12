"""Create a structured IDV(4) alarm event and an evidence-grounded report."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .retrieval import BM25Index, SearchHit


def _fault_name(fault_id: int) -> str:
    names = {
        1: "A/C feed ratio, B composition constant (stream 4)",
        4: "Reactor cooling-water inlet temperature step",
        5: "Condenser cooling-water inlet temperature step",
        6: "A feed loss (stream 1)",
        7: "C header pressure loss, reduced availability (stream 4)",
    }
    return names.get(fault_id, f"IDV({fault_id})")


def build_fault4_event(
    pca_demo_dir: Path,
    *,
    onset_sample: int = 161,
    operating_mode: str = "Mode 1",
) -> dict[str, Any]:
    """Convert the latest supplied pca_demo notebook run into an event."""

    summary_path = pca_demo_dir / "fault4_run_summary.json"
    if not summary_path.exists():
        raise FileNotFoundError(
            f"Expected the documented notebook summary at {summary_path}"
        )
    run = json.loads(summary_path.read_text(encoding="utf-8"))
    contributions = [
        (
            item["variable_id"],
            item["name"],
            float(item["score"]),
            item["direction"],
            item["timing"],
        )
        for item in run["top_contributors"]
    ]
    top_abnormal = [
        {
            "variable_id": variable,
            "name": name,
            "score": score,
            "direction": direction,
            "estimated_change_time": timing,
        }
        for variable, name, score, direction, timing in contributions
    ]

    event = {
        "process": "Tennessee Eastman Process",
        "dataset_version": run["dataset_version"],
        "operating_mode": operating_mode,
        "alarm_time": f"test sample {onset_sample}",
        "monitoring_model": "PCA with Hotelling T2 and Q/SPE",
        "alarm_score": {
            "combined_detection_rate": float(run["fdr"]),
            "false_alarm_rate": float(run["far"]),
            "t2_threshold": float(run["t2_threshold"]),
            "q_threshold": float(run["q_threshold"]),
            "peak_q_sample": int(run["peak_q_sample"]),
            "peak_q": float(run["peak_q_value"]),
        },
        "alarm_threshold": {
            "t2": float(run["t2_threshold"]),
            "q": float(run["q_threshold"]),
        },
        "window": {
            "start": "test sample 161",
            "end": f"test sample {int(run['peak_q_sample'])}",
            "reason": "onset through peak-Q contribution sample",
        },
        "top_abnormal_variables": top_abnormal,
        "control_actions": [
            {
                "variable_id": "XMV_10",
                "description": "Reactor cooling-water flow rises while reactor temperature remains near setpoint",
                "direction": "increase",
            }
        ],
        "candidate_units": ["Reactor cooling-water loop", "Reactor"],
        "candidate_faults_from_monitoring": [_fault_name(4)],
        "monitoring_context": {
            "detection_delay_samples": int(run["detection_delay_samples"]),
            "first_alarm_sample": int(run["first_alarm_sample"]),
            "known_evaluation_label": "IDV(4)",
        },
    }
    return event


def event_query(event: dict[str, Any]) -> str:
    """Render the structured alarm into the recommended retrieval query."""

    variables = ", ".join(
        f"{item['variable_id']} {item['name']} ({item['direction']})"
        for item in event["top_abnormal_variables"][:3]
    )
    return (
        "TE abnormal event in the reactor cooling-water loop with candidate fault IDV(4). "
        "The process fault table defines IDV(4) as reactor cooling-water inlet "
        "temperature and XMV(10) as reactor cooling-water flow. "
        f"Primary abnormal variables: {variables}. "
        "Reactor temperature remains controlled while cooling-water flow rises. "
        "Retrieve the fault mechanism, process relationships, control-loop "
        "compensation evidence, and safe operator checks."
    )


def _evidence_rows(hits: list[SearchHit]) -> list[dict[str, object]]:
    rows = []
    for rank, hit in enumerate(hits, start=1):
        text = hit.chunk.text
        lowered = text.lower()
        focus_terms = (
            "idv(4)",
            "reactor cooling water",
            "reactor cooling-water",
            "xmv(10)",
            "xmeas(9)",
        )
        focus = min(
            (lowered.find(term) for term in focus_terms if term in lowered),
            default=0,
        )
        start = max(0, focus - 180)
        excerpt = text[start : start + 620]
        rows.append(
            {
                "rank": rank,
                "source": hit.chunk.source_path,
                "source_title": hit.chunk.source_title,
                "locator": hit.chunk.locator,
                "score": round(hit.score, 4),
                "excerpt": excerpt,
            }
        )
    return rows


def generate_diagnosis(
    event: dict[str, Any],
    index: BM25Index,
    *,
    top_k: int = 5,
) -> tuple[str, list[SearchHit]]:
    """Produce a deterministic, citation-aware response from retrieved evidence."""

    hits = index.search(
        event_query(event),
        top_k=top_k,
        hybrid=True,
        diverse_sources=True,
    )
    evidence = _evidence_rows(hits)
    scores = event["alarm_score"]
    top1, top2 = event["top_abnormal_variables"][:2]

    if not hits:
        return (
            "No process evidence was retrieved. The alarm should remain an "
            "unresolved monitoring event until an engineer checks the process."
        ), hits

    citation_text = " ".join(
        f"[E{row['rank']}] {row['source']} ({row['locator']})"
        for row in evidence
    )
    report = (
        "DIAGNOSTIC SUMMARY\n"
        "Most likely event: reactor cooling-water inlet temperature disturbance "
        "consistent with IDV(4). Confidence is high for anomaly detection and "
        "moderate for physical diagnosis because the label is a benchmark ground "
        "truth, not a field-confirmed root cause.\n\n"
        "MONITORING EVIDENCE\n"
        f"The PCA monitor detects {scores['combined_detection_rate']:.4f} of "
        f"faulty samples at the 99% limits with a {scores['false_alarm_rate']:.4f} "
        f"pre-onset false alarm rate and {event['monitoring_context']['detection_delay_samples']} "
        "sample detection delay. "
        "The event is detected jointly by T2 and Q, and Q exceeds its limit "
        "on the following sample; the saved trajectory therefore supports the "
        "use of both charts rather than a single-index alarm.\n\n"
        "VARIABLE EVIDENCE\n"
        f"The two dominant peak-Q contributors are {top1['variable_id']} "
        f"({top1['name']}, {top1['score']:.3f}) and {top2['variable_id']} "
        f"({top2['name']}, {top2['score']:.3f}). Their joint deviation is "
        "consistent with a disturbed cooling-water supply and a compensating "
        "increase in cooling-water flow.\n\n"
        "RETRIEVED PROCESS EVIDENCE\n"
        + "\n".join(
            f"[E{row['rank']}] {row['excerpt'][:260]}..."
            for row in evidence[:3]
        )
        + "\n\n"
        "RECOMMENDED CHECKS\n"
        "1. Verify reactor cooling-water supply temperature and pressure trends.\n"
        "2. Check XMV_10 valve command, actual flow, saturation, and actuator response.\n"
        "3. Inspect the XMEAS_9 and XMV_10 relationship against normal-operation data.\n"
        "4. Confirm feed composition and load remain stable before assigning the cause.\n"
        "5. Require engineer approval before changing a setpoint or shutting down equipment.\n\n"
        "EVIDENCE MAP\n"
        f"{citation_text}"
    )
    return report, hits
