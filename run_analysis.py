#!/usr/bin/env python3
"""Run the pca_demo + Case 4 evidence-grounded diagnosis study."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from src.te_assistant.corpus import build_corpus
from src.te_assistant.evaluation import load_queries, run_benchmark
from src.te_assistant.event import (
    build_fault4_event,
    event_query,
    generate_diagnosis,
)
from src.te_assistant.retrieval import BM25Index


DEFAULT_CASE_DIR = Path(os.environ.get("CASE4_DIR", "data/case4"))
DEFAULT_PCA_DIR = Path(os.environ.get("PCA_DEMO_DIR", "data/pca_demo"))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case-dir", type=Path, default=DEFAULT_CASE_DIR)
    parser.add_argument("--pca-demo-dir", type=Path, default=DEFAULT_PCA_DIR)
    parser.add_argument(
        "--benchmark",
        type=Path,
        default=Path("benchmarks/retrieval_queries.json"),
    )
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts"))
    return parser.parse_args()


def _font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for name in ("arial.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(name, size=size)
        except OSError:
            continue
    return ImageFont.load_default()


def draw_retrieval_chart(summary: list[dict[str, float]], output: Path) -> None:
    """Draw a compact, readable report chart for the retrieval benchmark."""

    selected = [row for row in summary if row["split"] == "test"]
    metrics = [("hit@1", "Hit@1"), ("hit@3", "Hit@3"), ("mrr", "MRR")]
    width, height = 1120, 610
    image = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(image)
    font = _font(24)
    small = _font(18)
    title = _font(30)
    draw.text((62, 24), "Held-out retrieval performance", fill="#111111", font=title)
    left, top, plot_h = 120, 130, 350
    plot_w = 900
    draw.line((left, top + plot_h, left + plot_w, top + plot_h), fill="#555555", width=2)
    draw.line((left, top, left, top + plot_h), fill="#555555", width=2)
    for value in (0.0, 0.25, 0.5, 0.75, 1.0):
        y = top + plot_h - value * plot_h
        draw.line((left, y, left + plot_w, y), fill="#E4E4E4", width=1)
        draw.text((62, y - 10), f"{value:.2f}", fill="#444444", font=small)
    colors = {"bm25": "#6D8EA0", "hybrid": "#166C63"}
    bar_group = plot_w / len(metrics)
    bar_width = 105
    for metric_index, (metric, label) in enumerate(metrics):
        base_x = left + metric_index * bar_group + 125
        for mode_index, mode in enumerate(("bm25", "hybrid")):
            row = next(item for item in selected if item["mode"] == mode)
            value = float(row[metric])
            x0 = base_x + mode_index * (bar_width + 20)
            y0 = top + plot_h - value * plot_h
            draw.rectangle(
                (x0, y0, x0 + bar_width, top + plot_h),
                fill=colors[mode],
            )
            draw.text((x0 + 18, y0 - 27), f"{value:.2f}", fill="#222222", font=small)
        draw.text(
            (base_x + 53, top + plot_h + 20),
            label,
            fill="#222222",
            font=font,
            anchor="ma",
        )
    draw.rectangle((760, 72, 785, 97), fill=colors["bm25"])
    draw.text((795, 72), "BM25", fill="#222222", font=small)
    draw.rectangle((900, 72, 925, 97), fill=colors["hybrid"])
    draw.text((935, 72), "Hybrid", fill="#222222", font=small)
    draw.text(
        (62, 558),
        "Document-level labels; six held-out queries; higher is better.",
        fill="#555555",
        font=small,
    )
    image.save(output, dpi=(180, 180))


def main() -> None:
    args = parse_args()
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)

    chunks = build_corpus(args.case_dir)
    index = BM25Index(chunks)
    cases = load_queries(args.benchmark)
    summary, details = run_benchmark(index, cases)
    event = build_fault4_event(args.pca_demo_dir)
    diagnosis, hits = generate_diagnosis(event, index)

    (output / "corpus_inventory.json").write_text(
        json.dumps(
            [
                {
                    "chunk_id": chunk.chunk_id,
                    "source_path": chunk.source_path,
                    "source_title": chunk.source_title,
                    "source_type": chunk.source_type,
                    "locator": chunk.locator,
                    "concepts": chunk.concepts,
                    "variables": chunk.variables,
                    "fault_ids": chunk.fault_ids,
                }
                for chunk in chunks
            ],
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    (output / "retrieval_metrics.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    (output / "retrieval_details.json").write_text(
        json.dumps(details, indent=2), encoding="utf-8"
    )
    (output / "alarm_event.json").write_text(
        json.dumps(event, indent=2), encoding="utf-8"
    )
    (output / "event_query.txt").write_text(event_query(event), encoding="utf-8")
    (output / "diagnosis.md").write_text(diagnosis, encoding="utf-8")
    (output / "retrieval_evidence.json").write_text(
        json.dumps(
            [
                {
                    "rank": rank,
                    "source": hit.chunk.source_path,
                    "locator": hit.chunk.locator,
                    "score": hit.score,
                    "excerpt": hit.chunk.text[:800],
                }
                for rank, hit in enumerate(hits, start=1)
            ],
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    draw_retrieval_chart(summary, output / "retrieval_comparison.png")

    print(f"chunks={len(chunks)}")
    print(json.dumps(summary, indent=2))
    print("\nDIAGNOSIS\n")
    print(diagnosis)


if __name__ == "__main__":
    main()
