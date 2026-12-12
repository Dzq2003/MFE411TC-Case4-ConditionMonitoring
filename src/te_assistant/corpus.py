"""Convert the supplied Case 4 files into searchable evidence chunks."""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

from pypdf import PdfReader


@dataclass(frozen=True)
class SourceChunk:
    """One retrievable evidence unit with traceable source metadata."""

    chunk_id: str
    source_path: str
    source_title: str
    source_type: str
    locator: str
    text: str
    concepts: tuple[str, ...] = ()
    variables: tuple[str, ...] = ()
    fault_ids: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


CONCEPT_TERMS = {
    "process": ("tennessee eastman", "process description", "reactor", "separator"),
    "simulation": ("simulator", "simulation", "solver", "reproducibility"),
    "dataset": ("dataset", "reference data", "operating mode", "simulation data"),
    "monitoring": ("monitoring", "pca", "principal component", "hotelling", "spe"),
    "diagnosis": ("diagnosis", "fault isolation", "root cause", "classification"),
    "deep_learning": ("deep learning", "cnn", "lstm", "neural network", "gan"),
    "rag": ("retrieval-augmented", "retrieval augmented", "rag", "retrieval"),
    "knowledge_graph": ("knowledge graph", "ontology", "ontocape", "graph"),
    "llm": ("large language model", "llm", "foundation model"),
    "safety": ("safety", "validation", "p&id", "verification", "hallucination"),
    "operator_support": ("operator", "operator assistance", "decision support"),
    "workflow": ("workflow", "architecture", "interface", "pipeline"),
    "evaluation": ("evaluation", "metric", "recall", "accuracy", "benchmark"),
}


def _normalise_space(text: str) -> str:
    """Collapse extraction artefacts while retaining sentence boundaries."""

    text = text.replace("\u00ad", "")
    text = re.sub(r"(?<=\w)-\s*\n\s*(?=\w)", "", text)
    return re.sub(r"\s+", " ", text).strip()


def _concepts(text: str) -> tuple[str, ...]:
    lowered = text.lower()
    return tuple(
        concept
        for concept, terms in CONCEPT_TERMS.items()
        if any(term in lowered for term in terms)
    )


def _variables(text: str) -> tuple[str, ...]:
    matches = re.findall(r"\b(XMEAS|XMV)[ _]?\(?(\d{1,2})\)?", text, flags=re.I)
    values = {f"{kind.upper()}_{int(number)}" for kind, number in matches}
    return tuple(sorted(values))


def _fault_ids(text: str) -> tuple[str, ...]:
    matches = re.findall(r"\bIDV\s*\(?\s*(\d{1,2})\s*\)?", text, flags=re.I)
    return tuple(sorted({f"IDV({int(number)})" for number in matches}))


def _pdf_chunks(path: Path, root: Path) -> Iterable[SourceChunk]:
    reader = PdfReader(str(path))
    for page_number, page in enumerate(reader.pages, start=1):
        text = _normalise_space(page.extract_text() or "")
        if len(text) < 80:
            continue
        relative = path.relative_to(root).as_posix()
        yield SourceChunk(
            chunk_id=f"{relative}::p{page_number}",
            source_path=relative,
            source_title=path.stem,
            source_type="pdf",
            locator=f"page {page_number}",
            text=text,
            concepts=_concepts(text),
            variables=_variables(text),
            fault_ids=_fault_ids(text),
        )


def _markdown_chunks(path: Path, root: Path) -> Iterable[SourceChunk]:
    raw = path.read_text(encoding="utf-8", errors="replace")
    sections: list[tuple[str, list[str]]] = []
    title = path.stem.replace("_", " ").title()
    heading = "Document overview"
    body: list[str] = []
    for line in raw.splitlines():
        match = re.match(r"^(#{1,3})\s+(.*)$", line)
        if match:
            if body and _normalise_space(" ".join(body)):
                sections.append((heading, body))
            heading = match.group(2).strip()
            body = []
        else:
            body.append(line)
    if body and _normalise_space(" ".join(body)):
        sections.append((heading, body))

    relative = path.relative_to(root).as_posix()
    for index, (section_title, lines) in enumerate(sections, start=1):
        text = _normalise_space(" ".join(lines))
        if len(text) < 50:
            continue
        evidence_text = f"{section_title}. {text}"
        yield SourceChunk(
            chunk_id=f"{relative}::s{index}",
            source_path=relative,
            source_title=title,
            source_type="markdown",
            locator=f"section {section_title}",
            text=evidence_text,
            concepts=_concepts(evidence_text),
            variables=_variables(evidence_text),
            fault_ids=_fault_ids(evidence_text),
        )


def build_corpus(root: Path) -> list[SourceChunk]:
    """Read PDFs and Markdown files while excluding resource-fork files."""

    root = root.resolve()
    chunks: list[SourceChunk] = []
    for path in sorted(root.rglob("*.pdf")):
        if not path.name.startswith("._"):
            chunks.extend(_pdf_chunks(path, root))
    for path in sorted(root.rglob("*.md")):
        if not path.name.startswith("._"):
            chunks.extend(_markdown_chunks(path, root))
    if not chunks:
        raise ValueError(f"No supported evidence documents found under {root}")
    return chunks
