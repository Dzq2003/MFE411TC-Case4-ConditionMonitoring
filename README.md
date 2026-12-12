# Tennessee Eastman Evidence-Grounded Monitoring Assistant

This repository implements the Case 4 coursework project for MFE411TC. It
combines two supplied sources:

1. `pca_demo`: the latest supplied notebook execution for the IDV(4) PCA
   monitoring case. Older aggregate CSVs are not mixed with this run.
2. `Case_4_ConditionMonitoring`: the TE process papers, reading guides, fault
   examples, alarm-event schema, and retrieval design notes.

The project treats PCA as the numerical detector. A structured alarm event is
then queried against the Case 4 document collection. The final response keeps
monitoring measurements, retrieved evidence, uncertainty, and recommended
checks separate.

## What is implemented

- Page-level extraction of the supplied PDFs and section-level extraction of
  the Markdown knowledge base.
- A dependency-light BM25 retrieval baseline.
- A metadata-aware challenger that uses TE fault IDs, variable IDs, process
  concepts, and a small fixed vocabulary of domain expansions.
- Six development and six held-out retrieval queries with manually verified
  document-level relevance labels.
- Document-level Hit@1, Hit@3, Hit@5, Recall@5, and MRR.
- Conversion of the supplied IDV(4) PCA artifacts into the Case 4 alarm-event
  schema.
- A deterministic evidence-grounded diagnostic report. No external LLM is
  required, which prevents internet-dependent or non-reproducible results.

## Repository structure

```text
case4_assistant/
├── benchmarks/
│   └── retrieval_queries.json
├── data/
│   └── pca_demo/
│       └── fault4_run_summary.json
├── src/te_assistant/
│   ├── corpus.py
│   ├── evaluation.py
│   ├── event.py
│   └── retrieval.py
├── tests/
│   └── test_assistant.py
├── artifacts/
├── run_analysis.py
├── requirements.txt
└── README.md
```

## Input data

Place or mount the Case 4 folder at `data/case4`, or pass its location with
`--case-dir`. The folder must contain the supplied PDF and Markdown materials.
The PDFs are not redistributed in this repository.

The documented aggregate `fault4_run_summary.json` is included because the
supplied notebook is the latest source and contains no redistributed raw
records. To use another copy of the supplied demo folder, pass
`--pca-demo-dir`.

## Environment

Python 3.12 was used for the reported run.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Windows activation:

```powershell
.venv\Scripts\Activate.ps1
```

## Run

```bash
python run_analysis.py \
  --case-dir /path/to/Case_4_ConditionMonitoring \
  --pca-demo-dir /path/to/pca_demo \
  --output-dir artifacts
```

The run writes:

```text
artifacts/
  alarm_event.json
  corpus_inventory.json
  diagnosis.md
  event_query.txt
  retrieval_comparison.png
  retrieval_details.json
  retrieval_evidence.json
  retrieval_metrics.json
```

## Test

```bash
python -m unittest discover -s tests -v
```

## Method summary

BM25 ranks each evidence chunk from query-term frequency, inverse document
frequency, and chunk length. The hybrid method normalises BM25 and adds a fixed
metadata score for matching retrieval concepts, variable IDs, and fault IDs.
The metadata vocabulary is defined before evaluation and does not use the
held-out relevance labels.

The IDV(4) event uses the supplied 99% control limits, FAR, FDR, detection
delay, peak-Q sample, and contribution values transcribed from the latest
`pca_demo_EN.ipynb` execution. The assistant does not send raw sensor rows to a
generative model. It generates the event query from the structured event and
cites the retrieved source and page or section.

## Data governance

- Case 4 PDFs, scenario notes, and raw TE records are not uploaded to this
  public repository.
- Only aggregate PCA metrics, derived figures, and retrieval labels are
  retained.
- The code does not contain credentials or private absolute paths.
- The assistant cannot change a setpoint or issue a plant action.
- A process engineer must review the evidence before operational action.

## Limitations

The evaluation contains 12 manually labelled queries, so it is an internal
retrieval check rather than a general information-retrieval benchmark. The
PDF parser can introduce OCR-like artefacts in tables and diagrams. The IDV(4)
label is benchmark ground truth, not field-confirmed causality. The study uses
one operating mode and should be repeated with multi-mode and multi-magnitude
data before deployment.
