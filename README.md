# ICMR Knowledge Graph Clinical Q&A

A research prototype exploring a knowledge-graph-based question-answering
pipeline over publicly available Indian Council of Medical Research (ICMR)
Standard Treatment Workflows (STWs).

## Scope

The codebase contains components for document acquisition and parsing,
structured fact extraction, knowledge-graph construction, retrieval,
evidence-grounded question answering, and evaluation.

This repository is a software research prototype. It is not a clinically
validated system and must not be used to diagnose, prescribe, or make
patient-care decisions.

## Source documents and data

ICMR source PDFs, extracted clinical text, graph snapshots, gold evaluation
sets, and internal review artifacts are intentionally not redistributed
in this repository.

The document manifest identifies source documents and workflow metadata.
Users must obtain source documents from their official publishers and
ensure their use complies with applicable terms and permissions.

## Requirements

- Python 3.11+
- Neo4j 5.x for graph-backed functionality
- A locally configured language-model provider for model-backed workflows

## Local setup

1. Clone this repository.
2. Create and activate a Python virtual environment.
3. Install dependencies:

   `python -m pip install -e ".[dev]"`

4. Copy `.env.example` to `.env` and configure local connection details.
5. Obtain permitted source documents and follow the acquisition and parsing
   modules to prepare local data before attempting graph-backed workflows.

No source PDFs, extracted clinical corpus, or prebuilt graph snapshot are
included. The full end-to-end workflow therefore requires local data
preparation and configuration.

## Tests

Run the available tests with:

`python -m pytest -q`

Some integration and evaluation tests may require local source data,
Neo4j, or model-provider configuration. A successful test run has not
been asserted for this public source-only copy.

## Safety and limitations

- Answers are intended to be grounded in retrieved source evidence.
- Missing or insufficient evidence should not be interpreted as clinical
  guidance.
- No clinical validation, regulatory approval, or production readiness
  is claimed.
- Evaluation results are not published here as verified performance claims.

## License

No license is currently granted by this repository. All rights in third-party
source documents remain with their respective rights holders.
