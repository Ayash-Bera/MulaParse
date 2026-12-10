# MulaParse

Sanskrit Commentary Parser — End-to-end pipeline for Bhattikavya commentary pages: layout detection (DocLayout-YOLO), Sarvam OCR, ByT5 lemmatization, and pratika linking.

## Features

- **Layout Detection**: DocLayout-YOLO identifies mūla (root verse), ṭīkā (commentary), headers, page numbers, and footnotes
- **OCR**: Sarvam Vision API extracts Devanagari text from each region
- **Lemmatization**: ByT5 Sanskrit model produces normalized lemmas
- **Pratīka Linking**: Smith-Waterman alignment connects ṭīkā catchwords to their source mūla spans
- **Web Interface**: React frontend for uploading images, running the pipeline, and viewing results with interactive pratīka links

## Quick Start

**Prerequisites:** Python 3.11+, Node.js 18+, [uv](https://github.com/astral-sh/uv) package manager

```bash
uv sync
cd frontend && npm install && npm run build && cd ..
uv run python -m src.web_app
```

Open http://localhost:8000. That process serves both the API and the production bundle in `frontend/dist`.

`bhatti_001.jpg` opens saved results with no weights and no API key. Other pages use `outputs/bridge/<page>_bridge_output.json` when that file exists, and otherwise need `SARVAM_API_KEY` in `.env` plus the layout weights. For UI work, leave the server running and use `npm run dev` in `frontend/` (it proxies `/api` to port 8000).

## Command-Line Usage

```bash
# Run pipeline on a page (requires Sarvam API key)
uv run python src/run_pipeline.py --image data/raw_images/bhatti_002.jpg

# Or reuse cached results (faster, no API key needed)
uv run python src/run_pipeline.py --image data/raw_images/bhatti_001.jpg --use-cached-bridge
```

See `docs/annotation_protocol.md` for annotation schema and pipeline details.

## Pipeline Stages

1. **Layout Segmentation**: DocLayout-YOLO detects text regions
2. **OCR + Lemmatization**: Sarvam Vision → IAST → ByT5 normalized lemmas
3. **Pratīka Alignment**: Smith-Waterman links ṭīkā catchwords to mūla source spans
4. **Evaluation**: Metrics (IAA, mAP, CER/WER, P/R/F1/MRR) + interactive HTML viewer

## License

MIT License — see [LICENSE](LICENSE) file.

Forked from [BarnakG-51/MulaParse](https://github.com/BarnakG-51/MulaParse)
