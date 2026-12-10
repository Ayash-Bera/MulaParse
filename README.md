# MulaParse

Sanskrit Commentary Parser — End-to-end pipeline for Bhattikavya commentary pages: layout detection (DocLayout-YOLO), Sarvam OCR, ByT5 lemmatization, and pratika linking.

## Features

- **Layout Detection**: DocLayout-YOLO identifies mūla (root verse), ṭīkā (commentary), headers, page numbers, and footnotes
- **OCR**: Sarvam Vision API extracts Devanagari text from each region
- **Lemmatization**: ByT5 Sanskrit model produces normalized lemmas
- **Pratīka Linking**: Smith-Waterman alignment connects ṭīkā catchwords to their source mūla spans
- **Web Interface**: React frontend for uploading images, running the pipeline, and viewing results with interactive pratīka links

## Quick Start

### Prerequisites

- Python 3.11+
- Node.js 18+ (for frontend)
- [uv](https://github.com/astral-sh/uv) package manager
- Sarvam API key (optional, only needed for live OCR; cached mode works without it)

### Installation

```bash
# Install Python dependencies
uv sync

# Install frontend dependencies
cd frontend
npm install
cd ..
```

### Configuration (Optional)

For live OCR, create a `.env` file with your Sarvam API key:

```bash
echo "SARVAM_API_KEY=your_key_here" > .env
```

## Running the Web Application

### Development Mode

Start the backend and frontend separately:

```bash
# Terminal 1: Start FastAPI backend
uv run python -m src.web_app

# Terminal 2: Start React dev server
cd frontend
npm run dev
```

Then open http://localhost:5173 in your browser.

### Production Mode

Build the frontend and serve everything through FastAPI:

```bash
# Build the React app
cd frontend
npm run build
cd ..

# Start the server
uv run python -m src.web_app
```

Open http://localhost:8000

## Using the Web Interface

1. **Select an image** from the dropdown (or upload a new one)
2. **Choose mode:**
   - ✅ **Cached mode** (default): Reuses existing bridge output if available — fast, no API key needed
   - ⬜ **Live mode**: Runs full OCR + ByT5 — requires Sarvam API key
3. **Click "Run Pipeline"**
4. **View results:**
   - Layout detection boxes overlaid on the image
   - Side-by-side mūla and ṭīkā text with lemmas
   - Interactive pratīka links (hover to highlight)
   - Alignment metrics and confidence scores

## Command-Line Usage

You can also run the pipeline directly from the command line:

```bash
# Full live run (requires Sarvam API key)
uv run python src/run_pipeline.py --image data/raw_images/bhatti_002.jpg

# Fast offline run with cached bridge JSON
uv run python src/run_pipeline.py --image data/raw_images/bhatti_001.jpg --use-cached-bridge

# With ground-truth files for evaluation metrics
uv run python src/run_pipeline.py --image data/raw_images/bhatti_001.jpg \
  --annotator-a data/annotations/ann1.json \
  --annotator-b data/annotations/ann2.json \
  --gt-ocr data/annotations/bhatti_001_ocr_gt.txt \
  --gt-links data/annotations/bhatti_001_gt.json
```

See `docs/annotation_protocol.md` for details on the annotation schema and pipeline stages.

## Project Structure

```
MulaParse/
├── src/
│   ├── run_pipeline.py        # Master pipeline orchestrator
│   ├── pipeline_bridge.py     # Layout → OCR → IAST → ByT5
│   ├── web_app.py             # FastAPI backend
│   ├── metrics.py             # Evaluation metrics (IAA, mAP, CER, P/R/F1)
│   ├── cv_segmentation/       # YOLO training & dataset prep
│   └── nlp_linking/           # Pratīka alignment & link evaluation
├── frontend/                  # React web interface
│   ├── src/
│   │   ├── App.jsx           # Main UI component
│   │   ├── main.jsx          # Entry point
│   │   └── index.css         # Styling
│   ├── package.json
│   └── vite.config.js
├── data/
│   ├── raw_images/           # Input page scans
│   ├── annotations/          # Ground-truth COCO + pratīka JSON
│   └── linked_outputs/       # Aligned pratīka JSON outputs
├── outputs/
│   ├── bridge/               # Intermediate OCR + lemma JSON
│   └── linked_preview.html   # Static HTML viewer (legacy)
├── docs/
│   └── annotation_protocol.md
├── pyproject.toml
└── README.md
```

## Pipeline Stages

1. **Annotation & IAA Audit**: Dataset balance check, Cohen's κ / Krippendorff's α
2. **CV Layout Segmentation**: YOLO validation mAP@0.5 & mAP@0.5:0.95
3. **OCR + IAST + ByT5**: Layout crop → Sarvam Vision → IAST → ByT5 lemmas (optional CER/WER)
4. **Pratīka Alignment**: Smith-Waterman local lemma alignment → `*_linked.json`
5. **Link Evaluation**: Precision, Recall, F1, MRR + interactive viewer

## License

See [LICENSE](LICENSE) file.

## Credits

Forked from [BarnakG-51/MulaParse](https://github.com/BarnakG-51/MulaParse)
