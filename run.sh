# Full live run on any page (CV eval + Sarvam OCR + ByT5 + Alignment + HTML viewer + Report)
.venv/bin/python src/run_pipeline.py --image data/raw_images/bhatti_002.jpg

# Fast offline run reusing cached bridge JSON
.venv/bin/python src/run_pipeline.py --image data/raw_images/bhatti_001.jpg --use-cached-bridge

# With ground-truth files for IAA, CER/WER, and Pratīka P/R/F1/MRR
.venv/bin/python src/run_pipeline.py --image data/raw_images/bhatti_001.jpg \
  --annotator-a data/annotations/ann1.json --annotator-b data/annotations/ann2.json \
  --gt-ocr data/annotations/bhatti_001_ocr_gt.txt \
  --gt-links data/annotations/bhatti_001_gt.json