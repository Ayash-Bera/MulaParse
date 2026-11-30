# Phase 1 — Annotation Protocol for Sanskrit Commentary Layout & Pratīka Linking

> **Project:** Sanskrit Commentary Parsing Pipeline  
> **Phase:** 1 — Annotation Protocol Design  
> **Status:** Draft v1.0  
> **Image Corpus:** Bhaṭṭikāvya printed editions (`data/raw_images/bhatti_*.jpg`, ~950 × 1640 px RGB)

---

## Table of Contents

1. [Overview & Goals](#1-overview--goals)
2. [Layout Classes (DLA)](#2-layout-classes-dla)
3. [Bounding-Box Rules](#3-bounding-box-rules)
4. [Tie-Breaker Rules](#4-tie-breaker-rules)
5. [NLP Pratīka-Linking Annotation](#5-nlp-pratīka-linking-annotation)
6. [Target JSON Schema](#6-target-json-schema)
7. [Label Studio Setup](#7-label-studio-setup)
8. [Quality Checklist](#8-quality-checklist)

---

## 1. Overview & Goals

This protocol defines the ground-truth annotation workflow for two interconnected tasks:

| Task | Input | Output |
|------|-------|--------|
| **Document Layout Analysis (DLA)** | Raw page image | COCO-format bounding boxes with class labels |
| **Pratīka Linking (NLP)** | OCR text spans from DLA boxes | Character-span links from *ṭīkā* pratīka → *mūla* source range |

Annotators annotate DLA boxes in **Label Studio** (image labelling), then pratīka links in a **JSON side-file** (text-span annotation). The validator script (`src/validate_annotations.py`) checks both.

---

## 2. Layout Classes (DLA)

We define exactly **five** classes. Every pixel of every text region on a page must belong to exactly one class.

| # | Class | Devanagari term | Colour (Label Studio) | Description |
|---|-------|-----------------|----------------------|-------------|
| 1 | `mula` | मूलम् | 🟥 `#FF0000` (Red) | Root verse or prose of the base text (kāvya / sūtra). Typically set in larger or bolder type. |
| 2 | `tika` | टीका | 🟦 `#2196F3` (Blue) | Commentary / bhāṣya / vṛtti that glosses the mūla. Usually in smaller type. |
| 3 | `header` | शीर्षक | 🟩 `#4CAF50` (Green) | Running header (Shirolekha), chapter title, section number, or any title bar at top/bottom of text block. |
| 4 | `page_number` | पृष्ठसंख्या | 🟨 `#FFC107` (Amber) | Printed page number, folio number, or numbering glyph. |
| 5 | `footnote` | पादटिप्पणी | 🟪 `#9C27B0` (Purple) | Footnote, variant reading (*pāṭhabheda*), editor's note, or apparatus criticus below the main text block. |

> [!IMPORTANT]
> **No `other` / `ignore` class.** Decorative borders, blank margins, and printer's ornaments are *not* annotated — they are implicitly background.

---

## 3. Bounding-Box Rules

### 3.1 Coordinate System

- **Origin:** top-left corner of the image = (0, 0).
- **Format:** `[x, y, width, height]` (COCO convention), all values in **pixels** (not percentages).
- **Precision:** integer pixels. No sub-pixel coordinates.

### 3.2 Box Tightness

| Rule | Specification |
|------|---------------|
| **Tight fit** | The box must touch the ink bounding rectangle of the text block on all four sides. |
| **Shirolekha (शिरोलेखा) top padding** | The top edge of the box sits at the top of the highest *śirorēkhā* (headline stroke) in the block, **not** above any whitespace above it. If a vowel modifier (*e*, *ai*, *o*, *au* mātrā) rises above the headline, extend the box top to include it, with **≤ 2 px** breathing room. |
| **Lower mātrā bottom padding** | The bottom edge of the box sits at the lowest descender tip of vowel modifiers (*u*, *ū*, subscript *r*, *ṛ*), with **≤ 2 px** breathing room below. |
| **Horizontal padding** | ≤ 3 px on each side beyond the leftmost/rightmost ink stroke. |
| **Multi-line blocks** | A single bounding box wraps all contiguous lines of the same class that form one logical unit (e.g., one complete verse, one paragraph of ṭīkā). |

> [!TIP]
> **Rule of thumb:** If you can shrink the box by more than 3 px on any side without clipping ink, the box is too loose.

### 3.3 When to Split vs. Merge Boxes

| Situation | Action |
|-----------|--------|
| Two consecutive *mūla* verses separated by blank space ≥ 1 line-height | **Split** into two `mula` boxes. |
| Two consecutive *mūla* verses with no visible gap | **Merge** into one `mula` box. Mark `verse_count > 1` in metadata. |
| A *ṭīkā* paragraph followed by another *ṭīkā* paragraph with no class change | **Merge** unless a *mūla* quote intervenes (then split around the quote). |
| A footnote spanning two columns | **One box per column**, each labelled `footnote`. |

---

## 4. Tie-Breaker Rules

### 4.1 Inline Interruption: *ṭīkā* Interrupts *mūla* on the Same Line

This is the most common ambiguity in printed Sanskrit commentaries: a verse quarter (*pāda*) of *mūla* starts a line, and the *ṭīkā* gloss continues on the same line after a *daṇḍa* (।) or spacing change.

**Rule:**

```
┌─── mula ───────────────────────────────────────┐
│ रामो राजमणिः सदा विजयते रामं रामेशं भजे ।     │
└────────────────────────────────────────────────┘
┌─── tika ──────────────────────────────────────────────────────────┐
│ अत्र रामो राजमणिः इत्युक्त्वा तस्य वीरत्वं प्रतिपादयति ...        │
└──────────────────────────────────────────────────────────────────┘
```

1. **If the typographical switch (font size, weight, or indentation) is visible**, draw two separate boxes, one per class, even if they share the same pixel row. The boxes may **share a vertical edge** but must **not overlap** horizontally by more than **3 px**.

2. **If no typographical switch is visible** (same font, same size), assign the entire line to whichever class **started the line** (i.e., the leftmost token determines the class). Record a `"tie_breaker": "left-start"` flag in the annotation metadata.

### 4.2 Shared Paragraph — No Typographical Separation

When *mūla* and *ṭīkā* text are set in the **same** typeface and size within a single visual paragraph (common in older lithographed editions):

1. Annotate the entire paragraph as **`tika`** (the ṭīkā is the outer context).
2. Within the NLP pratīka-linking layer (§5), mark the embedded *mūla* spans explicitly so they can be extracted programmatically.
3. Record `"mixed_block": true` in metadata.

> [!WARNING]
> Never create two overlapping boxes of different classes. Overlapping `mula`-`tika` boxes with IoU > 0.15 will be flagged as errors by the validator.

### 4.3 Tight vs. Loose Padding — Shirolekha & Lower Mātrā

| Scenario | Box top | Box bottom |
|----------|---------|------------|
| A *header* line with tall vowel marks above शिरोरेखा | Top of tallest mātrā + 2 px | Bottom of lowest descender + 2 px |
| Adjacent *mūla* and *header* with < 5 px vertical gap | Boxes may share a horizontal edge (0 px gap) but **must not overlap vertically** by more than **2 px**. |
| Vertically adjacent *mūla* and *ṭīkā* blocks | Prefer a clean split at the midpoint of the inter-block whitespace. If whitespace < 4 px, split at the bottom of the upper block's lowest descender + 1 px. |

---

## 5. NLP Pratīka-Linking Annotation

After DLA annotation, each page's OCR text is segmented into *mūla* spans and *ṭīkā* spans. The NLP layer annotates **pratīka links**: which words in the *ṭīkā* are quoting or referencing the *mūla*.

### 5.1 Standard Pratīka Link

A *pratīka* is a verbatim (or near-verbatim) quotation of *mūla* words inside the *ṭīkā*, typically the opening words of a verse quarter.

```json
{
  "type": "verbatim",
  "tika_span": {"start": 42, "end": 68},
  "mula_span": {"start": 0, "end": 26},
  "confidence": "certain"
}
```

### 5.2 Edge Case: Partial Compound (Samāsa) Quotation

The commentator may cite only **part** of a compound word from the *mūla* — e.g., citing `rāja` from `rājamaṇiḥ`.

**Rule:**
- Set `"type": "partial_compound"`.
- `mula_span` covers the **full compound** in the *mūla* text.
- Add `"compound_part": "first"` (or `"last"`, `"middle"`) to indicate which morpheme is quoted.

```json
{
  "type": "partial_compound",
  "tika_span": {"start": 85, "end": 89},
  "mula_span": {"start": 5, "end": 17},
  "compound_part": "first",
  "mula_surface": "rājamaṇiḥ",
  "pratika_surface": "rāja"
}
```

### 5.3 Edge Case: Synonym Glossing / Semantic Paraphrase

The commentator **does not quote** the *mūla* directly but explains it with a synonym or paraphrase (e.g., *mūla* has `nṛpa`, *ṭīkā* says `rājā`).

**Rule:**
- Set `"type": "synonym_gloss"`.
- Both spans are still required.
- Add `"gloss_relation": "synonym" | "paraphrase" | "etymological"`.

```json
{
  "type": "synonym_gloss",
  "tika_span": {"start": 100, "end": 104},
  "mula_span": {"start": 5, "end": 9},
  "gloss_relation": "synonym",
  "mula_surface": "nṛpa",
  "tika_surface": "rājā"
}
```

### 5.4 Edge Case: Discontinuous / Out-of-Order Citations

The *ṭīkā* may cite verse quarters in a different order than they appear in the *mūla* (common when the commentator rearranges for *anvaya* — prose word order).

**Rule:**
- Create **one link per cited fragment**, each with its own `tika_span` and `mula_span`.
- Add `"citation_order": n` (1-indexed) to record the sequence in which the fragments appear in the *ṭīkā*.
- Group them with a shared `"anvaya_group_id": "<uuid>"`.

```json
[
  {
    "type": "verbatim",
    "tika_span": {"start": 50, "end": 65},
    "mula_span": {"start": 30, "end": 45},
    "citation_order": 1,
    "anvaya_group_id": "abc123"
  },
  {
    "type": "verbatim",
    "tika_span": {"start": 70, "end": 82},
    "mula_span": {"start": 0, "end": 12},
    "citation_order": 2,
    "anvaya_group_id": "abc123"
  }
]
```

### 5.5 Confidence Levels

| Level | Use when… |
|-------|-----------|
| `certain` | Verbatim match, no ambiguity. |
| `probable` | Minor orthographic variation (visarga elision, sandhi mismatch). |
| `uncertain` | Semantic link only, or multiple possible *mūla* referents. |

---

## 6. Target JSON Schema

Each annotated page produces a single JSON file with both DLA and NLP layers.

```json
{
  "$schema": "https://json-schema.org/draft/2020-12/schema",
  "title": "SanskritCommentaryAnnotation",
  "description": "Combined DLA + pratīka-linking annotation for one page image.",
  "type": "object",
  "required": ["image", "layout", "pratika_links"],
  "properties": {

    "image": {
      "type": "object",
      "required": ["file_name", "width", "height"],
      "properties": {
        "file_name": { "type": "string", "examples": ["bhatti_001.jpg"] },
        "width":     { "type": "integer", "minimum": 1 },
        "height":    { "type": "integer", "minimum": 1 },
        "id":        { "type": "integer" }
      }
    },

    "layout": {
      "type": "object",
      "required": ["annotations", "categories"],
      "properties": {

        "categories": {
          "type": "array",
          "items": {
            "type": "object",
            "required": ["id", "name"],
            "properties": {
              "id":   { "type": "integer" },
              "name": { "type": "string", "enum": ["mula", "tika", "header", "page_number", "footnote"] }
            }
          },
          "description": "Fixed 5-class category list (COCO-compatible)."
        },

        "annotations": {
          "type": "array",
          "items": {
            "type": "object",
            "required": ["id", "category_id", "bbox"],
            "properties": {
              "id":          { "type": "integer", "description": "Unique annotation ID across the dataset." },
              "image_id":    { "type": "integer" },
              "category_id": { "type": "integer", "minimum": 1, "maximum": 5 },
              "bbox":        {
                "type": "array",
                "items": { "type": "number", "minimum": 0 },
                "minItems": 4,
                "maxItems": 4,
                "description": "[x, y, width, height] in pixels (COCO format)."
              },
              "area":        { "type": "number", "minimum": 0 },
              "ocr_text":    { "type": "string", "description": "OCR transcript of this box (IAST)." },
              "metadata": {
                "type": "object",
                "properties": {
                  "tie_breaker": { "type": "string" },
                  "mixed_block": { "type": "boolean" },
                  "verse_count": { "type": "integer", "minimum": 1 }
                }
              }
            }
          }
        }
      }
    },

    "pratika_links": {
      "type": "array",
      "items": {
        "type": "object",
        "required": ["type", "tika_span", "mula_span"],
        "properties": {
          "type":             { "type": "string", "enum": ["verbatim", "partial_compound", "synonym_gloss"] },
          "tika_span":        {
            "type": "object",
            "required": ["start", "end"],
            "properties": {
              "start":         { "type": "integer", "minimum": 0 },
              "end":           { "type": "integer", "minimum": 0 },
              "annotation_id": { "type": "integer", "description": "ID of the tika layout box." }
            }
          },
          "mula_span":        {
            "type": "object",
            "required": ["start", "end"],
            "properties": {
              "start":         { "type": "integer", "minimum": 0 },
              "end":           { "type": "integer", "minimum": 0 },
              "annotation_id": { "type": "integer", "description": "ID of the mula layout box." }
            }
          },
          "confidence":       { "type": "string", "enum": ["certain", "probable", "uncertain"] },
          "compound_part":    { "type": "string", "enum": ["first", "middle", "last"] },
          "gloss_relation":   { "type": "string", "enum": ["synonym", "paraphrase", "etymological"] },
          "mula_surface":     { "type": "string" },
          "tika_surface":     { "type": "string" },
          "pratika_surface":  { "type": "string" },
          "citation_order":   { "type": "integer", "minimum": 1 },
          "anvaya_group_id":  { "type": "string" }
        }
      }
    }
  }
}
```

### 6.1 COCO Compatibility

The `layout` object can be trivially converted to a standard COCO `instances` JSON by:

1. Wrapping `image` as `images: [image]`.
2. Lifting `layout.annotations` to the top-level `annotations`.
3. Lifting `layout.categories` to the top-level `categories`.

This lets us use standard COCO evaluation tools (pycocotools) for mAP / mAR during Phase 2.

---

## 7. Label Studio Setup

### 7.1 Installation

```bash
# From the project root, inside the existing venv:
cd "/run/media/barnak/01DC4B19B0F98380/FY project"
source .venv/bin/activate

pip install label-studio

# Start the server (default port 8080):
label-studio start
```

> [!NOTE]
> Label Studio requires Python 3.9–3.12. Our venv targets **3.11.10**, which is fully supported.

### 7.2 Project Setup

1. Open `http://localhost:8080` and create a new project (e.g., **"Bhattikavya DLA"**).
2. Under **Labeling Setup → Custom template**, paste the contents of [`configs/label_studio_layout.xml`](../configs/label_studio_layout.xml).
3. Under **Data Import**, select **Upload Files** and import all images from `data/raw_images/`.
4. Assign annotators and begin labelling.

### 7.3 Export Format

After annotation, export as **COCO JSON** (built-in export format). Save the file to:

```
data/annotations/coco_instances.json
```

Then run the validator:

```bash
python src/validate_annotations.py
```

---

## 8. Quality Checklist

Before submitting annotations for Phase 2 (Inter-Annotator Agreement), verify:

- [ ] Every text region on every page has exactly one bounding box.
- [ ] No two boxes of **different** classes overlap with IoU > 0.15.
- [ ] No two boxes of the **same** class overlap with IoU > 0.50 (probable duplicate).
- [ ] All boxes have non-zero width and height.
- [ ] All box coordinates fall within image dimensions.
- [ ] `mula` boxes enclose complete verses or verse-halves (no mid-word splits).
- [ ] `tika` boxes do not accidentally include *mūla* verse text (unless `mixed_block: true`).
- [ ] `page_number` boxes are present on every page that has a printed page number.
- [ ] `header` boxes exclude decorative rules / horizontal lines (those are background).
- [ ] Pratīka links reference valid character spans within the OCR text of their respective boxes.
- [ ] Partial compound and synonym gloss links include `mula_surface` / `tika_surface` / `pratika_surface` strings.

> [!CAUTION]
> Run `python src/validate_annotations.py` **before** submitting. Any page with validation errors must be re-annotated.
