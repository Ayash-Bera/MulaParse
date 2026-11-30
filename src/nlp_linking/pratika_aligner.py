"""
Phase 5 — Local Lemma Aligner for Pratīka Sequence Linking
==========================================================
Reads structured JSON output from ``src/pipeline_bridge.py`` and links each
``tika`` catchword (pratīka) span to its source ``mula`` region using:

  1. Indexed lemma tokenization per bounding box, filtering Sanskrit commentary
     meta-markers (iti, arthaḥ, bhāvaḥ, yathā, tathā, ca, eva) from acting as
     standalone anchor matches.
  2. Token-level Smith-Waterman local alignment with normalized Levenshtein
     similarity (>= 0.82 soft match for partial samāsa / orthographic variants).
  3. Spatial reading-order windowing: each ``tika`` box is linked primarily
     against the ``mula`` box(es) immediately preceding it top-to-bottom.
  4. Waterman-Eggert multi-span extraction so every catchword inside a ``tika``
     commentary block can be linked without overlapping itself.

Usage:
    python src/nlp_linking/pratika_aligner.py
    python src/nlp_linking/pratika_aligner.py --input outputs/bridge/bhatti_001_bridge_output.json
"""

from __future__ import annotations

import argparse
import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

# ── Project paths ─────────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
BRIDGE_DIR   = PROJECT_ROOT / "outputs" / "bridge"
LINKED_DIR   = PROJECT_ROOT / "data" / "linked_outputs"

# ── Filtering & alignment constants ──────────────────────────────────────────
# Commentary meta-markers (both inflected and ByT5-lemmatized forms) that
# must not act as standalone anchor matches.
COMMENTARY_META_MARKERS: frozenset[str] = frozenset({
    "iti",
    "arthaḥ", "artha",
    "bhāvaḥ", "bhāva",
    "yathā",
    "tathā",
    "ca",
    "eva",
})

# High-frequency grammatical particles/pronouns or OCR marker tokens that
# should not initiate a standalone 1-token link on their own.
WEAK_SINGLETON_TOKENS: frozenset[str] = COMMENTARY_META_MARKERS | frozenset({
    "tad", "yad", "idam", "etad", "kim", "as", "bhū", "iva", "na", "api",
    "tu", "vā", "hi", "sa", "ta", "ya", "a", "it", "r",
})

# Punctuation / non-lexical marker pattern
_NON_LEXICAL_RE = re.compile(r"^[\W\d_]+$|^[0-9|./\\-]+$")


# ════════════════════════════════════════════════════════════════════════════
# Data Structures
# ════════════════════════════════════════════════════════════════════════════

@dataclass
class LemmaToken:
    """Single indexed lemma token anchored to character offsets in lemma text."""
    index: int
    lemma: str
    char_start: int
    char_end: int
    is_meta_marker: bool


@dataclass
class IndexedRegion:
    """Layout box enriched with reading order and indexed lemma tokens."""
    box_id: int
    region_type: str        # "mula" or "tika"
    bbox_xyxy: list[int]
    reading_order_index: int
    conf: float
    devanagari: str
    iast: str
    full_lemma_text: str
    tokens: list[LemmaToken]


# ════════════════════════════════════════════════════════════════════════════
# 1. Tokenization & String Similarity
# ════════════════════════════════════════════════════════════════════════════

def tokenize_lemmas(full_lemma_text: str) -> list[LemmaToken]:
    """Split ``full_lemma_text`` into indexed tokens on whitespace / underscores.

    Preserves exact ``(char_start, char_end)`` offsets into ``full_lemma_text``
    and tags Sanskrit commentary meta-markers so they cannot act as standalone
    anchor matches.
    """
    tokens: list[LemmaToken] = []
    idx = 0
    for m in re.finditer(r"[^\s_]+", full_lemma_text):
        raw = m.group(0)
        norm = raw.strip().lower()
        if not norm or _NON_LEXICAL_RE.match(norm):
            continue
        is_meta = norm in COMMENTARY_META_MARKERS
        tokens.append(
            LemmaToken(
                index=idx,
                lemma=raw,
                char_start=m.start(),
                char_end=m.end(),
                is_meta_marker=is_meta,
            )
        )
        idx += 1
    return tokens


def levenshtein_distance(a: str, b: str) -> int:
    """Compute character-level Levenshtein edit distance between *a* and *b*."""
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)

    if len(a) < len(b):
        a, b = b, a

    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        curr = [i]
        for j, cb in enumerate(b, 1):
            cost = 0 if ca == cb else 1
            curr.append(min(
                prev[j] + 1,      # deletion
                curr[j - 1] + 1,  # insertion
                prev[j - 1] + cost,
            ))
        prev = curr
    return prev[-1]


def normalized_levenshtein_ratio(a: str, b: str) -> float:
    """Normalized Levenshtein similarity in [0.0, 1.0]."""
    a_norm = a.lower()
    b_norm = b.lower()
    if a_norm == b_norm:
        return 1.0
    max_len = max(len(a_norm), len(b_norm))
    if max_len == 0:
        return 1.0
    dist = levenshtein_distance(a_norm, b_norm)
    return 1.0 - (dist / max_len)


# ════════════════════════════════════════════════════════════════════════════
# 2. Token-Level Smith-Waterman Local Alignment
# ════════════════════════════════════════════════════════════════════════════

def _is_valid_singleton(tok: LemmaToken) -> bool:
    """Return True if a single token is substantive enough to anchor a link."""
    norm = tok.lemma.lower()
    if tok.is_meta_marker or norm in WEAK_SINGLETON_TOKENS:
        return False
    return len(norm) >= 4


def smith_waterman_align_all(
    mula_tokens: list[LemmaToken],
    tika_tokens: list[LemmaToken],
    sim_threshold: float = 0.82,
    match_reward: float = 2.0,
    mismatch_penalty: float = -1.5,
    gap_penalty: float = -1.0,
    min_score: float = 2.0,
) -> list[dict[str, Any]]:
    """Find all non-overlapping high-scoring local alignments (Waterman-Eggert).

    Meta-marker tokens (``iti``, ``arthaḥ``, ``bhāvaḥ``, ``yathā``, ``tathā``,
    ``ca``, ``eva``) are filtered from the alignment token stream so they never
    act as standalone anchors or break multi-word pratīka quotes, while the
    returned alignments preserve original box token indices and character spans.
    """
    m_stream = [t for t in mula_tokens if not t.is_meta_marker]
    t_stream = [t for t in tika_tokens if not t.is_meta_marker]

    if not m_stream or not t_stream:
        return []

    m_len = len(m_stream)
    t_len = len(t_stream)

    # Precompute pairwise similarity matrix to avoid repeated Levenshtein calls
    sim_cache: list[list[float]] = [
        [normalized_levenshtein_ratio(m_stream[i].lemma, t_stream[j].lemma)
         for j in range(t_len)]
        for i in range(m_len)
    ]

    claimed_tika: set[int] = set()
    alignments: list[dict[str, Any]] = []

    while True:
        # Build DP matrix H and traceback matrix
        # Traceback codes: 0=stop, 1=diag, 2=up(gap in tika), 3=left(gap in mula)
        H = [[0.0] * (t_len + 1) for _ in range(m_len + 1)]
        tb = [[0] * (t_len + 1) for _ in range(m_len + 1)]

        best_score = 0.0
        best_pos = (0, 0)

        for i in range(1, m_len + 1):
            for j in range(1, t_len + 1):
                if (j - 1) in claimed_tika:
                    continue

                sim = sim_cache[i - 1][j - 1]
                sub = (match_reward * sim) if sim >= sim_threshold else mismatch_penalty

                diag = H[i - 1][j - 1] + sub
                up   = H[i - 1][j] + gap_penalty
                left = H[i][j - 1] + gap_penalty

                best_cell = 0.0
                direction = 0
                if diag > best_cell:
                    best_cell = diag
                    direction = 1
                if up > best_cell:
                    best_cell = up
                    direction = 2
                if left > best_cell:
                    best_cell = left
                    direction = 3

                H[i][j] = best_cell
                tb[i][j] = direction

                if best_cell > best_score:
                    best_score = best_cell
                    best_pos = (i, j)

        if best_score < min_score:
            break

        # Traceback from best_pos until score hits 0
        i, j = best_pos
        matched_pairs: list[tuple[LemmaToken, LemmaToken, float]] = []
        used_t_positions: list[int] = []

        while i > 0 and j > 0 and H[i][j] > 0.0:
            direction = tb[i][j]
            if direction == 1:
                sim = sim_cache[i - 1][j - 1]
                if sim >= sim_threshold:
                    matched_pairs.append((m_stream[i - 1], t_stream[j - 1], sim))
                used_t_positions.append(j - 1)
                i -= 1
                j -= 1
            elif direction == 2:
                i -= 1
            elif direction == 3:
                used_t_positions.append(j - 1)
                j -= 1
            else:
                break

        if not used_t_positions:
            break

        # Claim the entire traversed tika range so it won't re-align
        j_lo = min(used_t_positions)
        j_hi = max(used_t_positions)
        for pos in range(j_lo, j_hi + 1):
            claimed_tika.add(pos)

        if not matched_pairs:
            continue

        matched_pairs.reverse()

        # Guard against weak 1-token accidental pronoun/particle anchors
        if len(matched_pairs) == 1:
            m_tok, t_tok, sim = matched_pairs[0]
            if not (_is_valid_singleton(m_tok) and _is_valid_singleton(t_tok)):
                continue
            if sim < 0.85:
                continue

        # Also guard against sparse single-content matches stretched by huge gaps
        # Require substantive matched tokens >= 1 and non-meta
        mula_indices = [p[0].index for p in matched_pairs]
        tika_indices = [p[1].index for p in matched_pairs]
        avg_sim = sum(p[2] for p in matched_pairs) / len(matched_pairs)

        # Normalize score into [0, 1] confidence
        # Combines avg similarity, span coherence (score vs ideal), and length factor
        ideal_score = match_reward * len(matched_pairs)
        coherence = min(1.0, best_score / ideal_score) if ideal_score > 0 else 0.0
        length_factor = min(1.0, 0.35 + 0.18 * len(matched_pairs))
        confidence = round(min(1.0, max(0.0, avg_sim * 0.55 + coherence * 0.30 + length_factor * 0.15)), 4)

        alignments.append({
            "tika_token_indices": tika_indices,
            "mula_token_indices": mula_indices,
            "tika_char_span": {
                "start": matched_pairs[0][1].char_start,
                "end": matched_pairs[-1][1].char_end,
            },
            "mula_char_span": {
                "start": matched_pairs[0][0].char_start,
                "end": matched_pairs[-1][0].char_end,
            },
            "tika_matched_lemmas": [p[1].lemma for p in matched_pairs],
            "mula_matched_lemmas": [p[0].lemma for p in matched_pairs],
            "alignment_score": round(best_score, 4),
            "avg_token_similarity": round(avg_sim, 4),
            "confidence": confidence,
            "aligned_pairs": [
                {
                    "tika_idx": p[1].index,
                    "mula_idx": p[0].index,
                    "tika_lemma": p[1].lemma,
                    "mula_lemma": p[0].lemma,
                    "similarity": round(p[2], 4),
                }
                for p in matched_pairs
            ],
        })

    # Order extracted catchword spans in commentary reading order
    alignments.sort(key=lambda a: a["tika_token_indices"][0])
    return alignments


# ════════════════════════════════════════════════════════════════════════════
# 3. Spatial Reading-Order Window & Page Linking
# ════════════════════════════════════════════════════════════════════════════

def _y_mid(bbox_xyxy: list[int]) -> float:
    return (bbox_xyxy[1] + bbox_xyxy[3]) / 2.0


def _build_indexed_regions(bridge_data: dict[str, Any]) -> tuple[list[IndexedRegion], list[IndexedRegion]]:
    """Build IndexedRegion objects sorted top-to-bottom with unified reading order."""
    combined: list[tuple[float, float, str, dict[str, Any]]] = []
    for m in bridge_data.get("mula_lemmas", []):
        bbox = m["bbox_xyxy"]
        combined.append((_y_mid(bbox), float(bbox[0]), "mula", m))
    for t in bridge_data.get("tika_lemmas", []):
        bbox = t["bbox_xyxy"]
        combined.append((_y_mid(bbox), float(bbox[0]), "tika", t))

    combined.sort(key=lambda item: (item[0], item[1]))

    mula_regions: list[IndexedRegion] = []
    tika_regions: list[IndexedRegion] = []

    for ro_idx, (_, _, rtype, raw) in enumerate(combined):
        lemma_text = raw.get("lemma", "")
        region = IndexedRegion(
            box_id=raw.get("region_id", len(mula_regions) if rtype == "mula" else len(tika_regions)),
            region_type=rtype,
            bbox_xyxy=raw["bbox_xyxy"],
            reading_order_index=ro_idx,
            conf=raw.get("conf", 1.0),
            devanagari=raw.get("devanagari", ""),
            iast=raw.get("iast", ""),
            full_lemma_text=lemma_text,
            tokens=tokenize_lemmas(lemma_text),
        )
        if rtype == "mula":
            mula_regions.append(region)
        else:
            tika_regions.append(region)

    return mula_regions, tika_regions


def _candidate_mula_window(
    tika_reg: IndexedRegion,
    mula_regions: list[IndexedRegion],
    window_size: int = 2,
    same_row_tolerance_px: int = 25,
) -> list[tuple[IndexedRegion, int]]:
    """Select candidate ``mula`` boxes in the spatial reading-order window.

    Returns ``[(mula_region, spatial_distance), ...]`` ordered from the
    immediately preceding ``mula`` box backwards up to ``window_size``.
    """
    tika_y = _y_mid(tika_reg.bbox_xyxy)

    # Preceding mula boxes in top-to-bottom reading order (with small same-line tolerance)
    preceding = [
        m for m in mula_regions
        if m.reading_order_index < tika_reg.reading_order_index
        or _y_mid(m.bbox_xyxy) <= tika_y + same_row_tolerance_px
    ]
    # Sort closest-preceding first
    preceding.sort(key=lambda m: tika_reg.reading_order_index - m.reading_order_index)
    selected = preceding[:window_size]
    return [(m, dist + 1) for dist, m in enumerate(selected)]


def align_page(
    bridge_data: dict[str, Any],
    sim_threshold: float = 0.82,
    gap_penalty: float = -1.0,
    window_size: int = 2,
    allow_forward_fallback: bool = False,
) -> dict[str, Any]:
    """Align all ``tika`` catchwords to preceding ``mula`` regions for a page."""
    source_image = bridge_data.get("source_image", "unknown.jpg")
    page_id = Path(source_image).stem
    mula_regions, tika_regions = _build_indexed_regions(bridge_data)

    all_links: list[dict[str, Any]] = []
    link_counter = 0

    for tika_reg in tika_regions:
        candidates = _candidate_mula_window(
            tika_reg, mula_regions, window_size=window_size
        )
        if not candidates and allow_forward_fallback and mula_regions:
            candidates = [(mula_regions[0], 1)]

        if not candidates:
            continue

        # Collect candidate alignments across the spatial window, prioritizing
        # the immediately preceding mula block (spatial_distance == 1).
        per_tika_spans: list[dict[str, Any]] = []

        for mula_reg, spatial_dist in candidates:
            # Mild spatial decay for older preceding mula blocks in the window
            spatial_factor = 1.0 if spatial_dist == 1 else max(0.80, 1.0 - 0.08 * (spatial_dist - 1))
            hits = smith_waterman_align_all(
                mula_reg.tokens,
                tika_reg.tokens,
                sim_threshold=sim_threshold,
                gap_penalty=gap_penalty,
            )
            for hit in hits:
                adjusted_conf = round(hit["confidence"] * spatial_factor, 4)
                t_span = hit["tika_char_span"]
                m_span = hit["mula_char_span"]
                per_tika_spans.append({
                    **hit,
                    "tika_box_id": tika_reg.box_id,
                    "target_mula_box_id": mula_reg.box_id,
                    "tika_catchword_span": tika_reg.full_lemma_text[t_span["start"]:t_span["end"]],
                    "mula_target_span": mula_reg.full_lemma_text[m_span["start"]:m_span["end"]],
                    "confidence": adjusted_conf,
                    "spatial_distance": spatial_dist,
                })

        # Deduplicate overlapping tika spans across window candidates by higher score/proximity
        per_tika_spans.sort(
            key=lambda x: (x["alignment_score"] * (1.0 if x["spatial_distance"] == 1 else 0.9)),
            reverse=True,
        )
        kept_spans: list[dict[str, Any]] = []
        used_tika_indices: set[int] = set()
        for sp in per_tika_spans:
            t_idxs = set(sp["tika_token_indices"])
            if t_idxs & used_tika_indices:
                continue
            used_tika_indices.update(t_idxs)
            kept_spans.append(sp)

        kept_spans.sort(key=lambda x: x["tika_token_indices"][0])
        for sp in kept_spans:
            all_links.append({
                "link_id": link_counter,
                **sp,
            })
            link_counter += 1

    def _serialize_region(reg: IndexedRegion) -> dict[str, Any]:
        return {
            "box_id": reg.box_id,
            "region_type": reg.region_type,
            "bbox_xyxy": reg.bbox_xyxy,
            "reading_order_index": reg.reading_order_index,
            "conf": reg.conf,
            "devanagari": reg.devanagari,
            "iast": reg.iast,
            "full_lemma_text": reg.full_lemma_text,
            "tokens": [asdict(t) for t in reg.tokens],
        }

    return {
        "page_id": page_id,
        "source_image": source_image,
        "image_size": bridge_data.get("image_size", {}),
        "alignment_params": {
            "sim_threshold": sim_threshold,
            "gap_penalty": gap_penalty,
            "window_size": window_size,
            "meta_markers_filtered": sorted(COMMENTARY_META_MARKERS),
        },
        "mula_regions": [_serialize_region(m) for m in mula_regions],
        "tika_regions": [_serialize_region(t) for t in tika_regions],
        "links": all_links,
    }


def process_file(
    input_path: Path,
    output_dir: Path = LINKED_DIR,
    sim_threshold: float = 0.82,
    gap_penalty: float = -1.0,
    window_size: int = 2,
) -> Path:
    """Align a single bridge JSON file and write ``<page_id>_linked.json``."""
    output_dir.mkdir(parents=True, exist_ok=True)
    bridge_data = json.loads(input_path.read_text(encoding="utf-8"))

    linked = align_page(
        bridge_data,
        sim_threshold=sim_threshold,
        gap_penalty=gap_penalty,
        window_size=window_size,
    )
    page_id = linked["page_id"]
    out_path = output_dir / f"{page_id}_linked.json"
    out_path.write_text(json.dumps(linked, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"[ALIGN] {input_path.name} → {out_path}")
    print(f"        mūla={len(linked['mula_regions'])}, ṭīkā={len(linked['tika_regions'])}, links={len(linked['links'])}")
    for lk in linked["links"]:
        print(
            f"        • link#{lk['link_id']} tika[{lk['tika_box_id']}] "
            f"→ mula[{lk['target_mula_box_id']}] "
            f"({lk['tika_catchword_span']}  ↔  {lk['mula_target_span']}) "
            f"conf={lk['confidence']:.3f}"
        )
    return out_path


# ════════════════════════════════════════════════════════════════════════════
# CLI
# ════════════════════════════════════════════════════════════════════════════

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Phase 5: Smith-Waterman pratīka lemma aligner."
    )
    parser.add_argument(
        "--input", "-i", type=Path, default=None,
        help="Path to a bridge JSON file (default: process all *_bridge_output.json in outputs/bridge/).",
    )
    parser.add_argument("--output-dir", "-o", type=Path, default=LINKED_DIR)
    parser.add_argument("--sim-threshold", type=float, default=0.82)
    parser.add_argument("--gap-penalty", type=float, default=-1.0)
    parser.add_argument("--window-size", type=int, default=2)
    args = parser.parse_args()

    if args.input:
        files = [args.input]
    else:
        files = sorted(BRIDGE_DIR.glob("*_bridge_output.json"))

    if not files:
        raise FileNotFoundError(f"No bridge output JSON files found in {BRIDGE_DIR}")

    for path in files:
        process_file(
            path,
            output_dir=args.output_dir,
            sim_threshold=args.sim_threshold,
            gap_penalty=args.gap_penalty,
            window_size=args.window_size,
        )


if __name__ == "__main__":
    main()
