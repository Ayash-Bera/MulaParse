"""
Phase 5 — Pratīka Link Evaluator & Side-by-Side HTML Previewer
==============================================================
Compares predicted ``tika -> mula`` links (``data/linked_outputs/<page_id>_linked.json``)
against Phase 1/2 ground-truth pratīka annotations, computes Precision, Recall,
F1-score, and Mean Reciprocal Rank (MRR), and exports an interactive HTML
side-by-side visual viewer (``outputs/linked_preview.html``).

Usage:
    python src/nlp_linking/evaluate_links.py
    python src/nlp_linking/evaluate_links.py --pred data/linked_outputs/bhatti_001_linked.json --gt data/annotations/bhatti_001_gt.json
"""

from __future__ import annotations

import argparse
import html
import json
from pathlib import Path
from typing import Any

# ── Project paths ─────────────────────────────────────────────────────────────
PROJECT_ROOT    = Path(__file__).resolve().parent.parent.parent
LINKED_DIR      = PROJECT_ROOT / "data" / "linked_outputs"
ANNOTATIONS_DIR = PROJECT_ROOT / "data" / "annotations"
PREVIEW_HTML    = PROJECT_ROOT / "outputs" / "linked_preview.html"

# Distinct high-contrast color palette (fill + border) for linked spans
LINK_PALETTE: list[tuple[str, str]] = [
    ("#FFE082", "#F57F17"),  # amber
    ("#80DEEA", "#00838F"),  # cyan
    ("#A5D6A7", "#2E7D32"),  # green
    ("#F48FB1", "#AD1457"),  # pink
    ("#CE93D8", "#6A1B9A"),  # purple
    ("#FFAB91", "#D84315"),  # deep orange
    ("#90CAF9", "#1565C0"),  # blue
    ("#E6EE9C", "#9E9D24"),  # lime
]


# ════════════════════════════════════════════════════════════════════════════
# 1. Ground-Truth Loading & Normalization
# ════════════════════════════════════════════════════════════════════════════

def _normalise_gt_links(gt_data: dict[str, Any]) -> list[dict[str, Any]]:
    """Normalise Phase 1/2 GT pratīka annotations into a uniform link list.

    Supports both:
      - ``docs/annotation_protocol.md`` §6 schema (``pratika_links``)
      - Direct ``links`` format (matching ``<page_id>_linked.json``)
    """
    norm: list[dict[str, Any]] = []

    if "links" in gt_data:
        for idx, lk in enumerate(gt_data["links"]):
            norm.append({
                "gt_id": lk.get("link_id", idx),
                "tika_box_id": lk.get("tika_box_id"),
                "target_mula_box_id": lk.get("target_mula_box_id"),
                "tika_token_indices": set(lk.get("tika_token_indices", [])),
                "mula_token_indices": set(lk.get("mula_token_indices", [])),
                "tika_char_span": lk.get("tika_char_span"),
                "mula_char_span": lk.get("mula_char_span"),
                "tika_surface": lk.get("tika_catchword_span") or lk.get("tika_surface") or lk.get("pratika_surface") or "",
                "mula_surface": lk.get("mula_target_span") or lk.get("mula_surface") or "",
            })
        return norm

    for idx, lk in enumerate(gt_data.get("pratika_links", [])):
        t_span = lk.get("tika_span", {})
        m_span = lk.get("mula_span", {})
        norm.append({
            "gt_id": idx,
            "tika_box_id": t_span.get("annotation_id"),
            "target_mula_box_id": m_span.get("annotation_id"),
            "tika_token_indices": set(lk.get("tika_token_indices", [])),
            "mula_token_indices": set(lk.get("mula_token_indices", [])),
            "tika_char_span": {"start": t_span["start"], "end": t_span["end"]} if "start" in t_span else None,
            "mula_char_span": {"start": m_span["start"], "end": m_span["end"]} if "start" in m_span else None,
            "tika_surface": lk.get("pratika_surface") or lk.get("tika_surface") or "",
            "mula_surface": lk.get("mula_surface") or "",
        })
    return norm


def _char_overlap(a: dict[str, int] | None, b: dict[str, int] | None) -> float:
    """Return IoU of two {start, end} spans, or 0.0 if either is None."""
    if not a or not b:
        return 0.0
    inter = max(0, min(a["end"], b["end"]) - max(a["start"], b["start"]))
    if inter <= 0:
        return 0.0
    union = max(a["end"], b["end"]) - min(a["start"], b["start"])
    return inter / union if union > 0 else 0.0


def _token_overlap(a: set[int], b: set[int]) -> float:
    """Return Jaccard overlap of two token-index sets."""
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def _surface_overlap(a: str, b: str) -> bool:
    """Fuzzy substring / token overlap check when indices are unavailable."""
    a_clean = a.replace("_", " ").strip().lower()
    b_clean = b.replace("_", " ").strip().lower()
    if not a_clean or not b_clean:
        return False
    if a_clean in b_clean or b_clean in a_clean:
        return True
    ta = set(a_clean.split())
    tb = set(b_clean.split())
    if not ta or not tb:
        return False
    return (len(ta & tb) / len(ta | tb)) >= 0.4


def _links_match(pred: dict[str, Any], gt: dict[str, Any]) -> bool:
    """Determine if a predicted link matches a ground-truth link."""
    # Check bounding box IDs when specified in GT
    if gt["tika_box_id"] is not None and pred.get("tika_box_id") != gt["tika_box_id"]:
        return False
    if gt["target_mula_box_id"] is not None and pred.get("target_mula_box_id") != gt["target_mula_box_id"]:
        return False

    # Prefer token-index overlap if both provide token indices
    p_t_tok = set(pred.get("tika_token_indices", []))
    p_m_tok = set(pred.get("mula_token_indices", []))
    if gt["tika_token_indices"] and p_t_tok:
        t_ok = _token_overlap(p_t_tok, gt["tika_token_indices"]) > 0.0
        m_ok = True if not gt["mula_token_indices"] else (_token_overlap(p_m_tok, gt["mula_token_indices"]) > 0.0)
        return t_ok and m_ok

    # Next try character-span overlap
    if gt["tika_char_span"] and pred.get("tika_char_span"):
        t_ok = _char_overlap(pred["tika_char_span"], gt["tika_char_span"]) > 0.0
        m_ok = True if not gt["mula_char_span"] else (
            _char_overlap(pred.get("mula_char_span"), gt["mula_char_span"]) > 0.0
        )
        return t_ok and m_ok

    # Fallback to surface / lemma text overlap
    t_surf = pred.get("tika_catchword_span", "")
    if gt["tika_surface"]:
        return _surface_overlap(t_surf, gt["tika_surface"])

    # Box-level match if GT only specified box IDs
    return gt["tika_box_id"] is not None and gt["target_mula_box_id"] is not None


def _tika_query_matches(pred: dict[str, Any], gt: dict[str, Any]) -> bool:
    """Check whether a predicted link comes from the GT query's tika region/span."""
    if gt["tika_box_id"] is not None and pred.get("tika_box_id") != gt["tika_box_id"]:
        return False
    p_t_tok = set(pred.get("tika_token_indices", []))
    if gt["tika_token_indices"] and p_t_tok:
        return _token_overlap(p_t_tok, gt["tika_token_indices"]) > 0.0
    if gt["tika_char_span"] and pred.get("tika_char_span"):
        return _char_overlap(pred["tika_char_span"], gt["tika_char_span"]) > 0.0
    if gt["tika_surface"]:
        return _surface_overlap(pred.get("tika_catchword_span", ""), gt["tika_surface"])
    return True


# ════════════════════════════════════════════════════════════════════════════
# 2. Metrics: Precision, Recall, F1, MRR
# ════════════════════════════════════════════════════════════════════════════

def evaluate_predictions(
    pred_links: list[dict[str, Any]],
    gt_links: list[dict[str, Any]],
) -> dict[str, float | int]:
    """Compute Precision, Recall, F1, and Mean Reciprocal Rank (MRR)."""
    if not gt_links and not pred_links:
        return {"tp": 0, "fp": 0, "fn": 0, "precision": 1.0, "recall": 1.0, "f1": 1.0, "mrr": 1.0}

    sorted_preds = sorted(pred_links, key=lambda x: x.get("confidence", 0.0), reverse=True)
    matched_gt: set[int] = set()
    tp = 0

    for pred in sorted_preds:
        for gi, gt in enumerate(gt_links):
            if gi in matched_gt:
                continue
            if _links_match(pred, gt):
                matched_gt.add(gi)
                tp += 1
                break

    fp = len(sorted_preds) - tp
    fn = len(gt_links) - tp

    precision = tp / len(sorted_preds) if sorted_preds else 0.0
    recall    = tp / len(gt_links) if gt_links else 0.0
    f1        = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

    # MRR: for each GT pratīka link, rank predicted candidates for that tika query
    reciprocal_ranks: list[float] = []
    for gt in gt_links:
        # Rank candidates matching the query span first, else all predictions from that tika_box_id
        span_cands = [p for p in sorted_preds if _tika_query_matches(p, gt)]
        cands = span_cands if span_cands else [
            p for p in sorted_preds
            if gt["tika_box_id"] is None or p.get("tika_box_id") == gt["tika_box_id"]
        ]
        rr = 0.0
        for rank, cand in enumerate(cands, 1):
            if _links_match(cand, gt):
                rr = 1.0 / rank
                break
        reciprocal_ranks.append(rr)

    mrr = sum(reciprocal_ranks) / len(reciprocal_ranks) if reciprocal_ranks else 0.0

    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "mrr": round(mrr, 4),
    }


# ════════════════════════════════════════════════════════════════════════════
# 3. HTML Side-by-Side Visual Viewer
# ════════════════════════════════════════════════════════════════════════════

def _highlight_lemma_tokens(
    tokens: list[dict[str, Any]],
    token_highlights: dict[int, list[tuple[int, str, str, str]]],
) -> str:
    """Render a region's lemma tokens as HTML with color-coded linked spans.

    ``token_highlights`` maps ``token_index -> [(link_id, bg, border, tooltip), ...]``.
    """
    parts: list[str] = []
    for tok in tokens:
        idx = tok["index"]
        text = html.escape(tok["lemma"])
        if tok.get("is_meta_marker"):
            parts.append(f'<span class="tok meta" title="commentary meta-marker">{text}</span>')
        elif idx in token_highlights:
            link_id, bg, border, tip = token_highlights[idx][0]
            parts.append(
                f'<span class="tok linked" style="background:{bg};border-bottom:2px solid {border};" '
                f'title="{html.escape(tip)}">{text}<sub>#{link_id}</sub></span>'
            )
        else:
            parts.append(f'<span class="tok">{text}</span>')
    return " ".join(parts)


def render_html_preview(
    linked_pages: list[dict[str, Any]],
    metrics: dict[str, float | int] | None,
    out_path: Path = PREVIEW_HTML,
) -> Path:
    """Generate a self-contained HTML side-by-side viewer for assessment."""
    out_path.parent.mkdir(parents=True, exist_ok=True)

    metrics_banner = ""
    if metrics is not None:
        metrics_banner = f"""
        <div class="metrics-bar">
          <div class="metric"><span>Precision</span><strong>{metrics['precision']:.3f}</strong></div>
          <div class="metric"><span>Recall</span><strong>{metrics['recall']:.3f}</strong></div>
          <div class="metric"><span>F1-Score</span><strong>{metrics['f1']:.3f}</strong></div>
          <div class="metric"><span>MRR</span><strong>{metrics['mrr']:.3f}</strong></div>
          <div class="metric"><span>TP / FP / FN</span><strong>{metrics['tp']} / {metrics['fp']} / {metrics['fn']}</strong></div>
        </div>
        """
    else:
        metrics_banner = """
        <div class="metrics-bar muted">
          <span>No ground-truth pratīka JSON found in <code>data/annotations/</code> — displaying predicted alignments only.</span>
        </div>
        """

    page_sections: list[str] = []
    for page in linked_pages:
        page_id = html.escape(page.get("page_id", "page"))
        links = page.get("links", [])

        # Map box_id + token_idx -> color metadata
        mula_hl: dict[int, dict[int, list[tuple[int, str, str, str]]]] = {}
        tika_hl: dict[int, dict[int, list[tuple[int, str, str, str]]]] = {}

        for lk in links:
            lid = lk["link_id"]
            bg, border = LINK_PALETTE[lid % len(LINK_PALETTE)]
            t_box = lk["tika_box_id"]
            m_box = lk["target_mula_box_id"]
            tip = (
                f"Link #{lid} | tika[{t_box}] -> mula[{m_box}] | "
                f"conf={lk['confidence']:.3f} | sim={lk['avg_token_similarity']:.3f}"
            )
            for ti in lk["tika_token_indices"]:
                tika_hl.setdefault(t_box, {}).setdefault(ti, []).append((lid, bg, border, tip))
            for mi in lk["mula_token_indices"]:
                mula_hl.setdefault(m_box, {}).setdefault(mi, []).append((lid, bg, border, tip))

        mula_cards = []
        for reg in page.get("mula_regions", []):
            bid = reg["box_id"]
            hl_html = _highlight_lemma_tokens(reg["tokens"], mula_hl.get(bid, {}))
            mula_cards.append(f"""
            <div class="region-card mula">
              <div class="card-head">
                <span class="badge mula-badge">MŪLA #{bid}</span>
                <span class="meta-info">bbox {reg['bbox_xyxy']} · ro={reg['reading_order_index']}</span>
              </div>
              <div class="devanagari">{html.escape(reg.get('devanagari', ''))}</div>
              <div class="iast">{html.escape(reg.get('iast', ''))}</div>
              <div class="lemma-box">{hl_html}</div>
            </div>
            """)

        tika_cards = []
        for reg in page.get("tika_regions", []):
            bid = reg["box_id"]
            hl_html = _highlight_lemma_tokens(reg["tokens"], tika_hl.get(bid, {}))
            tika_cards.append(f"""
            <div class="region-card tika">
              <div class="card-head">
                <span class="badge tika-badge">ṬĪKĀ #{bid}</span>
                <span class="meta-info">bbox {reg['bbox_xyxy']} · ro={reg['reading_order_index']}</span>
              </div>
              <div class="devanagari">{html.escape(reg.get('devanagari', ''))}</div>
              <div class="iast">{html.escape(reg.get('iast', ''))}</div>
              <div class="lemma-box">{hl_html}</div>
            </div>
            """)

        table_rows = []
        for lk in links:
            lid = lk["link_id"]
            bg, border = LINK_PALETTE[lid % len(LINK_PALETTE)]
            table_rows.append(f"""
            <tr>
              <td><span class="pill" style="background:{bg};border:1px solid {border};">#{lid}</span></td>
              <td>ṭīkā[{lk['tika_box_id']}] → mūla[{lk['target_mula_box_id']}]</td>
              <td><code>{html.escape(lk['tika_catchword_span'])}</code></td>
              <td><code>{html.escape(lk['mula_target_span'])}</code></td>
              <td>{lk['tika_token_indices']} → {lk['mula_token_indices']}</td>
              <td>{lk['avg_token_similarity']:.3f}</td>
              <td><strong>{lk['confidence']:.3f}</strong></td>
            </tr>
            """)

        page_sections.append(f"""
        <section class="page-section">
          <h2>Page: {page_id} <small>({len(links)} aligned pratīka link(s))</small></h2>
          <div class="columns">
            <div class="col">
              <h3>Mūla (Root Text)</h3>
              {''.join(mula_cards) or '<p class="empty">No mūla regions</p>'}
            </div>
            <div class="col">
              <h3>Ṭīkā (Commentary)</h3>
              {''.join(tika_cards) or '<p class="empty">No ṭīkā regions</p>'}
            </div>
          </div>
          <h3>Aligned Pratīka Links</h3>
          <table>
            <thead>
              <tr>
                <th>Link</th><th>Regions</th><th>Ṭīkā Catchword Span</th>
                <th>Mūla Target Span</th><th>Token Indices</th><th>Avg Sim</th><th>Conf</th>
              </tr>
            </thead>
            <tbody>
              {''.join(table_rows) or '<tr><td colspan="7" class="empty">No links detected</td></tr>'}
            </tbody>
          </table>
        </section>
        """)

    html_doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>Phase 5 — Pratīka Alignment &amp; Linking Preview</title>
<style>
  :root {{ --bg: #faf8f5; --card: #ffffff; --ink: #1e293b; --muted: #64748b; --border: #e2e8f0; }}
  * {{ box-sizing: border-box; }}
  body {{ font-family: system-ui, -apple-system, "Segoe UI", Roboto, "Noto Sans Devanagari", sans-serif;
         background: var(--bg); color: var(--ink); margin: 0; padding: 24px; line-height: 1.55; }}
  header {{ max-width: 1440px; margin: 0 auto 20px; }}
  h1 {{ margin: 0 0 6px; font-size: 1.5rem; }}
  .subtitle {{ color: var(--muted); font-size: 0.92rem; margin-bottom: 14px; }}
  .metrics-bar {{ display: flex; flex-wrap: wrap; gap: 14px; background: var(--card);
                  border: 1px solid var(--border); border-radius: 10px; padding: 12px 16px; }}
  .metrics-bar.muted {{ color: var(--muted); font-size: 0.9rem; }}
  .metric {{ display: flex; flex-direction: column; min-width: 110px; }}
  .metric span {{ font-size: 0.75rem; text-transform: uppercase; color: var(--muted); }}
  .metric strong {{ font-size: 1.2rem; color: #0f172a; }}
  .page-section {{ max-width: 1440px; margin: 24px auto; background: var(--card);
                   border: 1px solid var(--border); border-radius: 12px; padding: 20px; }}
  .columns {{ display: grid; grid-template-columns: 1fr 1fr; gap: 20px; margin-bottom: 20px; }}
  @media (max-width: 960px) {{ .columns {{ grid-template-columns: 1fr; }} }}
  .region-card {{ border: 1px solid var(--border); border-radius: 8px; padding: 14px; margin-bottom: 14px; background: #fcfcfd; }}
  .region-card.mula {{ border-left: 4px solid #dc2626; }}
  .region-card.tika {{ border-left: 4px solid #2563eb; }}
  .card-head {{ display: flex; justify-content: space-between; align-items: center; margin-bottom: 8px; }}
  .badge {{ font-size: 0.72rem; font-weight: 700; padding: 2px 8px; border-radius: 999px; color: #fff; }}
  .mula-badge {{ background: #dc2626; }}
  .tika-badge {{ background: #2563eb; }}
  .meta-info {{ font-size: 0.78rem; color: var(--muted); font-family: monospace; }}
  .devanagari {{ font-size: 0.95rem; white-space: pre-wrap; margin-bottom: 6px; color: #0f172a; }}
  .iast {{ font-size: 0.85rem; color: #475569; white-space: pre-wrap; margin-bottom: 10px; font-style: italic; }}
  .lemma-box {{ background: #f8fafc; border: 1px dashed #cbd5e1; border-radius: 6px; padding: 10px;
                font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 0.84rem;
                display: flex; flex-wrap: wrap; gap: 5px; }}
  .tok {{ padding: 2px 5px; border-radius: 4px; background: #eef2f6; }}
  .tok.meta {{ background: transparent; color: #94a3b8; border: 1px dotted #cbd5e1; }}
  .tok.linked {{ font-weight: 600; color: #0f172a; }}
  .tok.linked sub {{ font-size: 0.68rem; margin-left: 2px; opacity: 0.8; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 0.86rem; }}
  th, td {{ text-align: left; padding: 8px 10px; border-bottom: 1px solid var(--border); }}
  th {{ background: #f1f5f9; font-weight: 600; }}
  .pill {{ display: inline-block; padding: 2px 8px; border-radius: 999px; font-weight: 600; font-size: 0.78rem; }}
  .empty {{ color: var(--muted); font-style: italic; }}
</style>
</head>
<body>
  <header>
    <h1>Phase 5 — Pratīka Sequence Alignment &amp; Linking Viewer</h1>
    <div class="subtitle">Token-level Smith-Waterman local lemma alignment (normalized Levenshtein ≥ 0.82)</div>
    {metrics_banner}
  </header>
  {''.join(page_sections)}
</body>
</html>
"""
    out_path.write_text(html_doc, encoding="utf-8")
    print(f"[EVAL] Saved HTML visual viewer → {out_path}")
    return out_path


# ════════════════════════════════════════════════════════════════════════════
# 4. End-to-End Evaluation Runner
# ════════════════════════════════════════════════════════════════════════════

def _find_gt_for_page(page_id: str, gt_dir: Path) -> Path | None:
    """Locate a matching ground-truth pratīka JSON file for *page_id*."""
    candidates = [
        gt_dir / f"{page_id}_gt.json",
        gt_dir / f"{page_id}_pratika_gt.json",
        gt_dir / f"{page_id}.json",
    ]
    for c in candidates:
        if c.exists():
            return c
    return None


def evaluate(
    pred_paths: list[Path],
    gt_path: Path | None = None,
    gt_dir: Path = ANNOTATIONS_DIR,
    html_out: Path = PREVIEW_HTML,
) -> dict[str, float | int] | None:
    """Evaluate predicted linked JSONs against GT (if available) & render HTML."""
    linked_pages: list[dict[str, Any]] = []
    all_pred_links: list[dict[str, Any]] = []
    all_gt_links: list[dict[str, Any]] = []
    found_any_gt = False

    for ppath in pred_paths:
        page_data = json.loads(ppath.read_text(encoding="utf-8"))
        linked_pages.append(page_data)
        page_id = page_data.get("page_id", ppath.stem.replace("_linked", ""))

        resolved_gt = gt_path if gt_path is not None else _find_gt_for_page(page_id, gt_dir)
        if resolved_gt and resolved_gt.exists():
            found_any_gt = True
            gt_raw = json.loads(resolved_gt.read_text(encoding="utf-8"))
            gt_norm = _normalise_gt_links(gt_raw)
            # Offset box IDs only if single page; keep page-scoped matching
            page_metrics = evaluate_predictions(page_data.get("links", []), gt_norm)
            print(
                f"[EVAL] {page_id}: P={page_metrics['precision']:.4f}  "
                f"R={page_metrics['recall']:.4f}  F1={page_metrics['f1']:.4f}  "
                f"MRR={page_metrics['mrr']:.4f}  "
                f"(TP={page_metrics['tp']} FP={page_metrics['fp']} FN={page_metrics['fn']})"
            )
            # Prefix box IDs with page_id for safe micro-averaging across pages
            for lk in page_data.get("links", []):
                all_pred_links.append({
                    **lk,
                    "tika_box_id": f"{page_id}:{lk.get('tika_box_id')}",
                    "target_mula_box_id": f"{page_id}:{lk.get('target_mula_box_id')}",
                })
            for gk in gt_norm:
                all_gt_links.append({
                    **gk,
                    "tika_box_id": f"{page_id}:{gk['tika_box_id']}" if gk["tika_box_id"] is not None else None,
                    "target_mula_box_id": f"{page_id}:{gk['target_mula_box_id']}" if gk["target_mula_box_id"] is not None else None,
                })
        else:
            print(f"[EVAL] {page_id}: {len(page_data.get('links', []))} predicted link(s) (no GT file found)")

    overall_metrics: dict[str, float | int] | None = None
    if found_any_gt:
        overall_metrics = evaluate_predictions(all_pred_links, all_gt_links)
        print(f"\n{'═'*60}")
        print("OVERALL PRATĪKA LINKING METRICS")
        print(f"{'═'*60}")
        print(f"  Precision : {overall_metrics['precision']:.4f}")
        print(f"  Recall    : {overall_metrics['recall']:.4f}")
        print(f"  F1-score  : {overall_metrics['f1']:.4f}")
        print(f"  MRR       : {overall_metrics['mrr']:.4f}")
        print(f"  Counts    : TP={overall_metrics['tp']}  FP={overall_metrics['fp']}  FN={overall_metrics['fn']}")
        print(f"{'═'*60}\n")
    else:
        print("\n[EVAL] No ground-truth pratīka JSON found in data/annotations/.")
        print("       Export/place <page_id>_gt.json in data/annotations/ to compute P/R/F1/MRR.")

    render_html_preview(linked_pages, overall_metrics, out_path=html_out)
    return overall_metrics


# ════════════════════════════════════════════════════════════════════════════
# CLI
# ════════════════════════════════════════════════════════════════════════════

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Phase 5: Evaluate pratīka links and export HTML preview."
    )
    parser.add_argument(
        "--pred", "-p", type=Path, default=None,
        help="Path to a single *_linked.json file (default: all files in data/linked_outputs/).",
    )
    parser.add_argument(
        "--gt", "-g", type=Path, default=None,
        help="Path to a specific ground-truth JSON file (only with --pred).",
    )
    parser.add_argument("--gt-dir", type=Path, default=ANNOTATIONS_DIR)
    parser.add_argument("--html-out", type=Path, default=PREVIEW_HTML)
    args = parser.parse_args()

    if args.pred:
        pred_paths = [args.pred]
    else:
        pred_paths = sorted(LINKED_DIR.glob("*_linked.json"))

    if not pred_paths:
        raise FileNotFoundError(
            f"No *_linked.json files found in {LINKED_DIR}. Run pratika_aligner.py first."
        )

    evaluate(pred_paths, gt_path=args.gt, gt_dir=args.gt_dir, html_out=args.html_out)


if __name__ == "__main__":
    main()
