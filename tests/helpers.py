"""Builds small PDFs with known content/page layout so tests can assert exact page numbers."""
from __future__ import annotations

import pymupdf

BODY, HEAD = 10, 14


def build_pdf(pages: list[list[tuple[str, str]]], labels: list[dict] | None = None, title_size: int = 20) -> bytes:
    """pages = [[(kind, text), ...]] with kind in {title, head, body, caption}."""
    doc = pymupdf.open()
    for blocks in pages:
        pg = doc.new_page()
        y = 60
        for kind, text in blocks:
            size, font = {"title": (title_size, "hebo"), "head": (HEAD, "hebo"), "body": (BODY, "helv"), "caption": (9, "helv")}[kind]
            h = 60 if kind == "title" else 30 if kind == "head" else max(40, 14 * (len(text) // 80 + 2))
            pg.insert_textbox(pymupdf.Rect(60, y, 540, y + h), text, fontsize=size, fontname=font)
            y += h + 8
    if labels:
        doc.set_page_labels(labels)
    data = doc.tobytes()
    doc.close()
    return data


def paper_a() -> bytes:
    """Four pages; first two are front matter labelled i, ii; body starts at printed page 1 (physical page 3)."""
    long = " ".join(["Widgets are small objects that appear in many industrial settings and must be sorted quickly."] * 3)
    pages = [
        [("title", "Efficient Widget Sorting with Graph Networks"), ("head", "Abstract"),
         ("body", "We propose the Graph Sorter, a neural model that sorts widgets by learning on a widget graph. " + long)],
        [("head", "1 Introduction"), ("body", "Sorting widgets is expensive. " + long + " Our contributions are a new sorter and a benchmark.")],
        [("head", "3 Method"),
         ("body", "We train the Graph Sorter using the Adam optimizer with a learning rate of 0.003 on the WidgetNet dataset. "
                  "The architecture consists of an encoder and a ranking head. " + long)],
        [("head", "5 Limitations"),
         ("body", "A limitation of our approach is that it cannot handle widgets larger than 10 meters. "
                  "Future work will explore larger widgets and multi-robot sorting. " + long)],
    ]
    labels = [{"startpage": 0, "prefix": "", "style": "r", "firstpagenum": 1}, {"startpage": 2, "prefix": "", "style": "D", "firstpagenum": 1}]
    return build_pdf(pages, labels)


def paper_b() -> bytes:
    long = " ".join(["Gadgets are ranked by quality using several learned signals and heuristics in this study."] * 3)
    pages = [
        [("title", "Quantum Gadget Ranking at Scale"), ("head", "Abstract"),
         ("body", "We study gadget ranking with a quantum-inspired annealer and report accuracy on GadgetBench. " + long)],
        [("head", "4 Experiments"),
         ("body", "We evaluate on the GadgetBench dataset and report accuracy and F1. The annealer reaches 91.5 accuracy. " + long)],
        [("head", "6 Limitations"),
         ("body", "Our method is limited to small gadget collections and requires expensive hardware. "
                  "In the future we plan to study streaming gadget data. " + long)],
    ]
    return build_pdf(pages)
