"""Chat over scanned / mixed documents: OCR -> chunking -> TF-IDF retrieval -> generation."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from ocr import extract_text
from rag.chunking import chunk_text
from rag.generator import generate
from rag.retriever import Passage, TfidfRetriever

SUPPORTED = {".pdf", ".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".txt", ".md"}


class DocChat:
    def __init__(self, chunk_size: int = 100, overlap: int = 20, k: int = 3, lang: str = "eng"):
        self.chunk_size, self.overlap, self.k, self.lang = chunk_size, overlap, k, lang
        self.retriever = TfidfRetriever()

    def ingest(self, folder: str | Path) -> dict:
        folder = Path(folder)
        if not folder.is_dir():
            raise FileNotFoundError(folder)
        passages, skipped = [], []
        for f in sorted(folder.iterdir()):
            if f.suffix.lower() not in SUPPORTED:
                continue
            try:
                text = extract_text(f, self.lang)
            except Exception as exc:  # keep going if one file is corrupt
                skipped.append({"file": f.name, "error": str(exc)})
                continue
            passages += [Passage(c, f.name) for c in chunk_text(text, self.chunk_size, self.overlap)]
        self.retriever.fit(passages)
        return {"chunks": len(passages), "skipped": skipped}

    def ask(self, question: str) -> dict:
        hits = self.retriever.search(question, self.k)
        return {"answer": generate(question, hits),
                "sources": [{"source": p.source, "score": round(p.score, 4)} for p in hits]}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("question")
    ap.add_argument("--docs", default="docs_input")
    ap.add_argument("--lang", default="eng", help="Tesseract language code, e.g. eng, fra")
    a = ap.parse_args()
    chat = DocChat(lang=a.lang)
    print(json.dumps(chat.ingest(a.docs)))
    print(json.dumps(chat.ask(a.question), indent=2, ensure_ascii=False))
