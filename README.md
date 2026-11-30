# OCR-Powered RAG Document Chatbot

> **Note:** This is an independent, from-scratch implementation of the technique. It is not the code written during the HAI-EDUCA internship.

Question answering over scanned documents: pages are read with OCR (Tesseract), chunked, indexed and answered with a RAG pipeline that cites the source file.

## Problem statement
Scanned PDFs and photos contain no text layer, so standard search and RAG pipelines cannot read them, which makes document retrieval fail on a large share of real-world archives.

## Objectives
- Extract text from PDFs (native text first), scanned PDFs and images.
- Improve OCR quality with image pre-processing.
- Feed the extracted text to a RAG pipeline with source attribution.
- Skip corrupt files without stopping the ingestion.

## Technologies used
Python, Tesseract + pytesseract, OpenCV, pypdf, poppler (`pdftoppm`), scikit-learn, Anthropic API (optional), pytest

## System architecture
```
file ─► type router ─┬─ PDF with text layer ─► pypdf text
                     ├─ scanned PDF page ───► pdftoppm (200 dpi) ─► pre-processing ─► Tesseract
                     └─ image ──────────────► pre-processing ─► Tesseract
                                                   │
                       chunking ─► TF-IDF retriever ─► grounded generation ─► answer + sources
```

## Implementation methodology
A PDF page whose native text is shorter than 25 characters is treated as scanned and sent to OCR. Pre-processing: grayscale, upscale to at least 1000 px width, non-local-means denoising, Otsu binarisation.

## Algorithms explained
- **Otsu thresholding** and **non-local-means denoising** (OpenCV) before OCR.
- **Tesseract LSTM OCR** (`--lang` selects eng, fra, ara, ...).
- **TF-IDF retrieval** and grounded generation (same design as the text-only RAG project).

## Installation guide
```bash
git clone https://github.com/Bouafi-hamza1/ocr-rag-document-chatbot.git
cd ocr-rag-document-chatbot
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Install system packages: `sudo apt install tesseract-ocr poppler-utils` (add `tesseract-ocr-fra` for French).

Secrets are read from environment variables only (see `.env.example`); no key is stored in the code.

## How to run
```bash
cp your_scans/*.pdf docs_input/
python docchat.py "What is the warranty period?" --docs docs_input --lang eng
```

Run the tests with `python -m pytest -q`.

## Results and evaluation
4 tests pass: OCR on a rendered image, scanned-PDF fallback, end-to-end question answering over two images, error handling.

## Future improvements
Layout-aware extraction (tables), handwriting models, dense retrieval, page-level citations, a web UI.
