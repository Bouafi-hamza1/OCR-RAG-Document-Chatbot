"""Text extraction: native PDF text first, OCR (Tesseract) for scanned pages and images."""
from __future__ import annotations

import subprocess
import tempfile
from pathlib import Path

import cv2
import numpy as np
import pytesseract
from pypdf import PdfReader

IMAGE_EXT = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}
MIN_NATIVE_CHARS = 25  # below this a PDF page is treated as scanned


def preprocess(img: np.ndarray) -> np.ndarray:
    """Grayscale, upscale small images, denoise, Otsu binarisation."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    if gray.shape[1] < 1000:
        scale = 1000 / gray.shape[1]
        gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    gray = cv2.fastNlMeansDenoising(gray, None, h=10)
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return binary


def ocr_image(path: str | Path, lang: str = "eng") -> str:
    img = cv2.imread(str(path))
    if img is None:
        raise ValueError(f"Cannot read image: {path}")
    return pytesseract.image_to_string(preprocess(img), lang=lang).strip()


def _pdf_page_to_png(pdf: Path, page: int, out_dir: Path) -> Path:
    prefix = out_dir / f"p{page}"
    subprocess.run(["pdftoppm", "-png", "-r", "200", "-f", str(page), "-l", str(page),
                    "-singlefile", str(pdf), str(prefix)], check=True, capture_output=True)
    return prefix.with_suffix(".png")


def extract_pdf(path: str | Path, lang: str = "eng") -> str:
    path = Path(path)
    reader = PdfReader(str(path))
    pages = []
    with tempfile.TemporaryDirectory() as tmp:
        for i, page in enumerate(reader.pages, start=1):
            text = (page.extract_text() or "").strip()
            if len(text) < MIN_NATIVE_CHARS:  # scanned page -> OCR
                text = ocr_image(_pdf_page_to_png(path, i, Path(tmp)), lang)
            pages.append(text)
    return "\n\n".join(pages)


def extract_text(path: str | Path, lang: str = "eng") -> str:
    path = Path(path)
    ext = path.suffix.lower()
    if ext == ".pdf":
        return extract_pdf(path, lang)
    if ext in IMAGE_EXT:
        return ocr_image(path, lang)
    if ext in {".txt", ".md"}:
        return path.read_text(encoding="utf-8", errors="ignore")
    raise ValueError(f"Unsupported file type: {ext}")
