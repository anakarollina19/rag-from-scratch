"""Testes da detecção de páginas digitalizadas. Rode com: python -m unittest

O OCR em si (EasyOCR) não é testado aqui porque baixa um modelo de ~100 MB.
"""
import os
import tempfile
import unittest

import pymupdf

from rag.ocr import needs_ocr
from rag.pdf_preview import scanned_pages


class NeedsOcrTest(unittest.TestCase):
    def test_empty_or_tiny_text_needs_ocr(self):
        self.assertTrue(needs_ocr(""))
        self.assertTrue(needs_ocr("  12  "))

    def test_normal_text_does_not(self):
        self.assertFalse(needs_ocr("Esta página tem um parágrafo de texto normal."))


class ScannedPagesTest(unittest.TestCase):
    def test_counts_image_only_pages(self):
        src = pymupdf.open()
        src.new_page().insert_text((72, 72), "Texto selecionável em uma página comum. " * 3)
        doc = pymupdf.open()
        doc.new_page().insert_text((72, 72), "Texto selecionável em uma página comum. " * 3)
        scan = doc.new_page()  # página "digitalizada": só uma imagem
        scan.insert_image(scan.rect, pixmap=src[0].get_pixmap(dpi=50))
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "misto.pdf")
            doc.save(path)
            self.assertEqual(scanned_pages(path), 1)


if __name__ == "__main__":
    unittest.main()
