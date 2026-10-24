"""OCR para páginas digitalizadas (que são só imagem, sem texto selecionável).

Usa o EasyOCR, uma rede neural que roda no PyTorch, o mesmo do resto do projeto.
O modelo (~100 MB) é baixado na primeira vez. Na CPU, leva alguns segundos por página,
por isso só é aplicado às páginas que não têm texto.
"""
import numpy as np
import pymupdf

from . import config

_reader = None


def needs_ocr(text: str) -> bool:
    """Página sem texto (ou quase): provavelmente é uma imagem digitalizada."""
    return len(text.strip()) < config.OCR_MIN_CHARS


def get_reader():
    global _reader
    if _reader is None:
        import easyocr  # importa só se algum PDF precisar de OCR
        _reader = easyocr.Reader(config.OCR_LANGS, gpu=config.DEVICE == "cuda", verbose=False)
    return _reader


def ocr_page(page: pymupdf.Page, dpi: int = 200) -> str:
    """Renderiza a página como imagem e reconhece o texto, em ordem de leitura."""
    pix = page.get_pixmap(dpi=dpi)
    image = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)
    paragraphs = get_reader().readtext(image[:, :, :3], detail=0, paragraph=True)
    return " ".join(paragraphs)
