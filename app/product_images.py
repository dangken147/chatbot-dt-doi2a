"""Product image lookup for the separately delivered static image bundle."""

from __future__ import annotations

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
PRODUCT_IMAGES_DIR = BASE_DIR / "static" / "product_images"

_SKU_IMAGE_FILES = {
    "CYH2": "product_03.jpg",
    "CYH4": "product_04.jpg",
    "CYNV": "product_01.jpg",
    "CYRN": "product_02.jpg",
    "DT-RH100": "product_23.jpg",
    "DT-RH240": "product_24.jpg",
    "DT-RT100": "product_25.jpg",
    "DT-STK70": "product_28.jpg",
    "DT-STK70C4": "product_29.jpg",
    "DT-YDP70": "product_13.jpg",
    "DT-YDP70C": "product_15.jpg",
    "DT-YDP70HQ": "product_14.jpg",
    "DT-YDP70L6": "product_16.jpg",
    "DT-YDT70": "product_10.jpg",
    "DT-YDT70HQ": "product_11.jpg",
    "DT-YDT70L6": "product_12.jpg",
    "DT-YK70": "product_26.jpg",
    "DT-YK70L6": "product_27.jpg",
    "DT-YKD70": "product_05.jpg",
    "DT-YKD70HQ": "product_06.jpg",
    "DT-YT800": "product_17.jpg",
    "DT-YTV70": "product_07.jpg",
    "DT-YTV70HQ": "product_08.jpg",
    "DT-YTV70L6": "product_09.jpg",
    "HCYTT": "product_04.jpg",
    "KN-YDP70": "product_18.jpg",
    "KN-YDP70HQ": "product_19.jpg",
    "KN-YDP70L6": "product_20.jpg",
    "KN-YKC70": "product_30.jpg",
    "KN-YKC70L6": "product_31.jpg",
    "KN-YKT70": "product_32.jpg",
    "KN-YKT70L6": "product_33.jpg",
    "TM4V": "product_21.jpg",
    "TTRN": "product_22.jpg",
    "TTRN1000": "product_22.jpg",
    "TTRN500": "product_22.jpg",
}


def product_image_path(sku: str) -> Path | None:
    """Return the bundled representative image for a product SKU, if installed."""
    filename = _SKU_IMAGE_FILES.get(str(sku or "").strip().upper())
    if not filename:
        return None
    path = (PRODUCT_IMAGES_DIR / filename).resolve()
    if not path.is_relative_to(PRODUCT_IMAGES_DIR.resolve()) or not path.is_file():
        return None
    return path
