"""Quản lý ảnh đại diện theo SKU: ưu tiên ảnh admin tải riêng, fallback bộ ảnh đóng gói static/product_images/."""

from __future__ import annotations

import os
import re
from pathlib import Path

from app.config import notify_agent_data_changed

BASE_DIR = Path(__file__).resolve().parent.parent
PRODUCT_IMAGES_DIR = BASE_DIR / "static" / "product_images"
CUSTOM_PRODUCT_IMAGES_DIR = PRODUCT_IMAGES_DIR / "custom"

_SAFE_SKU_RE = re.compile(r"^[A-Z0-9][A-Z0-9_-]{0,48}$")
_MIME_TO_EXT: dict[str, str] = {
    "image/jpeg": ".jpg",
    "image/png": ".png",
    "image/webp": ".webp",
}
_CUSTOM_EXTS: tuple[str, ...] = (".jpg", ".png", ".webp")

_SKU_IMAGE_FILES: dict[str, str] = {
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


def normalize_image_sku(sku: str) -> str:
    """Chuẩn hóa mã SKU an toàn cho tên file; trả rỗng nếu chứa ký tự không hợp lệ / path traversal."""
    cleaned = re.sub(r"\s*-\s*", "-", str(sku or "").strip().upper())
    if not cleaned or not _SAFE_SKU_RE.fullmatch(cleaned):
        return ""
    return cleaned


def custom_product_image_path(sku: str) -> Path | None:
    """Trả đường dẫn ảnh tải riêng theo SKU trong static/product_images/custom/ nếu tồn tại."""
    norm = normalize_image_sku(sku)
    if not norm:
        return None
    custom_root = CUSTOM_PRODUCT_IMAGES_DIR.resolve()
    if not custom_root.is_dir():
        return None
    for ext in _CUSTOM_EXTS:
        candidate = (custom_root / f"{norm}{ext}").resolve()
        if candidate.is_relative_to(custom_root) and candidate.is_file():
            return candidate
    return None


def has_custom_product_image(sku: str) -> bool:
    return custom_product_image_path(sku) is not None


def product_image_path(sku: str) -> Path | None:
    """Trả đường dẫn ảnh đại diện cho SKU (ưu tiên ảnh admin tải riêng, sau đó tới gói ảnh chuẩn)."""
    norm = normalize_image_sku(sku)
    if not norm:
        return None
    custom = custom_product_image_path(norm)
    if custom is not None:
        return custom
    filename = _SKU_IMAGE_FILES.get(norm)
    if not filename:
        return None
    root = PRODUCT_IMAGES_DIR.resolve()
    path = (root / filename).resolve()
    if not path.is_relative_to(root) or not path.is_file():
        return None
    return path


_IMAGE_URL_CACHE: dict[tuple[str, str, str], tuple[int, int, int, Path | None]] = {}
_IMAGE_CACHE_GEN = 0


def _dir_mtime_ns(p: Path) -> int:
    try:
        return int(p.stat().st_mtime_ns)
    except OSError:
        return -1


def product_image_url(sku: str) -> str:
    """Trả URL công khai kèm cache-buster theo mtime file thật (cache đường dẫn đã phân giải theo mtime thư mục)."""
    norm = normalize_image_sku(sku)
    if not norm:
        return ""
    cache_key = (norm, str(PRODUCT_IMAGES_DIR), str(CUSTOM_PRODUCT_IMAGES_DIR))
    prod_mt = _dir_mtime_ns(PRODUCT_IMAGES_DIR)
    cust_mt = _dir_mtime_ns(CUSTOM_PRODUCT_IMAGES_DIR)
    cached = _IMAGE_URL_CACHE.get(cache_key)
    path: Path | None = None
    hit_ok = False
    if cached is not None and cached[0] == _IMAGE_CACHE_GEN and cached[1] == prod_mt and cached[2] == cust_mt:
        path = cached[3]
        if path is None:
            return ""
        try:
            ver = int(path.stat().st_mtime_ns // 1_000_000)
            return f"/product-images/{norm}?v={ver}"
        except OSError:
            hit_ok = False
    if not hit_ok:
        path = product_image_path(norm)
        if len(_IMAGE_URL_CACHE) >= 256:
            _IMAGE_URL_CACHE.clear()
        _IMAGE_URL_CACHE[cache_key] = (_IMAGE_CACHE_GEN, prod_mt, cust_mt, path)
    if path is None:
        return ""
    try:
        ver = int(path.stat().st_mtime_ns // 1_000_000)
    except OSError:
        ver = 1
    return f"/product-images/{norm}?v={ver}"


def save_custom_product_image(sku: str, data: bytes, mime: str) -> Path:
    """Lưu ảnh tải riêng cho đúng 1 SKU (ghi nguyên tử, không ảnh hưởng ảnh dùng chung của SKU khác)."""
    norm = normalize_image_sku(sku)
    if not norm:
        raise ValueError("Mã SKU không hợp lệ.")
    ext = _MIME_TO_EXT.get(str(mime or "").strip().lower())
    if not ext:
        raise ValueError("Chỉ hỗ trợ ảnh JPEG, PNG hoặc WebP.")
    CUSTOM_PRODUCT_IMAGES_DIR.mkdir(parents=True, exist_ok=True)
    custom_root = CUSTOM_PRODUCT_IMAGES_DIR.resolve()
    target = (custom_root / f"{norm}{ext}").resolve()
    if not target.is_relative_to(custom_root):
        raise ValueError("Đường dẫn ảnh không hợp lệ.")
    tmp_path = (custom_root / f".{norm}{ext}.tmp").resolve()
    tmp_path.write_bytes(data)
    os.replace(tmp_path, target)
    for other_ext in _CUSTOM_EXTS:
        if other_ext == ext:
            continue
        other = (custom_root / f"{norm}{other_ext}").resolve()
        if other.is_relative_to(custom_root) and other.is_file():
            try:
                other.unlink()
            except OSError:
                pass
    global _IMAGE_CACHE_GEN
    _IMAGE_CACHE_GEN += 1
    _IMAGE_URL_CACHE.clear()
    notify_agent_data_changed()
    return target


def delete_custom_product_image(sku: str) -> bool:
    """Xóa ảnh tùy chỉnh của SKU (nếu SKU có ảnh gốc trong gói sẽ tự động quay lại ảnh gốc)."""
    norm = normalize_image_sku(sku)
    if not norm:
        return False
    custom_root = CUSTOM_PRODUCT_IMAGES_DIR.resolve()
    if not custom_root.is_dir():
        return False
    removed = False
    for ext in _CUSTOM_EXTS:
        candidate = (custom_root / f"{norm}{ext}").resolve()
        if candidate.is_relative_to(custom_root) and candidate.is_file():
            try:
                candidate.unlink()
                removed = True
            except OSError:
                pass
    if removed:
        global _IMAGE_CACHE_GEN
        _IMAGE_CACHE_GEN += 1
        _IMAGE_URL_CACHE.clear()
        notify_agent_data_changed()
    return removed
