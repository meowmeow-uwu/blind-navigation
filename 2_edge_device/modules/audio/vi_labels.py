"""
vi_labels.py - Từ điển tiếng Việt chuẩn hóa & Whitelist vật cản (dùng chung)
=============================================================================
Dùng chung cho cả `2_edge_device` và `3_web_dashboard` để:
1. Chỉ đọc vật cản thực sự cản đường (loại bỏ `cup`, `bottle`, `mouse`, `book`, `cell phone`...).
2. Mọi nhãn đều chuẩn hóa `.strip().lower()` trước khi tra cứu (hết lỗi `Person` vs `person`).
3. Tuyệt đối KHÔNG trả về tên tiếng Anh gốc — fallback cuối cùng luôn là `"Vật cản"`.
4. Cung cấp `cache_key_for_phrase()` và `resolve_audio_cache_path()` cho bộ `.wav` offline.
"""

from __future__ import annotations

import re
import unicodedata
from pathlib import Path
from typing import Dict, Optional, Set

# Repository root (`blind-navigation/`)
BLIND_NAV_ROOT = Path(__file__).resolve().parents[3]
AUDIO_CACHE_DIR = BLIND_NAV_ROOT / "audio_cache" / "vi"

# Whitelist các vật cản thực sự ảnh hưởng an toàn di chuyển (100% chữ thường)
OBSTACLE_WHITELIST: Set[str] = {
    # ROD-25
    "person",
    "car",
    "motorcycle",
    "bike",
    "bicycle",
    "bus",
    "truck",
    "stairs",
    "manhole",
    "electrical pole",
    "pole",
    "electrical box",
    "guard rail",
    "traffic cone",
    "teraffic barrel",
    "traffic barrel",
    "bollard",
    "fire hydrant",
    "dustbin",
    "bench",
    "chair",
    "table",
    "door",
    "tree",
    "plant pot",
    "fence",
    "dog",
    "bicycle rack",
    # ROD-29 bổ sung
    "board",
    "road barrier",
    # COCO-80 bổ sung
    "couch",
    "bed",
    "dining table",
    "potted plant",
    "suitcase",
    "backpack",
    "stop sign",
    "traffic sign",
    "train",
    # Synthetic / ultrasonic unlabeled obstacle
    "vật cản",
    "vật cản (siêu âm)",
    "vat can",
    "obstacle",
}

# Bảng ánh xạ 100% chữ thường -> nhãn tiếng Việt ngắn gọn (1-2 từ)
CLASS_VI_MAP: Dict[str, str] = {
    "person": "Người",
    "car": "Ô tô",
    "motorcycle": "Xe máy",
    "bike": "Xe đạp",
    "bicycle": "Xe đạp",
    "bus": "Xe buýt",
    "truck": "Xe tải",
    "train": "Tàu",
    "stairs": "Cầu thang",
    "manhole": "Hố ga",
    "electrical pole": "Cột điện",
    "pole": "Cột điện",
    "electrical box": "Tủ điện",
    "guard rail": "Lan can",
    "fence": "Hàng rào",
    "road barrier": "Rào chắn",
    "board": "Bảng",
    "traffic cone": "Cọc chắn",
    "teraffic barrel": "Thùng chắn",
    "traffic barrel": "Thùng chắn",
    "bollard": "Cọc chắn",
    "fire hydrant": "Trụ nước",
    "dustbin": "Thùng rác",
    "bench": "Ghế dài",
    "chair": "Ghế",
    "couch": "Ghế dài",
    "table": "Bàn",
    "dining table": "Bàn",
    "bed": "Giường",
    "door": "Cửa",
    "tree": "Cây",
    "plant pot": "Chậu cây",
    "potted plant": "Chậu cây",
    "bicycle rack": "Giá xe",
    "dog": "Chó",
    "suitcase": "Vali",
    "backpack": "Ba lô",
    "stop sign": "Biển dừng",
    "traffic sign": "Biển báo",
    "vật cản": "Vật cản",
    "vật cản (siêu âm)": "Vật cản",
    "vat can": "Vật cản",
    "obstacle": "Vật cản",
}

LANE_VI_MAP: Dict[str, str] = {
    "center": "trước mặt",
    "left": "bên trái",
    "right": "bên phải",
    "truoc mat": "trước mặt",
    "ben trai": "bên trái",
    "ben phai": "bên phải",
}

# Ánh xạ câu tĩnh cố định -> tên file cache trong audio_cache/vi/
FIXED_PHRASE_CACHE_KEYS: Dict[str, str] = {
    "dừng lại": "urgent_stop",
    "dừng lại!": "urgent_stop",
    "bên trái trống": "free_left",
    "bên phải trống": "free_right",
    "hai bên hẹp, đi chậm": "all_blocked",
    "phía trước kẹt, đi chậm hoặc dừng lại": "all_blocked",
    "phát hiện té ngã! lắc đầu để hủy trong 10 giây.": "sos_countdown",
    "phát hiện té ngã! lắc đầu để hủy trong 10 giây": "sos_countdown",
    "phát hiện té ngã! lắc đầu để hủy.": "sos_countdown",
    "phát hiện té ngã! lắc đầu để hủy": "sos_countdown",
    "đã hủy cảnh báo": "sos_cancelled",
    "đã hủy cảnh báo.": "sos_cancelled",
    "đã gửi tín hiệu cấp cứu": "sos_sent",
    "đã gửi tín hiệu cấp cứu.": "sos_sent",
    "đã phát hiện té ngã! cần trợ giúp khẩn cấp!": "sos_repeat",
    "đã phát hiện té ngã! cần trợ giúp khẩn cấp": "sos_repeat",
    "cảnh báo! bạn đã rời khỏi vùng an toàn.": "geofence_breach",
    "cảnh báo! bạn đã rời khỏi vùng an toàn": "geofence_breach",
    "cảnh báo! bạn vẫn đang ngoài vùng an toàn.": "geofence_repeat",
    "cảnh báo! bạn vẫn đang ngoài vùng an toàn": "geofence_repeat",
    "bạn đã quay lại vùng an toàn.": "geofence_recover",
    "bạn đã quay lại vùng an toàn": "geofence_recover",
}


def normalize_label_vi(raw_name: str) -> Optional[str]:
    """
    Chuẩn hóa nhãn vật cản sang tiếng Việt ngắn gọn:
    - Trả về `None` nếu không nằm trong OBSTACLE_WHITELIST (bỏ qua, không đọc rác/tiếng Anh).
    - Fallback cuối cùng luôn là `"Vật cản"`, TUYỆT ĐỐI không trả lại `raw_name` tiếng Anh.
    """
    key = (raw_name or "").strip().lower()
    if not key or key not in OBSTACLE_WHITELIST:
        return None
    return CLASS_VI_MAP.get(key, "Vật cản")


def normalize_lane_vi(lane: str) -> str:
    key = (lane or "").strip().lower()
    return LANE_VI_MAP.get(key, "trước mặt")


def slugify_vi(text: str) -> str:
    """Chuyển chuỗi tiếng Việt có dấu thành tên file ASCII an toàn (`Người trước mặt` -> `nguoi_truoc_mat`)."""
    s = (text or "").strip().lower().replace("đ", "d")
    s = unicodedata.normalize("NFD", s)
    s = "".join(ch for ch in s if unicodedata.category(ch) != "Mn")
    s = re.sub(r"[^a-z0-9]+", "_", s).strip("_")
    return s


def resolve_audio_cache_path(phrase: str, cache_dir: Optional[Path] = None) -> Optional[Path]:
    """Tìm file `.wav` pre-generated khớp với câu thoại trong `audio_cache/vi/`."""
    base = cache_dir or AUDIO_CACHE_DIR
    if not base.exists():
        return None

    low = (phrase or "").strip().lower()
    if not low:
        return None

    # 1. Fixed system phrases
    fixed_key = FIXED_PHRASE_CACHE_KEYS.get(low)
    if fixed_key:
        p = base / f"{fixed_key}.wav"
        if p.exists():
            return p

    # 2. Direct slug match (e.g. "Người trước mặt" -> "nguoi_truoc_mat.wav")
    slug = slugify_vi(low)
    if slug:
        p = base / f"{slug}.wav"
        if p.exists():
            return p

    return None
