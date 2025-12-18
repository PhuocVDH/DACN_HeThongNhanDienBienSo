import cv2
import numpy as np
import re
import string

# ==================================================
# NORMALIZE TEXT (A-Z, 0-9, -)
# ==================================================
def normalize_plate_text(text: str) -> str:
    """
    Chuẩn hóa text OCR:
    - In hoa
    - Đổi các dạng gạch về '-'
    - Bỏ khoảng trắng
    - Chỉ giữ A-Z, 0-9, -
    """
    if not text:
        return ""

    text = text.upper().strip()

    # Chuẩn hóa dấu gạch
    text = (
        text.replace("_", "-")
            .replace("–", "-")
            .replace("—", "-")
    )

    # Bỏ khoảng trắng
    text = text.replace(" ", "")

    # Chỉ giữ ký tự hợp lệ
    text = re.sub(r'[^A-Z0-9\-]', '', text)

    return text


# ==================================================
# KIỂM TRA BIỂN SỐ (RẤT MỀM)
# ==================================================
def is_reasonable_plate(text: str) -> bool:
    """
    Kiểm tra mềm:
    - Độ dài hợp lý
    - Có ít nhất 1 chữ và 1 số
    - Không phải chuỗi rác (AAAAAA)
    """
    if not text:
        return False

    if len(text) < 4 or len(text) > 12:
        return False

    # phải có ít nhất 1 số
    if not any(c.isdigit() for c in text):
        return False

    # không toàn 1-2 ký tự lặp
    if len(set(text)) <= 2:
        return False

    return True


# ==================================================
# OCR BIỂN SỐ (UNIVERSAL)
# ==================================================
def recognize_text(plate_img, reader, min_conf: float = 0.3):
    """
    Nhận diện biển số:
    - Hỗ trợ VN + quốc tế
    - Không regex cứng
    - Ưu tiên: conf cao + text dài
    """

    # =====================
    # Kiểm tra input
    # =====================
    if plate_img is None or not isinstance(plate_img, np.ndarray):
        return None, 0.0

    if plate_img.size == 0:
        return None, 0.0

    # =====================
    # Chuyển sang RGB
    # =====================
    try:
        if len(plate_img.shape) == 2:
            img_rgb = cv2.cvtColor(plate_img, cv2.COLOR_GRAY2RGB)
        else:
            img_rgb = cv2.cvtColor(plate_img, cv2.COLOR_BGR2RGB)
    except Exception:
        img_rgb = plate_img

    # =====================
    # OCR
    # =====================
    try:
        results = reader.readtext(
            img_rgb,
            detail=1,
            allowlist='0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ-',
            paragraph=False
        )
    except Exception as e:
        print("[OCR ERROR]", e)
        return None, 0.0

    if not results:
        return None, 0.0

    # =====================
    # Lọc & chấm điểm
    # =====================
    candidates = []

    for _, raw_text, conf in results:
        if conf < min_conf:
            continue

        clean_text = normalize_plate_text(raw_text)

        if not is_reasonable_plate(clean_text):
            continue

        # Score: ưu tiên chuỗi dài + conf cao
        score = conf * len(clean_text)

        candidates.append((clean_text, conf, score))

    if not candidates:
        return None, 0.0

    # =====================
    # Chọn kết quả tốt nhất
    # =====================
    best_text, best_conf, _ = max(candidates, key=lambda x: x[2])

    return best_text, float(best_conf)
