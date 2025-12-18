import cv2
import numpy as np


def detect_plate(frame, model, conf_threshold=0.25, imgsz=640):
    """
    Detect license plates using YOLO (Ultralytics).
    Supports VN + international plates.
    Returns: [(x1, y1, x2, y2, conf), ...]
    """

    boxes = []

    # ===============================
    # Validate input
    # ===============================
    if frame is None or not isinstance(frame, np.ndarray):
        return boxes
    if frame.size == 0:
        return boxes

    try:
        # ===============================
        # YOLO prediction
        # ===============================
        results = model.predict(
            source=frame,
            conf=conf_threshold,
            imgsz=imgsz,
            verbose=False
        )

        if not results:
            return boxes

        result = results[0]
        if not hasattr(result, "boxes") or result.boxes is None:
            return boxes

        h, w = frame.shape[:2]

        # ===============================
        # Parse boxes
        # ===============================
        for box in result.boxes:
            try:
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                conf = float(box.conf[0].cpu().numpy())
            except Exception:
                continue

            if conf < conf_threshold:
                continue

            # Clamp coordinates
            x1 = int(max(0, min(w - 1, x1)))
            y1 = int(max(0, min(h - 1, y1)))
            x2 = int(max(0, min(w - 1, x2)))
            y2 = int(max(0, min(h - 1, y2)))

            bw = x2 - x1
            bh = y2 - y1

            # ===============================
            # Soft size filter (RẤT QUAN TRỌNG)
            # ===============================
            if bw < 18 or bh < 12:
                continue

            # Aspect ratio filter (biển số thường ngang)
            aspect = bw / max(bh, 1)
            if aspect < 1.2 or aspect > 6.5:
                continue

            boxes.append((x1, y1, x2, y2, conf))

        # ===============================
        # Sort by confidence (cao → thấp)
        # ===============================
        boxes.sort(key=lambda x: x[4], reverse=True)

    except Exception as e:
        print(f"[ERROR] detect_plate error: {e}")

    return boxes
