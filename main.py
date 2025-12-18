import os
import cv2
import time
import re
import threading
import tkinter as tk
from tkinter import ttk, messagebox
from PIL import Image, ImageTk
from ultralytics import YOLO
import easyocr
import numpy as np
from datetime import datetime

from utils.recognize_text import recognize_text
from utils.database import insert_plate

# ======================================================
# CONFIG
# ======================================================
MODEL_PATHS = [
    "./models/license_plate_detector.pt",
    "./models/license-plate-finetune-v1n.pt"
]

DISPLAY_WIDTH = 800
DETECT_IMG_SZ = 400
CONF_THRESHOLD = 0.35
OCR_MIN_CONF = 0.45
STABLE_FRAMES = 4

SAVE_FOLDER = "images"
os.makedirs(SAVE_FOLDER, exist_ok=True)

CAM_OPTIONS = {
    "Webcam": 0,
    "DroidCam": "http://192.168.1.108:4747/video"
}

# ======================================================
# OCR Enhancement
# ======================================================
def enhance_for_ocr(img):
    if img is None or img.size == 0:
        return img

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # Remove shadows
    dilated = cv2.dilate(gray, np.ones((7,7), np.uint8))
    bg = cv2.medianBlur(dilated, 21)
    diff = 255 - cv2.absdiff(gray, bg)

    # Normalize
    norm = cv2.normalize(diff, None, 0, 255, cv2.NORM_MINMAX)

    # Sharpen
    sharpen_kernel = np.array([[0,-1,0],[-1,5,-1],[0,-1,0]])
    sharp = cv2.filter2D(norm, -1, sharpen_kernel)

    # Reduce noise
    blur = cv2.GaussianBlur(sharp, (3,3), 0)

    # Morph close (fix broken numbers)
    kernel = np.ones((2,2), np.uint8)
    morph = cv2.morphologyEx(blur, cv2.MORPH_CLOSE, kernel)

    # Adapt threshold
    thresh = cv2.adaptiveThreshold(
        morph, 255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        15, 3
    )
    return thresh


# Safe import plate detector
try:
    from utils.detect_plate import detect_plate
# except:
except ImportError:
    def detect_plate(frame, model, conf_threshold, imgsz):
        return []

# ======================================================
# MAIN APP
# ======================================================
class PlateScannerApp:
    def __init__(self, root):
        # ===============================
        # OCR buffer + stability
        # ===============================
        self.ocr_buffer = []
        self.BUFFER_MAX = 7
        self.plate_confirmed = ""
        self.conf_confirmed = 0.0
        self.lock_plate = False

        # ===============================
        # ROOT WINDOW
        # ===============================
        self.root = root
        self.root.title("License Plate Recognition System")
        self.root.geometry("1500x880")
        self.root.configure(bg="#f0f0f0")

        # ===============================
        # LOAD YOLO MODELS
        # ===============================
        self.models = []
        for path in MODEL_PATHS:
            if os.path.exists(path):
                print("Loaded model:", path)
                try:
                    self.models.append(YOLO(path))
                except Exception as e:
                    print(f"❌ Failed to load model {path}: {e}")
            else:
                print("❌ Missing model:", path)

        if not self.models:
            messagebox.showerror(
                "Model Error",
                "No YOLO models found!\nPlease check ./models folder."
            )
            self.root.destroy()
            return

        # ===============================
        # LOAD OCR
        # ===============================
        try:
            self.reader = easyocr.Reader(['en', 'vi'], gpu=False)
        except Exception as e:
            messagebox.showerror("OCR Error", f"Failed to load OCR: {e}")
            self.root.destroy()
            return

        # ===============================
        # INTERNAL STATES
        # ===============================
        self.last_text = ""
        self.last_crop = None           # lưu ảnh plate hiện tại
        self.stable_count = 0
        self.running = True
        self.cap = None

        # ===============================
        # UI COMPONENTS (init placeholders)
        # ===============================
        self.lbl_video = None
        self.lbl_plate_img = None
        self.lbl_text = None
        self.lbl_conf = None
        self.thread = None

        # ===============================
        # BUILD UI
        # ===============================
        self.setup_ui()

    # ======================================================

    def center_window(self, width, height):
        self.root.update_idletasks()
        screen_w = self.root.winfo_screenwidth()
        screen_h = self.root.winfo_screenheight()

        x = (screen_w - width) // 2
        y = (screen_h - height) // 2

        self.root.geometry(f"{width}x{height}+{x}+{y}")


    def setup_ui(self):
        # ================= WINDOW =================
        self.center_window(1280, 720)
        self.root.configure(bg="#e9ecef")

        # ================= HEADER =================
        header = tk.Frame(self.root, bg="#1f2937", height=60)
        header.pack(fill="x")

        title = tk.Label(
            header,
            text="🚗 AUTOMATIC LICENSE PLATE RECOGNITION SYSTEM",
            bg="#1f2937",
            fg="white",
            font=("Segoe UI", 18, "bold")
        )
        title.pack(pady=12)

        # ================= MAIN CONTENT =================
        main = tk.Frame(self.root, bg="#e9ecef")
        main.pack(fill="both", expand=True, padx=15, pady=10)

        main.columnconfigure(0, weight=3)
        main.columnconfigure(1, weight=2)

        # ---------- LEFT: CAMERA ----------
        cam_frame = tk.LabelFrame(
            main,
            text="Camera View (DroidCam)",
            font=("Segoe UI", 11, "bold"),
            bg="white",
            fg="#111827",
            width=760,
            height=480
        )
        cam_frame.grid(row=0, column=0, padx=10, pady=5, sticky="nsew")
        cam_frame.pack_propagate(False)

        self.lbl_video = tk.Label(cam_frame, bg="black")
        self.lbl_video.pack(fill="both", expand=True, padx=5, pady=5)

        # ---------- RIGHT: INFO ----------
        info_frame = tk.LabelFrame(
            main,
            text="Plate Information",
            font=("Segoe UI", 11, "bold"),
            bg="white",
            fg="#111827",
            width=420,
            height=480
        )
        info_frame.grid(row=0, column=1, padx=10, pady=5, sticky="nsew")
        info_frame.pack_propagate(False)

        self.lbl_plate_img = tk.Label(
            info_frame,
            text="No plate detected",
            bg="#dee2e6",
            fg="#495057",
            height=7
        )
        self.lbl_plate_img.pack(fill="x", padx=15, pady=15)

        self.lbl_text = tk.Label(
            info_frame,
            text="Plate: ---",
            font=("Segoe UI", 16, "bold"),
            bg="white"
        )
        self.lbl_text.pack(fill="x", padx=15, pady=10)

        self.lbl_conf = tk.Label(
            info_frame,
            text="Confidence: ---",
            font=("Segoe UI", 13),
            bg="white"
        )
        self.lbl_conf.pack(fill="x", padx=15, pady=5)

        # ================= CONTROL BAR =================
        control = tk.Frame(self.root, bg="#f8f9fa", height=70)
        control.pack(fill="x", pady=5)

        ttk.Style().configure(
            "TButton",
            font=("Segoe UI", 11),
            padding=8
        )

        ttk.Button(
            control,
            text="🔌 Connect DroidCam",
            command=self.connect_camera
        ).pack(side=tk.LEFT, padx=25)

        ttk.Button(
            control,
            text="💾 Save Plate (OK)",
            command=self.save_plate
        ).pack(side=tk.LEFT, padx=25)

        ttk.Button(
            control,
            text="🧹 Clear Info",
            command=self.clear_plate_info
        ).pack(side=tk.LEFT, padx=25)

        ttk.Button(
            control,
            text="❌ Exit",
            command=self.exit_app
        ).pack(side=tk.RIGHT, padx=25)

    # ======================================================
    def connect_camera(self):
        if self.cap:
            self.running = False
            self.cap.release()
            time.sleep(0.5)
            self.running = True

        # Chỉ dùng DroidCam
        cam_source = CAM_OPTIONS["DroidCam"]

        self.cap = cv2.VideoCapture(cam_source)
        time.sleep(1)

        if not self.cap.isOpened():
            messagebox.showerror("Camera Error", "Cannot open DroidCam")
            return

        self.thread = threading.Thread(target=self.update_frame, daemon=True)
        self.thread.start()

    # ======================================================
    def update_frame(self):
        while self.running:
            if not self.cap:
                time.sleep(0.1)
                continue

            ret, frame = self.cap.read()
            if not ret or frame is None:
                continue

            # resize
            h, w = frame.shape[:2]
            frame = cv2.resize(frame, (DISPLAY_WIDTH, int(h * DISPLAY_WIDTH / w)))

            display = frame.copy()

            # Detect best plate
            best = {"conf": 0, "text": "", "crop": None, "box": None}

            for model in self.models:
                boxes = detect_plate(frame, model, CONF_THRESHOLD, DETECT_IMG_SZ)
                if not boxes:
                    continue

                x1, y1, x2, y2, box_conf = sorted(boxes, key=lambda x: x[4], reverse=True)[0]
                # guard coordinates
                h, w = frame.shape[:2]
                x1, y1 = max(0, x1), max(0, y1)
                x2, y2 = min(w-1, x2), min(h-1, y2)
                if x2 <= x1 or y2 <= y1:
                    continue

                crop = frame[y1:y2, x1:x2]

                processed = enhance_for_ocr(crop)
                text, ocr_conf = recognize_text(processed, self.reader, OCR_MIN_CONF)

                if text and ocr_conf > best["conf"]:
                    best.update({"conf": ocr_conf, "text": text, "crop": crop, "box": (x1, y1, x2, y2)})

            # Draw result
            if best["box"]:
                x1, y1, x2, y2 = best["box"]
                cv2.rectangle(display, (x1, y1), (x2, y2), (0,255,0), 2)
                cv2.putText(display, f"{best['text']} {best['conf']:.2f}",
                            (x1, y1-10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,0), 2)

                if best["text"] == self.last_text:
                    self.stable_count += 1
                else:
                    self.stable_count = 1
                    self.last_text = best["text"]

                if self.stable_count >= STABLE_FRAMES and not self.lock_plate:
                    self.last_crop = best["crop"].copy() if best["crop"] is not None else None
                    self.show_plate(best["text"], best["conf"], best["crop"])
                    self.lock_plate = True


            else:
                cv2.putText(display, "No plate detected", (20,30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0,0,255), 2)

            img = ImageTk.PhotoImage(Image.fromarray(cv2.cvtColor(display, cv2.COLOR_BGR2RGB)))
            # update ui in main thread safe way (we're in daemon thread but tkinter update is usually ok for simple apps)
            try:
                # self.lbl_video.config(image=img)
                # self.lbl_video.image = img
                self.root.after(0, lambda i=img: (
                    self.lbl_video.config(image=i),
                    setattr(self.lbl_video, "image", i)
                ))

            except Exception:
                pass

            # small sleep to reduce CPU
            time.sleep(0.01)

    # ======================================================
    def show_plate(self, text, conf, crop):
        self.plate_confirmed = text
        self.conf_confirmed = conf

        self.lbl_text.config(text=f"Plate: {text}")
        self.lbl_conf.config(text=f"Confidence: {conf:.2f}")

        if crop is not None and crop.size != 0:
            crop_rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
            preview = ImageTk.PhotoImage(
                Image.fromarray(crop_rgb).resize((350, 150))
            )
            self.lbl_plate_img.config(image=preview, text="")
            self.lbl_plate_img.image = preview
        else:
            self.lbl_plate_img.config(image="", text="No plate image")

    # ======================================================
    def save_plate(self):
        plate = self.plate_confirmed

        if not plate:
            messagebox.showwarning("Warning", "No plate detected!")
            return

        if self.last_crop is None:
            messagebox.showwarning("Warning", "No plate image to save!")
            return

        timestamp = datetime.now().strftime("%Y%m%d%H%M%S")
        safe_plate = re.sub(r'[^A-Z0-9\-]', '_', plate)
        filename = f"{safe_plate}_{timestamp}.jpg"
        image_path = os.path.join(SAVE_FOLDER, filename)

        cv2.imwrite(image_path, self.last_crop)

        try:
            insert_plate(plate, image_path)
        except Exception as e:
            messagebox.showerror("DB Error", f"Failed to save to database: {e}")
            return

        messagebox.showinfo(
            "Saved",
            f"Plate {plate} saved successfully to database!"
        )

    # ======================================================
    def clear_plate_info(self):
        """
        Xóa thông tin biển số hiện tại
        Cho phép nhận diện biển số mới
        """

        # Reset trạng thái
        self.plate_confirmed = ""
        self.conf_confirmed = 0.0
        self.last_text = ""
        self.last_crop = None
        self.stable_count = 0
        self.ocr_buffer.clear()
        self.lock_plate = False

        # Reset UI
        self.lbl_text.config(text="Plate: ---")
        self.lbl_conf.config(text="Confidence: ---")

        self.lbl_plate_img.config(
            image="",
            text="No plate detected",
            bg="#dee2e6"
        )
        self.lbl_plate_img.image = None

    def exit_app(self):
        self.running = False
        if self.cap:
            self.cap.release()
        # don't try to close SQL connection here because insert_plate handles connections itself
        self.root.destroy()


# ======================================================
# RUN APP
# ======================================================
if __name__ == "__main__":
    root = tk.Tk()
    app = PlateScannerApp(root)
    root.mainloop()