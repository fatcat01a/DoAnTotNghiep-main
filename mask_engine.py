"""
Module lõi cho ứng dụng nhận diện khẩu trang (hỗ trợ cả mô hình 3 lớp và 2 lớp).
Tối ưu xử lý đường dẫn chứa dấu tiếng Việt trên Windows (readNetFromCaffe bytes, h5py, imdecode/imencode).
"""
import csv
import json
import os
import sys
import threading
from datetime import datetime

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

import cv2
import h5py
import numpy as np
from PIL import Image, ImageDraw, ImageFont

# Khi đóng gói PyInstaller: tài nguyên chỉ đọc nằm trong sys._MEIPASS,
# còn dữ liệu người dùng (ảnh chụp, vi phạm, log, cài đặt) lưu cạnh file .exe.
if getattr(sys, "frozen", False):
    BASE_DIR = getattr(sys, "_MEIPASS", os.path.dirname(os.path.abspath(sys.executable)))
    DATA_DIR = os.path.dirname(os.path.abspath(sys.executable))
else:
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    DATA_DIR = BASE_DIR

PROTOTXT_PATH = os.path.join(BASE_DIR, "face_detector", "deploy.prototxt")
WEIGHTS_PATH = os.path.join(BASE_DIR, "face_detector", "res10_300x300_ssd_iter_140000.caffemodel")
MODEL_3CLASS_PATH = os.path.join(BASE_DIR, "mask_detector_3class.h5")
MODEL_2CLASS_PATH = os.path.join(BASE_DIR, "mask_detector.model")
CLASSES_3_PATH = os.path.join(BASE_DIR, "class_names.json")

CAPTURES_DIR = os.path.join(DATA_DIR, "captures")
VIOLATIONS_DIR = os.path.join(DATA_DIR, "violations")
LOGS_DIR = os.path.join(DATA_DIR, "logs")
HISTORY_CSV = os.path.join(LOGS_DIR, "history.csv")
SETTINGS_PATH = os.path.join(DATA_DIR, "settings.json")

DEFAULT_SETTINGS = {
    "theme": "light",
    "mode": "3class",
    "camera_index": 0,
    "face_conf": 0.50,
    "min_face": 20,
    "mirror": True,
    "show_vn_label": True,
    "beep_enabled": True,
    "beep_cooldown": 2.5,
    "autosave_enabled": True,
    "autosave_cooldown": 4.0,
    "save_image_history": False,
}


def load_settings():
    data = dict(DEFAULT_SETTINGS)
    if os.path.exists(SETTINGS_PATH):
        try:
            with open(SETTINGS_PATH, "r", encoding="utf-8") as f:
                saved = json.load(f)
            if isinstance(saved, dict):
                data.update({k: saved[k] for k in DEFAULT_SETTINGS if k in saved})
        except Exception:
            pass
    return data


def save_settings(settings):
    data = dict(DEFAULT_SETTINGS)
    data.update({k: settings[k] for k in DEFAULT_SETTINGS if k in settings})
    with open(SETTINGS_PATH, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    return data

# Cấu hình nhãn tiếng Việt + màu RGB (cho Pillow) & BGR (cho OpenCV)
LABEL_META = {
    "with_mask": {
        "vi": "Đeo đúng",
        "en": "Mask OK",
        "bgr": (82, 196, 26),
        "rgb": (26, 196, 82),
        "hex": "#1AC452",
        "is_violation": False,
    },
    "mask_weared_incorrect": {
        "vi": "Đeo sai cách",
        "en": "Mask INCORRECT",
        "bgr": (0, 184, 255),
        "rgb": (255, 184, 0),
        "hex": "#FFB800",
        "is_violation": True,
    },
    "without_mask": {
        "vi": "Không đeo",
        "en": "NO MASK",
        "bgr": (72, 68, 255),
        "rgb": (255, 68, 72),
        "hex": "#FF4448",
        "is_violation": True,
    },
}

DEFAULT_META = {
    "vi": "Không rõ",
    "en": "Unknown",
    "bgr": (200, 200, 200),
    "rgb": (200, 200, 200),
    "hex": "#C8C8C8",
    "is_violation": False,
}


def ensure_dirs():
    for d in (CAPTURES_DIR, VIOLATIONS_DIR, LOGS_DIR):
        os.makedirs(d, exist_ok=True)


def _find_vietnamese_font(size=16):
    candidates = [
        r"C:\Windows\Fonts\segoeuib.ttf",
        r"C:\Windows\Fonts\segoeui.ttf",
        r"C:\Windows\Fonts\arialbd.ttf",
        r"C:\Windows\Fonts\arial.ttf",
        r"C:\Windows\Fonts\tahomabd.ttf",
        r"C:\Windows\Fonts\tahoma.ttf",
    ]
    for path in candidates:
        if os.path.exists(path):
            try:
                return ImageFont.truetype(path, size=size)
            except Exception:
                continue
    return None


_FONT_CACHE = {}


def get_font(size=16):
    if size not in _FONT_CACHE:
        _FONT_CACHE[size] = _find_vietnamese_font(size)
    return _FONT_CACHE[size]


def read_image_unicode(path):
    """Đọc ảnh BGR hỗ trợ đường dẫn Unicode tiếng Việt."""
    data = np.fromfile(path, dtype=np.uint8)
    if data.size == 0:
        return None
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def write_image_unicode(path, bgr_img):
    """Ghi ảnh BGR hỗ trợ đường dẫn Unicode tiếng Việt."""
    ext = os.path.splitext(path)[1].lower() or ".jpg"
    ok, buf = cv2.imencode(ext, bgr_img)
    if not ok:
        raise IOError(f"Không thể mã hóa ảnh: {path}")
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    buf.tofile(path)


def get_label_meta(class_key):
    return LABEL_META.get(class_key, DEFAULT_META)


def format_size_mb(path):
    if not os.path.exists(path):
        return "Không có"
    return f"{os.path.getsize(path) / (1024 * 1024):.1f} MB"


def load_splits_stats():
    """Đọc thống kê train/val/test theo từng lớp từ splits.csv."""
    splits_path = os.path.join(BASE_DIR, "splits.csv")
    if not os.path.exists(splits_path):
        return None
    stats = {}
    totals = {"train": 0, "val": 0, "test": 0, "total": 0}
    with open(splits_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            lbl = row.get("label", "").strip()
            sp = row.get("split", "").strip()
            if not lbl or sp not in ("train", "val", "test"):
                continue
            stats.setdefault(lbl, {"train": 0, "val": 0, "test": 0, "total": 0})
            stats[lbl][sp] += 1
            stats[lbl]["total"] += 1
            totals[sp] += 1
            totals["total"] += 1
    return {"by_class": stats, "totals": totals}


class MaskDetectorEngine:
    """Bộ máy nhận diện khuôn mặt + phân loại khẩu trang (thread-safe khi nạp model)."""

    def __init__(self):
        self.face_net = None
        self.mask_models = {}
        self.class_lists = {}
        self.current_mode = None
        self._lock = threading.Lock()
        ensure_dirs()

    def _ensure_face_net(self):
        if self.face_net is not None:
            return
        with open(PROTOTXT_PATH, "rb") as f:
            proto_bytes = f.read()
        with open(WEIGHTS_PATH, "rb") as f:
            weights_bytes = f.read()
        self.face_net = cv2.dnn.readNetFromCaffe(proto_bytes, weights_bytes)

    def load_mode(self, mode="3class"):
        """
        mode: '3class' hoặc '2class'.
        Nạp face detector và mask model (có cache để chuyển qua lại nhanh).
        """
        from tensorflow.keras.models import load_model

        with self._lock:
            self._ensure_face_net()
            if mode in self.mask_models:
                self.current_mode = mode
                return self.class_lists[mode]

            if mode == "3class":
                if not os.path.exists(MODEL_3CLASS_PATH):
                    raise FileNotFoundError(f"Không tìm thấy mô hình 3 lớp: {MODEL_3CLASS_PATH}")
                with open(CLASSES_3_PATH, "r", encoding="utf-8") as f:
                    classes = json.load(f)
                with h5py.File(MODEL_3CLASS_PATH, "r") as f:
                    model = load_model(f, compile=False)
            elif mode == "2class":
                if not os.path.exists(MODEL_2CLASS_PATH):
                    raise FileNotFoundError(f"Không tìm thấy mô hình 2 lớp: {MODEL_2CLASS_PATH}")
                classes = ["with_mask", "without_mask"]
                with h5py.File(MODEL_2CLASS_PATH, "r") as f:
                    model = load_model(f, compile=False)
            else:
                raise ValueError(f"Chế độ không hợp lệ: {mode}")

            self.mask_models[mode] = model
            self.class_lists[mode] = classes
            self.current_mode = mode
            return classes

    def is_ready(self, mode=None):
        target = mode or self.current_mode
        return self.face_net is not None and target in self.mask_models

    def predict_frame(self, frame_bgr, mode=None, face_conf=0.5, min_face=20):
        """
        Nhận diện trên 1 khung hình BGR.
        Trả về list dict: [{box, class_key, label_vi, confidence, probs, is_violation}]
        """
        from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

        active_mode = mode or self.current_mode
        if active_mode is None or active_mode not in self.mask_models:
            return []

        model = self.mask_models[active_mode]
        classes = self.class_lists[active_mode]

        (h, w) = frame_bgr.shape[:2]
        blob = cv2.dnn.blobFromImage(frame_bgr, 1.0, (300, 300), (104.0, 177.0, 123.0))

        with self._lock:
            self.face_net.setInput(blob)
            detections = self.face_net.forward()

        faces = []
        locs = []
        face_scores = []

        for i in range(detections.shape[2]):
            score = float(detections[0, 0, i, 2])
            if score < face_conf:
                continue
            box = detections[0, 0, i, 3:7] * np.array([w, h, w, h])
            (startX, startY, endX, endY) = box.astype("int")
            startX, startY = max(0, startX), max(0, startY)
            endX, endY = min(w - 1, endX), min(h - 1, endY)
            if endX - startX < min_face or endY - startY < min_face:
                continue

            face = frame_bgr[startY:endY, startX:endX]
            face = cv2.cvtColor(face, cv2.COLOR_BGR2RGB)
            face = cv2.resize(face, (224, 224))
            faces.append(preprocess_input(face.astype("float32")))
            locs.append((int(startX), int(startY), int(endX), int(endY)))
            face_scores.append(score)

        if not faces:
            return []

        batch = np.array(faces, dtype="float32")
        with self._lock:
            preds = model.predict(batch, batch_size=32, verbose=0)

        results = []
        for box, pred, fscore in zip(locs, preds, face_scores):
            idx = int(np.argmax(pred))
            class_key = classes[idx]
            meta = get_label_meta(class_key)
            prob_map = {classes[j]: float(pred[j]) for j in range(len(classes))}
            results.append({
                "box": box,
                "face_score": fscore,
                "class_key": class_key,
                "label_vi": meta["vi"],
                "label_en": meta["en"],
                "confidence": float(pred[idx]),
                "bgr": meta["bgr"],
                "rgb": meta["rgb"],
                "is_violation": meta["is_violation"],
                "probs": prob_map,
            })
        return results

    def draw_results(self, frame_bgr, results, fps=None, show_vn=True):
        """Vẽ khung bo sắc nét và nhãn tiếng Việt có dấu (dùng Pillow) lên ảnh BGR."""
        out = frame_bgr.copy()
        h, w = out.shape[:2]

        # Vẽ khung chữ nhật + góc nhấn bằng OpenCV
        for r in results:
            x1, y1, x2, y2 = r["box"]
            color = r["bgr"]
            thickness = max(2, int(round(min(w, h) / 280)))
            cv2.rectangle(out, (x1, y1), (x2, y2), color, thickness)

            # Vẽ 4 góc nổi bật
            corner = max(10, min(26, int((x2 - x1) * 0.2)))
            ct = thickness + 2
            cv2.line(out, (x1, y1), (x1 + corner, y1), color, ct)
            cv2.line(out, (x1, y1), (x1, y1 + corner), color, ct)
            cv2.line(out, (x2, y1), (x2 - corner, y1), color, ct)
            cv2.line(out, (x2, y1), (x2, y1 + corner), color, ct)
            cv2.line(out, (x1, y2), (x1 + corner, y2), color, ct)
            cv2.line(out, (x1, y2), (x1, y2 - corner), color, ct)
            cv2.line(out, (x2, y2), (x2 - corner, y2), color, ct)
            cv2.line(out, (x2, y2), (x2, y2 - corner), color, ct)

        # Vẽ badge nhãn tiếng Việt có dấu bằng Pillow
        font_size = max(14, min(24, int(round(min(w, h) / 30))))
        font = get_font(font_size) if show_vn else None

        if font is not None:
            rgb_img = cv2.cvtColor(out, cv2.COLOR_BGR2RGB)
            pil_img = Image.fromarray(rgb_img)
            draw = ImageDraw.Draw(pil_img)

            for r in results:
                x1, y1, x2, y2 = r["box"]
                text = f"{r['label_vi']}: {r['confidence'] * 100:.1f}%"
                bbox = draw.textbbox((0, 0), text, font=font)
                tw = bbox[2] - bbox[0]
                th = bbox[3] - bbox[1]
                pad_x, pad_y = 8, 5

                bx1 = max(0, min(x1, w - tw - 2 * pad_x - 1))
                by2 = y1 - 4
                by1 = by2 - th - 2 * pad_y
                if by1 < 0:
                    by1 = y1 + 4
                    by2 = by1 + th + 2 * pad_y
                bx2 = bx1 + tw + 2 * pad_x

                draw.rounded_rectangle([bx1, by1, bx2, by2], radius=6, fill=r["rgb"])
                # Chữ đen trên nền vàng, chữ trắng trên xanh/đỏ
                txt_color = (18, 22, 28) if r["class_key"] == "mask_weared_incorrect" else (255, 255, 255)
                draw.text((bx1 + pad_x, by1 + pad_y - bbox[1]), text, font=font, fill=txt_color)

            if fps is not None:
                fps_font = get_font(max(13, font_size - 2))
                fps_text = f"FPS: {fps:.1f}"
                fb = draw.textbbox((0, 0), fps_text, font=fps_font)
                fw, fh = fb[2] - fb[0], fb[3] - fb[1]
                draw.rounded_rectangle([10, 10, 10 + fw + 16, 10 + fh + 10], radius=6, fill=(20, 24, 34))
                draw.text((18, 15 - fb[1]), fps_text, font=fps_font, fill=(240, 245, 255))

            out = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
        else:
            for r in results:
                x1, y1, _, _ = r["box"]
                label = f"{r['label_en']}: {r['confidence'] * 100:.1f}%"
                y = y1 - 10 if y1 - 10 > 15 else y1 + 20
                cv2.putText(out, label, (x1, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, r["bgr"], 2)
            if fps is not None:
                cv2.putText(out, f"FPS: {fps:.1f}", (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)

        return out


# ====================== LỊCH SỬ CSV ======================
HISTORY_FIELDS = ["timestamp", "source", "mode", "label_key", "label_vi", "confidence", "image_path"]
_CSV_LOCK = threading.Lock()


def append_history(source, mode, class_key, confidence, image_path=""):
    ensure_dirs()
    meta = get_label_meta(class_key)
    row = {
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "source": source,
        "mode": "3 lớp" if mode == "3class" else "2 lớp",
        "label_key": class_key,
        "label_vi": meta["vi"],
        "confidence": f"{confidence * 100:.1f}%",
        "image_path": image_path,
    }
    with _CSV_LOCK:
        file_exists = os.path.exists(HISTORY_CSV) and os.path.getsize(HISTORY_CSV) > 0
        with open(HISTORY_CSV, "a", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(f, fieldnames=HISTORY_FIELDS)
            if not file_exists:
                writer.writeheader()
            writer.writerow(row)
    return row


def load_history():
    if not os.path.exists(HISTORY_CSV):
        return []
    rows = []
    with _CSV_LOCK:
        with open(HISTORY_CSV, "r", encoding="utf-8-sig") as f:
            reader = csv.DictReader(f)
            for row in reader:
                rows.append(row)
    rows.reverse()  # mới nhất lên đầu
    return rows


def clear_history():
    with _CSV_LOCK:
        if os.path.exists(HISTORY_CSV):
            os.remove(HISTORY_CSV)
