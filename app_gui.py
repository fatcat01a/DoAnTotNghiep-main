"""
Ứng dụng Desktop thuần (PySide6 / Qt 6) nhận diện khẩu trang.
Thiết kế Precision Studio hiện đại (Light & Dark), không dùng Flask / HTML / WebView.

Cấu trúc tách bạch:
  - Thanh điều hướng trên cùng: Giám sát | Ảnh & Video | Lịch sử | Mô hình  ---  Trạng thái | Đổi giao diện | Cài đặt
  - Giám sát: khung viewfinder chuyên nghiệp (reticle + overlay LIVE) + bảng telemetry thời gian thực,
    điều khiển nhanh (đổi 3/2 lớp, lật gương, cảnh báo âm thanh) và danh sách vi phạm gần đây.
  - Ảnh & Video: kéo thả/chọn tệp kèm nhãn định dạng, bảng xác suất từng lớp, tóm tắt kết quả, xuất MP4.
  - Lịch sử: thẻ thống kê có icon, tìm kiếm có icon kính lúp, lọc theo lớp, bảng hiện đại kèm badge màu, xem trước ảnh.
  - Mô hình: thẻ thông số 2 mô hình (chuyển nhanh 1 chạm), phân bố splits.csv, xem biểu đồ đánh giá.
  - Cài đặt: hộp thoại QDialog riêng với card nổi bật, mũi tên SVG sắc nét, công tắc gạt (ToggleSwitch).
"""
import os
import shutil
import sys
import tempfile
import threading
import time
import winsound
from datetime import datetime

import cv2
import numpy as np
from PySide6.QtCore import (
    Property,
    QByteArray,
    QEasingCurve,
    QObject,
    QPointF,
    QPropertyAnimation,
    QRectF,
    QSize,
    Qt,
    QTimer,
    Signal,
)
from PySide6.QtGui import (
    QColor,
    QDragEnterEvent,
    QDropEvent,
    QFont,
    QIcon,
    QImage,
    QKeySequence,
    QPainter,
    QPainterPath,
    QPen,
    QPixmap,
    QShortcut,
)
from PySide6.QtSvg import QSvgRenderer
from PySide6.QtWidgets import (
    QAbstractButton,
    QAbstractItemView,
    QApplication,
    QButtonGroup,
    QComboBox,
    QDialog,
    QDoubleSpinBox,
    QFileDialog,
    QFrame,
    QGraphicsDropShadowEffect,
    QGridLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSlider,
    QSpinBox,
    QStackedWidget,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from mask_engine import (
    BASE_DIR,
    CAPTURES_DIR,
    DATA_DIR,
    DEFAULT_SETTINGS,
    HISTORY_CSV,
    MODEL_2CLASS_PATH,
    MODEL_3CLASS_PATH,
    VIOLATIONS_DIR,
    MaskDetectorEngine,
    append_history,
    clear_history,
    ensure_dirs,
    format_size_mb,
    get_label_meta,
    load_history,
    load_settings,
    load_splits_stats,
    read_image_unicode,
    save_settings,
    write_image_unicode,
)

EXPORTS_DIR = os.path.join(DATA_DIR, "exports")
os.makedirs(EXPORTS_DIR, exist_ok=True)

# ==================== ICONS SVG (render sắc nét bằng QtSvg) ====================
SVG_ICONS = {
    "logo": '<svg viewBox="0 0 24 24" fill="none" stroke="{c}" stroke-width="2.1" stroke-linecap="round" stroke-linejoin="round"><path d="M4 8V6a2 2 0 0 1 2-2h2"/><path d="M16 4h2a2 2 0 0 1 2 2v2"/><path d="M20 16v2a2 2 0 0 1-2 2h-2"/><path d="M8 20H6a2 2 0 0 1-2-2v-2"/><path d="M7.5 13c1.2 1.8 2.8 2.6 4.5 2.6s3.3-.8 4.5-2.6"/><circle cx="9.2" cy="9.5" r="0.9" fill="{c}" stroke="none"/><circle cx="14.8" cy="9.5" r="0.9" fill="{c}" stroke="none"/></svg>',
    "video": '<svg viewBox="0 0 24 24" fill="none" stroke="{c}" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round"><path d="M23 7l-7 5 7 5V7z"/><rect x="1" y="5" width="15" height="14" rx="2.5"/></svg>',
    "image": '<svg viewBox="0 0 24 24" fill="none" stroke="{c}" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round"><rect x="3" y="3" width="18" height="18" rx="2.5"/><circle cx="8.5" cy="8.5" r="1.5"/><path d="M21 15l-5-5L5 21"/></svg>',
    "history": '<svg viewBox="0 0 24 24" fill="none" stroke="{c}" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="9"/><path d="M12 7v5l3 2"/></svg>',
    "chart": '<svg viewBox="0 0 24 24" fill="none" stroke="{c}" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round"><path d="M3 3v18h18"/><path d="M7 15l4-4 3 3 5-6"/></svg>',
    "settings": '<svg viewBox="0 0 24 24" fill="none" stroke="{c}" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="3"/><path d="M19.4 15a1.65 1.65 0 0 0 .33 1.82l.06.06a2 2 0 1 1-2.83 2.83l-.06-.06a1.65 1.65 0 0 0-1.82-.33 1.65 1.65 0 0 0-1 1.51V21a2 2 0 1 1-4 0v-.09a1.65 1.65 0 0 0-1-1.51 1.65 1.65 0 0 0-1.82.33l-.06.06a2 2 0 1 1-2.83-2.83l.06-.06a1.65 1.65 0 0 0 .33-1.82 1.65 1.65 0 0 0-1.51-1H3a2 2 0 1 1 0-4h.09a1.65 1.65 0 0 0 1.51-1 1.65 1.65 0 0 0-.33-1.82l-.06-.06a2 2 0 1 1 2.83-2.83l.06.06a1.65 1.65 0 0 0 1.82.33h.09a1.65 1.65 0 0 0 1-1.51V3a2 2 0 1 1 4 0v.09a1.65 1.65 0 0 0 1 1.51 1.65 1.65 0 0 0 1.82-.33l.06-.06a2 2 0 1 1 2.83 2.83l-.06.06a1.65 1.65 0 0 0-.33 1.82v.09a1.65 1.65 0 0 0 1.51 1H21a2 2 0 1 1 0 4h-.09a1.65 1.65 0 0 0-1.51 1z"/></svg>',
    "camera": '<svg viewBox="0 0 24 24" fill="none" stroke="{c}" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round"><path d="M23 19a2 2 0 0 1-2 2H3a2 2 0 0 1-2-2V8a2 2 0 0 1 2-2h4l2-3h6l2 3h4a2 2 0 0 1 2 2z"/><circle cx="12" cy="13" r="4"/></svg>',
    "upload": '<svg viewBox="0 0 24 24" fill="none" stroke="{c}" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round"><path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/><polyline points="17 8 12 3 7 8"/><line x1="12" y1="3" x2="12" y2="15"/></svg>',
    "play": '<svg viewBox="0 0 24 24" fill="{c}"><polygon points="6,4 20,12 6,20"/></svg>',
    "stop": '<svg viewBox="0 0 24 24" fill="{c}"><rect x="6" y="6" width="12" height="12" rx="2.5"/></svg>',
    "pause": '<svg viewBox="0 0 24 24" fill="{c}"><rect x="6" y="4" width="4" height="16" rx="1.2"/><rect x="14" y="4" width="4" height="16" rx="1.2"/></svg>',
    "folder": '<svg viewBox="0 0 24 24" fill="none" stroke="{c}" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round"><path d="M22 19a2 2 0 0 1-2 2H4a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2h5l2 3h9a2 2 0 0 1 2 2z"/></svg>',
    "download": '<svg viewBox="0 0 24 24" fill="none" stroke="{c}" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round"><path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/><polyline points="7 10 12 15 17 10"/><line x1="12" y1="15" x2="12" y2="3"/></svg>',
    "refresh": '<svg viewBox="0 0 24 24" fill="none" stroke="{c}" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round"><polyline points="23 4 23 10 17 10"/><path d="M20.49 15a9 9 0 1 1-2.12-9.36L23 10"/></svg>',
    "trash": '<svg viewBox="0 0 24 24" fill="none" stroke="{c}" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round"><polyline points="3 6 5 6 21 6"/><path d="M19 6l-1 14a2 2 0 0 1-2 2H8a2 2 0 0 1-2-2L5 6"/><path d="M10 11v6M14 11v6"/><path d="M9 6V4a1 1 0 0 1 1-1h4a1 1 0 0 1 1 1v2"/></svg>',
    "search": '<svg viewBox="0 0 24 24" fill="none" stroke="{c}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><circle cx="11" cy="11" r="7"/><line x1="21" y1="21" x2="16.65" y2="16.65"/></svg>',
    "sun": '<svg viewBox="0 0 24 24" fill="none" stroke="{c}" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="4"/><path d="M12 2v2M12 20v2M4.93 4.93l1.41 1.41M17.66 17.66l1.41 1.41M2 12h2M20 12h2M6.34 17.66l-1.41 1.41M19.07 4.93l-1.41 1.41"/></svg>',
    "moon": '<svg viewBox="0 0 24 24" fill="none" stroke="{c}" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round"><path d="M21 12.79A9 9 0 1 1 11.21 3 7 7 0 0 0 21 12.79z"/></svg>',
    "shield_check": '<svg viewBox="0 0 24 24" fill="none" stroke="{c}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/><path d="M9 12l2 2 4-4"/></svg>',
    "alert_tri": '<svg viewBox="0 0 24 24" fill="none" stroke="{c}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M10.29 3.86L1.82 18a2 2 0 0 0 1.71 3h16.94a2 2 0 0 0 1.71-3L13.71 3.86a2 2 0 0 0-3.42 0z"/><line x1="12" y1="9" x2="12" y2="13"/><circle cx="12" cy="17" r="0.8" fill="{c}" stroke="none"/></svg>',
    "shield_x": '<svg viewBox="0 0 24 24" fill="none" stroke="{c}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/><line x1="9.5" y1="9.5" x2="14.5" y2="14.5"/><line x1="14.5" y1="9.5" x2="9.5" y2="14.5"/></svg>',
    "layers": '<svg viewBox="0 0 24 24" fill="none" stroke="{c}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><polygon points="12 2 2 7 12 12 22 7 12 2"/><polyline points="2 17 12 22 22 17"/><polyline points="2 12 12 17 22 12"/></svg>',
    "cpu": '<svg viewBox="0 0 24 24" fill="none" stroke="{c}" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round"><rect x="4" y="4" width="16" height="16" rx="2"/><rect x="9" y="9" width="6" height="6"/><path d="M9 1v3M15 1v3M9 20v3M15 20v3M20 9h3M20 14h3M1 9h3M1 14h3"/></svg>',
    "external": '<svg viewBox="0 0 24 24" fill="none" stroke="{c}" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round"><path d="M18 13v6a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2V8a2 2 0 0 1 2-2h6"/><polyline points="15 3 21 3 21 9"/><line x1="10" y1="14" x2="21" y2="3"/></svg>',
    "chevron_down": '<svg viewBox="0 0 24 24" fill="none" stroke="{c}" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round"><polyline points="6 9 12 15 18 9"/></svg>',
    "chevron_up": '<svg viewBox="0 0 24 24" fill="none" stroke="{c}" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round"><polyline points="18 15 12 9 6 15"/></svg>',
    "check": '<svg viewBox="0 0 24 24" fill="none" stroke="{c}" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round"><polyline points="20 6 9 17 4 12"/></svg>',
}


def render_svg_pixmap(name, color="#0F172A", size=18):
    svg = SVG_ICONS[name].format(c=color).encode("utf-8")
    renderer = QSvgRenderer(QByteArray(svg))
    dpr = 2.0
    px = int(round(size * dpr))
    pm = QPixmap(px, px)
    pm.setDevicePixelRatio(dpr)
    pm.fill(Qt.GlobalColor.transparent)
    painter = QPainter(pm)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    renderer.render(painter, QRectF(0, 0, size, size))
    painter.end()
    return pm


def _ensure_qss_arrow_icons(theme, color):
    """Lưu file PNG sắc nét trong thư mục temp để QSS url(...) hiển thị mũi tên chuẩn."""
    folder = os.path.join(tempfile.gettempdir(), "mask_detector_ui_icons")
    os.makedirs(folder, exist_ok=True)
    paths = {}
    for key in ("chevron_down", "chevron_up"):
        out = os.path.join(folder, f"{key}_{theme}.png")
        pm = render_svg_pixmap(key, color, 12)
        pm.save(out, "PNG")
        paths[key] = out.replace("\\", "/")
    return paths


def bgr_to_pixmap(frame_bgr, max_w, max_h):
    rgb = np.ascontiguousarray(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
    h, w, ch = rgb.shape
    qimg = QImage(rgb.data, w, h, ch * w, QImage.Format.Format_RGB888).copy()
    pm = QPixmap.fromImage(qimg)
    if max_w > 10 and max_h > 10:
        return pm.scaled(max_w, max_h, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation)
    return pm


def bgr_to_rounded_thumb(frame_bgr, size=44, radius=8):
    """Tạo thumbnail vuông bo góc mượt cho danh sách vi phạm gần đây."""
    rgb = np.ascontiguousarray(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
    h, w, ch = rgb.shape
    qimg = QImage(rgb.data, w, h, ch * w, QImage.Format.Format_RGB888).copy()
    pm = QPixmap.fromImage(qimg).scaled(
        size, size,
        Qt.AspectRatioMode.KeepAspectRatioByExpanding,
        Qt.TransformationMode.SmoothTransformation,
    )
    x = max(0, (pm.width() - size) // 2)
    y = max(0, (pm.height() - size) // 2)
    cropped = pm.copy(x, y, size, size)

    out = QPixmap(size, size)
    out.fill(Qt.GlobalColor.transparent)
    p = QPainter(out)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    path = QPainterPath()
    path.addRoundedRect(QRectF(0, 0, size, size), radius, radius)
    p.setClipPath(path)
    p.drawPixmap(0, 0, cropped)
    p.end()
    return out


def make_shadow(widget, dark=False, blur=20, y=4):
    effect = QGraphicsDropShadowEffect(widget)
    effect.setBlurRadius(blur)
    effect.setOffset(0, y)
    effect.setColor(QColor(0, 0, 0, 95 if dark else 18))
    widget.setGraphicsEffect(effect)
    return effect


def play_beep_async(kind="without_mask"):
    def _w():
        try:
            winsound.Beep(1100 if kind == "without_mask" else 780, 140)
        except Exception:
            pass
    threading.Thread(target=_w, daemon=True).start()


def safe_open_path(path):
    ensure_dirs()
    if os.path.exists(path):
        try:
            os.startfile(path)
        except Exception:
            pass


def resolve_history_image(path):
    """Tìm ảnh lịch sử theo đường dẫn gốc, hoặc fallback theo tên tệp trong violations/captures."""
    if not path:
        return ""
    if os.path.exists(path):
        return path
    fname = os.path.basename(path)
    for folder in (VIOLATIONS_DIR, CAPTURES_DIR):
        cand = os.path.join(folder, fname)
        if os.path.exists(cand):
            return cand
    return ""


# ==================== CÔNG TẮC GẠT HIỆN ĐẠI ====================
class ToggleSwitch(QAbstractButton):
    def __init__(self, checked=False, colors=None, parent=None):
        super().__init__(parent)
        self.setCheckable(True)
        self.setChecked(checked)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setFixedSize(40, 22)
        self._colors = colors or {
            "accent": "#4F46E5",
            "border_strong": "#CBD5E1",
        }
        self._pos = 1.0 if checked else 0.0
        self._anim = QPropertyAnimation(self, b"thumbPos", self)
        self._anim.setDuration(150)
        self._anim.setEasingCurve(QEasingCurve.Type.OutCubic)
        self.toggled.connect(self._animate)

    def set_colors(self, colors):
        self._colors = colors
        self.update()

    def _animate(self, state):
        self._anim.stop()
        self._anim.setStartValue(self._pos)
        self._anim.setEndValue(1.0 if state else 0.0)
        self._anim.start()

    def get_thumb_pos(self):
        return self._pos

    def set_thumb_pos(self, val):
        self._pos = val
        self.update()

    thumbPos = Property(float, get_thumb_pos, set_thumb_pos)

    def paintEvent(self, _event):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        w, h = self.width(), self.height()
        track_color = QColor(self._colors["accent"] if self.isChecked() else self._colors["border_strong"])
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(track_color)
        p.drawRoundedRect(QRectF(0, 0, w, h), h / 2, h / 2)

        margin = 3.0
        d = h - 2 * margin
        x = margin + (w - d - 2 * margin) * self._pos
        p.setBrush(QColor("#FFFFFF"))
        p.drawEllipse(QRectF(x, margin, d, d))
        p.end()


# ==================== KHUNG VIEWFINDER TRỐNG (reticle + grid) ====================
class ViewfinderEmptyWidget(QWidget):
    """Màn hình chờ của camera với lưới chấm mảnh và khung ngắm 4 góc tinh tế."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, False)

    def paintEvent(self, _event):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        w, h = self.width(), self.height()

        # Lưới chấm mờ kiểu studio AI
        dot_col = QColor(148, 163, 184, 26)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(dot_col)
        step = 28
        for x in range(18, w - 12, step):
            for y in range(18, h - 12, step):
                p.drawEllipse(QPointF(x, y), 1.1, 1.1)

        # Khung ngắm 4 góc quanh vùng trung tâm
        box_w = min(380, max(220, int(w * 0.56)))
        box_h = min(240, max(170, int(h * 0.52)))
        left = (w - box_w) / 2.0
        top = (h - box_h) / 2.0
        right = left + box_w
        bottom = top + box_h
        arm = 22.0
        rad = 10.0

        pen = QPen(QColor(99, 102, 241, 115), 2.0)
        pen.setCapStyle(Qt.PenCapStyle.RoundCap)
        p.setPen(pen)
        p.setBrush(Qt.BrushStyle.NoBrush)

        # Top-left
        path = QPainterPath()
        path.moveTo(left, top + arm)
        path.lineTo(left, top + rad)
        path.quadTo(left, top, left + rad, top)
        path.lineTo(left + arm, top)
        # Top-right
        path.moveTo(right - arm, top)
        path.lineTo(right - rad, top)
        path.quadTo(right, top, right, top + rad)
        path.lineTo(right, top + arm)
        # Bottom-right
        path.moveTo(right, bottom - arm)
        path.lineTo(right, bottom - rad)
        path.quadTo(right, bottom, right - rad, bottom)
        path.lineTo(right - arm, bottom)
        # Bottom-left
        path.moveTo(left + arm, bottom)
        path.lineTo(left + rad, bottom)
        path.quadTo(left, bottom, left, bottom - rad)
        path.lineTo(left, bottom - arm)
        p.drawPath(path)

        p.end()


# ==================== PALETTE & QSS HIỆN ĐẠI ====================
def get_palette(theme="light"):
    if theme == "dark":
        return {
            "theme": "dark",
            "bg": "#0B0E14",
            "surface": "#131822",
            "surface_2": "#19202D",
            "subtle": "#1B2231",
            "hover": "#20283A",
            "border": "#242C3D",
            "border_strong": "#334155",
            "text": "#F1F5F9",
            "muted": "#94A3B8",
            "dim": "#64748B",
            "accent": "#6366F1",
            "accent_hover": "#818CF8",
            "accent_soft": "#1E1F40",
            "accent_border": "#4F46E5",
            "accent_fg": "#FFFFFF",
            "stage": "#080B10",
            "stage_border": "#1E2636",
            "ok": "#34D399",
            "ok_bg": "#0D2B22",
            "warn": "#FBBF24",
            "warn_bg": "#2B200B",
            "danger": "#FB7185",
            "danger_bg": "#2E151B",
            "danger_solid": "#E11D48",
            "danger_hover": "#F43F5E",
            "sel": "#1C2541",
            "plot_bg": "#19202D",
            "dark": True,
        }
    return {
        "theme": "light",
        "bg": "#F4F6FB",
        "surface": "#FFFFFF",
        "surface_2": "#F8FAFC",
        "subtle": "#EFF2F7",
        "hover": "#F6F8FC",
        "border": "#E3E7F0",
        "border_strong": "#CBD5E1",
        "text": "#0F172A",
        "muted": "#64748B",
        "dim": "#94A3B8",
        "accent": "#4F46E5",
        "accent_hover": "#4338CA",
        "accent_soft": "#EEF2FF",
        "accent_border": "#818CF8",
        "accent_fg": "#FFFFFF",
        "stage": "#0F172A",
        "stage_border": "#1E293B",
        "ok": "#059669",
        "ok_bg": "#ECFDF5",
        "warn": "#D97706",
        "warn_bg": "#FFFBEB",
        "danger": "#E11D48",
        "danger_bg": "#FFF1F2",
        "danger_solid": "#E11D48",
        "danger_hover": "#BE123C",
        "sel": "#EEF2FF",
        "plot_bg": "#FFFFFF",
        "dark": False,
    }


def build_qss(theme="light"):
    c = get_palette(theme)
    arrows = _ensure_qss_arrow_icons(theme, c["muted"])
    down_url = arrows["chevron_down"]
    up_url = arrows["chevron_up"]

    return c, f"""
    QWidget {{
        font-family: "Segoe UI Variable Text", "Segoe UI", sans-serif;
        color: {c['text']};
        font-size: 13px;
    }}
    QLabel {{
        background: transparent;
        border: none;
    }}
    QMainWindow, QDialog, QWidget#RootPage, QWidget#SettingsBody {{
        background-color: {c['bg']};
    }}
    QFrame#TopBar {{
        background-color: {c['surface']};
        border: none;
        border-bottom: 1px solid {c['border']};
    }}
    QFrame#NavTrack {{
        background-color: {c['subtle']};
        border: 1px solid {c['border']};
        border-radius: 10px;
    }}
    QPushButton[role="nav"] {{
        background: transparent;
        border: 1px solid transparent;
        border-radius: 7px;
        padding: 6px 14px;
        font-size: 13px;
        font-weight: 500;
        color: {c['muted']};
    }}
    QPushButton[role="nav"]:hover {{
        color: {c['text']};
        background-color: {c['hover']};
    }}
    QPushButton[role="nav"]:checked {{
        background-color: {c['surface']};
        color: {c['accent']};
        font-weight: 600;
        border: 1px solid {c['border']};
    }}
    QFrame#Card {{
        background-color: {c['surface']};
        border: 1px solid {c['border']};
        border-radius: 14px;
    }}
    QFrame#CardActive {{
        background-color: {c['surface']};
        border: 1.5px solid {c['accent']};
        border-radius: 14px;
    }}
    QFrame#ControlBar {{
        background-color: {c['surface']};
        border: 1px solid {c['border']};
        border-radius: 12px;
    }}
    QFrame#DarkStage {{
        background-color: {c['stage']};
        border: 1px solid {c['stage_border']};
        border-radius: 16px;
    }}
    QFrame#LiveOverlayPill {{
        background-color: rgba(15, 23, 42, 185);
        border: 1px solid rgba(255, 255, 255, 32);
        border-radius: 13px;
    }}
    QFrame#DropZone {{
        background-color: {c['surface']};
        border: 1.5px dashed {c['border_strong']};
        border-radius: 16px;
    }}
    QFrame#DropZone[dragover="true"] {{
        background-color: {c['accent_soft']};
        border-color: {c['accent']};
    }}
    QFrame#StatusPill {{
        background-color: {c['subtle']};
        border: 1px solid {c['border']};
        border-radius: 15px;
    }}
    QFrame#StatTile {{
        background-color: {c['surface_2']};
        border: 1px solid {c['border']};
        border-radius: 11px;
    }}
    QFrame#FaceItem {{
        background-color: {c['surface_2']};
        border: 1px solid {c['border']};
        border-radius: 11px;
    }}
    QFrame#RecentItem {{
        background-color: {c['surface_2']};
        border: 1px solid {c['border']};
        border-radius: 10px;
    }}
    QFrame#RecentItem:hover {{
        background-color: {c['hover']};
        border-color: {c['border_strong']};
    }}
    QFrame#PreviewBox {{
        background-color: {c['surface_2']};
        border: 1px solid {c['border']};
        border-radius: 11px;
    }}
    QFrame#PlotFrame {{
        background-color: #FFFFFF;
        border: 1px solid {c['border']};
        border-radius: 10px;
    }}
    QFrame#DialogSurface {{
        background-color: {c['surface']};
        border: none;
    }}
    QFrame#Divider {{
        background-color: {c['border']};
        border: none;
    }}
    QLabel#PageTitle {{
        font-size: 21px;
        font-weight: 700;
        color: {c['text']};
    }}
    QLabel#HeroTitle {{
        font-size: 18px;
        font-weight: 700;
    }}
    QLabel#CardTitle {{
        font-size: 13.5px;
        font-weight: 600;
        color: {c['text']};
    }}
    QLabel#Subtitle {{
        font-size: 12.5px;
        color: {c['muted']};
    }}
    QLabel#DimText {{
        font-size: 11.5px;
        color: {c['dim']};
    }}
    QLabel#SectionLabel {{
        font-size: 10.5px;
        font-weight: 700;
        color: {c['dim']};
        letter-spacing: 0.8px;
    }}
    QLabel#Chip {{
        background-color: {c['subtle']};
        color: {c['muted']};
        border: 1px solid {c['border']};
        border-radius: 8px;
        padding: 3px 9px;
        font-size: 11.5px;
        font-weight: 600;
    }}
    QLabel#FormatChip {{
        background-color: {c['subtle']};
        color: {c['muted']};
        border: 1px solid {c['border']};
        border-radius: 6px;
        padding: 2px 8px;
        font-size: 10.5px;
        font-weight: 600;
    }}
    QLabel#BadgeOk {{
        background-color: {c['ok_bg']};
        color: {c['ok']};
        border-radius: 9px;
        padding: 3px 10px;
        font-size: 11.5px;
        font-weight: 600;
    }}
    QLabel#BadgeWarn {{
        background-color: {c['warn_bg']};
        color: {c['warn']};
        border-radius: 9px;
        padding: 3px 10px;
        font-size: 11.5px;
        font-weight: 600;
    }}
    QLabel#BadgeDanger {{
        background-color: {c['danger_bg']};
        color: {c['danger']};
        border-radius: 9px;
        padding: 3px 10px;
        font-size: 11.5px;
        font-weight: 600;
    }}
    QLabel#BadgeAccent {{
        background-color: {c['accent_soft']};
        color: {c['accent']};
        border-radius: 9px;
        padding: 3px 10px;
        font-size: 11.5px;
        font-weight: 600;
    }}
    QPushButton {{
        outline: none;
    }}
    QPushButton[role="primary"] {{
        background-color: {c['accent']};
        color: {c['accent_fg']};
        border: none;
        border-radius: 9px;
        padding: 8px 16px;
        font-size: 13px;
        font-weight: 600;
    }}
    QPushButton[role="primary"]:hover {{
        background-color: {c['accent_hover']};
    }}
    QPushButton[role="primary"]:disabled {{
        background-color: {c['subtle']};
        color: {c['dim']};
        border: 1px solid {c['border']};
    }}
    QPushButton[role="stop"] {{
        background-color: {c['danger_solid']};
        color: #FFFFFF;
        border: none;
        border-radius: 9px;
        padding: 8px 16px;
        font-size: 13px;
        font-weight: 600;
    }}
    QPushButton[role="stop"]:hover {{
        background-color: {c['danger_hover']};
    }}
    QPushButton[role="secondary"] {{
        background-color: {c['surface']};
        color: {c['text']};
        border: 1px solid {c['border_strong']};
        border-radius: 9px;
        padding: 7px 14px;
        font-size: 13px;
        font-weight: 500;
    }}
    QPushButton[role="secondary"]:hover {{
        background-color: {c['hover']};
        border-color: {c['muted']};
    }}
    QPushButton[role="secondary"]:disabled {{
        color: {c['dim']};
        border-color: {c['border']};
        background-color: {c['surface_2']};
    }}
    QPushButton[role="icon_btn"] {{
        background-color: {c['surface']};
        border: 1px solid {c['border_strong']};
        border-radius: 9px;
        padding: 0px;
    }}
    QPushButton[role="icon_btn"]:hover {{
        background-color: {c['hover']};
        border-color: {c['muted']};
    }}
    QPushButton[role="ghost"] {{
        background: transparent;
        color: {c['muted']};
        border: none;
        border-radius: 9px;
        padding: 7px 12px;
        font-size: 13px;
        font-weight: 500;
    }}
    QPushButton[role="ghost"]:hover {{
        background-color: {c['subtle']};
        color: {c['text']};
    }}
    QPushButton[role="link"] {{
        background: transparent;
        color: {c['accent']};
        border: none;
        padding: 2px 4px;
        font-size: 12px;
        font-weight: 600;
    }}
    QPushButton[role="link"]:hover {{
        color: {c['accent_hover']};
    }}
    QPushButton[role="danger"] {{
        background: transparent;
        color: {c['danger']};
        border: 1px solid transparent;
        border-radius: 9px;
        padding: 7px 12px;
        font-size: 13px;
        font-weight: 500;
    }}
    QPushButton[role="danger"]:hover {{
        background-color: {c['danger_bg']};
        border-color: {c['danger']};
    }}
    QPushButton[role="pill"] {{
        background: transparent;
        border: 1px solid transparent;
        border-radius: 7px;
        padding: 5px 12px;
        font-size: 12px;
        color: {c['muted']};
        font-weight: 500;
    }}
    QPushButton[role="pill"]:hover {{
        color: {c['text']};
    }}
    QPushButton[role="pill"]:checked {{
        background-color: {c['surface']};
        color: {c['text']};
        font-weight: 600;
        border: 1px solid {c['border']};
    }}
    QPushButton[role="pill"][compact="true"] {{
        padding: 2px 10px;
        font-size: 11.5px;
    }}
    QLineEdit, QComboBox, QSpinBox, QDoubleSpinBox {{
        background-color: {c['surface']};
        color: {c['text']};
        border: 1px solid {c['border_strong']};
        border-radius: 8px;
        padding: 6px 10px;
        min-height: 22px;
        font-size: 12.5px;
    }}
    QLineEdit:hover, QComboBox:hover, QSpinBox:hover, QDoubleSpinBox:hover {{
        border-color: {c['muted']};
    }}
    QLineEdit:focus, QComboBox:focus, QSpinBox:focus, QDoubleSpinBox:focus {{
        border: 1.5px solid {c['accent']};
    }}
    QComboBox {{
        padding-right: 28px;
    }}
    QComboBox::drop-down {{
        subcontrol-origin: padding;
        subcontrol-position: center right;
        width: 26px;
        border: none;
        background: transparent;
    }}
    QComboBox::down-arrow {{
        image: url("{down_url}");
        width: 12px;
        height: 12px;
    }}
    QComboBox QAbstractItemView {{
        background-color: {c['surface']};
        color: {c['text']};
        border: 1px solid {c['border_strong']};
        border-radius: 8px;
        selection-background-color: {c['accent_soft']};
        selection-color: {c['text']};
        padding: 4px;
        outline: 0;
    }}
    QSpinBox, QDoubleSpinBox {{
        padding-right: 24px;
    }}
    QSpinBox::up-button, QDoubleSpinBox::up-button {{
        subcontrol-origin: border;
        subcontrol-position: top right;
        width: 24px;
        border-left: 1px solid {c['border']};
        border-bottom: 1px solid {c['border']};
        border-top-right-radius: 8px;
        background: {c['surface_2']};
    }}
    QSpinBox::down-button, QDoubleSpinBox::down-button {{
        subcontrol-origin: border;
        subcontrol-position: bottom right;
        width: 24px;
        border-left: 1px solid {c['border']};
        border-bottom-right-radius: 8px;
        background: {c['surface_2']};
    }}
    QSpinBox::up-button:hover, QDoubleSpinBox::up-button:hover,
    QSpinBox::down-button:hover, QDoubleSpinBox::down-button:hover {{
        background: {c['subtle']};
    }}
    QSpinBox::up-arrow, QDoubleSpinBox::up-arrow {{
        image: url("{up_url}");
        width: 10px;
        height: 10px;
    }}
    QSpinBox::down-arrow, QDoubleSpinBox::down-arrow {{
        image: url("{down_url}");
        width: 10px;
        height: 10px;
    }}
    QTableWidget {{
        background-color: {c['surface']};
        alternate-background-color: {c['surface_2']};
        border: none;
        border-bottom-left-radius: 13px;
        border-bottom-right-radius: 13px;
        font-size: 12.5px;
        selection-background-color: {c['sel']};
        selection-color: {c['text']};
        outline: 0;
    }}
    QTableWidget::item {{
        border-bottom: 1px solid {c['border']};
        padding: 0 12px;
    }}
    QTableWidget::item:hover {{
        background-color: {c['hover']};
    }}
    QTableWidget::item:selected {{
        background-color: {c['sel']};
        color: {c['text']};
    }}
    QHeaderView {{
        background-color: transparent;
        border: none;
    }}
    QHeaderView::section {{
        background-color: {c['surface_2']};
        color: {c['muted']};
        border: none;
        border-bottom: 1px solid {c['border']};
        padding: 10px 12px;
        font-size: 11px;
        font-weight: 700;
    }}
    QHeaderView::section:first {{
        border-top-left-radius: 12px;
    }}
    QHeaderView::section:last {{
        border-top-right-radius: 12px;
    }}
    QProgressBar {{
        background-color: {c['subtle']};
        border: none;
        border-radius: 4px;
        height: 8px;
    }}
    QProgressBar::chunk {{
        background-color: {c['accent']};
        border-radius: 4px;
    }}
    QProgressBar[tone="ok"]::chunk {{ background-color: {c['ok']}; }}
    QProgressBar[tone="warn"]::chunk {{ background-color: {c['warn']}; }}
    QProgressBar[tone="danger"]::chunk {{ background-color: {c['danger']}; }}
    QScrollArea {{
        border: none;
        background: transparent;
    }}
    QScrollArea > QWidget > QWidget {{
        background: transparent;
    }}
    QScrollBar:vertical {{
        background: transparent;
        width: 7px;
        margin: 4px 0;
    }}
    QScrollBar::handle:vertical {{
        background: {c['border_strong']};
        border-radius: 3px;
        min-height: 28px;
    }}
    QScrollBar::handle:vertical:hover {{
        background: {c['muted']};
    }}
    QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{
        height: 0;
    }}
    QScrollBar:horizontal {{
        background: transparent;
        height: 7px;
    }}
    QScrollBar::handle:horizontal {{
        background: {c['border_strong']};
        border-radius: 3px;
    }}
    QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal {{
        width: 0;
    }}
    QSlider::groove:horizontal {{
        height: 6px;
        background: {c['border_strong']};
        border-radius: 3px;
    }}
    QSlider::sub-page:horizontal {{
        background: {c['accent']};
        border-radius: 3px;
    }}
    QSlider::handle:horizontal {{
        width: 16px;
        height: 16px;
        margin: -5px 0;
        border-radius: 8px;
        background: {c['accent']};
        border: 2px solid {c['surface']};
    }}
    QSlider::handle:horizontal:hover {{
        background: {c['accent_hover']};
    }}
    """


def make_divider():
    line = QFrame()
    line.setObjectName("Divider")
    line.setFixedHeight(1)
    return line


def make_pill_badge(text, class_key):
    lbl = QLabel(text)
    lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
    if class_key == "with_mask":
        lbl.setObjectName("BadgeOk")
    elif class_key == "mask_weared_incorrect":
        lbl.setObjectName("BadgeWarn")
    else:
        lbl.setObjectName("BadgeDanger")
    return lbl


# ==================== SIGNAL BRIDGE ====================
class WorkerSignals(QObject):
    model_ready = Signal(str)
    model_error = Signal(str)
    cam_frame = Signal(object, list, float, str)
    cam_stopped = Signal(str)
    vid_frame = Signal(object, list, int, int)
    vid_finished = Signal()
    vid_error = Signal(str)
    export_progress = Signal(float, int, int)
    export_done = Signal(bool, str)


# ==================== DROPZONE KÉO THẢ ====================
class DropZoneFrame(QFrame):
    file_dropped = Signal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("DropZone")
        self.setAcceptDrops(True)

    def dragEnterEvent(self, event: QDragEnterEvent):
        if event.mimeData().hasUrls():
            event.acceptProposedAction()
            self.setProperty("dragover", True)
            self.style().unpolish(self)
            self.style().polish(self)

    def dragLeaveEvent(self, _event):
        self.setProperty("dragover", False)
        self.style().unpolish(self)
        self.style().polish(self)

    def dropEvent(self, event: QDropEvent):
        self.setProperty("dragover", False)
        self.style().unpolish(self)
        self.style().polish(self)
        urls = event.mimeData().urls()
        if urls:
            path = urls[0].toLocalFile()
            if path and os.path.isfile(path):
                self.file_dropped.emit(path)


# ==================== HỘP THOẠI CÀI ĐẶT ====================
class SettingsDialog(QDialog):
    def __init__(self, parent, settings, colors):
        super().__init__(parent)
        self.setWindowTitle("Cài đặt hệ thống")
        self.setModal(True)
        self.resize(590, 640)
        self.colors = colors
        self.result_settings = None

        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        hdr = QFrame()
        hdr.setObjectName("DialogSurface")
        hl = QHBoxLayout(hdr)
        hl.setContentsMargins(24, 20, 24, 18)
        hl.setSpacing(12)
        icon_box = QLabel()
        icon_box.setFixedSize(38, 38)
        icon_box.setAlignment(Qt.AlignmentFlag.AlignCenter)
        icon_box.setStyleSheet(
            f"background-color: {colors['accent_soft']}; border-radius: 10px;"
        )
        icon_box.setPixmap(render_svg_pixmap("settings", colors["accent"], 19))
        ht = QVBoxLayout()
        ht.setSpacing(2)
        t = QLabel("Cài đặt hệ thống")
        t.setStyleSheet("font-size: 17px; font-weight: 700;")
        sub = QLabel("Thay đổi được lưu vào settings.json và áp dụng ngay khi nhấn Lưu.")
        sub.setObjectName("Subtitle")
        ht.addWidget(t)
        ht.addWidget(sub)
        hl.addWidget(icon_box)
        hl.addLayout(ht, 1)
        root.addWidget(hdr)
        root.addWidget(make_divider())

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        body = QWidget()
        body.setObjectName("SettingsBody")
        bl = QVBoxLayout(body)
        bl.setContentsMargins(22, 18, 22, 18)
        bl.setSpacing(16)

        def make_group(title):
            wrap = QWidget()
            wl = QVBoxLayout(wrap)
            wl.setContentsMargins(0, 0, 0, 0)
            wl.setSpacing(7)
            lbl = QLabel(title.upper())
            lbl.setObjectName("SectionLabel")
            lbl.setContentsMargins(4, 0, 0, 0)
            wl.addWidget(lbl)
            card = QFrame()
            card.setObjectName("Card")
            cl = QVBoxLayout(card)
            cl.setContentsMargins(18, 4, 18, 4)
            cl.setSpacing(0)
            wl.addWidget(card)
            bl.addWidget(wrap)
            return cl

        def add_row(group_layout, title, desc, widget, is_last=False):
            row = QWidget()
            rl = QHBoxLayout(row)
            rl.setContentsMargins(0, 12, 0, 12)
            rl.setSpacing(16)
            left = QVBoxLayout()
            left.setSpacing(2)
            lt = QLabel(title)
            lt.setStyleSheet("font-size: 13px; font-weight: 600;")
            ld = QLabel(desc)
            ld.setObjectName("Subtitle")
            ld.setWordWrap(True)
            left.addWidget(lt)
            left.addWidget(ld)
            rl.addLayout(left, 1)
            rl.addWidget(widget, 0, Qt.AlignmentFlag.AlignVCenter)
            group_layout.addWidget(row)
            if not is_last:
                group_layout.addWidget(make_divider())

        # Nhóm 1: Giao diện
        g_ui = make_group("Giao diện")
        self.cb_theme = QComboBox()
        self.cb_theme.addItem("Sáng (hiện đại)", "light")
        self.cb_theme.addItem("Tối (dịu mắt)", "dark")
        self.cb_theme.setFixedWidth(200)
        add_row(g_ui, "Chế độ màu", "Chọn nền sáng tinh gọn hoặc nền tối.", self.cb_theme, is_last=True)

        # Nhóm 2: Mô hình & Camera
        g_mod = make_group("Mô hình & Camera")
        self.cb_mode = QComboBox()
        self.cb_mode.addItem("3 lớp (Đúng / Sai / Không đeo)", "3class")
        self.cb_mode.addItem("2 lớp (Đeo / Không đeo)", "2class")
        self.cb_mode.setFixedWidth(258)
        add_row(g_mod, "Mô hình phân loại", "Bản 3 lớp nhận diện thêm đeo sai cách.", self.cb_mode)

        self.sp_cam = QSpinBox()
        self.sp_cam.setRange(0, 5)
        self.sp_cam.setFixedWidth(92)
        add_row(g_mod, "Chỉ số camera", "Mặc định là 0 cho webcam tích hợp.", self.sp_cam)

        conf_wrap = QWidget()
        cwl = QHBoxLayout(conf_wrap)
        cwl.setContentsMargins(0, 0, 0, 0)
        cwl.setSpacing(10)
        self.sl_conf = QSlider(Qt.Orientation.Horizontal)
        self.sl_conf.setRange(30, 95)
        self.sl_conf.setFixedWidth(140)
        self.lbl_conf = QLabel("0.50")
        self.lbl_conf.setFixedWidth(38)
        self.lbl_conf.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        self.lbl_conf.setStyleSheet(f"font-weight: 700; color: {colors['accent']};")
        self.sl_conf.valueChanged.connect(lambda v: self.lbl_conf.setText(f"{v / 100:.2f}"))
        cwl.addWidget(self.sl_conf)
        cwl.addWidget(self.lbl_conf)
        add_row(g_mod, "Ngưỡng phát hiện mặt", "Cao hơn giúp lọc bớt nhận nhầm.", conf_wrap)

        self.sp_min_face = QSpinBox()
        self.sp_min_face.setRange(15, 180)
        self.sp_min_face.setSingleStep(5)
        self.sp_min_face.setFixedWidth(92)
        add_row(g_mod, "Cỡ mặt tối thiểu (px)", "Bỏ qua khuôn mặt quá nhỏ hoặc xa.", self.sp_min_face, is_last=True)

        # Nhóm 3: Hiển thị & Cảnh báo
        g_disp = make_group("Hiển thị & Cảnh báo")
        self.sw_mirror = ToggleSwitch(colors=colors)
        add_row(g_disp, "Lật gương webcam", "Hiển thị tự nhiên như soi gương.", self.sw_mirror)

        self.sw_vn = ToggleSwitch(colors=colors)
        add_row(g_disp, "Nhãn tiếng Việt có dấu", "Tắt để dùng nhãn tiếng Anh.", self.sw_vn)

        self.sw_beep = ToggleSwitch(colors=colors)
        add_row(g_disp, "Cảnh báo âm thanh (Beep)", "Phát tiếng bíp ngắn khi phát hiện vi phạm.", self.sw_beep)

        self.sp_beep_cd = QDoubleSpinBox()
        self.sp_beep_cd.setRange(0.5, 20.0)
        self.sp_beep_cd.setSingleStep(0.5)
        self.sp_beep_cd.setFixedWidth(92)
        add_row(g_disp, "Giãn cách cảnh báo (giây)", "Tránh phát âm thanh liên tục.", self.sp_beep_cd, is_last=True)

        # Nhóm 4: Lưu trữ
        g_save = make_group("Lưu trữ tự động")
        self.sw_autosave = ToggleSwitch(colors=colors)
        add_row(g_save, "Tự lưu ảnh vi phạm & CSV", "Lưu vào thư mục violations/.", self.sw_autosave)

        self.sp_autosave_cd = QDoubleSpinBox()
        self.sp_autosave_cd.setRange(1.0, 60.0)
        self.sp_autosave_cd.setSingleStep(0.5)
        self.sp_autosave_cd.setFixedWidth(92)
        add_row(g_save, "Giãn cách lưu tự động (giây)", "Khoảng cách giữa hai lần lưu.", self.sp_autosave_cd)

        self.sw_img_hist = ToggleSwitch(colors=colors)
        add_row(g_save, "Ghi lịch sử ảnh tĩnh", "Lưu kết quả khi phân tích tệp ảnh.", self.sw_img_hist, is_last=True)

        bl.addStretch()
        scroll.setWidget(body)
        root.addWidget(scroll, 1)

        # Footer
        root.addWidget(make_divider())
        ftr = QFrame()
        ftr.setObjectName("DialogSurface")
        fl = QHBoxLayout(ftr)
        fl.setContentsMargins(22, 13, 22, 13)
        btn_reset = QPushButton("Khôi phục mặc định")
        btn_reset.setProperty("role", "ghost")
        btn_reset.setCursor(Qt.CursorShape.PointingHandCursor)
        btn_reset.clicked.connect(lambda: self._load(DEFAULT_SETTINGS))
        btn_cancel = QPushButton("Hủy")
        btn_cancel.setProperty("role", "secondary")
        btn_cancel.setCursor(Qt.CursorShape.PointingHandCursor)
        btn_cancel.clicked.connect(self.reject)
        btn_save = QPushButton("Lưu cài đặt")
        btn_save.setProperty("role", "primary")
        btn_save.setCursor(Qt.CursorShape.PointingHandCursor)
        btn_save.clicked.connect(self._apply)
        fl.addWidget(btn_reset)
        fl.addStretch()
        fl.addWidget(btn_cancel)
        fl.addSpacing(8)
        fl.addWidget(btn_save)
        root.addWidget(ftr)

        self._load(settings)

    def _load(self, s):
        self.cb_theme.setCurrentIndex(0 if s.get("theme", "light") == "light" else 1)
        self.cb_mode.setCurrentIndex(0 if s.get("mode", "3class") == "3class" else 1)
        self.sp_cam.setValue(int(s.get("camera_index", 0)))
        conf = int(round(float(s.get("face_conf", 0.5)) * 100))
        self.sl_conf.setValue(conf)
        self.lbl_conf.setText(f"{conf / 100:.2f}")
        self.sp_min_face.setValue(int(s.get("min_face", 20)))
        self.sw_mirror.setChecked(bool(s.get("mirror", True)))
        self.sw_vn.setChecked(bool(s.get("show_vn_label", True)))
        self.sw_beep.setChecked(bool(s.get("beep_enabled", True)))
        self.sp_beep_cd.setValue(float(s.get("beep_cooldown", 2.5)))
        self.sw_autosave.setChecked(bool(s.get("autosave_enabled", True)))
        self.sp_autosave_cd.setValue(float(s.get("autosave_cooldown", 4.0)))
        self.sw_img_hist.setChecked(bool(s.get("save_image_history", False)))

    def _apply(self):
        self.result_settings = {
            "theme": self.cb_theme.currentData(),
            "mode": self.cb_mode.currentData(),
            "camera_index": int(self.sp_cam.value()),
            "face_conf": round(self.sl_conf.value() / 100.0, 2),
            "min_face": int(self.sp_min_face.value()),
            "mirror": bool(self.sw_mirror.isChecked()),
            "show_vn_label": bool(self.sw_vn.isChecked()),
            "beep_enabled": bool(self.sw_beep.isChecked()),
            "beep_cooldown": float(self.sp_beep_cd.value()),
            "autosave_enabled": bool(self.sw_autosave.isChecked()),
            "autosave_cooldown": float(self.sp_autosave_cd.value()),
            "save_image_history": bool(self.sw_img_hist.isChecked()),
        }
        self.accept()


# ==================== CỬA SỔ CHÍNH ====================
class MaskDetectorWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Nhận diện Khẩu trang")
        self.resize(1260, 800)
        self.setMinimumSize(1020, 660)

        icon_path = os.path.join(BASE_DIR, "app_icon.ico")
        if os.path.exists(icon_path):
            self.setWindowIcon(QIcon(icon_path))

        ensure_dirs()
        self.settings = load_settings()
        self.colors, qss = build_qss(self.settings.get("theme", "light"))
        self.setStyleSheet(qss)

        self.engine = MaskDetectorEngine()
        self.signals = WorkerSignals()
        self.signals.model_ready.connect(self._on_model_ready)
        self.signals.model_error.connect(self._on_model_error)
        self.signals.cam_frame.connect(self._on_cam_frame)
        self.signals.cam_stopped.connect(self._on_cam_stopped)
        self.signals.vid_frame.connect(self._on_vid_frame)
        self.signals.vid_finished.connect(self._on_vid_finished)
        self.signals.vid_error.connect(self._on_vid_error)
        self.signals.export_progress.connect(self._on_export_progress)
        self.signals.export_done.connect(self._on_export_done)

        self.model_loading = False
        self.cam_running = False
        self.cam_stop = threading.Event()
        self.last_cam_bgr = None
        self.last_cam_results = []
        self.last_beep_t = 0.0
        self.last_save_t = 0.0
        self._current_status = ("Đang nạp...", "warn")

        self.media_kind = None
        self.last_img_bgr = None
        self.last_img_path = ""
        self.vid_path = ""
        self.vid_running = False
        self.vid_paused = False
        self.vid_stop = threading.Event()
        self.vid_exporting = False
        self.last_media_bgr = None
        self.last_media_results = []

        self.history_rows = []
        self.shown_history_rows = []
        self.selected_history_path = ""
        self.hist_filter = "all"
        self.active_plot_file = "plot_3class.png"

        # Danh sách widget cần đồng bộ màu khi đổi theme
        self._shadows = []
        self._themed_buttons = []
        self._kpi_icon_boxes = []
        self._stat_accent_bars = []
        self._stat_value_labels = []
        self._kpi_value_labels = []
        self._toggles = []

        central = QWidget()
        central.setObjectName("RootPage")
        self.setCentralWidget(central)
        main_layout = QVBoxLayout(central)
        main_layout.setContentsMargins(0, 0, 0, 0)
        main_layout.setSpacing(0)

        self._build_topbar(main_layout)
        self.stack = QStackedWidget()
        main_layout.addWidget(self.stack, 1)

        self.stack.addWidget(self._build_live_page())
        self.stack.addWidget(self._build_media_page())
        self.stack.addWidget(self._build_history_page())
        self.stack.addWidget(self._build_model_page())

        QShortcut(QKeySequence("Ctrl+,"), self, activated=self.open_settings)
        QShortcut(QKeySequence("Ctrl+O"), self, activated=self.pick_image)
        QShortcut(QKeySequence("Ctrl+H"), self, activated=lambda: self.switch_page(2))
        QShortcut(QKeySequence("Space"), self, activated=self._shortcut_space)
        QShortcut(QKeySequence("C"), self, activated=self._shortcut_capture)

        self._toast_timer = QTimer(self)
        self._toast_timer.setSingleShot(True)
        self._toast_timer.timeout.connect(self._hide_toast)
        self.toast_lbl = QLabel("", self)
        self.toast_lbl.hide()

        self._set_status("Đang nạp...", "warn")
        self._refresh_theme_visuals()
        self._refresh_recent_violations()
        self.switch_page(0)
        QTimer.singleShot(120, lambda: self.ensure_model_async(self.settings["mode"]))

    def _add_shadow(self, widget, blur=18, y=3):
        eff = make_shadow(widget, self.colors["dark"], blur=blur, y=y)
        self._shadows.append(eff)
        return eff

    def _register_btn_icon(self, btn, icon_key, color_key="text", size=15):
        self._themed_buttons.append((btn, icon_key, color_key, size))
        btn.setIcon(QIcon(render_svg_pixmap(icon_key, self.colors.get(color_key, color_key), size)))
        btn.setIconSize(QSize(size, size))

    def _shortcut_space(self):
        if self.stack.currentIndex() == 0:
            self.toggle_webcam()
        elif self.stack.currentIndex() == 1 and self.vid_running:
            self.toggle_pause_video()

    def _shortcut_capture(self):
        if self.stack.currentIndex() == 0 and self.cam_running:
            self.capture_webcam()

    # ==================== TOP BAR ====================
    def _build_topbar(self, parent_layout):
        bar = QFrame()
        bar.setObjectName("TopBar")
        bar.setFixedHeight(64)
        hl = QHBoxLayout(bar)
        hl.setContentsMargins(24, 0, 24, 0)
        hl.setSpacing(14)

        # Brand
        brand_w = QWidget()
        bl = QHBoxLayout(brand_w)
        bl.setContentsMargins(0, 0, 0, 0)
        bl.setSpacing(11)
        self.logo_box = QLabel()
        self.logo_box.setFixedSize(36, 36)
        self.logo_box.setAlignment(Qt.AlignmentFlag.AlignCenter)
        title_box = QVBoxLayout()
        title_box.setSpacing(1)
        title = QLabel("MaskVision")
        title.setStyleSheet("font-size: 14.5px; font-weight: 700;")
        sub = QLabel("Nhận diện khẩu trang · Đồ án")
        sub.setObjectName("Subtitle")
        sub.setStyleSheet("font-size: 11px;")
        title_box.addWidget(title)
        title_box.addWidget(sub)
        bl.addWidget(self.logo_box)
        bl.addLayout(title_box)
        bl.addStretch()
        hl.addWidget(brand_w, 1)

        # Center navigation (dùng && để hiển thị ký tự & thật trong Qt!)
        nav_track = QFrame()
        nav_track.setObjectName("NavTrack")
        nl = QHBoxLayout(nav_track)
        nl.setContentsMargins(4, 4, 4, 4)
        nl.setSpacing(3)

        self.nav_group = QButtonGroup(self)
        self.nav_group.setExclusive(True)
        self.nav_btns = []
        for idx, (label, icon_key) in enumerate([
            ("Giám sát", "video"),
            ("Ảnh && Video", "image"),
            ("Lịch sử", "history"),
            ("Mô hình", "chart"),
        ]):
            btn = QPushButton(f"  {label}")
            btn.setProperty("role", "nav")
            btn.setCheckable(True)
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            btn.clicked.connect(lambda _c, i=idx: self.switch_page(i))
            self.nav_group.addButton(btn, idx)
            nl.addWidget(btn)
            self.nav_btns.append((btn, icon_key))
        hl.addWidget(nav_track, 0)

        # Right status, theme toggle, settings
        right_w = QWidget()
        rl = QHBoxLayout(right_w)
        rl.setContentsMargins(0, 0, 0, 0)
        rl.setSpacing(8)
        rl.addStretch()

        pill = QFrame()
        pill.setObjectName("StatusPill")
        pill.setFixedHeight(32)
        pl = QHBoxLayout(pill)
        pl.setContentsMargins(11, 0, 12, 0)
        pl.setSpacing(7)
        self.status_dot = QLabel()
        self.status_dot.setFixedSize(8, 8)
        self.status_text = QLabel("Đang nạp...")
        self.status_text.setStyleSheet("font-size: 12px; font-weight: 600;")
        pl.addWidget(self.status_dot)
        pl.addWidget(self.status_text)
        rl.addWidget(pill)

        self.btn_theme_toggle = QPushButton()
        self.btn_theme_toggle.setProperty("role", "icon_btn")
        self.btn_theme_toggle.setFixedSize(34, 34)
        self.btn_theme_toggle.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_theme_toggle.setToolTip("Chuyển nhanh giao diện Sáng / Tối")
        self.btn_theme_toggle.clicked.connect(self.quick_toggle_theme)
        rl.addWidget(self.btn_theme_toggle)

        self.btn_settings = QPushButton("  Cài đặt")
        self.btn_settings.setProperty("role", "secondary")
        self.btn_settings.setFixedHeight(34)
        self.btn_settings.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_settings.clicked.connect(self.open_settings)
        self._register_btn_icon(self.btn_settings, "settings", "text", 15)
        rl.addWidget(self.btn_settings)

        hl.addWidget(right_w, 1)
        parent_layout.addWidget(bar)

    def _refresh_theme_visuals(self):
        c = self.colors
        # Logo badge với gradient chéo hiện đại
        self.logo_box.setStyleSheet(
            f"background: qlineargradient(x1:0, y1:0, x2:1, y2:1, stop:0 {c['accent']}, stop:1 #7C3AED);"
            "border-radius: 10px;"
        )
        self.logo_box.setPixmap(render_svg_pixmap("logo", "#FFFFFF", 20))

        # Nav icons
        for btn, key in self.nav_btns:
            col = c["accent"] if btn.isChecked() else c["muted"]
            btn.setIcon(QIcon(render_svg_pixmap(key, col, 15)))
            btn.setIconSize(QSize(15, 15))

        # Theme quick toggle button
        t_icon = "sun" if c["dark"] else "moon"
        self.btn_theme_toggle.setIcon(QIcon(render_svg_pixmap(t_icon, c["text"], 16)))
        self.btn_theme_toggle.setIconSize(QSize(16, 16))

        # Registered themed buttons
        for btn, icon_key, color_key, size in self._themed_buttons:
            col = c.get(color_key, color_key)
            btn.setIcon(QIcon(render_svg_pixmap(icon_key, col, size)))
            btn.setIconSize(QSize(size, size))

        # Status dot
        txt, tone = self._current_status
        self._set_status(txt, tone)

        # Shadows
        alpha = 95 if c["dark"] else 18
        for eff in self._shadows:
            eff.setColor(QColor(0, 0, 0, alpha))

        # Toggles
        for sw in self._toggles:
            sw.set_colors(c)

        # Live buttons & icons
        if hasattr(self, "btn_live_toggle"):
            if self.cam_running:
                self.btn_live_toggle.setIcon(QIcon(render_svg_pixmap("stop", "#FFFFFF", 13)))
            else:
                self.btn_live_toggle.setIcon(QIcon(render_svg_pixmap("play", "#FFFFFF", 13)))
            self.btn_live_toggle.setIconSize(QSize(13, 13))
        if hasattr(self, "btn_hero_start"):
            self.btn_hero_start.setIcon(QIcon(render_svg_pixmap("play", "#FFFFFF", 14)))
            self.btn_hero_start.setIconSize(QSize(14, 14))
        if hasattr(self, "empty_cam_icon"):
            self.empty_cam_icon.setStyleSheet(
                "background-color: rgba(99, 102, 241, 38);"
                "border: 1px solid rgba(129, 140, 248, 95);"
                "border-radius: 18px;"
            )
            self.empty_cam_icon.setPixmap(render_svg_pixmap("video", "#A5B4FC", 28))
        if hasattr(self, "drop_icon"):
            self.drop_icon.setStyleSheet(
                f"background-color: {c['accent_soft']}; border: 1px solid {c['border']}; border-radius: 18px;"
            )
            self.drop_icon.setPixmap(render_svg_pixmap("upload", c["accent"], 28))
        if hasattr(self, "hist_prev_empty_icon"):
            self.hist_prev_empty_icon.setStyleSheet(
                f"background-color: {c['subtle']}; border-radius: 12px;"
            )
            self.hist_prev_empty_icon.setPixmap(render_svg_pixmap("image", c["dim"], 24))
        if hasattr(self, "search_action"):
            self.search_action.setIcon(QIcon(render_svg_pixmap("search", c["dim"], 14)))

        # Stat tiles & KPI icons
        for bar, tone in self._stat_accent_bars:
            bar.setStyleSheet(f"background-color: {c[tone] if tone else c['accent']}; border-radius: 2px;")
        for val_lbl, tone in self._stat_value_labels:
            val_lbl.setStyleSheet(
                f"font-size: 22px; font-weight: 700; color: {c[tone] if tone else c['text']};"
            )
        for box, icon_key, tone in self._kpi_icon_boxes:
            bg = c[f"{tone}_bg"] if tone else c["accent_soft"]
            fg = c[tone] if tone else c["accent"]
            box.setStyleSheet(f"background-color: {bg}; border-radius: 10px;")
            box.setPixmap(render_svg_pixmap(icon_key, fg, 18))
        for val_lbl, tone in self._kpi_value_labels:
            val_lbl.setStyleSheet(
                f"font-size: 26px; font-weight: 700; color: {c[tone] if tone else c['text']};"
            )

    def _set_status(self, text, tone="warn"):
        self._current_status = (text, tone)
        col = self.colors.get(tone, self.colors["warn"])
        self.status_dot.setStyleSheet(f"background-color: {col}; border-radius: 4px;")
        self.status_text.setText(text)

    def quick_toggle_theme(self):
        new_theme = "light" if self.settings.get("theme", "light") == "dark" else "dark"
        updated = dict(self.settings)
        updated["theme"] = new_theme
        self.settings = save_settings(updated)
        self._apply_theme(new_theme)
        self.show_toast("Đã chuyển sang chế độ tối." if new_theme == "dark" else "Đã chuyển sang chế độ sáng.")

    def _apply_theme(self, theme):
        self.colors, qss = build_qss(theme)
        self.setStyleSheet(qss)
        self._refresh_theme_visuals()
        self._refresh_recent_violations()
        if self.last_media_results:
            self._render_media_details(self.last_media_results)
        if self.stack.currentIndex() == 2:
            self.refresh_history()
        elif self.stack.currentIndex() == 3:
            self.refresh_model_page()

    def switch_page(self, idx):
        self.stack.setCurrentIndex(idx)
        self.nav_btns[idx][0].setChecked(True)
        for btn, key in self.nav_btns:
            col = self.colors["accent"] if btn.isChecked() else self.colors["muted"]
            btn.setIcon(QIcon(render_svg_pixmap(key, col, 15)))
        if idx == 0:
            self._refresh_recent_violations()
        elif idx == 2:
            self.refresh_history()
        elif idx == 3:
            self.refresh_model_page()

    # ==================== TRANG 1: GIÁM SÁT WEBCAM ====================
    def _build_live_page(self):
        page = QWidget()
        root = QHBoxLayout(page)
        root.setContentsMargins(24, 20, 24, 22)
        root.setSpacing(18)

        # ---- Left: Dark Viewfinder Stage ----
        stage = QFrame()
        stage.setObjectName("DarkStage")
        self._add_shadow(stage, blur=26, y=6)
        stage_lay = QVBoxLayout(stage)
        stage_lay.setContentsMargins(0, 0, 0, 0)
        stage_lay.setSpacing(0)

        self.live_stage_stack = QStackedWidget()
        stage_lay.addWidget(self.live_stage_stack, 1)

        # Empty state with reticle + dark sleek aesthetic
        empty = ViewfinderEmptyWidget()
        el = QVBoxLayout(empty)
        el.setAlignment(Qt.AlignmentFlag.AlignCenter)
        el.setSpacing(10)

        self.empty_cam_icon = QLabel()
        self.empty_cam_icon.setFixedSize(64, 64)
        self.empty_cam_icon.setAlignment(Qt.AlignmentFlag.AlignCenter)

        eh = QLabel("Sẵn sàng giám sát")
        eh.setStyleSheet("font-size: 20px; font-weight: 700; color: #F8FAFC;")

        self.live_empty_sub = QLabel("Mô hình AI đang nạp nền. Nhấn bắt đầu để mở luồng camera trực tiếp.")
        self.live_empty_sub.setStyleSheet("font-size: 12.5px; color: #94A3B8;")
        self.live_empty_sub.setAlignment(Qt.AlignmentFlag.AlignCenter)

        self.btn_hero_start = QPushButton("  Bắt đầu camera")
        self.btn_hero_start.setProperty("role", "primary")
        self.btn_hero_start.setFixedHeight(42)
        self.btn_hero_start.setMinimumWidth(190)
        self.btn_hero_start.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_hero_start.clicked.connect(self.toggle_webcam)

        hint = QLabel("Phím tắt: Space bắt đầu/dừng  ·  C chụp ảnh nhanh")
        hint.setStyleSheet("font-size: 11px; color: #64748B;")

        el.addWidget(self.empty_cam_icon, 0, Qt.AlignmentFlag.AlignCenter)
        el.addSpacing(4)
        el.addWidget(eh, 0, Qt.AlignmentFlag.AlignCenter)
        el.addWidget(self.live_empty_sub, 0, Qt.AlignmentFlag.AlignCenter)
        el.addSpacing(12)
        el.addWidget(self.btn_hero_start, 0, Qt.AlignmentFlag.AlignCenter)
        el.addSpacing(4)
        el.addWidget(hint, 0, Qt.AlignmentFlag.AlignCenter)
        self.live_stage_stack.addWidget(empty)

        # Live camera feed with top status overlay bar
        feed_wrap = QWidget()
        fl = QVBoxLayout(feed_wrap)
        fl.setContentsMargins(12, 12, 12, 12)
        fl.setSpacing(8)

        overlay_row = QHBoxLayout()
        overlay_row.setContentsMargins(2, 0, 2, 0)
        live_pill = QFrame()
        live_pill.setObjectName("LiveOverlayPill")
        live_pill.setFixedHeight(26)
        lpl = QHBoxLayout(live_pill)
        lpl.setContentsMargins(10, 0, 11, 0)
        lpl.setSpacing(6)
        red_dot = QLabel()
        red_dot.setFixedSize(7, 7)
        red_dot.setStyleSheet("background-color: #F43F5E; border-radius: 3px;")
        live_txt = QLabel("TRỰC TIẾP")
        live_txt.setStyleSheet("color: #F8FAFC; font-size: 11px; font-weight: 700; letter-spacing: 0.6px;")
        lpl.addWidget(red_dot)
        lpl.addWidget(live_txt)

        self.live_cam_meta = QFrame()
        self.live_cam_meta.setObjectName("LiveOverlayPill")
        self.live_cam_meta.setFixedHeight(26)
        cml = QHBoxLayout(self.live_cam_meta)
        cml.setContentsMargins(10, 0, 10, 0)
        self.lbl_overlay_meta = QLabel("Camera 0 · 3 lớp")
        self.lbl_overlay_meta.setStyleSheet("color: #CBD5E1; font-size: 11px; font-weight: 600;")
        cml.addWidget(self.lbl_overlay_meta)

        overlay_row.addWidget(live_pill)
        overlay_row.addStretch()
        overlay_row.addWidget(self.live_cam_meta)
        fl.addLayout(overlay_row)

        self.live_img_lbl = QLabel()
        self.live_img_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        fl.addWidget(self.live_img_lbl, 1)
        self.live_stage_stack.addWidget(feed_wrap)

        root.addWidget(stage, 1)

        # ---- Right: Telemetry & Quick Control Panel ----
        side = QWidget()
        side.setFixedWidth(306)
        sl = QVBoxLayout(side)
        sl.setContentsMargins(0, 0, 0, 0)
        sl.setSpacing(14)

        # Card 1: Real-time stats 2x2
        stat_card = QFrame()
        stat_card.setObjectName("Card")
        self._add_shadow(stat_card, blur=16, y=2)
        sc_lay = QVBoxLayout(stat_card)
        sc_lay.setContentsMargins(15, 12, 15, 13)
        sc_lay.setSpacing(10)

        sh = QHBoxLayout()
        st = QLabel("Thống kê trực tiếp")
        st.setObjectName("CardTitle")
        self.lbl_live_total = QLabel("0 khuôn mặt")
        self.lbl_live_total.setObjectName("Chip")
        sh.addWidget(st)
        sh.addStretch()
        sh.addWidget(self.lbl_live_total)
        sc_lay.addLayout(sh)

        grid = QGridLayout()
        grid.setSpacing(8)
        self.lbl_m_ok = self._make_stat_tile("Đeo đúng", "ok", "0")
        self.lbl_m_inc = self._make_stat_tile("Đeo sai", "warn", "0")
        self.lbl_m_no = self._make_stat_tile("Không đeo", "danger", "0")
        self.lbl_m_fps = self._make_stat_tile("Tốc độ FPS", None, "--")
        grid.addWidget(self.lbl_m_ok[0], 0, 0)
        grid.addWidget(self.lbl_m_inc[0], 0, 1)
        grid.addWidget(self.lbl_m_no[0], 1, 0)
        grid.addWidget(self.lbl_m_fps[0], 1, 1)
        sc_lay.addLayout(grid)
        sl.addWidget(stat_card)

        # Card 2: Quick controls
        ctrl_card = QFrame()
        ctrl_card.setObjectName("Card")
        self._add_shadow(ctrl_card, blur=16, y=2)
        cc_lay = QVBoxLayout(ctrl_card)
        cc_lay.setContentsMargins(15, 12, 15, 13)
        cc_lay.setSpacing(10)

        ct = QLabel("Điều khiển nhanh")
        ct.setObjectName("CardTitle")
        cc_lay.addWidget(ct)

        btn_row = QHBoxLayout()
        btn_row.setSpacing(8)
        self.btn_live_toggle = QPushButton("  Bắt đầu")
        self.btn_live_toggle.setProperty("role", "primary")
        self.btn_live_toggle.setFixedHeight(38)
        self.btn_live_toggle.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_live_toggle.clicked.connect(self.toggle_webcam)

        self.btn_live_capture = QPushButton("  Chụp")
        self.btn_live_capture.setProperty("role", "secondary")
        self.btn_live_capture.setFixedHeight(38)
        self.btn_live_capture.setEnabled(False)
        self.btn_live_capture.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_live_capture.clicked.connect(self.capture_webcam)
        self._register_btn_icon(self.btn_live_capture, "camera", "text", 14)

        btn_row.addWidget(self.btn_live_toggle, 3)
        btn_row.addWidget(self.btn_live_capture, 2)
        cc_lay.addLayout(btn_row)

        cc_lay.addWidget(make_divider())

        # Quick model switcher
        mode_row = QHBoxLayout()
        ml = QLabel("Mô hình")
        ml.setObjectName("Subtitle")
        mode_row.addWidget(ml)
        mode_row.addStretch()

        m_track = QFrame()
        m_track.setObjectName("NavTrack")
        m_track.setFixedHeight(32)
        mtl = QHBoxLayout(m_track)
        mtl.setContentsMargins(3, 3, 3, 3)
        mtl.setSpacing(2)
        self.quick_mode_group = QButtonGroup(self)
        self.quick_mode_group.setExclusive(True)
        self.btn_qmode_3 = QPushButton("3 lớp")
        self.btn_qmode_2 = QPushButton("2 lớp")
        for b, mode_key in ((self.btn_qmode_3, "3class"), (self.btn_qmode_2, "2class")):
            b.setProperty("role", "pill")
            b.setProperty("compact", True)
            b.setCheckable(True)
            b.setFixedHeight(24)
            b.setMinimumWidth(58)
            b.setCursor(Qt.CursorShape.PointingHandCursor)
            b.setChecked(self.settings["mode"] == mode_key)
            b.clicked.connect(lambda _c, m=mode_key: self._quick_switch_mode(m))
            self.quick_mode_group.addButton(b)
            mtl.addWidget(b)
        mode_row.addWidget(m_track)
        cc_lay.addLayout(mode_row)

        # Quick toggles
        def add_quick_toggle(label_txt, init_val, slot):
            r = QHBoxLayout()
            l = QLabel(label_txt)
            l.setObjectName("Subtitle")
            sw = ToggleSwitch(checked=init_val, colors=self.colors)
            sw.toggled.connect(slot)
            self._toggles.append(sw)
            r.addWidget(l)
            r.addStretch()
            r.addWidget(sw)
            cc_lay.addLayout(r)
            return sw

        self.qsw_mirror = add_quick_toggle(
            "Lật gương camera", bool(self.settings["mirror"]), self._on_quick_mirror
        )
        self.qsw_beep = add_quick_toggle(
            "Cảnh báo âm thanh", bool(self.settings["beep_enabled"]), self._on_quick_beep
        )
        self.qsw_autosave = add_quick_toggle(
            "Tự lưu vi phạm", bool(self.settings["autosave_enabled"]), self._on_quick_autosave
        )
        sl.addWidget(ctrl_card)

        # Card 3: Recent violations mini feed
        rec_card = QFrame()
        rec_card.setObjectName("Card")
        self._add_shadow(rec_card, blur=16, y=2)
        rc_lay = QVBoxLayout(rec_card)
        rc_lay.setContentsMargins(15, 11, 15, 11)
        rc_lay.setSpacing(7)

        rh_w = QWidget()
        rh_w.setFixedHeight(24)
        rh = QHBoxLayout(rh_w)
        rh.setContentsMargins(0, 0, 0, 0)
        rt = QLabel("Ghi nhận gần đây")
        rt.setObjectName("CardTitle")
        btn_all = QPushButton("Xem tất cả")
        btn_all.setProperty("role", "link")
        btn_all.setCursor(Qt.CursorShape.PointingHandCursor)
        btn_all.clicked.connect(lambda: self.switch_page(2))
        rh.addWidget(rt)
        rh.addStretch()
        rh.addWidget(btn_all)
        rc_lay.addWidget(rh_w)

        rec_scroll = QScrollArea()
        rec_scroll.setWidgetResizable(True)
        rec_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        rec_body = QWidget()
        self.recent_container = QVBoxLayout(rec_body)
        self.recent_container.setContentsMargins(0, 0, 2, 0)
        self.recent_container.setSpacing(6)
        self.recent_container.addStretch()
        rec_scroll.setWidget(rec_body)
        rc_lay.addWidget(rec_scroll, 1)
        sl.addWidget(rec_card, 1)

        root.addWidget(side)
        return page

    def _make_stat_tile(self, title, tone, init_val="0"):
        tile = QFrame()
        tile.setObjectName("StatTile")
        tl = QVBoxLayout(tile)
        tl.setContentsMargins(12, 10, 12, 10)
        tl.setSpacing(4)

        top = QHBoxLayout()
        top.setSpacing(6)
        bar = QFrame()
        bar.setFixedSize(4, 12)
        top.addWidget(bar)
        lbl = QLabel(title)
        lbl.setStyleSheet("font-size: 11.5px; font-weight: 500;")
        lbl.setObjectName("Subtitle")
        top.addWidget(lbl)
        top.addStretch()

        val = QLabel(init_val)
        tl.addLayout(top)
        tl.addWidget(val)

        self._stat_accent_bars.append((bar, tone))
        self._stat_value_labels.append((val, tone))
        return tile, val

    def _quick_switch_mode(self, mode):
        if self.settings["mode"] == mode:
            return
        updated = dict(self.settings)
        updated["mode"] = mode
        self.settings = save_settings(updated)
        self.ensure_model_async(mode)
        self._update_overlay_meta()

    def _on_quick_mirror(self, val):
        self.settings = save_settings({**self.settings, "mirror": bool(val)})

    def _on_quick_beep(self, val):
        self.settings = save_settings({**self.settings, "beep_enabled": bool(val)})

    def _on_quick_autosave(self, val):
        self.settings = save_settings({**self.settings, "autosave_enabled": bool(val)})

    def _update_overlay_meta(self):
        lbl = "3 lớp" if self.settings["mode"] == "3class" else "2 lớp"
        cam_i = int(self.settings["camera_index"])
        if hasattr(self, "lbl_overlay_meta"):
            self.lbl_overlay_meta.setText(f"Camera {cam_i} · {lbl}")

    def _refresh_recent_violations(self):
        if not hasattr(self, "recent_container"):
            return
        while self.recent_container.count() > 1:
            it = self.recent_container.takeAt(0)
            if it.widget():
                it.widget().deleteLater()

        rows = load_history()[:3]
        if not rows:
            empty_lbl = QLabel("Chưa có vi phạm nào được ghi nhận.")
            empty_lbl.setObjectName("Subtitle")
            empty_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
            empty_lbl.setContentsMargins(0, 14, 0, 14)
            self.recent_container.insertWidget(0, empty_lbl)
            return

        for idx, r in enumerate(rows):
            item = QFrame()
            item.setObjectName("RecentItem")
            item.setFixedHeight(46)
            item.setCursor(Qt.CursorShape.PointingHandCursor)
            il = QHBoxLayout(item)
            il.setContentsMargins(7, 5, 10, 5)
            il.setSpacing(10)

            thumb = QLabel()
            thumb.setFixedSize(34, 34)
            thumb.setAlignment(Qt.AlignmentFlag.AlignCenter)
            path = resolve_history_image(r.get("image_path", ""))
            loaded = False
            if path:
                bgr = read_image_unicode(path)
                if bgr is not None:
                    thumb.setPixmap(bgr_to_rounded_thumb(bgr, size=34, radius=7))
                    loaded = True
            if not loaded:
                thumb.setStyleSheet(f"background-color: {self.colors['subtle']}; border-radius: 7px;")
                thumb.setPixmap(render_svg_pixmap("image", self.colors["dim"], 15))

            info = QVBoxLayout()
            info.setSpacing(1)
            l_key = r.get("label_key", "")
            l_txt = r.get("label_vi", "Vi phạm")
            tone = "ok" if l_key == "with_mask" else ("warn" if l_key == "mask_weared_incorrect" else "danger")
            t1 = QLabel(f"{l_txt} · {r.get('confidence', '')}")
            t1.setStyleSheet(f"font-size: 12px; font-weight: 600; color: {self.colors[tone]};")
            ts = r.get("timestamp", "")
            t2 = QLabel(ts[-8:] if len(ts) >= 8 else ts)
            t2.setObjectName("DimText")
            info.addWidget(t1)
            info.addWidget(t2)

            il.addWidget(thumb)
            il.addLayout(info, 1)
            item.mousePressEvent = lambda _e: self.switch_page(2)
            self.recent_container.insertWidget(idx, item)

    # ==================== TRANG 2: ẢNH & VIDEO ====================
    def _build_media_page(self):
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(24, 20, 24, 22)
        layout.setSpacing(16)

        hdr = QHBoxLayout()
        tl = QVBoxLayout()
        tl.setSpacing(2)
        t = QLabel("Ảnh & Video")
        t.setObjectName("PageTitle")
        sub = QLabel("Phân tích tệp ảnh tĩnh hoặc phát video có gắn nhãn trực tiếp.")
        sub.setObjectName("Subtitle")
        tl.addWidget(t)
        tl.addWidget(sub)
        hdr.addLayout(tl, 1)

        b_img = QPushButton("  Chọn ảnh")
        b_img.setProperty("role", "secondary")
        b_img.setCursor(Qt.CursorShape.PointingHandCursor)
        b_img.clicked.connect(self.pick_image)
        self._register_btn_icon(b_img, "image", "text", 15)

        b_vid = QPushButton("  Chọn video")
        b_vid.setProperty("role", "secondary")
        b_vid.setCursor(Qt.CursorShape.PointingHandCursor)
        b_vid.clicked.connect(self.pick_video)
        self._register_btn_icon(b_vid, "video", "text", 15)

        hdr.addWidget(b_img)
        hdr.addSpacing(8)
        hdr.addWidget(b_vid)
        layout.addLayout(hdr)

        self.media_stack = QStackedWidget()
        layout.addWidget(self.media_stack, 1)

        # Dropzone
        dz = DropZoneFrame()
        dz.file_dropped.connect(self._on_file_dropped)
        dl = QVBoxLayout(dz)
        dl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        dl.setSpacing(11)

        self.drop_icon = QLabel()
        self.drop_icon.setFixedSize(68, 68)
        self.drop_icon.setAlignment(Qt.AlignmentFlag.AlignCenter)

        dh = QLabel("Kéo thả ảnh hoặc video vào đây")
        dh.setObjectName("HeroTitle")
        dp = QLabel("Hoặc chọn trực tiếp tệp từ máy tính để bắt đầu phân tích.")
        dp.setObjectName("Subtitle")

        fmt_row = QHBoxLayout()
        fmt_row.setSpacing(6)
        fmt_row.addStretch()
        for ext in ("JPG", "PNG", "WEBP", "MP4", "AVI", "MOV", "MKV"):
            fc = QLabel(ext)
            fc.setObjectName("FormatChip")
            fmt_row.addWidget(fc)
        fmt_row.addStretch()

        btn_row = QHBoxLayout()
        btn_row.setSpacing(10)
        bi2 = QPushButton("  Mở ảnh từ máy")
        bi2.setProperty("role", "primary")
        bi2.setFixedHeight(40)
        bi2.setMinimumWidth(164)
        bi2.setCursor(Qt.CursorShape.PointingHandCursor)
        bi2.clicked.connect(self.pick_image)
        self._register_btn_icon(bi2, "image", "#FFFFFF", 15)

        bv2 = QPushButton("  Mở video từ máy")
        bv2.setProperty("role", "secondary")
        bv2.setFixedHeight(40)
        bv2.setMinimumWidth(164)
        bv2.setCursor(Qt.CursorShape.PointingHandCursor)
        bv2.clicked.connect(self.pick_video)
        self._register_btn_icon(bv2, "video", "text", 15)

        btn_row.addStretch()
        btn_row.addWidget(bi2)
        btn_row.addWidget(bv2)
        btn_row.addStretch()

        dl.addWidget(self.drop_icon, 0, Qt.AlignmentFlag.AlignCenter)
        dl.addSpacing(4)
        dl.addWidget(dh, 0, Qt.AlignmentFlag.AlignCenter)
        dl.addWidget(dp, 0, Qt.AlignmentFlag.AlignCenter)
        dl.addLayout(fmt_row)
        dl.addSpacing(10)
        dl.addLayout(btn_row)
        self.media_stack.addWidget(dz)

        # Workspace
        ws = QWidget()
        wl = QHBoxLayout(ws)
        wl.setContentsMargins(0, 0, 0, 0)
        wl.setSpacing(16)

        left = QVBoxLayout()
        left.setSpacing(12)
        media_card = QFrame()
        media_card.setObjectName("DarkStage")
        self._add_shadow(media_card, blur=20, y=4)
        mcl = QVBoxLayout(media_card)
        mcl.setContentsMargins(10, 10, 10, 10)
        self.media_img_lbl = QLabel()
        self.media_img_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        mcl.addWidget(self.media_img_lbl, 1)
        left.addWidget(media_card, 1)

        mbar = QFrame()
        mbar.setObjectName("ControlBar")
        mbar.setFixedHeight(56)
        self._add_shadow(mbar, blur=12, y=2)
        ml = QHBoxLayout(mbar)
        ml.setContentsMargins(14, 0, 14, 0)
        ml.setSpacing(8)
        self.lbl_media_name = QLabel("tep.jpg")
        self.lbl_media_name.setObjectName("Chip")
        ml.addWidget(self.lbl_media_name)
        ml.addStretch()

        self.btn_save_img = QPushButton("  Lưu ảnh kết quả")
        self.btn_save_img.setProperty("role", "primary")
        self.btn_save_img.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_save_img.clicked.connect(self.save_detected_image)
        self._register_btn_icon(self.btn_save_img, "download", "#FFFFFF", 14)
        ml.addWidget(self.btn_save_img)

        self.vid_prog = QProgressBar()
        self.vid_prog.setFixedWidth(140)
        self.vid_prog.setTextVisible(False)
        self.lbl_vid_prog = QLabel("0 / 0")
        self.lbl_vid_prog.setObjectName("Subtitle")
        self.btn_vid_pause = QPushButton("Tạm dừng")
        self.btn_vid_pause.setProperty("role", "secondary")
        self.btn_vid_pause.clicked.connect(self.toggle_pause_video)
        self.btn_vid_stop = QPushButton("Dừng")
        self.btn_vid_stop.setProperty("role", "secondary")
        self.btn_vid_stop.clicked.connect(self.stop_video)
        self.btn_vid_export = QPushButton("  Xuất MP4")
        self.btn_vid_export.setProperty("role", "primary")
        self.btn_vid_export.clicked.connect(self.export_video)
        self._register_btn_icon(self.btn_vid_export, "download", "#FFFFFF", 14)
        for w in (self.vid_prog, self.lbl_vid_prog, self.btn_vid_pause, self.btn_vid_stop, self.btn_vid_export):
            w.hide()
            ml.addWidget(w)
        left.addWidget(mbar)
        wl.addLayout(left, 1)

        detail_card = QFrame()
        detail_card.setObjectName("Card")
        detail_card.setFixedWidth(316)
        self._add_shadow(detail_card, blur=16, y=3)
        dcl = QVBoxLayout(detail_card)
        dcl.setContentsMargins(0, 0, 0, 0)
        dcl.setSpacing(0)
        dh2 = QHBoxLayout()
        dh2.setContentsMargins(16, 13, 16, 13)
        dt = QLabel("Chi tiết nhận diện")
        dt.setObjectName("CardTitle")
        self.lbl_media_count = QLabel("0 mặt")
        self.lbl_media_count.setObjectName("Chip")
        dh2.addWidget(dt)
        dh2.addStretch()
        dh2.addWidget(self.lbl_media_count)
        dcl.addLayout(dh2)
        dcl.addWidget(make_divider())

        dscroll = QScrollArea()
        dscroll.setWidgetResizable(True)
        self.detail_container = QWidget()
        self.detail_layout = QVBoxLayout(self.detail_container)
        self.detail_layout.setContentsMargins(12, 12, 12, 12)
        self.detail_layout.setSpacing(10)
        self.detail_layout.addStretch()
        dscroll.setWidget(self.detail_container)
        dcl.addWidget(dscroll, 1)

        wl.addWidget(detail_card)
        self.media_stack.addWidget(ws)
        return page

    # ==================== TRANG 3: LỊCH SỬ ====================
    def _build_history_page(self):
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(24, 20, 24, 22)
        layout.setSpacing(15)

        hdr = QHBoxLayout()
        tl = QVBoxLayout()
        tl.setSpacing(2)
        t = QLabel("Lịch sử nhận diện")
        t.setObjectName("PageTitle")
        sub = QLabel("Danh sách vi phạm và ảnh chụp thủ công được ghi nhận tự động.")
        sub.setObjectName("Subtitle")
        tl.addWidget(t)
        tl.addWidget(sub)
        hdr.addLayout(tl, 1)

        for label, icon_k, role, cb in [
            ("  Làm mới", "refresh", "secondary", self.refresh_history),
            ("  Mở thư mục", "folder", "secondary", lambda: safe_open_path(VIOLATIONS_DIR)),
            ("  Xuất CSV", "download", "secondary", self.export_history_csv),
            ("  Xóa tất cả", "trash", "danger", self.confirm_clear_history),
        ]:
            b = QPushButton(label)
            b.setProperty("role", role)
            b.setCursor(Qt.CursorShape.PointingHandCursor)
            b.clicked.connect(cb)
            self._register_btn_icon(b, icon_k, "danger" if role == "danger" else "text", 14)
            hdr.addWidget(b)
            hdr.addSpacing(6)
        layout.addLayout(hdr)

        # KPI cards với icon badge màu
        kgrid = QGridLayout()
        kgrid.setSpacing(14)
        self.hist_kpis = {}
        for i, (key, title, icon_k, tone) in enumerate([
            ("total", "Tổng bản ghi", "layers", None),
            ("with_mask", "Đeo đúng", "shield_check", "ok"),
            ("mask_weared_incorrect", "Đeo sai cách", "alert_tri", "warn"),
            ("without_mask", "Không đeo", "shield_x", "danger"),
        ]):
            card = QFrame()
            card.setObjectName("Card")
            self._add_shadow(card, blur=14, y=2)
            cl = QHBoxLayout(card)
            cl.setContentsMargins(18, 15, 18, 15)
            cl.setSpacing(14)

            ibox = QLabel()
            ibox.setFixedSize(42, 42)
            ibox.setAlignment(Qt.AlignmentFlag.AlignCenter)
            self._kpi_icon_boxes.append((ibox, icon_k, tone))

            txt_col = QVBoxLayout()
            txt_col.setSpacing(1)
            lbl = QLabel(title)
            lbl.setObjectName("Subtitle")
            val = QLabel("0")
            self._kpi_value_labels.append((val, tone))
            txt_col.addWidget(lbl)
            txt_col.addWidget(val)

            cl.addWidget(ibox)
            cl.addLayout(txt_col, 1)
            kgrid.addWidget(card, 0, i)
            self.hist_kpis[key] = val
        layout.addLayout(kgrid)

        # Filter bar
        fbar = QHBoxLayout()
        self.hist_search = QLineEdit()
        self.hist_search.setPlaceholderText("Tìm theo thời gian, nguồn, tên tệp...")
        self.hist_search.setFixedWidth(320)
        self.hist_search.setClearButtonEnabled(True)
        self.search_action = self.hist_search.addAction(
            QIcon(render_svg_pixmap("search", self.colors["dim"], 14)),
            QLineEdit.ActionPosition.LeadingPosition,
        )
        self.hist_search.textChanged.connect(self._populate_history)
        fbar.addWidget(self.hist_search)
        fbar.addStretch()

        pill_track = QFrame()
        pill_track.setObjectName("NavTrack")
        pl = QHBoxLayout(pill_track)
        pl.setContentsMargins(3, 3, 3, 3)
        pl.setSpacing(2)
        self.hist_filter_group = QButtonGroup(self)
        self.hist_filter_group.setExclusive(True)
        for idx, (label, key) in enumerate([
            ("Tất cả", "all"),
            ("Không đeo", "without_mask"),
            ("Đeo sai cách", "mask_weared_incorrect"),
            ("Đeo đúng", "with_mask"),
        ]):
            pb = QPushButton(label)
            pb.setProperty("role", "pill")
            pb.setCheckable(True)
            pb.setCursor(Qt.CursorShape.PointingHandCursor)
            if idx == 0:
                pb.setChecked(True)
            pb.clicked.connect(lambda _c, k=key: self._set_hist_filter(k))
            self.hist_filter_group.addButton(pb, idx)
            pl.addWidget(pb)
        fbar.addWidget(pill_track)
        layout.addLayout(fbar)

        # Table card + Preview card
        body = QHBoxLayout()
        body.setSpacing(16)

        tbl_card = QFrame()
        tbl_card.setObjectName("Card")
        self._add_shadow(tbl_card, blur=14, y=2)
        tl2 = QVBoxLayout(tbl_card)
        tl2.setContentsMargins(1, 1, 1, 1)
        self.hist_table = QTableWidget(0, 5)
        self.hist_table.setHorizontalHeaderLabels(["THỜI GIAN", "NGUỒN", "MÔ HÌNH", "KẾT QUẢ", "TIN CẬY"])
        self.hist_table.setShowGrid(False)
        self.hist_table.setAlternatingRowColors(True)
        self.hist_table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.hist_table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.hist_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.hist_table.verticalHeader().setVisible(False)
        self.hist_table.verticalHeader().setDefaultSectionSize(46)
        hh = self.hist_table.horizontalHeader()
        hh.setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        hh.setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        hh.setSectionResizeMode(4, QHeaderView.ResizeMode.ResizeToContents)
        hh.setMinimumSectionSize(96)
        self.hist_table.itemSelectionChanged.connect(self._on_history_select)
        self.hist_table.doubleClicked.connect(self._open_selected_history_image)
        tl2.addWidget(self.hist_table)
        body.addWidget(tbl_card, 1)

        prev_card = QFrame()
        prev_card.setObjectName("Card")
        prev_card.setFixedWidth(292)
        self._add_shadow(prev_card, blur=14, y=2)
        pv = QVBoxLayout(prev_card)
        pv.setContentsMargins(0, 0, 0, 0)
        pv.setSpacing(0)
        pt = QLabel("Xem trước ảnh")
        pt.setObjectName("CardTitle")
        pt.setContentsMargins(16, 13, 16, 13)
        pv.addWidget(pt)
        pv.addWidget(make_divider())

        img_pad = QVBoxLayout()
        img_pad.setContentsMargins(13, 13, 13, 10)
        img_wrap = QFrame()
        img_wrap.setObjectName("PreviewBox")
        iwl = QVBoxLayout(img_wrap)
        iwl.setContentsMargins(8, 8, 8, 8)
        iwl.setAlignment(Qt.AlignmentFlag.AlignCenter)

        self.hist_prev_empty_icon = QLabel()
        self.hist_prev_empty_icon.setFixedSize(48, 48)
        self.hist_prev_empty_icon.setAlignment(Qt.AlignmentFlag.AlignCenter)

        self.hist_prev_img = QLabel("Chọn một dòng để xem ảnh")
        self.hist_prev_img.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.hist_prev_img.setObjectName("Subtitle")
        self.hist_prev_img.setWordWrap(True)
        self.hist_prev_img.setMinimumHeight(200)
        iwl.addWidget(self.hist_prev_empty_icon, 0, Qt.AlignmentFlag.AlignCenter)
        iwl.addWidget(self.hist_prev_img, 1)
        img_pad.addWidget(img_wrap, 1)
        pv.addLayout(img_pad, 1)

        meta_wrap = QVBoxLayout()
        meta_wrap.setContentsMargins(14, 0, 14, 14)
        meta_wrap.setSpacing(8)
        self.hist_prev_meta = QLabel("")
        self.hist_prev_meta.setObjectName("Subtitle")
        self.hist_prev_meta.setWordWrap(True)
        self.btn_hist_open = QPushButton("  Mở ảnh gốc")
        self.btn_hist_open.setProperty("role", "secondary")
        self.btn_hist_open.setEnabled(False)
        self.btn_hist_open.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_hist_open.clicked.connect(self._open_selected_history_image)
        self._register_btn_icon(self.btn_hist_open, "external", "text", 14)
        meta_wrap.addWidget(self.hist_prev_meta)
        meta_wrap.addWidget(self.btn_hist_open)
        pv.addLayout(meta_wrap)

        body.addWidget(prev_card)
        layout.addLayout(body, 1)
        return page

    # ==================== TRANG 4: MÔ HÌNH & ĐÁNH GIÁ ====================
    def _build_model_page(self):
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(24, 20, 24, 22)
        layout.setSpacing(16)

        tl = QVBoxLayout()
        tl.setSpacing(2)
        t = QLabel("Mô hình & Đánh giá")
        t.setObjectName("PageTitle")
        sub = QLabel("Thông số kiến trúc, phân bố tập dữ liệu và biểu đồ kết quả huấn luyện.")
        sub.setObjectName("Subtitle")
        tl.addWidget(t)
        tl.addWidget(sub)
        layout.addLayout(tl)

        self.model_cards_layout = QHBoxLayout()
        self.model_cards_layout.setSpacing(14)
        layout.addLayout(self.model_cards_layout)

        grid = QHBoxLayout()
        grid.setSpacing(16)

        ds_card = QFrame()
        ds_card.setObjectName("Card")
        self._add_shadow(ds_card, blur=14, y=2)
        dsl = QVBoxLayout(ds_card)
        dsl.setContentsMargins(0, 0, 0, 0)
        dsl.setSpacing(0)
        dsh = QHBoxLayout()
        dsh.setContentsMargins(16, 13, 16, 13)
        dt = QLabel("Phân bố dữ liệu (splits.csv)")
        dt.setObjectName("CardTitle")
        self.lbl_ds_total = QLabel("-- ảnh")
        self.lbl_ds_total.setObjectName("BadgeAccent")
        dsh.addWidget(dt)
        dsh.addStretch()
        dsh.addWidget(self.lbl_ds_total)
        dsl.addLayout(dsh)
        dsl.addWidget(make_divider())

        self.ds_bars_layout = QVBoxLayout()
        self.ds_bars_layout.setContentsMargins(18, 16, 18, 16)
        self.ds_bars_layout.setSpacing(14)
        dsl.addLayout(self.ds_bars_layout)

        dsl.addWidget(make_divider())
        self.ds_table = QTableWidget(0, 5)
        self.ds_table.setHorizontalHeaderLabels(["LỚP", "TRAIN", "VAL", "TEST", "TỔNG"])
        self.ds_table.setShowGrid(False)
        self.ds_table.setAlternatingRowColors(True)
        self.ds_table.verticalHeader().setVisible(False)
        self.ds_table.verticalHeader().setDefaultSectionSize(40)
        self.ds_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.ds_table.setSelectionMode(QAbstractItemView.SelectionMode.NoSelection)
        self.ds_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        dsl.addWidget(self.ds_table, 1)
        grid.addWidget(ds_card, 4)

        plot_card = QFrame()
        plot_card.setObjectName("Card")
        self._add_shadow(plot_card, blur=14, y=2)
        pll = QVBoxLayout(plot_card)
        pll.setContentsMargins(0, 0, 0, 0)
        pll.setSpacing(0)
        plh = QHBoxLayout()
        plh.setContentsMargins(16, 10, 16, 10)
        pt = QLabel("Biểu đồ đánh giá")
        pt.setObjectName("CardTitle")
        plh.addWidget(pt)
        plh.addStretch()

        ptrack = QFrame()
        ptrack.setObjectName("NavTrack")
        ptl = QHBoxLayout(ptrack)
        ptl.setContentsMargins(3, 3, 3, 3)
        ptl.setSpacing(2)
        self.plot_group = QButtonGroup(self)
        self.plot_group.setExclusive(True)
        for idx, (label, fname) in enumerate([
            ("3 lớp", "plot_3class.png"),
            ("Ma trận nhầm lẫn", "confusion_matrix.png"),
            ("2 lớp", "plot.png"),
        ]):
            pb = QPushButton(label)
            pb.setProperty("role", "pill")
            pb.setCheckable(True)
            pb.setCursor(Qt.CursorShape.PointingHandCursor)
            if idx == 0:
                pb.setChecked(True)
            pb.clicked.connect(lambda _c, f=fname: self._show_eval_plot(f))
            self.plot_group.addButton(pb, idx)
            ptl.addWidget(pb)
        plh.addWidget(ptrack)
        pll.addLayout(plh)
        pll.addWidget(make_divider())

        plot_pad = QVBoxLayout()
        plot_pad.setContentsMargins(14, 14, 14, 14)
        plot_frame = QFrame()
        plot_frame.setObjectName("PlotFrame")
        pfl = QVBoxLayout(plot_frame)
        pfl.setContentsMargins(8, 8, 8, 8)
        self.eval_plot_lbl = QLabel("Đang tải biểu đồ...")
        self.eval_plot_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.eval_plot_lbl.setMinimumHeight(310)
        pfl.addWidget(self.eval_plot_lbl, 1)
        plot_pad.addWidget(plot_frame, 1)
        pll.addLayout(plot_pad, 1)
        grid.addWidget(plot_card, 5)

        layout.addLayout(grid, 1)
        return page

    # ==================== TOAST ====================
    def show_toast(self, msg, is_error=False):
        bg = self.colors["danger_solid"] if is_error else ("#1E293B" if not self.colors["dark"] else self.colors["accent"])
        self.toast_lbl.setStyleSheet(
            f"background-color: {bg}; color: #FFFFFF; padding: 10px 18px; border-radius: 10px; "
            "font-size: 12.5px; font-weight: 600;"
        )
        self.toast_lbl.setText(msg)
        self.toast_lbl.adjustSize()
        self.toast_lbl.move(self.width() - self.toast_lbl.width() - 24, self.height() - self.toast_lbl.height() - 22)
        self.toast_lbl.show()
        self.toast_lbl.raise_()
        self._toast_timer.start(2800)

    def _hide_toast(self):
        self.toast_lbl.hide()

    # ==================== MÔ HÌNH ====================
    def ensure_model_async(self, mode, on_done=None):
        if self.engine.is_ready(mode):
            self.engine.current_mode = mode
            self._on_model_ready(mode)
            if on_done:
                on_done()
            return
        if self.model_loading:
            return
        self.model_loading = True
        self._set_status("Đang nạp...", "warn")

        def _worker():
            try:
                self.engine.load_mode(mode)
                self.signals.model_ready.emit(mode)
                if on_done:
                    QTimer.singleShot(0, on_done)
            except Exception as exc:
                self.signals.model_error.emit(str(exc))
            finally:
                self.model_loading = False

        threading.Thread(target=_worker, daemon=True).start()

    def _on_model_ready(self, mode):
        lbl = "3 lớp" if mode == "3class" else "2 lớp"
        self.btn_qmode_3.setChecked(mode == "3class")
        self.btn_qmode_2.setChecked(mode == "2class")
        self._update_overlay_meta()
        self._set_status(f"Đang chạy · {lbl}" if self.cam_running else f"Sẵn sàng · {lbl}", "ok")
        self.live_empty_sub.setText(f"Mô hình {lbl} đã sẵn sàng. Nhấn bắt đầu để giám sát trực tiếp.")
        if self.stack.currentIndex() == 3:
            self.refresh_model_page()

    def _on_model_error(self, msg):
        self._set_status("Lỗi mô hình", "danger")
        self.show_toast(msg, is_error=True)

    # ==================== WEBCAM ====================
    def toggle_webcam(self):
        if self.cam_running:
            self.stop_webcam()
        else:
            self.stop_video()
            self.ensure_model_async(self.settings["mode"], on_done=self._start_webcam)

    def _start_webcam(self):
        if self.cam_running:
            return
        cam_idx = int(self.settings["camera_index"])
        self.cam_stop.clear()
        self.cam_running = True
        self.live_stage_stack.setCurrentIndex(1)
        self.btn_live_toggle.setText("  Dừng")
        self.btn_live_toggle.setProperty("role", "stop")
        self.btn_live_toggle.style().unpolish(self.btn_live_toggle)
        self.btn_live_toggle.style().polish(self.btn_live_toggle)
        self.btn_live_capture.setEnabled(True)
        self._update_overlay_meta()
        self._refresh_theme_visuals()
        lbl = "3 lớp" if self.settings["mode"] == "3class" else "2 lớp"
        self._set_status(f"Đang chạy · {lbl}", "ok")

        def _loop():
            cap = cv2.VideoCapture(cam_idx, cv2.CAP_DSHOW)
            if not cap.isOpened():
                cap = cv2.VideoCapture(cam_idx)
            if not cap.isOpened():
                self.signals.cam_stopped.emit(f"Không thể mở Camera {cam_idx}.")
                return

            prev = time.time()
            fps = 0.0
            try:
                while not self.cam_stop.is_set():
                    ok, frame = cap.read()
                    if not ok or frame is None:
                        time.sleep(0.03)
                        continue
                    cfg = dict(self.settings)
                    if cfg["mirror"]:
                        frame = cv2.flip(frame, 1)
                    h, w = frame.shape[:2]
                    if w > 900:
                        frame = cv2.resize(frame, (900, int(round(h * 900 / w))))

                    results = self.engine.predict_frame(
                        frame,
                        mode=cfg["mode"],
                        face_conf=float(cfg["face_conf"]),
                        min_face=int(cfg["min_face"]),
                    )
                    now = time.time()
                    fps = 0.85 * fps + 0.15 * (1.0 / max(now - prev, 1e-6))
                    prev = now
                    annotated = self.engine.draw_results(frame, results, fps=None, show_vn=bool(cfg["show_vn_label"]))

                    note = ""
                    violations = [r for r in results if r["is_violation"]]
                    if violations:
                        worst = max(violations, key=lambda r: (r["class_key"] == "without_mask", r["confidence"]))
                        if cfg["beep_enabled"] and (now - self.last_beep_t) >= float(cfg["beep_cooldown"]):
                            self.last_beep_t = now
                            play_beep_async(worst["class_key"])
                        if cfg["autosave_enabled"] and (now - self.last_save_t) >= float(cfg["autosave_cooldown"]):
                            self.last_save_t = now
                            fname = f"viol_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')[:-3]}.jpg"
                            fpath = os.path.join(VIOLATIONS_DIR, fname)
                            try:
                                write_image_unicode(fpath, annotated)
                                append_history("Webcam", cfg["mode"], worst["class_key"], worst["confidence"], fpath)
                                note = f"Đã lưu vi phạm ({worst['label_vi']})"
                            except Exception:
                                pass

                    self.signals.cam_frame.emit(annotated, results, fps, note)
            finally:
                cap.release()
                self.signals.cam_stopped.emit("")

        threading.Thread(target=_loop, daemon=True).start()

    def _on_cam_frame(self, annotated, results, fps, note):
        if not self.cam_running:
            return
        self.last_cam_bgr = annotated
        self.last_cam_results = results
        w = max(200, self.live_img_lbl.width() - 4)
        h = max(160, self.live_img_lbl.height() - 4)
        self.live_img_lbl.setPixmap(bgr_to_pixmap(annotated, w, h))

        c_ok = sum(1 for r in results if r["class_key"] == "with_mask")
        c_inc = sum(1 for r in results if r["class_key"] == "mask_weared_incorrect")
        c_no = sum(1 for r in results if r["class_key"] == "without_mask")
        self.lbl_m_ok[1].setText(str(c_ok))
        self.lbl_m_inc[1].setText(str(c_inc))
        self.lbl_m_no[1].setText(str(c_no))
        self.lbl_m_fps[1].setText(f"{fps:.1f}")
        self.lbl_live_total.setText(f"{len(results)} khuôn mặt")
        if note:
            self.show_toast(note)
            self._refresh_recent_violations()
            if self.stack.currentIndex() == 2:
                self.refresh_history()

    def _on_cam_stopped(self, err):
        self.cam_running = False
        self.live_stage_stack.setCurrentIndex(0)
        self.btn_live_toggle.setText("  Bắt đầu")
        self.btn_live_toggle.setProperty("role", "primary")
        self.btn_live_toggle.style().unpolish(self.btn_live_toggle)
        self.btn_live_toggle.style().polish(self.btn_live_toggle)
        self.btn_live_capture.setEnabled(False)
        self.lbl_m_ok[1].setText("0")
        self.lbl_m_inc[1].setText("0")
        self.lbl_m_no[1].setText("0")
        self.lbl_m_fps[1].setText("--")
        self.lbl_live_total.setText("0 khuôn mặt")
        self._refresh_theme_visuals()
        lbl = "3 lớp" if self.settings["mode"] == "3class" else "2 lớp"
        self._set_status(f"Sẵn sàng · {lbl}", "ok")
        if err:
            self.show_toast(err, is_error=True)

    def stop_webcam(self):
        self.cam_running = False
        self.cam_stop.set()

    def capture_webcam(self):
        if self.last_cam_bgr is None:
            return
        fname = f"cap_{datetime.now().strftime('%Y%m%d_%H%M%S')}.jpg"
        fpath = os.path.join(CAPTURES_DIR, fname)
        try:
            write_image_unicode(fpath, self.last_cam_bgr)
            if self.last_cam_results:
                top = max(self.last_cam_results, key=lambda r: r["confidence"])
                append_history("Chụp thủ công", self.settings["mode"], top["class_key"], top["confidence"], fpath)
                self._refresh_recent_violations()
            self.show_toast(f"Đã chụp ảnh: captures/{fname}")
        except Exception as exc:
            self.show_toast(f"Lỗi chụp ảnh: {exc}", is_error=True)

    # ==================== ẢNH & VIDEO ====================
    def _on_file_dropped(self, path):
        ext = os.path.splitext(path)[1].lower()
        self.switch_page(1)
        if ext in (".mp4", ".avi", ".mov", ".mkv", ".wmv"):
            self.start_video(path)
        else:
            self.process_image(path)

    def pick_image(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Chọn ảnh để nhận diện", "",
            "Tệp ảnh (*.jpg *.jpeg *.png *.bmp *.webp);;Tất cả (*.*)",
        )
        if path:
            self.switch_page(1)
            self.process_image(path)

    def pick_video(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Chọn video để nhận diện", "",
            "Tệp video (*.mp4 *.avi *.mov *.mkv);;Tất cả (*.*)",
        )
        if path:
            self.switch_page(1)
            self.start_video(path)

    def _set_media_mode_ui(self, kind, name):
        self.media_kind = kind
        self.media_stack.setCurrentIndex(1)
        self.lbl_media_name.setText(name)
        is_img = kind == "image"
        self.btn_save_img.setVisible(is_img)
        for w in (self.vid_prog, self.lbl_vid_prog, self.btn_vid_pause, self.btn_vid_stop, self.btn_vid_export):
            w.setVisible(not is_img)

    def _render_media_details(self, results):
        self.last_media_results = results
        while self.detail_layout.count() > 1:
            item = self.detail_layout.takeAt(0)
            if item.widget():
                item.widget().deleteLater()

        self.lbl_media_count.setText(f"{len(results)} mặt")
        if not results:
            lbl = QLabel("Không phát hiện khuôn mặt nào.\nThử giảm ngưỡng trong Cài đặt.")
            lbl.setObjectName("Subtitle")
            lbl.setWordWrap(True)
            lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
            lbl.setContentsMargins(10, 28, 10, 28)
            self.detail_layout.insertWidget(0, lbl)
            return

        for idx, r in enumerate(results, 1):
            card = QFrame()
            card.setObjectName("FaceItem")
            cl = QVBoxLayout(card)
            cl.setContentsMargins(12, 11, 12, 11)
            cl.setSpacing(7)
            top = QHBoxLayout()
            ht = QLabel(f"Khuôn mặt #{idx}")
            ht.setStyleSheet("font-size: 12.5px; font-weight: 700;")
            badge = make_pill_badge(f"{r['label_vi']} · {r['confidence'] * 100:.1f}%", r["class_key"])
            top.addWidget(ht)
            top.addStretch()
            top.addWidget(badge)
            cl.addLayout(top)

            for ck, pv in r.get("probs", {}).items():
                prow = QHBoxLayout()
                prow.setSpacing(8)
                plbl = QLabel(get_label_meta(ck)["vi"])
                plbl.setStyleSheet(f"font-size: 11.5px; color: {self.colors['muted']};")
                plbl.setFixedWidth(80)
                bar = QProgressBar()
                bar.setRange(0, 100)
                bar.setValue(int(round(pv * 100)))
                bar.setTextVisible(False)
                bar.setFixedHeight(7)
                bar.setProperty(
                    "tone",
                    "ok" if ck == "with_mask" else ("warn" if ck == "mask_weared_incorrect" else "danger"),
                )
                pval = QLabel(f"{pv * 100:.1f}%")
                pval.setStyleSheet(f"font-size: 11.5px; font-weight: 600; color: {self.colors['muted']};")
                pval.setFixedWidth(42)
                pval.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
                prow.addWidget(plbl)
                prow.addWidget(bar, 1)
                prow.addWidget(pval)
                cl.addLayout(prow)

            self.detail_layout.insertWidget(idx - 1, card)

    def process_image(self, path):
        self.stop_video()

        def _run():
            img = read_image_unicode(path)
            if img is None:
                self.show_toast("Không thể đọc tệp ảnh.", is_error=True)
                return
            cfg = self.settings
            results = self.engine.predict_frame(
                img, mode=cfg["mode"], face_conf=float(cfg["face_conf"]), min_face=int(cfg["min_face"])
            )
            annotated = self.engine.draw_results(img, results, fps=None, show_vn=bool(cfg["show_vn_label"]))
            self.last_img_bgr = annotated
            self.last_img_path = path
            self.last_media_bgr = annotated
            self._set_media_mode_ui("image", os.path.basename(path))
            self._rerender_media_image()
            self._render_media_details(results)
            self.show_toast(f"Đã phát hiện {len(results)} khuôn mặt.")
            if cfg["save_image_history"] and results:
                for r in results:
                    append_history("Ảnh tĩnh", cfg["mode"], r["class_key"], r["confidence"], path)

        self.ensure_model_async(self.settings["mode"], on_done=_run)

    def _rerender_media_image(self):
        if self.last_media_bgr is not None:
            w = max(200, self.media_img_lbl.width() - 4)
            h = max(160, self.media_img_lbl.height() - 4)
            self.media_img_lbl.setPixmap(bgr_to_pixmap(self.last_media_bgr, w, h))

    def save_detected_image(self):
        if self.last_img_bgr is None:
            return
        default_name = "ketqua_" + os.path.basename(self.last_img_path or "mask.jpg")
        dest, _ = QFileDialog.getSaveFileName(self, "Lưu ảnh kết quả", default_name, "JPEG (*.jpg);;PNG (*.png)")
        if not dest:
            return
        try:
            write_image_unicode(dest, self.last_img_bgr)
            self.show_toast(f"Đã lưu ảnh: {os.path.basename(dest)}")
        except Exception as exc:
            self.show_toast(f"Lỗi lưu ảnh: {exc}", is_error=True)

    def start_video(self, path):
        self.stop_webcam()
        self.stop_video()

        def _run():
            self.vid_path = path
            self.vid_stop.clear()
            self.vid_running = True
            self.vid_paused = False
            self._set_media_mode_ui("video", os.path.basename(path))
            self.btn_vid_pause.setText("Tạm dừng")
            self.btn_vid_pause.setEnabled(True)
            self.btn_vid_stop.setEnabled(True)
            self.btn_vid_export.setEnabled(True)
            self.vid_prog.setValue(0)

            def _loop():
                cap = cv2.VideoCapture(path)
                if not cap.isOpened():
                    self.signals.vid_error.emit("Không thể mở tệp video.")
                    return
                total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
                fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
                if fps <= 0 or fps > 120:
                    fps = 25.0
                idx = 0
                try:
                    while not self.vid_stop.is_set():
                        if self.vid_paused:
                            time.sleep(0.05)
                            continue
                        ok, frame = cap.read()
                        if not ok or frame is None:
                            break
                        idx += 1
                        h, w = frame.shape[:2]
                        if w > 900:
                            frame = cv2.resize(frame, (900, int(round(h * 900 / w))))
                        cfg = dict(self.settings)
                        res = self.engine.predict_frame(
                            frame, mode=cfg["mode"], face_conf=float(cfg["face_conf"]), min_face=int(cfg["min_face"])
                        )
                        out = self.engine.draw_results(frame, res, fps=None, show_vn=bool(cfg["show_vn_label"]))
                        self.signals.vid_frame.emit(out, res, idx, total)
                        time.sleep(max(0.005, 0.45 / fps))
                finally:
                    cap.release()
                    self.signals.vid_finished.emit()

            threading.Thread(target=_loop, daemon=True).start()

        self.ensure_model_async(self.settings["mode"], on_done=_run)

    def _on_vid_frame(self, annotated, results, idx, total):
        self.last_media_bgr = annotated
        self._rerender_media_image()
        self._render_media_details(results)
        if total > 0:
            self.vid_prog.setValue(int(round(idx * 100 / total)))
        self.lbl_vid_prog.setText(f"{idx} / {total or '?'}")

    def _on_vid_finished(self):
        self.vid_running = False
        self.vid_paused = False
        self.btn_vid_pause.setEnabled(False)
        self.btn_vid_stop.setEnabled(False)

    def _on_vid_error(self, msg):
        self.stop_video()
        self.show_toast(msg, is_error=True)

    def toggle_pause_video(self):
        if self.vid_running:
            self.vid_paused = not self.vid_paused
            self.btn_vid_pause.setText("Tiếp tục" if self.vid_paused else "Tạm dừng")

    def stop_video(self):
        self.vid_running = False
        self.vid_paused = False
        self.vid_stop.set()

    def export_video(self):
        if not self.vid_path or not os.path.exists(self.vid_path):
            return
        self.stop_video()
        default_name = "ketqua_" + os.path.splitext(os.path.basename(self.vid_path))[0] + ".mp4"
        dest, _ = QFileDialog.getSaveFileName(self, "Xuất video đã gắn nhãn", default_name, "MP4 Video (*.mp4)")
        if not dest:
            return
        self.vid_exporting = True
        self.btn_vid_export.setEnabled(False)
        self.btn_vid_pause.setEnabled(False)
        self.vid_prog.setValue(0)
        self.show_toast("Đang xuất video MP4...")

        def _worker():
            tmp_out = os.path.join(tempfile.gettempdir(), f"mask_exp_{int(time.time())}.mp4")
            cap = cv2.VideoCapture(self.vid_path)
            if not cap.isOpened():
                self.signals.export_done.emit(False, "Không thể mở video gốc.")
                return
            w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
            total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            writer = cv2.VideoWriter(tmp_out, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
            idx = 0
            try:
                cfg = dict(self.settings)
                while True:
                    ok, frame = cap.read()
                    if not ok or frame is None:
                        break
                    idx += 1
                    res = self.engine.predict_frame(
                        frame, mode=cfg["mode"], face_conf=float(cfg["face_conf"]), min_face=int(cfg["min_face"])
                    )
                    writer.write(self.engine.draw_results(frame, res, fps=None, show_vn=bool(cfg["show_vn_label"])))
                    if total > 0 and idx % 4 == 0:
                        self.signals.export_progress.emit(idx * 100.0 / total, idx, total)
                writer.release()
                cap.release()
                shutil.move(tmp_out, dest)
                self.signals.export_done.emit(True, dest)
            except Exception as exc:
                writer.release()
                cap.release()
                self.signals.export_done.emit(False, str(exc))

        threading.Thread(target=_worker, daemon=True).start()

    def _on_export_progress(self, pct, idx, total):
        self.vid_prog.setValue(int(round(pct)))
        self.lbl_vid_prog.setText(f"Xuất {pct:.0f}%")

    def _on_export_done(self, ok, info):
        self.vid_exporting = False
        self.btn_vid_export.setEnabled(True)
        if ok:
            self.vid_prog.setValue(100)
            self.lbl_vid_prog.setText("Hoàn tất")
            self.show_toast(f"Đã xuất video: {os.path.basename(info)}")
        else:
            self.show_toast(f"Lỗi xuất video: {info}", is_error=True)

    # ==================== LỊCH SỬ ====================
    def _set_hist_filter(self, key):
        self.hist_filter = key
        self._populate_history()

    def refresh_history(self):
        self.history_rows = load_history()
        counts = {"total": len(self.history_rows), "with_mask": 0, "mask_weared_incorrect": 0, "without_mask": 0}
        for r in self.history_rows:
            k = r.get("label_key", "")
            if k in counts:
                counts[k] += 1
        for k, lbl in self.hist_kpis.items():
            lbl.setText(str(counts[k]))
        self._populate_history()

    def _populate_history(self):
        kw = self.hist_search.text().strip().lower()
        self.shown_history_rows = []
        for r in self.history_rows:
            if self.hist_filter != "all" and r.get("label_key") != self.hist_filter:
                continue
            fname = os.path.basename(r.get("image_path", "")) if r.get("image_path") else ""
            if kw:
                hay = f"{r.get('timestamp','')} {r.get('source','')} {r.get('label_vi','')} {fname}".lower()
                if kw not in hay:
                    continue
            self.shown_history_rows.append(r)

        self.hist_table.setRowCount(len(self.shown_history_rows))
        for row_idx, r in enumerate(self.shown_history_rows):
            vals = [
                r.get("timestamp", ""),
                r.get("source", ""),
                r.get("mode", ""),
                "",
                r.get("confidence", ""),
            ]
            for col_idx, val in enumerate(vals):
                if col_idx == 3:
                    wrap = QWidget()
                    wl = QHBoxLayout(wrap)
                    wl.setContentsMargins(6, 0, 6, 0)
                    wl.setAlignment(Qt.AlignmentFlag.AlignCenter)
                    wl.addWidget(make_pill_badge(r.get("label_vi", ""), r.get("label_key", "")))
                    self.hist_table.setCellWidget(row_idx, col_idx, wrap)
                    continue
                it = QTableWidgetItem(val)
                if col_idx in (0, 1):
                    it.setTextAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
                elif col_idx == 4:
                    it.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
                    f = it.font()
                    f.setBold(True)
                    it.setFont(f)
                else:
                    it.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                self.hist_table.setItem(row_idx, col_idx, it)

    def _on_history_select(self):
        row = self.hist_table.currentRow()
        if row < 0 or row >= len(self.shown_history_rows):
            return
        item = self.shown_history_rows[row]
        path = resolve_history_image(item.get("image_path", ""))
        if path:
            bgr = read_image_unicode(path)
            if bgr is not None:
                self.hist_prev_empty_icon.hide()
                pm = bgr_to_pixmap(
                    bgr,
                    max(200, self.hist_prev_img.width() - 4),
                    max(200, self.hist_prev_img.height() - 4),
                )
                self.hist_prev_img.setPixmap(pm)
                self.selected_history_path = path
                self.btn_hist_open.setEnabled(True)
                self.hist_prev_meta.setText(
                    f"{os.path.basename(path)}\n"
                    f"{item.get('timestamp','')}  ·  {item.get('label_vi','')} ({item.get('confidence','')})"
                )
                return
        self.hist_prev_empty_icon.show()
        self.hist_prev_img.clear()
        self.hist_prev_img.setText("Không tìm thấy ảnh trên đĩa")
        self.selected_history_path = ""
        self.btn_hist_open.setEnabled(False)
        self.hist_prev_meta.setText(item.get("timestamp", ""))

    def _open_selected_history_image(self):
        if self.selected_history_path and os.path.exists(self.selected_history_path):
            safe_open_path(self.selected_history_path)

    def export_history_csv(self):
        if not os.path.exists(HISTORY_CSV):
            self.show_toast("Chưa có dữ liệu lịch sử để xuất.")
            return
        dest, _ = QFileDialog.getSaveFileName(
            self, "Xuất lịch sử CSV",
            f"lich_su_khau_trang_{datetime.now().strftime('%Y%m%d')}.csv",
            "CSV (*.csv)",
        )
        if not dest:
            return
        try:
            shutil.copyfile(HISTORY_CSV, dest)
            self.show_toast(f"Đã xuất CSV: {os.path.basename(dest)}")
        except Exception as exc:
            self.show_toast(f"Lỗi xuất CSV: {exc}", is_error=True)

    def confirm_clear_history(self):
        reply = QMessageBox.question(
            self,
            "Xác nhận xóa",
            "Xóa toàn bộ bảng lịch sử CSV?\n(Các ảnh trong thư mục violations/ vẫn được giữ lại.)",
        )
        if reply == QMessageBox.StandardButton.Yes:
            clear_history()
            self.hist_prev_empty_icon.show()
            self.hist_prev_img.clear()
            self.hist_prev_img.setText("Chọn một dòng để xem ảnh")
            self.hist_prev_meta.setText("")
            self.btn_hist_open.setEnabled(False)
            self.refresh_history()
            self._refresh_recent_violations()
            self.show_toast("Đã xóa lịch sử.")

    # ==================== MÔ HÌNH & ĐÁNH GIÁ ====================
    def refresh_model_page(self):
        while self.model_cards_layout.count():
            it = self.model_cards_layout.takeAt(0)
            if it.widget():
                it.widget().deleteLater()

        for mode, title, fname, fpath, desc in [
            ("3class", "Mô hình 3 lớp", "mask_detector_3class.h5", MODEL_3CLASS_PATH, "Đeo đúng · Đeo sai cách · Không đeo"),
            ("2class", "Mô hình 2 lớp", "mask_detector.model", MODEL_2CLASS_PATH, "Đeo khẩu trang · Không đeo"),
        ]:
            active = mode == self.settings["mode"]
            card = QFrame()
            card.setObjectName("CardActive" if active else "Card")
            eff = make_shadow(card, self.colors["dark"], blur=14, y=2)
            card.setGraphicsEffect(eff)
            cl = QVBoxLayout(card)
            cl.setContentsMargins(18, 16, 18, 16)
            cl.setSpacing(8)

            top = QHBoxLayout()
            top.setSpacing(10)
            icon_lbl = QLabel()
            icon_lbl.setFixedSize(36, 36)
            icon_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
            bg = self.colors["accent_soft"] if active else self.colors["subtle"]
            fg = self.colors["accent"] if active else self.colors["muted"]
            icon_lbl.setStyleSheet(f"background-color: {bg}; border-radius: 9px;")
            icon_lbl.setPixmap(render_svg_pixmap("cpu", fg, 18))

            tt_wrap = QVBoxLayout()
            tt_wrap.setSpacing(1)
            tt = QLabel(title)
            tt.setStyleSheet("font-size: 14.5px; font-weight: 700;")
            f_info = QLabel(f"{fname}  ·  {format_size_mb(fpath)}")
            f_info.setObjectName("DimText")
            tt_wrap.addWidget(tt)
            tt_wrap.addWidget(f_info)

            top.addWidget(icon_lbl)
            top.addLayout(tt_wrap, 1)

            if active:
                badge = QLabel("Đang dùng")
                badge.setObjectName("BadgeOk")
                top.addWidget(badge)
            else:
                use_btn = QPushButton("Kích hoạt")
                use_btn.setProperty("role", "secondary")
                use_btn.setFixedHeight(30)
                use_btn.setCursor(Qt.CursorShape.PointingHandCursor)
                use_btn.clicked.connect(lambda _c, m=mode: self._quick_switch_mode(m))
                top.addWidget(use_btn)
            cl.addLayout(top)

            for line in (
                f"Phân loại: {desc}",
                "Backbone: MobileNetV2 (224×224)  ·  Detector: SSD ResNet-10 (300×300)",
            ):
                m = QLabel(line)
                m.setObjectName("Subtitle")
                cl.addWidget(m)
            self.model_cards_layout.addWidget(card)

        while self.ds_bars_layout.count():
            it = self.ds_bars_layout.takeAt(0)
            if it.widget():
                it.widget().deleteLater()

        stats = load_splits_stats()
        if not stats:
            self.lbl_ds_total.setText("Chưa có")
            self.ds_table.setRowCount(0)
        else:
            tot = stats["totals"]
            grand = max(1, tot["total"])
            self.lbl_ds_total.setText(f"{grand:,} ảnh".replace(",", "."))
            rows = []
            for ck in ("with_mask", "mask_weared_incorrect", "without_mask"):
                info = stats["by_class"].get(ck)
                if not info:
                    continue
                vi = get_label_meta(ck)["vi"]
                pct = info["total"] * 100.0 / grand
                wrap = QWidget()
                wl = QVBoxLayout(wrap)
                wl.setContentsMargins(0, 0, 0, 0)
                wl.setSpacing(6)
                hdr = QHBoxLayout()
                nl = QLabel(vi)
                nl.setStyleSheet("font-size: 12.5px; font-weight: 600;")
                vl = QLabel(f"{info['total']:,} ảnh ({pct:.1f}%)".replace(",", "."))
                vl.setObjectName("Subtitle")
                hdr.addWidget(nl)
                hdr.addStretch()
                hdr.addWidget(vl)
                bar = QProgressBar()
                bar.setRange(0, 100)
                bar.setValue(int(round(pct)))
                bar.setTextVisible(False)
                bar.setFixedHeight(8)
                bar.setProperty(
                    "tone",
                    "ok" if ck == "with_mask" else ("warn" if ck == "mask_weared_incorrect" else "danger"),
                )
                wl.addLayout(hdr)
                wl.addWidget(bar)
                self.ds_bars_layout.addWidget(wrap)
                rows.append((vi, info["train"], info["val"], info["test"], info["total"]))
            rows.append(("Tổng cộng", tot["train"], tot["val"], tot["test"], tot["total"]))
            self.ds_table.setRowCount(len(rows))
            for r_idx, vals in enumerate(rows):
                for c_idx, val in enumerate(vals):
                    it = QTableWidgetItem(str(val) if c_idx == 0 else f"{val:,}".replace(",", "."))
                    it.setTextAlignment(
                        Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter
                        if c_idx == 0
                        else Qt.AlignmentFlag.AlignCenter
                    )
                    if r_idx == len(rows) - 1:
                        f = it.font()
                        f.setBold(True)
                        it.setFont(f)
                        it.setBackground(QColor(self.colors["accent_soft"]))
                    self.ds_table.setItem(r_idx, c_idx, it)

        self._show_eval_plot(self.active_plot_file)

    def _show_eval_plot(self, fname):
        self.active_plot_file = fname
        fpath = os.path.join(BASE_DIR, fname)
        if not os.path.exists(fpath):
            self.eval_plot_lbl.clear()
            self.eval_plot_lbl.setText(f"Không tìm thấy biểu đồ: {fname}")
            return
        bgr = read_image_unicode(fpath)
        if bgr is None:
            self.eval_plot_lbl.setText(f"Không thể đọc biểu đồ: {fname}")
            return
        pm = bgr_to_pixmap(bgr, max(400, self.eval_plot_lbl.width() - 16), max(280, self.eval_plot_lbl.height() - 16))
        self.eval_plot_lbl.setPixmap(pm)

    # ==================== CÀI ĐẶT ====================
    def open_settings(self):
        dlg = SettingsDialog(self, self.settings, self.colors)
        if dlg.exec() == QDialog.DialogCode.Accepted and dlg.result_settings:
            old_mode = self.settings["mode"]
            old_theme = self.settings.get("theme", "light")
            self.settings = save_settings(dlg.result_settings)
            self.qsw_mirror.setChecked(bool(self.settings["mirror"]))
            self.qsw_beep.setChecked(bool(self.settings["beep_enabled"]))
            self.qsw_autosave.setChecked(bool(self.settings["autosave_enabled"]))
            self._update_overlay_meta()
            if self.settings["theme"] != old_theme:
                self._apply_theme(self.settings["theme"])
            if self.settings["mode"] != old_mode:
                self.ensure_model_async(self.settings["mode"])
            if self.stack.currentIndex() == 3:
                self.refresh_model_page()
            self.show_toast("Đã lưu và áp dụng cài đặt.")

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if self.stack.currentIndex() == 1 and self.media_kind == "image":
            self._rerender_media_image()
        elif self.stack.currentIndex() == 3:
            self._show_eval_plot(self.active_plot_file)

    def closeEvent(self, event):
        self.stop_webcam()
        self.stop_video()
        event.accept()


def main():
    app = QApplication(sys.argv)
    app.setApplicationName("Nhận diện Khẩu trang")
    font = QFont("Segoe UI Variable Text", 10)
    if not font.exactMatch():
        font = QFont("Segoe UI", 10)
    app.setFont(font)
    win = MaskDetectorWindow()
    win.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
