# MaskVision — Hệ thống Nhận diện Khẩu trang (Đồ án Tốt nghiệp)

Ứng dụng **Desktop (PySide6 / Qt 6)** và **Android (Kotlin + TensorFlow Lite)** nhận diện việc đeo khẩu trang theo thời gian thực bằng Deep Learning (**MobileNetV2** kết hợp face detector **SSD ResNet-10**).

## Tính năng chính (Desktop — `app_gui.py`)
- **Giám sát trực tiếp**: Webcam thời gian thực, đếm số người **Đeo đúng / Đeo sai cách / Không đeo**, hiển thị FPS, đổi nhanh mô hình **3 lớp / 2 lớp**, lật gương, cảnh báo âm thanh và tự lưu ảnh vi phạm.
- **Ảnh & Video**: Kéo thả hoặc chọn ảnh (`.jpg`, `.png`, `.webp`) và video (`.mp4`, `.avi`, `.mov`, `.mkv`), xem bảng xác suất từng lớp, xuất video `.mp4` đã gắn nhãn.
- **Lịch sử nhận diện**: Thẻ KPI thống kê, tìm kiếm, lọc theo lớp, xem trước ảnh vi phạm và xuất file CSV.
- **Mô hình & Đánh giá**: Thông số kiến trúc 2 mô hình, phân bố dữ liệu từ `splits.csv`, biểu đồ `plot_3class.png`, `confusion_matrix.png`, `plot.png`.
- **Cài đặt & Giao diện**: Hỗ trợ **chế độ Sáng / Tối** đồng bộ, tùy chỉnh ngưỡng phát hiện mặt, cỡ mặt tối thiểu, giãn cách cảnh báo và tự động lưu vào `settings.json`.
- **Phím tắt**: `Space` (bắt đầu/dừng camera hoặc tạm dừng video), `C` (chụp ảnh nhanh), `Ctrl+O` (mở ảnh), `Ctrl+H` (lịch sử), `Ctrl+,` (cài đặt).

## Cấu trúc thư mục
```text
├── app_gui.py                    # Ứng dụng Desktop PySide6 (giao diện chính)
├── mask_engine.py                # Lõi nhận diện, xử lý đường dẫn Unicode & CSV
├── DoAnTotNghiep.spec            # Cấu hình đóng gói PyInstaller (.exe)
├── requirements.txt              # Thư viện Python cần thiết
├── mask_detector_3class.h5       # Mô hình 3 lớp (Đeo đúng / Đeo sai / Không đeo)
├── mask_detector.model           # Mô hình 2 lớp (Đeo / Không đeo)
├── class_names.json              # Danh sách nhãn mô hình 3 lớp
├── face_detector/                # SSD ResNet-10 (deploy.prototxt + .caffemodel)
├── splits.csv                    # Phân chia tập Train / Val / Test (6.733 ảnh)
├── plot_3class.png               # Biểu đồ quá trình huấn luyện 3 lớp
├── plot.png                      # Biểu đồ quá trình huấn luyện 2 lớp
├── confusion_matrix.png          # Ma trận nhầm lẫn
├── train_mask_detector_3class.py # Script huấn luyện mô hình 3 lớp
├── train_mask_detector.py        # Script huấn luyện mô hình 2 lớp
├── detect_mask_video_3class.py   # Script CLI nhận diện 3 lớp
├── detect_mask_video.py          # Script CLI nhận diện 2 lớp
└── android_app/                  # Ứng dụng Android (Kotlin + TFLite)
```

## Cài đặt & chạy (Desktop)
Yêu cầu **Python 3.11** (Windows).

```powershell
python -m venv .venv_py311
.venv_py311\Scripts\Activate.ps1
pip install -r requirements.txt
python app_gui.py
```

### Đóng gói thành file `.exe`
```powershell
pip install pyinstaller
python -m PyInstaller DoAnTotNghiep.spec --noconfirm --clean
```
Kết quả nằm tại `dist/DoAnTotNghiep/DoAnTotNghiep.exe`.

## Dữ liệu huấn luyện (`dataset/`)
Thư mục `dataset/` không được đưa vào Git vì dung lượng lớn (~972 MB). Chi tiết phân bố dữ liệu (6.733 ảnh gồm `with_mask`, `mask_weared_incorrect`, `without_mask`) nằm trong `splits.csv`.

## Ghi chú
- Các thư mục dữ liệu chạy thực tế (`violations/`, `captures/`, `exports/`, `logs/`, `settings.json`) đã được loại bỏ khỏi Git để bảo vệ quyền riêng tư.
