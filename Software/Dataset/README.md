# Dataset — Chuẩn bị dữ liệu & huấn luyện **PlateNet-T + PlateOCR_CTC (160×48)**

Bộ công cụ này biến dữ liệu thật đã làm sạch trong `Data/Plate` + `Data/OCR` (**437 ảnh**, **855 biển số** 1 dòng & 2 dòng) kết hợp dữ liệu ký tự ngoài (**Chars74K 31 lớp**) thành bộ dữ liệu **sẵn sàng huấn luyện** cho:

1. **`PlateNet-T` (16.581 tham số, `160×128` xám → lưới `10×8×5`):** tìm vùng biển số.
2. **`PlateOCR_CTC` (171.312 tham số, `160×48` xám chuẩn hoá `[-1,1]` → `[64, 2, 30]` tách 32 kênh hàng trên + 32 kênh hàng dưới = 60 bước CTC):** đọc thẳng nguyên biển số (**cả 1 dòng lẫn 2 dòng**) với **31 ký tự (`0–9` + 21 chữ hoa bỏ `I, J, O, Q, W`) + `blank=31`**, **bỏ hoàn toàn bước tách từng ô ký tự Otsu + chiếu cột**.
   - Dùng 7 lớp `Conv 3×3 (SAME/VALID) + MaxPool 2×2` kèm `BatchNorm2d` (gộp 100% vào Conv weights + bias qua `fuse_bn()` khi xuất int8), feature map đỉnh `30,7 KB ≤ 41 KB`, chạy trên bộ tăng tốc CNN 16×9 PE Slide 8 của FPGA mà **không phải sửa RTL**.

---

## Chạy nhanh

```bash
cd Software/Dataset                          # đã có sẵn .venv (Python 3.12 + PyTorch MPS)

# 1. Tải & đóng gói bộ 31 lớp ký tự chữ in từ Internet (Chars74K) -> Data/External/
.venv/bin/python fetch_external.py

# 2. Sinh 20.000 biển tổng hợp 31 lớp (1 dòng + 2 dòng) -> Data/Aug/ocr_synth/
.venv/bin/python synth_plates.py --n-train 20000 --n-val 1000 --overwrite

# 3. Tăng cường dữ liệu thật (CHỈ từ fold 2-4 = train; tự đóng gói train/val/test_real_160x48.npz)
.venv/bin/python augment.py --folds 2,3,4 --target 10000 --ocr-target 10000 --overwrite

# 4. Huấn luyện trực tiếp cả 2 mạng -> Data/Models/{platenet_t.pt, plateocr_ctc.pt}
.venv/bin/python train.py --model both

# 5. Kiểm chứng khoa học CV theo phiên chụp -> Data/Proof/REPORT.md
.venv/bin/python train_eval.py --quick --folds 0 --no-baseline   # chạy nhanh (~1 phút)
.venv/bin/python train_eval.py                                   # CV 5 fold đầy đủ
```

---

## 1. Cấu trúc dữ liệu đã chuẩn bị (`Data/`)

| Thư mục / Tệp | Nội dung | Dùng cho |
|---|---|---|
| `Data/Plate/` | 437 ảnh thật (xoay đứng, sạch ảnh trùng) + nhãn YOLO (`train` 262 · `val` 88 · `test` 87 theo phiên chụp) | Val / Test thật của `PlateNet-T` |
| `Data/OCR/` | 855 crop biển gốc + `labels.tsv`, `boxes.tsv` (đã sửa 15 nhãn gõ nhầm, `0` typo hiếm) | Nguồn sinh `ocr/*_real_160x48.npz` |
| `Data/External/chars74k_31.npz` | **31.326 ký tự chữ in 32×32** phủ đủ **31/31 lớp** (≥ 1.000 mẫu/lớp, lọc dingbat) | Nguồn phông chữ cho `synth_plates.py` |
| `Data/Aug/plate/` | **10.000 khung `320×240`** (~6% âm tính) + nhãn YOLO biến đổi chính xác theo homography (chỉ từ fold 2–4) | Train `PlateNet-T` |
| `Data/Aug/ocr/plates_ctc.npz` | **10.000 crop `160×48` xám** từ biển thật fold 2–4 qua `camera.degrade()` | Train `PlateOCR_CTC` (50%/batch) |
| `Data/Aug/ocr/{train,val,test}_real_160x48.npz` | Crop biển thật nguyên bản `160×48` chia rạch ròi theo fold `train` / `val` / `test` | Val / Test thật của `PlateOCR_CTC` |
| `Data/Aug/ocr_synth/train_synth_160x48.npz` | **20.000 biển tổng hợp `160×48`** (50% 1 dòng, 50% 2 dòng, phủ đều **31/31 lớp** gồm cả 17 chữ thiếu ở sa bàn) | Train `PlateOCR_CTC` (50%/batch) |
| `Data/Aug/ocr_synth/val_synth31_160x48.npz` | **1.000 biển tổng hợp `160×48`** từ phông chữ/font_id tách rời để kiểm tra nhận diện đủ 31 lớp | Val 31 lớp |

> **Lưu ý chống rò rỉ:** `Data/Aug/plate/` và `Data/Aug/ocr/plates_ctc.npz` chỉ sinh từ **fold 2–4** (`train`). Tập `val` (fold 1) và `test` (fold 0) hoàn toàn tách biệt.

---

## 2. Vì sao bỏ bước tách từng ô ký tự?

Trên 855 box thật hiện có, thuật toán tách ký tự Otsu + chiếu cột của firmware (`v1`) chỉ tách đúng số ký tự ở **0%–1%** box (và `v2` chỉ đạt **8%** trên toàn bộ hoặc ~23% trên box 1 dòng sạch), đồng thời 87,8% vạch chia gán tay cũ bị kéo lệch sang mép cản xe.

Chuyển sang **`PlateOCR_CTC` (`160×48 → [64, 2, 30]` tách 32+32 kênh = 60 bước, `blank = 31`)**:
- Không cần vạch chia từng ký tự khi gán nhãn và không cần Otsu + chiếu cột trên firmware (AE350 chỉ cần greedy argmax hàng trên `y=0`, kênh `0..31` nối hàng dưới `y=1`, kênh `32..63` bằng `@micropython.viper`).
- Cùng một đầu vào `160×48` đọc được cả **biển 1 dòng** lẫn **biển 2 dòng** (24 px/hàng trên biển 2 dòng, đủ nét cho ký tự).
- Khi nạp sang `train.py`, trộn 50% crop thật tăng cường + crop thật sạch fold train với 50% biển tổng hợp 31 lớp giúp mô hình vừa khớp ngoại hình tem xe sa bàn thật vừa học đủ **31/31 ký tự**.

---

## 3. Các script trong `Software/Dataset/`

| Tệp | Chức năng |
|---|---|
| `clean_labels.py` | Sửa 15 nhãn gõ nhầm đã kiểm chứng + đánh dấu bỏ qua 3 ảnh trùng trong `labeling.db` (idempotent, tự backup trước khi sửa) |
| `fetch_external.py` | Tải và đóng gói `Data/External/chars74k_31.npz` (+ kiểm thử preview) |
| `synth_plates.py` | Sinh `train_synth_160x48.npz` và `val_synth31_160x48.npz` phủ đều 31 lớp |
| `augment.py`, `camera.py` | Máy ảnh ảo, chuỗi suy giảm DVP, QA gates chống rò rỉ, xuất `plates_ctc.npz` & `*_real_160x48.npz` |
| `models.py`, `common.py` | Định nghĩa `PlateNetT`, `PlateOCR_CTC`, `ctc_loss`, `ctc_decode`, bộ nạp `Data/` |
| `train.py` | Script huấn luyện trực tiếp `PlateNet-T` & `PlateOCR_CTC`, lưu checkpoint ra `Data/Models/` |
| `train_eval.py`, `stats.py`, `report.py` | Cross-validation theo phiên chụp + bootstrap 95% CI, sinh `Data/Proof/REPORT.md` |
| `selftest.py` | Kiểm tra máy móc toàn bộ pipeline + `PlateOCR_CTC` trong sandbox tạm (không đụng `Data/`) |
| `split_eval.py` | Script đo đối chứng thuật toán tách ký tự cũ (`v1`/`v2`) trên `Data/OCR/boxes.tsv` |

Dựng lại môi trường: `python3.12 -m venv .venv && .venv/bin/pip install -r requirements.txt`.
