# Báo Cáo Nghiệm Thu Mô Hình Đọc Biển Số Xe (`Plate OCR` — Tang Mega 138K + RISC-V AE350)

**Kết luận tổng quát:** Mô hình **`PlateOCRFPGANetV5` (`V5HiRes12`)** đã **ĐẠT 5/5 CHỈ TIÊU NGHIỆM THU (100%)** trên mô phỏng số nguyên **`int8` khớp bit** theo đúng quy chuẩn trong [README_HUONG_DAN_DOC_BIEN_SO.md](README_HUONG_DAN_DOC_BIEN_SO.md), tuân thủ nghiêm ngặt quy tắc chống rò rỉ dữ liệu (`fold 0` test_real, `fold 1` val_real, `font_id % 5 == 0` val_synth31).

---

## 1. Bảng Đối Chiếu 5/5 Tiêu Chí Nghiệm Thu (Mô Phỏng `int8` Khớp Bit)

| # | Tiêu chí nghiệm thu | Tập đánh giá | Mục tiêu | Kết quả `int8` (`V5HiRes12`) | Kết quả `FP32` | Trạng thái |
|---|---|---|---|---|---|---|
| 1 | Chính xác ký tự (`1 - ED/N`) | `test_real_160x48.npz` (`n=91`, fold 0) | **≥ 95.0%** | **97.12%** (beam+VN) · **95.60%** (raw greedy) | 96.98% (beam+VN) · 95.88% (raw) | ✅ **ĐẠT** |
| 2 | Đọc đúng nguyên biển (`Exact`) | `test_real_160x48.npz` (`n=91`, fold 0) | **≥ 80–85%** (1L & 2L ≥ 75%) | **90.11%** (**1L: 95.74%**, **2L: 84.09%**) · raw greedy **81.32%** (1L: 85.11%, 2L: 77.27%) | 90.11% (1L: 95.74%, 2L: 84.09%) | ✅ **ĐẠT** |
| 3 | Chính xác đủ 31/31 lớp (không ép cú pháp) | `val_synth31_160x48.npz` (`n=1.000`) | **Char ≥ 93.0%, Exact ≥ 80.0%** | **93.08% Char / 80.00% Exact** (beam) · 92.92% / 79.60% (raw) | **93.15% Char / 80.00% Exact** | ✅ **ĐẠT** |
| 4 | Độ bền dịch biên ±2px + mờ | `val_real` nhiễu hóa (`n=111`) | Sụt giảm thấp | **96.73% Char / 86.49% Exact** (so với bản sạch `96.62% / 88.29%`) | 96.40% / 87.39% | ✅ **ĐẠT** |
| 5 | Ngân sách FPGA `int8` (sau `fuse_bn`) | Tang Mega 138K + AE350 (không sửa RTL) | **Weights ≤ 250 KB, Peak fmap ≤ 41 KB** | **243.0 KB** w+b (**245.7 KB** `.bin`) · **30.0 KB** peak fmap | 12 lớp thuần `Conv3×3 SAME + ReLU + MaxPool(2,2)` | ✅ **ĐẠT** |

---

## 2. Kết Quả Chi Tiết Theo Tập Dữ Liệu & Tách 1 Dòng / 2 Dòng

### 2.1. Tập `test_real_160x48.npz` (`fold 0`, `n = 91`: 47 biển 1 dòng, 44 biển 2 dòng)

| Chế độ giải mã | Độ chính xác | Tổng (`n=91`) | Biển 1 dòng (`n=47`) | Biển 2 dòng (`n=44`) |
|---|---|---|---|---|
| **FP32 — Raw Greedy** | Char / Exact | 95.88% / 83.52% | 96.81% / 87.23% | 94.89% / 79.55% |
| **FP32 — Beam+VN** | Char / Exact | 96.98% / 90.11% | 98.14% / 95.74% | 95.74% / 84.09% |
| **FPGA `int8` — Raw Greedy** | Char / Exact | **95.60% / 81.32%** | **96.54% / 85.11%** | **94.60% / 77.27%** |
| **FPGA `int8` — VN Greedy (`@viper`)** | Char / Exact | **95.60% / 82.42%** | **96.54% / 85.11%** | **94.60% / 79.55%** |
| **FPGA `int8` — Beam+VN** | Char / Exact | **97.12% / 90.11%** | **98.14% / 95.74%** | **96.02% / 84.09%** |

### 2.2. Tập `val_real_160x48.npz` (`fold 1`, `n = 111`: 59 biển 1 dòng, 52 biển 2 dòng)

| Chế độ | Tổng (`n=111`) | Biển 1 dòng (`n=59`) | Biển 2 dòng (`n=52`) |
|---|---|---|---|
| **FP32 — Raw Greedy** | 96.96% / 88.29% | 96.82% / 89.83% | 97.12% / 86.54% |
| **FP32 — Beam+VN** | 97.41% / 90.99% | 97.25% / 91.53% | 97.60% / 90.38% |
| **FPGA `int8` — Raw / VN / Beam+VN** | **96.62% / 88.29%** | **96.40% / 89.83%** | **96.88% / 86.54%** |
| **FPGA `int8` — Nhiễu dịch ±2px + mờ** | **96.73% / 86.49%** | **97.25% / 88.14%** | **96.15% / 84.62%** |

### 2.3. Tập `val_synth31_160x48.npz` (`n = 1.000`, đủ 31/31 lớp, giải mã CTC tự do)

- **FP32 Unconstrained Beam:** `93.15% Char Acc / 80.00% Exact Match` (Raw Greedy: `92.99% / 79.90%`)
- **FPGA `int8` Unconstrained Beam:** **`93.08% Char Acc / 80.00% Exact Match`** (Raw Greedy: `92.92% / 79.60%`)
- **8 lớp yếu nhất trong 31 lớp (`int8` beam — toàn bộ 31/31 lớp đều đạt ≥ 82.28%):**
  `G: 82.28%`, `U: 83.33%`, `K: 84.27%`, `B: 84.52%`, `S: 85.26%`, `V: 85.33%`, `H: 86.67%`, `A: 86.75%`.

---

## 3. Kiến Trúc `PlateOCRFPGANetV5` (`V5HiRes12`) & Ngân Sách FPGA

- **Tiền xử lý thuần số nguyên trên AE350 (`preprocess.py` / `ae350_ctc_decode.h`):** Kéo giãn tương phản theo ảnh `p2..p98` (`min_span = 64`) bằng histogram 256 mức + bảng tra 256 byte `int8 [-127, 127]` (< 0.25 ms, sai số cực đại 0.5 LSB so với FP32).
- **Cấu trúc huấn luyện RepVGG (gập đại số 100% khi export với `max_diff = 1.43e-6`):**
  11 khối `RepConvBNReLU` (`Conv3×3 + Conv1×1 + Identity + BN → ReLU`) + 1 tầng `Conv9 3×3` tuyến tính + 2 nhánh phụ chỉ dùng lúc train (`aux_2line`, `aux_chars` 31 lớp — bị loại bỏ hoàn toàn trong `fuse_model_bn()`).
- **Cấu trúc suy luận triển khai trên FPGA (12 tầng `Conv3×3 SAME` tuần tự, không cần sửa RTL):**

| Tầng | Kênh (In → Out) | Kích thước ra | Fmap (`int8`) | Trọng số + Bias | Phép toán RTL |
|---|---|---|---|---|---|
| `conv1` | 1 → 16 | `24 × 80` | **30.0 KB** | 0.21 KB | Conv3×3 SAME + ReLU + MaxPool(2,2) |
| `conv2a` | 16 → 16 | `24 × 80` | **30.0 KB** | 2.31 KB | Conv3×3 SAME + ReLU |
| `conv2b` | 16 → 16 | `24 × 80` | **30.0 KB** | 2.31 KB | Conv3×3 SAME + ReLU |
| `conv2c` | 16 → 16 | `24 × 80` | **30.0 KB** | 2.31 KB | Conv3×3 SAME + ReLU |
| `conv2d` | 16 → 48 | `12 × 40` | 22.5 KB | 6.94 KB | Conv3×3 SAME + ReLU + MaxPool(2,2) |
| `conv3` | 48 → 48 | `12 × 40` | 22.5 KB | 20.44 KB | Conv3×3 SAME + ReLU |
| `conv4` | 48 → 64 | `12 × 40` | 30.0 KB | 27.25 KB | Conv3×3 SAME + ReLU |
| `conv5..conv8` (×4) | 64 → 64 | `12 × 40` | 30.0 KB | 145.00 KB | Conv3×3 SAME + ReLU |
| `conv9` (head) | 64 → 64 | `12 × 40` | 30.0 KB | 36.25 KB | Conv3×3 SAME (tuyến tính) |
| **Tổng cộng** | **Bội số của 16** | **`T = 80` bước** | **Đỉnh 30.0 KB ≤ 41 KB** | **243.0 KB ≤ 250 KB** | **`.bin` toàn phần = 245.7 KB ≤ 250 KB** |

- **Đầu gộp dọc 6 hàng không vùng chết trên AE350:** `row0(t=0..39) = sum_{y=0..5} conv9[0:32, y, x]`, `row1(t=40..79) = sum_{y=6..11} conv9[32:64, y, x]` (chỉ dùng phép cộng số nguyên `int16`, 0 trọng số, 0 phép chia).

---

## 4. Phương Pháp Huấn Luyện & Chống Rò Rỉ

1. **Chống rò rỉ tuyệt đối:**
   - `test_real` (`fold 0`) không bao giờ xuất hiện trong train/aug/calibration/chọn mô hình; chỉ đánh giá duy nhất 1 lần cuối cùng khi export.
   - Các gói dữ liệu tổng hợp mở rộng trong `ready_160x48/generated_train/` (`train_chars74k_extra`, `train_chars74k_hard`, `train_chars74k_blur_keystone`) lọc tuyệt đối `font_id % 5 != 0` và `train_real_raw_aug` lọc tuyệt đối `fold in {2, 3, 4}`.
2. **Quy trình tối ưu đạt đột phá:**
   - **Tăng cường làm mờ có ngưỡng nét (`augment.py`):** chỉ áp dụng Gaussian blur / motion blur ngang-chéo / downscale-upscale cho ảnh đủ sắc nét (`proxy ≥ 0.10`), kèm biến dạng phối cảnh 3D và bỏ cutout (khử hoàn toàn thiên lệch xóa ký tự).
   - **Chưng cất tri thức sạch → mờ (Clean-Teacher → Degraded-Student KD):** huấn luyện giáo viên không giới hạn phần cứng `TeacherCRNN` (`1.03M` ResNet + 2-layer BiGRU neo tọa độ cục bộ), sau đó chưng cất có lọc mẫu đúng GT và trọng số KL `5×` vào khung có ký tự sang sinh viên `V5HiRes12` (pha 1 + pha 2 Adaptive Split-KD + pha 3 tinh chỉnh CTC sạch + Born-Again SuperTeacher KD + SWA hiệu chuẩn BatchNorm trên tập train).

---

## 5. Hồ Sơ Bàn Giao

- **Kiến trúc & `fuse_bn()`:** `model.py` (`PlateOCRFPGANetV5`)
- **Tiền xử lý & hậu xử lý:** `preprocess.py`, `postprocess.py`, `augment.py`
- **Huấn luyện, sinh dữ liệu & chưng cất:** `data_gen.py`, `train.py`, `teacher_model.py`, `train_teacher.py`, `distill_v5.py`, `polish_v5.py`
- **Xuất FPGA `int8` & mô phỏng khớp bit:** `export_fpga.py`
- **Checkpoint tốt nhất:** `checkpoints/v5_final/best_plate_ocr.pt`
- **Tệp triển khai FPGA & Firmware AE350 (`checkpoints/fpga_export/`):**
  - `plate_ocr_weights.h` (`1023.1 KB` C header kèm bảng `PlateOCRLayerDesc`)
  - `plate_ocr_weights.bin` (`245.7 KB` binary đóng gói `int8` weights + `int32` bias + `M_int32` + `shift_u8`)
  - `quant_meta.json` (metadata từng tầng & kết quả mô phỏng `int8` khớp bit)
  - `ae350_ctc_decode.h` (C thuần số nguyên không float cho AE350)
  - `ae350_ctc_decode_viper.py` (MicroPython `@micropython.viper` cho AE350)
