# Bộ Dữ Liệu 2 — Đọc Ký Tự Biển Số Xe (`Plate OCR`)

> **Lưu ý quan trọng về thiết kế:** Bạn **toàn quyền tự thiết kế kiến trúc mô hình, tiền xử lý và quy trình huấn luyện** miễn sao đọc đúng biển số đạt chỉ tiêu nghiệm thu và chạy được trong ngân sách phần cứng FPGA của nhóm. Các phân tích và kiến trúc bên dưới là **kết quả thực nghiệm đã đo trực tiếp trên bộ dữ liệu này**, giúp bạn đi đúng hướng ngay từ đầu.

---

## 1. Mục tiêu bài toán & Bảng chữ cái 31 lớp

- **Đầu vào:** Ảnh vùng biển số cắt từ Mô hình 1 (bộ dữ liệu đã dựng sẵn kích thước **`160×48` xám**, đồng thời kèm đủ **855 ảnh crop gốc chất lượng cao** trong `real_raw/` để bạn tự chọn kích thước hoặc augmentation nếu muốn).
- **Đầu ra:** Chuỗi ký tự sạch của biển số (viết hoa, **bỏ dấu gạch `-` và dấu chấm `.`**), ví dụ:
  - Biển 1 dòng: ảnh ghi `61A-123.45` → nhãn `"61A12345"`
  - Biển 2 dòng: ảnh ghi `59A` / `853.68` → nhãn `"59A85368"` (đọc **hàng trên nối tiếp hàng dưới**)
- **Bảng chữ cái cố định (31 ký tự, bỏ 5 chữ dễ nhầm `I, J, O, Q, W`):**
  ```text
  ALPHABET = "0123456789ABCDEFGHKLMNPRSTUVXYZ"   # chỉ số 0..30
  # Nếu dùng CTCLoss: CTC_BLANK = 31 -> N_CTC_CLASS = 32 (bội số đúng của 16 PE!)
  ```

---

## 2. Cấu trúc thư mục

```text
LPR_Dataset_2_Plate_OCR/
├── README_HUONG_DAN_DOC_BIEN_SO.md         # Tài liệu này
├── quickstart_dataloader.py                # Script mẫu nạp 50/50 real+synth & chấm Exact / Char Acc
├── previews/                               # Ảnh ghép để xem nhanh chất lượng từng nguồn dữ liệu
│   ├── preview_rois.png                    # Mẫu crop thật tăng cường camera
│   ├── preview_synth_ocr.png               # Mẫu biển tổng hợp 31 lớp (1 dòng & 2 dòng)
│   └── preview_chars74k.png                # Mẫu glyph 31 lớp từ Chars74K
├── ready_160x48/                           # ĐÓNG GÓI SẴN 160×48 uint8 — ĐƯA VÀO TRAIN NGAY
│   ├── plates_ctc.npz                      # 10.000 crop thật tăng cường camera (CHỈ từ fold 2-4)
│   ├── train_real_160x48.npz               # 653 crop thật gốc sạch (fold 2-4: 335 1-dòng, 318 2-dòng)
│   ├── val_real_160x48.npz                 # 111 crop thật gốc sạch (fold 1: 59 1-dòng, 52 2-dòng) -> TUNE
│   ├── test_real_160x48.npz                # 91 crop thật gốc sạch (fold 0: 47 1-dòng, 44 2-dòng)  -> CHẤM CUỐI
│   ├── train_synth_160x48.npz              # 20.000 biển tổng hợp 31 lớp (min 1.673 mẫu/lớp, ~45% 2-dòng)
│   ├── val_synth31_160x48.npz              # 1.000 biển tổng hợp 31 lớp (TÁCH font hoàn toàn) -> ĐO 31 LỚP
│   ├── alphabet.json                       # Bảng chữ cái, CTC blank=31, kích thước chuẩn
│   ├── manifest_aug_real.tsv               # Metadata từng mẫu trong plates_ctc.npz (hpx, sev, theta, retain...)
│   └── synth_report.json                   # Thống kê từng lớp ký tự trong train_synth & val_synth31
├── real_raw/                               # Ảnh crop biển gốc độ phân giải đầy đủ (dùng nếu đổi kích thước vào)
│   ├── plates/*.png                        # 855 ảnh biển gốc đã xoay đúng chiều, đã sửa nhãn sạch
│   ├── split_manifest.tsv                  # Bảng gộp sẵn: plate_file, stem, fold, split, session, text, w, h, ar, is_2line_est
│   ├── labels.tsv                          # Ánh xạ plate_file -> text
│   └── boxes.tsv                           # Thông tin box gốc trên ảnh lớn
└── external/
    └── chars74k_31.npz                     # 31.326 glyph 32×32 từ Chars74K (31/31 lớp, có font_id để tách train/val)
```

### Quy tắc chia tách & Chống rò rỉ (BẮT BUỘC)
- Dữ liệu ảnh thật được chia theo **25 phiên chụp (`session`)** vào 5 fold (`0..4`):
  - **Train:** fold `2, 3, 4` (`plates_ctc.npz`, `train_real_160x48.npz`, `train_synth_160x48.npz`).
  - **Validation:** `val_real_160x48.npz` (fold `1`, ảnh thật) + `val_synth31_160x48.npz` (kiểm tra đủ 31/31 lớp, tách font `font_id % 5 == 0` với Chars74K và tách file font hệ thống).
  - **Test:** `test_real_160x48.npz` (fold `0`, 91 biển) — **TUYỆT ĐỐI KHÔNG** đưa vào train/aug dưới mọi hình thức; chỉ đánh giá 1 lần cuối cùng.
- Nếu bạn tự sinh thêm dữ liệu tổng hợp từ `external/chars74k_31.npz`, **phải giữ nguyên quy tắc `font_id % 5 != 0` cho train** và không được đụng tới các `font_id % 5 == 0` đã giữ cho `val_synth31`.

---

## 3. Ba đặc thù & bẫy thực tế cực kỳ quan trọng của bộ dữ liệu này

Nhóm đã kiểm chứng thực nghiệm trước trên toàn bộ 855 biển thật; bạn nên nắm 3 điều sau để tránh mất thời gian đi đường vòng:

1. **KHÔNG dùng tách ký tự truyền thống (`Otsu + chiếu cột`):**
   - Thực nghiệm đo thuật toán tách ký tự cũ (`v1`/`v2`) trên toàn bộ 855 box thật cho tỷ lệ tách đúng số lượng ký tự chỉ **0%–8%** (thậm chí trên biển 1 dòng sạch nhất cũng chỉ ~23%).
   - Nguyên nhân: ~48% là **biển 2 dòng** (chiếu cột làm 2 dòng đè lên nhau), nhiều biển chụp góc nghiêng `20°–35°`, viền tem trắng mảnh sát chữ và dấu `.`/`-` hay gây nhiễu cắt.
   - **Kết luận:** Cần đọc **nguyên biển số (whole-plate / end-to-end sequence)** thay vì tách từng chữ thủ công.

2. **Dữ liệu thật thiếu 17 chữ cái (`14/31` lớp):**
   - 855 biển xe mô hình thật chỉ có `48` tổ hợp chuỗi khác nhau và chỉ xuất hiện **14/31 lớp** (`0–9, A, B, C, D`), **thiếu hoàn toàn 17 chữ cái:** `E, F, G, H, K, L, M, N, P, R, S, T, U, V, X, Y, Z`.
   - Nếu chỉ train trên ảnh thật, mô hình sẽ mù toàn bộ 17 chữ cái này (và dễ học vẹt đúng 48 chuỗi thật, đạt 100% train nhưng sụp khi đổi biển mới).
   - **Giải pháp bắt buộc:** Trộn **dữ liệu thật + dữ liệu tổng hợp 31 lớp** trong mỗi batch (ví dụ `50% real [plates_ctc + 3× train_real] + 50% train_synth`), kết hợp jitter độ sáng/tương phản để xoá chênh lệch ánh sáng giữa ảnh sa bàn (`mean ≈ 95–104`) và ảnh tổng hợp (`mean ≈ 121`).

3. **Các bài học thực nghiệm đã đo (tránh giẫm lại vết xe đổ):**
   - **Chuẩn hoá & BatchNorm với CTC:** Nếu không chuẩn hoá đầu vào về khoảng đối xứng `[-1, 1]` (qua `x / 127.5 - 1.0`) hoặc thiếu `BatchNorm2d`, `CTCLoss` ở mạng CNN nông rất dễ suy biến về dự đoán toàn ký tự rỗng `""` (char acc < 10%).
   - **Đừng ép chiều cao quá bé (`32 px`):** Biển 2 dòng ở `H=32` chỉ còn ~10 px mỗi hàng chữ → mất nét. Nâng lên **`H = 48` (`160×48`)** giúp độ chính xác biển 2 dòng tăng vọt.
   - **Giữ độ phân giải bước thời gian ngang đủ dài:** Dùng 3 tầng `MaxPool(2,2)` (stride ngang 8 → chỉ còn `18` cột) khiến mạng khó tách các số lặp (`44`, `99`, `111`) và rất yếu trên biển 2 dòng. Chỉ dùng **2 tầng `MaxPool(2,2)`** (stride ngang 4 → còn `~30` cột mỗi hàng) cho kết quả khái quát vượt trội.
   - **Tách kênh hàng trên / hàng dưới ở đầu ra (`Split-channel head`):** Với đầu ra 2 hàng `H_out = 2` (do biển 2 dòng xếp theo 2 hàng), nếu dùng chung 32 kênh đầu ra cho cả hàng trên `y=0` và hàng dưới `y=1` thì mạng rất hay bắn nhầm nhiễu ở hàng trên đối với biển 1 dòng. Chỉ cần đầu ra tầng cuối có `64` kênh (`0..31` đọc tại `y=0`, `32..63` đọc tại `y=1`, nối lại thành `T = 60` bước) là tách bạch 1 dòng vs 2 dòng mà không tốn thêm bất kỳ phần cứng nào.

---

## 4. Ràng buộc phần cứng FPGA đích (Tang Mega 138K + AE350)

Mô hình 2 chạy chung board **Tang Mega 138K Pro Dock (GW5AST-138 + RISC-V AE350)** với Mô hình 1:
- **Tổng BSRAM toàn chip:** `~765 KB` (dùng chung cho Mô hình 1 + Mô hình 2 + ping-pong buffer).
- **Ngân sách khuyến nghị cho Mô hình 2 (Plate OCR):**
  - Trọng số sau lượng tử `int8`: **≤ 180–250 KB** (baseline tham chiếu là `~171 KB`, vừa dư trong 765 KB).
  - Feature map đỉnh (activation tensor lớn nhất): **≤ 41 KB** (ví dụ `160×48` qua Conv1 `MaxPool2` có 16 kênh → `80×24×16 = 30.720 B < 40.960 B`!).
- **Khối tăng tốc CNN 16×9 PE hỗ trợ trực tiếp (không cần sửa RTL):**
  - `Conv2d 3×3` (`SAME padding=1` hoặc `VALID padding=0`, stride 1), `ReLU`, `MaxPool2d(2, 2)`.
  - `BatchNorm2d` (gộp 100% vào trọng số `int8` + bias `int32` + requant `×M >> s` khi export).
  - Chiều rộng đầu vào **`W ≤ 160`**, số kênh bội số của **`16`**.
- **Nên tránh (nếu giữ nguyên RTL hiện tại):**
  - **BiLSTM / GRU / Transformer / Attention** (chưa có khối tăng tốc phần cứng; chạy RNN trên AE350 RV32IMC rất chậm).
  - Depthwise Conv, SiLU/GELU/Mish, Reshape phức tạp giữa mạng.
- **Giải mã CTC trên RISC-V AE350:** Chỉ cần greedy argmax (`idx != prev and idx != 31`) với ~15 dòng `@micropython.viper` (< 0,2 ms).

---

## 5. Gợi ý kiến trúc & Hướng phát triển vượt baseline

### Tham chiếu đã kiểm chứng nhanh (`160×48` thuần Conv + CTC)
- Kiến trúc tham chiếu:
  `Input 160×48×1 ([-1, 1]) → 2×[Conv3×3 SAME + BN + ReLU + MaxPool2] (16, 32) → 4×[Conv3×3 VALID + BN + ReLU] (64, 64, 64, 64) → Conv3×3 VALID (64) → [B, 64, 2, 30]` → tách `[0:32, y=0]` + `[32:64, y=1]` = `T=60` bước CTC (`171.312` tham số, fmap đỉnh `30,7 KB`).
- Kết quả mới chạy nhanh `2.000` bước (`bs=128`) đã đạt trên **fold 0 chưa từng thấy**:
  - `test_real` sạch (`n=91`): **91,5% chính xác ký tự / 70,3% đúng nguyên biển** (1 dòng: `93,1% / 74,5%` · 2 dòng: `89,8% / 65,9%`).
  - `val_synth31` đủ 31/31 lớp (`n=1.000`): **85,9% chính xác ký tự / 61,9% đúng nguyên biển**.

### Hướng bạn có thể tự nghiên cứu để đẩy lên ≥ 95% Char Acc / ≥ 85% Exact Match
1. **Huấn luyện sâu hơn + Lịch học hợp lý:** Chạy 6.000–12.000 bước với Cosine / OneCycle LR, label smoothing nhẹ hoặc focal/CTC regularization, fine-tune nhẹ phần đầu/cuối.
2. **Tiền xử lý & Augmentation online cho `160×48` hoặc kích thước tự chọn (`real_raw/`):**
   - Trong `real_raw/plates/` có các biển rất nghiêng (`20°–35°`) như biển gắn góc cản xe; nếu bạn tự dùng `real_raw/`, có thể giữ nguyên tỉ lệ khung hình hoặc thêm xoay ±25°–35°, co dãn phối cảnh, mờ chuyển động/out-of-focus nhẹ, cắt mép giả lập box phát hiện lệch ±5–10% từ Mô hình 1!
   - Xem xét chuẩn hoá độ sáng cục bộ (ví dụ CLAHE / contrast normalization đơn giản viết được bằng `@viper` trên AE350) nếu thấy chênh lệch vùng bóng đổ mạnh.
3. **Thử các biến thể kiến trúc thuần CNN gọn FPGA:**
   - So sánh `160×48` vs `128×48` vs `160×40` (nhớ `80×24×16 = 30.7 KB ≤ 41 KB`).
   - Thêm nhánh phụ chỉ dùng lúc train (ví dụ dự đoán nhị phân `1 dòng` vs `2 dòng` hoặc phân loại vị trí có chữ để định hình đặc trưng, rồi **bỏ nhánh phụ khi export lên FPGA**).
   - Thử `Spatial Dropout` nhẹ hoặc `Stochastic Depth` / weight decay chống nhớ vẹt 48 chuỗi biển thật.
4. **Hậu xử lý cú pháp nhẹ trên CPU AE350 (không tốn FPGA):**
   - Sau CTC decode, có thể thử **Beam Search / constrained CTC nhẹ** hoặc kiểm tra luật biển VN thông dụng (2 ký tự đầu là số `0–9`, ký tự thứ 3 là chữ cái trong 21 chữ hợp lệ — phân biệt `8/B`, `0/D`, `5/S`, `2/Z` bằng xác suất lớp cao nhất trong tập hợp lệ tương ứng!). *Chú ý:* vẫn phải giữ chế độ đọc không ép cứng nếu gặp chuỗi bất kỳ trên `val_synth31`.
5. **Chuẩn bị lượng tử `int8` / QAT:** Kiểm tra mô hình bằng `fuse_conv_bn_eval` + QAT `int8` cuối kỳ để đảm bảo không rơi accuracy khi chuyển lên board.

---

## 6. Kiểm thử nhanh dữ liệu & Tiêu chí nghiệm thu

Chạy script mẫu để xác nhận đủ 6 tệp `.npz`, kiểm tra 50/50 batch mixing và chạy thử bộ chấm điểm:
```bash
python quickstart_dataloader.py
```

### Chỉ tiêu mục tiêu trước khi bàn giao
| Chỉ số | Tập đo | Mục tiêu đề xuất |
|---|---|---|
| **Chính xác ký tự (`1 - ED/N`)** | `test_real_160x48.npz` (`n=91`) | **≥ 95%** |
| **Đọc đúng nguyên biển (`Exact`)** | `test_real_160x48.npz` (`n=91`) | **≥ 80–85%** (cả 1 dòng & 2 dòng đều ≥ 75%) |
| **Chính xác đủ 31/31 lớp** | `val_synth31_160x48.npz` (`n=1.000`) | **Char Acc ≥ 93%**, **Exact ≥ 80%** |
| **Độ bền khi crop hơi lệch/mờ** | Crop giả lập hộp phát hiện + mờ nhẹ | Suy giảm không quá sâu so với bản sạch |
| **Ngân sách FPGA int8** | Export sau `fuse_bn` | **Weights ≤ 250 KB**, **Peak fmap ≤ 41 KB** |

### Hồ sơ bàn giao cần gửi lại cho nhóm
1. Mã nguồn huấn luyện + kiến trúc mô hình PyTorch + hàm `fuse_bn()` + script xuất `int8`.
2. Checkpoint tốt nhất (`.pt`).
3. Bảng kết quả đo đầy đủ trên **`val_real`**, **`test_real`** (tách rõ **1 dòng** vs **2 dòng**), và **`val_synth31`** (báo cáo chi tiết các chữ cái yếu nhất trong 31 lớp nếu có).
