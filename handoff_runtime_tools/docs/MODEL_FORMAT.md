# Đặc tả định dạng nhị phân `model.bin` (Mốc 3)

Định dạng `model.bin` là chuẩn lưu trữ **độc lập với kiến trúc cụ thể của từng mô hình** (thay đổi số tầng, số kênh, padding, pool hoặc dùng cho cả Detection lẫn OCR không cần sửa code runtime trên AE350). Tất cả giá trị đa byte đều dùng **Little-Endian** và căn lề **4 byte**.

---

## 1. Cấu trúc tổng thể

```text
+-----------------------------------+  0x0000
| Header (32 bytes = 8 x u32)       |
+-----------------------------------+  0x0020
| Layer Descriptor Table            |
| (n_layers x 52 bytes = 13 x u32)  |
+-----------------------------------+  0x0020 + 52 * n_layers (4-byte aligned)
| Layer 0: M[out_c] (int32)         |
|          W[out_c, in_c, k, k] (i8)|  (padded lên bội số 4 byte)
|          B[out_c] (int32)         |
+-----------------------------------+
| Layer 1: M, W, B ...              |
+-----------------------------------+
| ...                               |
+-----------------------------------+
```

---

## 2. Header (32 bytes)

| Offset | Kiểu | Tên | Mô tả |
|---|---|---|---|
| `0x00` | `u32` | `magic` | `0x314E4E43` (`"CNN1"` trong bộ nhớ: `43 4E 4E 31`) |
| `0x04` | `u32` | `version` | `1` |
| `0x08` | `u32` | `in_w` | Chiều rộng ảnh vào (ví dụ `160`) |
| `0x0C` | `u32` | `in_h` | Chiều cao ảnh vào (ví dụ `128` cho Det, `48` cho OCR) |
| `0x10` | `u32` | `in_c` | Số kênh ảnh vào (`1` cho ảnh xám) |
| `0x14` | `u32` | `n_layers` | Tổng số tầng trong mô hình |
| `0x18` | `u32` | `out_format` | `0`: tensor `int8` thô · `1`: Det lưới `5×8×10` · `2`: OCR CTC `64×2×30` |
| `0x1C` | `u32` | `in_mode` | Quy ước đầu vào `int8`: `0` = zero-centered `[-128..127]` (`x/127.5 - 1`) · `1` = `U7` `[0..127]` (`x/255`) |

---

## 3. Bảng Descriptor từng tầng (`52 bytes = 13 × u32`)

Mỗi tầng `L` nằm tại địa chỉ `base + 32 + L * 52`:

| Chỉ số `u32` | Offset | Tên | Mô tả |
|---|---|---|---|
| `0` | `+0x00` | `op_type` | `0` = `CONV2D` (stride 1, kèm ReLU + MaxPool 2×2 tuỳ chọn) |
| `1` | `+0x04` | `in_c` | Số kênh đầu vào của tầng |
| `2` | `+0x08` | `out_c` | Số kênh đầu ra của tầng |
| `3` | `+0x0C` | `h` | Chiều cao đầu vào của tầng |
| `4` | `+0x10` | `w` | Chiều rộng đầu vào của tầng |
| `5` | `+0x14` | `kernel` | Kích thước nhân tích chập (`3` hoặc `1`) |
| `6` | `+0x18` | `pad` | Đệm biên 0 xung quanh (`1` = SAME cho kernel `3×3`, `0` = VALID) |
| `7` | `+0x1C` | `pool2` | `0` = không pool · `1` = `MaxPool2d(2, 2)` ngay sau ReLU/clamp |
| `8` | `+0x20` | `relu` | `0` = giữ nguyên dấu `[-128, 127]` · `1` = `ReLU` + kẹp `[0, 127]` |
| `9` | `+0x24` | `shift` | Số bit dịch phải số học `sh` (`1 ≤ sh ≤ 31`) cho phép nhân lượng tử |
| `10` | `+0x28` | `mult_offset` | Offset (byte từ đầu `model.bin`) tới mảng `M[out_c]` (`int32`) |
| `11` | `+0x2C` | `weight_offset` | Offset (byte từ đầu `model.bin`) tới mảng `W[out_c][in_c][kernel][kernel]` (`int8`) |
| `12` | `+0x30` | `bias_offset` | Offset (byte từ đầu `model.bin`) tới mảng `B[out_c]` (`int32`) |

---

## 4. Thứ tự bố trí tensor & Phép toán số nguyên chuẩn (Bit-exact)

- **Bố trí Activation (CHW):** `addr + (c * H + y) * W + x`, kiểu **`int8` có dấu** (`mem8s` trên AE350).
- **Bố trí Weights (OIHW):** `W[oc, ic, ky, kx]` tại `weight_offset + ((oc * in_c + ic) * kernel + ky) * kernel + kx`, kiểu **`int8` có dấu**. Vùng weights được đệm `0x00` ở cuối cho đủ bội số 4 byte để `bias` và `mult` tiếp theo luôn căn lề 4 byte.
- **Kích thước đầu ra sau tầng:**
  - Trước pool: `conv_h = h + 2 * pad - kernel + 1`, `conv_w = w + 2 * pad - kernel + 1`.
  - Sau pool: nếu `pool2 == 1` thì `out_h = conv_h // 2`, `out_w = conv_w // 2`; ngược lại `out_h = conv_h`, `out_w = conv_w`.
- **Phép tính từng điểm ảnh đầu ra `(oc, oy, ox)` trước pool:**
  1. Tích luỹ `int32`:
     ```text
     acc = B[oc] + sum_{ic=0..in_c-1} sum_{ky=0..k-1} sum_{kx=0..k-1} in[ic, oy+ky-pad, ox+kx-pad] * W[oc, ic, ky, kx]
     ```
     (Điểm nằm ngoài `[0..h-1, 0..w-1]` lấy giá trị `0`).
  2. Tái lượng tử 64-bit làm tròn nửa lên (`round half up` + dịch số học `sh` bit, `1 ≤ sh ≤ 31`):
     ```text
     prod64 = int64(acc) * int64(M[oc])
     q32    = int32((prod64 + (1 << (sh - 1))) >> sh)
     ```
  3. Kích hoạt & kẹp `int8`:
     - Nếu `relu == 1`: kẹp về `[0, 127]`.
     - Nếu `relu == 0`: kẹp về `[-128, 127]`.
  4. Nếu `pool2 == 1`: lấy giá trị `max` của 4 điểm `2×2` đã kẹp `int8` tại `(2*py, 2*px) .. (2*py+1, 2*px+1)` để ghi trực tiếp ra `(py, px)`. Nhờ gộp trực tiếp MaxPool khi tính, peak feature map không bao giờ vượt quá buffer sau pool (`≤ 41 KB`).

---

## 5. Ngân sách bộ nhớ mặc định trên AE350

Theo [MEMORY_MAP.md](MEMORY_MAP.md):
- `WEIGHTS_DET`: DDR3 `0x00200000` (hoặc Flash `0x800000`)
- `WEIGHTS_OCR`: DDR3 `0x00300000` (hoặc Flash `0x900000`)
- `PING_BUF` = `0x00130000` (`64 KB`) · `PONG_BUF` = `0x00140000` (`64 KB`) — peak activation bắt buộc `≤ 41 KB` (`41.984 B`) để vừa chung với BSRAM FPGA.
