# Đặc tả Định dạng Nhị phân Mô hình (`LPRW v1.0`)

Định dạng thống nhất được tạo bởi [export_int8.py](../Software/Dataset/export_int8.py), đóng gói **cả 2 mô hình** (`PlateNet-T+` và `PlateOCR_CTC`) vào cùng một ảnh `Data/Models/lpr_weights.bin` (222.880 B) kèm các tệp `.hex` cho mô phỏng RTL.

---

## 1. Cấu trúc tệp `lpr_weights.bin`

```text
+-------------------------------------------------------+ 0x0000
| Header (32 B): magic="LPRW", ver=0x0100, n_models=2,  |
|   n_layers=13, desc_off, data_off, total_bytes,       |
|   crc32, det_conf_thr_f32                             |
+-------------------------------------------------------+ 0x0020
| Model Table (2 x 16 B = 32 B):                        |
|   Model 0 (PlateNet-T+) : first=0, n=6, 160x128       |
|   Model 1 (PlateOCR_CTC): first=6, n=7, 160x48        |
+-------------------------------------------------------+ 0x0040 (desc_off)
| Layer Descriptor Table (13 x 32 B = 416 B)            |
|   -> nạp trực tiếp vào CNN_DESC_RAM @ 0x4001_0000     |
+-------------------------------------------------------+ 0x01E0 (data_off)
| Unified Weight + Q-Param BSRAM Image (222.368 B)      |
|   -> nạp trực tiếp vào CNN_WEIGHT_RAM @ 0x4004_0000   |
+-------------------------------------------------------+
```

---

## 2. Thứ tự đóng gói trọng số & tham số lượng tử (khớp 16×9 PE)

Để khối `lpr_cnn_core.v` đọc liên tiếp không cần phép nhân địa chỉ:
- Chia `C_out` thành các nhóm (tile) `P = 16` kênh ra (`n_tiles = ceil(C_out / 16)`). Kênh dư (khi `C_out` không chia hết cho 16 như `8` hoặc `5`) được đệm bằng `0`.
- **Khối trọng số mỗi tầng:** duyệt `tile = 0 .. n_tiles-1`, bên trong `ic = 0 .. C_in-1`:
  - `16 × 9 = 144 byte` (`36 word` 32-bit little-endian): `idx = oc_local * 9 + ky * 3 + kx`.
- **Khối Q-param mỗi tầng** (8 byte = 2 word / kênh ra, đệm đủ bội 16 kênh):
  - `word 0`: `bias_q` (`int32` ở thang bộ cộng dồn `s_x * s_w`)
  - `word 1`: `(shift_u8 << 16) | mult_u16` (`mult ∈ [0, 32767]`, `shift ∈ [0, 31]`)

---

## 3. Số học nguyên Bit-Exact (PyTorch Golden == Verilog RTL == C AE350)

1. **Chuẩn hoá ảnh đầu vào không mất mát:**
   $$x_q = \text{int8}(u_8 \oplus \text{0x80}) = u_8 - 128 \in [-128, 127], \quad s_x = \frac{1}{128}$$
   Đệm viền `SAME` trong PyTorch (`0.0`) trùng khớp tuyệt đối với `x_q = 0` trong miền số nguyên.
2. **Tích chập & Cộng dồn (`int32`):**
   $$\text{acc}[oc, y, x] = b_q[oc] + \sum_{ic=0}^{C_{in}-1} \sum_{ky=0}^{2} \sum_{kx=0}^{2} x_q[ic, y+ky-\text{pad}, x+kx-\text{pad}] \cdot W_q[oc, ic, ky, kx]$$
3. **Requantization 48-bit có dấu (làm tròn half-up):**
   $$r = \begin{cases} 2^{s-1} & s > 0 \\ 0 & s = 0 \end{cases}, \qquad y_{rq} = \left(\text{int48}(\text{acc}) \cdot M + r\right) \ggg s$$
4. **Kích hoạt & Kẹp bão hoà:**
   - Nếu `ReLU = 1`: $y_q = \operatorname{clamp}(y_{rq}, 0, 127)$
   - Nếu `ReLU = 0` (tầng đầu ra): $y_q = \operatorname{clamp}(y_{rq}, -128, 127)$
5. **MaxPool 2×2 (nếu `pool2 = 1`):** lấy `max` có dấu trên khối `2×2` ngay sau bước requant.
