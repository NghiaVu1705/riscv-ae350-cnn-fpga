# Đặc tả thanh ghi MMIO bộ tăng tốc CNN RTL (`FPGA_MMIO_SPEC.md`)

Tài liệu này chốt giao diện phần cứng–phần mềm (MMIO) giữa `cnn_runtime.py` trên **RISC-V AE350** và khối tăng tốc **CNN 16×9 PE** trên FPGA **GW5AST-138B**.  
Khi bitstream mới tích hợp xong khối tăng tốc CNN RTL, chỉ cần bật `backend=1` (`FPGA`) trong `cnn_runtime.py` mà không thay đổi API tầng trên.

> **Trạng thái hiện tại:** Bitstream `ae350_customized_demo` hiện chưa gắn IP CNN RTL (`EXTENDED_MEMORY_SUBSYSTEM=false` trong `riscv_ae350_soc.ipc`). Địa chỉ nền `CNN_BASE` dưới đây là đề xuất chuẩn trên không gian ngoại vi AHB/APB của AE350 — khi bên RTL tích hợp xong chỉ cần xác nhận lại đúng hằng số `CNN_BASE` và thứ tự offset nếu có điều chỉnh.

---

## 1. Địa chỉ nền & Quy ước bus

- **Địa chỉ nền mặc định (`CNN_BASE`):** `0xE0000000` (không gian AHB/APB Slave mở rộng của AE350, tách biệt khỏi DDR3 `0x00000000`, Flash XIP `0x80000000`, ILM/DLM `0xA0000000`/`0xA0200000`, và ngoại vi SoC `0xF0000000`).
- **Độ rộng truy cập:** Tất cả thanh ghi đều là **32-bit (`mem32`)**, căn lề 4 byte, Little-Endian.
- **Địa chỉ DMA / Buffer:** Bộ tăng tốc đọc trực tiếp từ **DDR3** (hoặc nạp vào BSRAM nội qua DMA trước khi tính) theo cùng địa chỉ vật lý CPU đã quy hoạch trong [MEMORY_MAP.md](MEMORY_MAP.md).
- **Đồng bộ D-cache (`mcache_ctl` bit `DC_EN = 1`):** Do firmware `py2bin.py` đã bật cả I-cache và D-cache (`csrsi 0x7CA, 3`), khi tích hợp DMA FPGA cần bảo đảm vùng MMIO (`0xE0000000`..`0xFFFFFFFF`) là *Device / Non-cacheable* và thực hiện flush/write-back D-cache (hoặc tắt `DC_EN` tạm thời trước khi gọi IP FPGA) để DDR3 có dữ liệu mới nhất trước khi DMA đọc.

---

## 2. Bảng thanh ghi MMIO (`CNN_BASE + offset`)

| Offset | Tên | R/W | Mô tả chi tiết |
|---|---|---|---|
| `0x00` | `CTRL` | R/W | Bit `0`: `START` (ghi `1` để phát xung khởi chạy tầng, tự xoá về `0`). Bit `1`: `SOFT_RST` (ghi `1` reset máy trạng thái). Bit `2`: `IRQ_EN`. |
| `0x04` | `STATUS` | R/W1C | Bit `0`: `BUSY` (`1` khi đang chạy). Bit `1`: `DONE` (`1` khi xong tầng, ghi `1` để xoá cờ). Bit `2`: `ERR` (cấu hình không hợp lệ, vd `W > 160`). |
| `0x08` | `SRC_ADDR` | R/W | Địa chỉ DDR3 tensor đầu vào `int8` (bố trí CHW hoặc định dạng tile thống nhất). |
| `0x0C` | `DST_ADDR` | R/W | Địa chỉ DDR3 tensor đầu ra `int8` (sau ReLU & MaxPool nếu bật). |
| `0x10` | `WGT_ADDR` | R/W | Địa chỉ DDR3 mảng trọng số `W[out_c, in_c, k, k]` (`int8`). |
| `0x14` | `BIAS_ADDR` | R/W | Địa chỉ DDR3 mảng `B[out_c]` (`int32`). |
| `0x18` | `MULT_ADDR` | R/W | Địa chỉ DDR3 mảng hệ số tái lượng tử `M[out_c]` (`int32`). |
| `0x1C` | `DIM_IN` | R/W | `[31:16] = H` (chiều cao vào) · `[15:0] = W` (chiều rộng vào, `≤ 160`). |
| `0x20` | `CH_CFG` | R/W | `[31:16] = OUT_C` · `[15:0] = IN_C`. |
| `0x24` | `OP_CFG` | R/W | `[3:0] = KERNEL` (`3`/`1`) · `[7:4] = PAD` (`1`/`0`) · `[8] = POOL2` · `[9] = RELU` · `[15:10] = SHIFT` (`1..31`) · `[17:16] = OP_TYPE` (`0=CONV2D`). |
| `0x28` | `CYCLE_CNT` | R | Số chu kỳ `AHB_CLK` (100 MHz) mà bộ tăng tốc thực thi tầng vừa rồi (phục vụ đo speedup). |
| `0x2C` | `VERSION` | R | Mã nhận diện phần cứng, ví dụ `0x434E0100` (`"CN" + v1.0`) — firmware dùng để kiểm tra có khối RTL thật trên bitstream hay không (`!= 0xFFFFFFFF` và `!= 0`). |

---

## 3. Trình tự điều khiển 1 tầng từ `cnn_runtime.py` (`backend=1`)

1. Ghi xoá cờ `DONE` nếu cần: `mem32[CNN_BASE + 0x04] = 0x2`.
2. Nạp 3 địa chỉ dữ liệu:
   - `mem32[CNN_BASE + 0x08] = src_addr`
   - `mem32[CNN_BASE + 0x0C] = dst_addr`
   - `mem32[CNN_BASE + 0x10] = wgt_addr`
   - `mem32[CNN_BASE + 0x14] = bias_addr`
   - `mem32[CNN_BASE + 0x18] = mult_addr`
3. Nạp cấu hình hình học & phép tính:
   - `mem32[CNN_BASE + 0x1C] = (h << 16) | w`
   - `mem32[CNN_BASE + 0x20] = (out_c << 16) | in_c`
   - `mem32[CNN_BASE + 0x24] = (op_type << 16) | (shift << 10) | (relu << 9) | (pool2 << 8) | (pad << 4) | kernel`
4. Kích chạy: `mem32[CNN_BASE + 0x00] = 1`.
5. Chờ hoàn tất (polling với timeout bảo vệ):
   - Đợi `(mem32[CNN_BASE + 0x04] & 0x2) != 0` rồi ghi `mem32[CNN_BASE + 0x04] = 0x2` để xoá cờ `DONE`.

---

## 4. Yêu cầu khớp toán học với bản CPU (Bit-Exact)

Để kết quả chạy `backend=1` (FPGA) khớp **bit-exact** với `backend=0` (CPU) và Golden Model PC:
- Phép nhân tích chập trên `int8 × int8 → int32` cộng `bias[oc]`.
- Tái lượng tử làm tròn nửa lên giống hệt [MODEL_FORMAT.md](MODEL_FORMAT.md#L56-L65):
  `((int64(acc) * int64(M[oc])) + (1 << (shift - 1))) >> shift`.
- Kẹp về `[0, 127]` nếu `RELU=1`, hoặc `[-128, 127]` nếu `RELU=0`.
- Nếu `POOL2=1`: `MaxPool2d(2, 2)` trên giá trị `int8` đã kẹp ở trên (bỏ qua 1 hàng/cột dư nếu `conv_h` hoặc `conv_w` lẻ).
