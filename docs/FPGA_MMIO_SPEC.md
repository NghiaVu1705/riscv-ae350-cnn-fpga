# Đặc tả Giao diện MMIO FPGA (`lpr_cnn_accel_top`)

Giao diện bus: **64-bit AHB-Lite Slave** nối qua `ahb64_interconnect_2s` trên bus `DDR_*` của lõi RISC-V AE350 (`DDR_HCLK = 50 MHz` đồng bộ hoàn toàn, không CDC).  
Địa chỉ nền: **`0x0100_0000`** (`HADDR[24] == 1`).

---

## 1. Bảng thanh ghi MMIO (`0x0100_0000 + offset`)

| Offset | Tên | Quyền | Giá trị Reset | Mô tả từng bit |
|---|---|---|---|---|
| `+0x00` | `REG_CTRL` | W | `0x00000000` | `bit[0]`: `start` (xung tự xoá, kích hoạt bộ điều phối đa lớp khi `busy=0`)<br>`bit[1]`: `soft_rst` (reset mềm FSM về `S_IDLE`) |
| `+0x04` | `REG_STATUS` | R/W1C | `0xA3500000` | `bit[0]`: `busy` (R, luôn = 1 ngay từ chu kỳ sau khi ghi `start`)<br>`bit[1]`: `done` (R/W1C — ghi `1` để xoá)<br>`bit[12:8]`: `cur_layer` (chỉ số lớp đang thực thi `0..31`)<br>`bit[31:16]`: `HW_ID = 0xA350` |
| `+0x08` | `REG_DESC_BASE` | R/W | `0x00000000` | `bit[4:0]`: chỉ số descriptor lớp bắt đầu (`0` = PlateNet-T+, `6` = PlateOCR_CTC) |
| `+0x0C` | `REG_N_LAYER` | R/W | `0x00000000` | `bit[5:0]`: tổng số lớp thực thi liên tiếp (`6` = PlateNet-T+, `7` = PlateOCR_CTC) |
| `+0x10` | `REG_CYCLE_CNT` | R | `0x00000000` | Số chu kỳ xung `DDR_HCLK` thực tế tiêu tốn cho lần suy luận gần nhất |
| `+0x14` | `REG_MAC_CNT` | R | `0x00000000` | Tổng số phép nhân-cộng INT8 đã thực thi (`PlateNet-T+`: `19.526.400`; `PlateOCR_CTC`: `42.024.960`) |
| `+0x18` | `REG_VERSION` | R | `0x01001009` | Phiên bản RTL: `v1.0` (`0x0100`), `PE_OUT=16` (`0x10`), `KERNEL=9` (`0x09`) |
| `+0x1C` | `REG_SCRATCH` | R/W | `0x00000000` | Thanh ghi 32-bit R/W kiểm tra nhanh kết nối bus AHB |

---

## 2. Cấu trúc mô tả lớp trong Descriptor RAM (`0x0101_0000 + layer_idx * 32`)

Mỗi lớp chiếm **32 byte (8 word 32-bit)** để giải mã địa chỉ bằng dịch bit `<< 5`:

| Word | Byte Offset | Bố trí bit | Ý nghĩa |
|---|---|---|---|
| `w0` | `+0x00` | `[15:0] in_bank`, `[31:16] out_bank` | `0 = Ping (0x0102_0000)`, `1 = Pong (0x0103_0000)` |
| `w1` | `+0x04` | `[7:0] flags`, `[31:8] w_word_off` | `flags`: `b0=ReLU`, `b1=MaxPool2`, `b2=SAME`, `b3=SignedOut`<br>`w_word_off`: địa chỉ word 32-bit đầu trọng số trong `Weight BSRAM` |
| `w2` | `+0x08` | `[11:0] H_in`, `[23:12] W_in` | Chiều cao (`≤ 256`) và chiều rộng (`≤ 160`) tensor đầu vào |
| `w3` | `+0x0C` | `[9:0] C_in`, `[19:10] C_out` | Số kênh vào và số kênh ra (`1..256`) |
| `w4` | `+0x10` | `[31:0] q_word_off` | Địa chỉ word 32-bit đầu bảng Q-param trong `Weight BSRAM` |
| `w5` | `+0x14` | `[31:0] s_y_f32` | Thang lượng tử đầu ra `s_y` dạng IEEE-754 float32 (tham khảo cho phần mềm) |
| `w6` | `+0x18` | `[11:0] H_out`, `[23:12] W_out` | Kích thước đầu ra sau Conv + MaxPool |
| `w7` | `+0x1C` | `0x00000000` | Dự phòng |

---

## 3. Trình tự điều khiển chuẩn từ AE350 (Python `py2bin` hoặc C)

1. *(Một lần khi khởi động)* Ghi 13 descriptor vào `0x0101_0000` và `222.368 B` trọng số vào `0x0104_0000`.
2. Ghi ảnh đầu vào đã chuẩn hoá `int8` (`pixel ^ 0x80`, thứ tự `CHW`) vào Ping BSRAM (`0x0102_0000`).
3. Xoá cờ `done`: `mem32[0x0100_0004] = 2`.
4. Chọn mô hình:
   - **PlateNet-T+:** `DESC_BASE = 0`, `N_LAYER = 6` (kết quả `5×8×10 = 400 B` nằm ở Ping `0x0102_0000`).
   - **PlateOCR_CTC:** `DESC_BASE = 6`, `N_LAYER = 7` (kết quả `64×2×30 = 3.840 B` nằm ở Pong `0x0103_0000`).
5. Kích hoạt: `mem32[0x0100_0000] = 1`.
6. Chờ hoàn tất: `while ((mem32[0x0100_0004] & 2) == 0) {}`.
7. Đọc kết quả từ Ping/Pong BSRAM và đọc `REG_CYCLE_CNT` (`0x0100_0010`) để đo thời gian suy luận chính xác theo chu kỳ phần cứng.

---

## 4. Giao thức nhị phân UART2 PC ↔ AE350

Định dạng khung chung (little-endian):
```text
[0xAA][0x55][cmd: 1B][len: 4B u32][payload: len B][crc16: 2B u16]
```
- `crc16`: CRC-16/CCITT-FALSE (`poly = 0x1021`, `init = 0xFFFF`), tính trên `[cmd + len + payload]`.
- Các mã lệnh hỗ trợ:
  - `0x01 CMD_PING`: trả `[HW_VERSION, STATUS, mcycle]` (12 B).
  - `0x02 CMD_DDR_TEST`: tự kiểm tra 256 KB DDR3, trả `[errors, cpu_cycles]` (8 B).
  - `0x03 CMD_LOAD_DESC`: nạp descriptor vào `0x0101_0000`.
  - `0x04 CMD_LOAD_WEIGHTS`: nạp từng khối trọng số vào `0x0104_0000`.
  - `0x05 CMD_RUN_LPR`: gửi khung xám `320×240` (76.800 B) → chạy trọn pipeline Det → NMS → Crop → OCR → CTC trên FPGA → trả danh sách box + chuỗi biển số + thống kê chu kỳ.
  - `0x06 CMD_CRC_MEM`: tính CRC16 toàn bộ payload đã ghi vào DDR3.
  - `0x07 CMD_RUN_CNN_RAW`: chạy tensor thô bất kỳ để kiểm chứng bit-exact từng lớp/mô hình.
  - `0x08 CMD_RUN_LPR_CPU` *(firmware C)*: chạy cùng pipeline bằng CPU AE350 để đo hệ số tăng tốc FPGA/CPU.

---

### Chụp ảnh bằng firmware C

- `0x09 CMD_SNAP_RUN` giữ ảnh HD. Phản hồi có 5 u32 (số hộp, mã khung, ms detector, ms OCR, số pixel RGB565 đã đọc), mỗi hộp 32 byte (8 u16 và 16 byte chữ). Từ cờ cuối, bit 0 báo center640, bit 1 báo xoay 180°. Khi có hộp, theo sau là 7.680 byte xám của hộp đầu. Từ v2, hai u32 cuối lưu `0x43520000 | crc16_logits` và CRC32 dữ liệu LPRW. Giá trị CRC32 bằng 0 báo không rõ trọng số, ví dụ sau khi nạp qua UART.
- `0x0A CMD_SNAP_ROI` nhận 5 u16 (x, y, rộng, cao, bước) và trả ảnh xám. `0x0B CMD_SNAP_RELEASE` nhả khung kể cả khi phân tích lỗi.
- `0x0C CMD_SNAP_INFO` từ v2.1 chỉ dùng lúc đang giữ ảnh. 12 u32 theo thứ tự gồm phiên bản `0x00020001`, CRC32 LPRW, CPU kHz, CNN kHz, chu kỳ chuẩn bị detector, CNN detector, giải mã hộp, cắt ảnh, CNN OCR, giải mã OCR, pixel detector và số lượt detector. Dùng clock CNN cho hai trường CNN và CPU cho các thời gian còn lại. Số chu kỳ giải mã OCR gồm cả đọc logits và CRC. Firmware cũ trả `0xEEEE0002` khi không hỗ trợ lệnh này.
- `--verify-raw` gửi lại tensor đầu tiên bằng `0x07` (4 u32 gồm 6, 7, 1, 3840 và 7.680 byte xám XOR 128). Phản hồi gồm số chu kỳ CNN và 3.840 byte INT8 theo CHW. Đối chiếu riêng lần chạy lại và CRC16 của lần chụp. Hai chuỗi OCR khác nhau chưa đủ chứng minh lỗi CNN.

## 5. Thanh ghi Camera OV5640 PMOD1+PMOD2 & Dual-HDMI 720p60 HD + 3×3 Sharpen OSD (`0x0108_0000 – 0x010A_00FF`)

| Địa chỉ | Tên | Quyền | Mô tả |
|---|---|---|---|
| `0x0108_0000..0x0109_2BFF` | `VID_FB` | R/W | Framebuffer AI `320×240` (40 BSRAM DPB `32+8`). Đọc từ AE350 trả về mức xám `Gray8` BT.601 tính trực tiếp từ RGB332; ghi từ AE350 khi `hil_fb_mode=1` để chiếu ảnh HIL lên HDMI. |
| `0x010A_0000` | `VID_CTRL` | R/W | `b0=cam_freeze` (khoá ghi camera khi chụp snapshot), `b1=hil_fb_mode`, `b2=osd_en` (mặc định `1`), `b3=tpg_en` (màu thử nghiệm), `b4=sharpen_disable` (`0` = bật bộ lọc tăng nét 3×3 phần cứng), `b5=live_fb` (hiển thị BSRAM và tiếp tục nhận camera khi b1=0). |
| `0x010A_0004` | `VID_STATUS` | R | `b0=i2c_done`, `b1=i2c_err`, `b2=tmds_lock`, `b3=cam_active`, `b4=hd_ready` (đã lưu ít nhất một khung HD hoàn chỉnh), `b5=hd_cam_drop` (đã loại một khung lỗi), `b6=hd_vid_underflow` (HDMI từng thiếu pixel khi quét), `[15:8]=frame_cnt`, `[31:16]=0xCA56`. Hai cờ lỗi giữ nguyên đến lần reset miền tương ứng. |
| `0x010A_0008` | `OSD_N_BOX` | R/W | `[2:0]` số biển số cần vẽ trên HDMI (`0..4`). Ghi sau cùng để công bố đồng thời các tọa độ và chuỗi đã ghi vào OSD_SLOT. Ghi 0 để xóa. |
| `0x010A_000C` | `OSD_STATS` | R/W | Độ trễ suy luận (ms) hiển thị/đọc telemetry. |
| `0x010A_0010 + k*0x1C` | `OSD_SLOT[0..3]` | W | Mỗi slot 28 B: `+0x00={y0,x0}`, `+0x04={y1,x1}` (toạ độ `320×240`, phần cứng tự nhân `4×3` lên `1280×720`), `+0x08={len,score}`, `+0x0C..+0x14` = 12 ký tự ASCII biển số. |
| `0x010A_0080` | `VID_SNAPSHOT` | R/W | Ghi 1 để giữ khung HD hoàn chỉnh gần nhất, ghi 0 để nhả. Đọc `[31:16]=0x4844`, `[15:8]` là số thứ tự khung hoàn chỉnh (modulo 256), `b0=ACK`. |
| `0x010A_0084` | `VID_SHARP` | R/W | Đọc `[31:16]=0x5348`. Ghi `0` cho ảnh gốc, `1` cho mức ⅛, `2` cho mức ¼ (mặc định). LCD nhận cấu hình tại khoảng trống giữa hai khung. `VID_CTRL[4]` có quyền tắt bộ lọc. |

Firmware chờ ACK về 0 trước khi yêu cầu khung mới. Khi ACK lên 1, AE350 đọc pixel RGB565 little-endian tại `0x00E0_0000 + 2 × (1280 × y + x)`. Khung này được giữ suốt lúc lấy mẫu detector và cắt các vùng OCR. Khi nhả, firmware chờ ACK về 0 trước khi dùng lại cửa sổ như bộ nhớ DDR thông thường. Giao diện này dùng với D-cache tắt như cấu hình khởi động của dự án.
