# Bản đồ Bộ nhớ — Hệ thống LPR trên RISC-V AE350 + FPGA GW5AST-138B

Tài liệu đặc tả thống nhất bản đồ địa chỉ **SPI Flash (16 MB)**, **AE350 CPU Address Space**, **DDR3 (1 GB)** và **BSRAM nội khối tăng tốc CNN** — dùng chung giữa Verilog RTL (`ae350_customized_demo/src/lpr_accel/`), firmware Python (`Compilation_Tools/lpr_ae350_app.py`) và firmware C (`ae350_customized_demo/src_ae350/`).

---

## 1. Quy hoạch SPI Flash 16 MB (`W25Q128`)

| Địa chỉ Flash vật lý | Kích thước | Nội dung | Công cụ nạp (Gowin Programmer) |
|---|---:|---|---|
| `0x000000` | ~4,5 MB | Bitstream FPGA (`impl/pnr/ae350_customized_demo.fs`) | `exFlash Erase,Program Arora V` |
| `0x600000` | tối đa 1 MB | Firmware AE350 (`.bin`, chạy XIP tại `0x8000_0000`) | `exFlash C Bin Erase,Program,Verify Arora V` |
| `0x700000` | `222.880 B` | Ảnh trọng số hợp nhất `Data/Models/lpr_weights.bin` (XIP tại **`0x8010_0000`**) | `exFlash C Bin Erase,Program,Verify Arora V` *(tự động nạp khi bật nguồn để chạy standalone Camera→HDMI không cần PC!)* |

> **Cảnh báo:** Địa chỉ firmware là **`0x600000`** (không phải `0x6000000`). Luôn giữ nguyên constraint `INS_LOC "u_Gowin_PLL_AE350/PLL_inst" PLL_R[0];` trong `src/ae350_customized_demo.cst`.

---

## 2. Bản đồ địa chỉ CPU AE350 (`RV32IMAFDC` @ 400 MHz, chuẩn chip C1)

| Vùng địa chỉ CPU | Kích thước | Bus / Slave | Mô tả |
|---|---:|---|---|
| `0x0000_0000 – 0x00FF_FFFF` | 16 MB | 64-bit AHB Slave 0 (`HADDR[24]=0`) | **DDR3** (`gw_ahb_ddr3_top`): khung ảnh AI, buffer làm việc |
| `0x0100_0000 – 0x010A_00FF` | 640 KB | 64-bit AHB Slave 1 (`HADDR[24]=1`) | **Khối tăng tốc CNN 16×9 PE + Video/HDMI OSD** (`lpr_cnn_accel_top`) *(lưu ý: AE350 cứng che bit `HADDR[30]`, nên giải mã S1 trên `HADDR[24]`)* |
| `0x8000_0000 – 0x8FFF_FFFF` | 256 MB | SPI Flash XIP (`AHB_CLK = 50 MHz`) | Lệnh & `.rodata` (ánh xạ từ Flash vật lý `0x600000`) |
| `0xA000_0000 – 0xA000_FFFF` | 64 KB | Nội hardcore | **ILM** (Instruction Local Memory, bật trong `start.S`) |
| `0xA020_0000 – 0xA020_FFFF` | 64 KB | Nội hardcore | **DLM** (Data Local Memory: `.data`, `.bss`, stack `0xA020_F800`) |
| `0xF010_0000` | 64 KB | APB SoC | SMU (System Management Unit) |
| `0xF030_0000` | 64 KB | APB SoC | **UART2** (`ATCUART100`, `TXD=P15`, `RXD=N16` qua BL616 USB-C, APB `50 MHz`, `DIV=27 → 115200 8N1`) |
| `0xF070_0000` | 64 KB | APB SoC | **GPIO** (`LED[3:0]` active-LOW, `KEY[6:4]` input) |

---

## 3. Phân bổ vùng nhớ cố định trên DDR3 (1 GB Rank 0)

| Địa chỉ DDR3 (CPU / UI) | Kích thước | Tên ký hiệu | Mục đích |
|---|---:|---|---|
| `0x0000_0000` (AHB) | 76.800 B (~75 KB) | `DDR_IMG_320x240` | Khung ảnh xám `320×240` uint8 (từ UART2 hoặc DVP) & buffer nhận lệnh |
| `0x0002_0000` (AHB) | 4 KB | `DDR_WORK_BOXES` | Danh sách ứng viên & kết quả box sau NMS (24 B/box) |
| `0x0002_FF00` (AHB) | 256 B | `DDR_STATE_*` | Biến trạng thái standalone (`fcnt`, `weights_ready`, buffer `uart_put_u32`) |
| `0x0003_0000` (AHB) | 8 KB | `DDR_RESP_BUF` | Bộ đệm đóng gói phản hồi nhị phân gửi PC qua UART2 |
| `0x0004_0000` (AHB) | 64 KB | `DDR_CPU_PING` | Buffer Ping cho chế độ suy luận `backend="cpu"` (đối chứng) |
| `0x0005_0000` (AHB) | 64 KB | `DDR_CPU_PONG` | Buffer Pong cho chế độ suy luận `backend="cpu"` (đối chứng) |
| `0x0010_0000` (AHB) | 256 KB | `DDR_TEST_256K` | Vùng tự kiểm tra ghi/đọc toàn vẹn DDR3 (`CMD_DDR_TEST`) |
| `0x00E0_0000..0x00FF_FFFF` (AHB) | 2 MiB | Cửa sổ đọc khung HD | Khi `VID_SNAPSHOT.ACK=1`, pixel hợp lệ từ `0x00E0_0000` đến `0x00FC_1FFF`. Lệnh ghi đi vào DDR thông thường. |
| DDR3, địa chỉ cổng native `{8'h20, bank[1:0], beat[15:0], 3'b000}` | 4 slot × 2 MiB | Framebuffer RGB565 | Mỗi khung chiếm 1.843.200 byte. Bank đã giao cho CPU được bảo vệ đến khi nhả, trong khi camera và HDMI dùng các bank còn lại. |

---

## 4. Phân bổ vùng nhớ bên trong Khối tăng tốc CNN (`0x0100_0000`)

| Địa chỉ CPU | Kích thước | BSRAM sử dụng | Mô tả |
|---|---:|---:|---|
| `0x0100_0000 – 0x0100_00FF` | 256 B | 0 (FF) | Thanh ghi điều khiển & trạng thái MMIO (`CTRL`, `STATUS`, `CYCLE_CNT`...) |
| `0x0101_0000 – 0x0101_03FF` | 1 KB | 1 | **Descriptor RAM** (`32 lớp × 32 B`, lớp `0..5` = PlateNet-T+, `6..12` = PlateOCR_CTC) |
| `0x0102_0000 – 0x0102_FFFF` | 64 KB | 32 | **Ping Fmap BSRAM** (4 bank 8-bit, hỗ trợ R/W 8/16/32-bit; peak Det = `40.960 B`) |
| `0x0103_0000 – 0x0103_FFFF` | 64 KB | 32 | **Pong Fmap BSRAM** (4 bank 8-bit, hỗ trợ R/W 8/16/32-bit; peak OCR = `30.720 B`) |
| `0x0104_0000 – 0x0107_FFFF` | 256 KB | 128 | **Unified Weight & Q-Param BSRAM** (chứa ĐỒNG THỜI cả 2 mô hình: `222.368 B` = `84,83%`) |
| `0x0108_0000 – 0x0109_2BFF` | 76.800 B | 40 (`32+8` DPB) | **AI Framebuffer `320×240`** (Port A: `HCLK` Camera ghi / AE350 đọc Gray8 BT.601 hoặc ghi HIL; Port B: dự phòng hiển thị HIL / trước khi HD VFB sẵn sàng) |
| `0x010A_0000 – 0x010A_00FF` | 256 B | 0 (FF) | **Video & HDMI OSD Control Registers** (`VID_CTRL` gồm `sharpen_disable`, `VID_STATUS=0xCA56xxxx` gồm `hd_ready`, `OSD_N_BOX`, 4 slot box + chữ biển số) |
