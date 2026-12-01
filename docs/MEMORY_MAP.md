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

## 2. Bản đồ địa chỉ CPU AE350 (`RV32IMAFDC` @ 800 MHz)

| Vùng địa chỉ CPU | Kích thước | Bus / Slave | Mô tả |
|---|---:|---|---|
| `0x0000_0000 – 0x3FFF_FFFF` | 1 GB | 64-bit AHB Slave 0 (`HADDR[30]=0`) | **DDR3** (`gw_ahb_ddr3_top`): khung ảnh, buffer làm việc |
| `0x4000_0000 – 0x4007_FFFF` | 512 KB | 64-bit AHB Slave 1 (`HADDR[30]=1`) | **Khối tăng tốc CNN 16×9 PE** (`lpr_cnn_accel_top`) |
| `0x8000_0000 – 0x8FFF_FFFF` | 256 MB | SPI Flash XIP | Lệnh & `.rodata` (ánh xạ từ Flash vật lý `0x600000`) |
| `0xA000_0000 – 0xA000_FFFF` | 64 KB | Nội hardcore | **ILM** (Instruction Local Memory, bật trong `start.S`) |
| `0xA020_0000 – 0xA020_FFFF` | 64 KB | Nội hardcore | **DLM** (Data Local Memory: `.data`, `.bss`, stack `0xA020_F800`) |
| `0xF010_0000` | 64 KB | APB SoC | SMU (System Management Unit) |
| `0xF030_0000` | 64 KB | APB SoC | **UART2** (`ATCUART100`, `TXD=U16`, `RXD=V16`, APB 100 MHz) |
| `0xF070_0000` | 64 KB | APB SoC | **GPIO** (`LED[3:0]` active-LOW, `KEY[6:4]` input) |

---

## 3. Phân bổ vùng nhớ cố định trên DDR3 (`0x0000_0000`)

| Địa chỉ DDR3 | Kích thước | Tên ký hiệu | Mục đích |
|---|---:|---|---|
| `0x0000_0000` | 76.800 B (~75 KB) | `DDR_IMG_320x240` | Khung ảnh xám `320×240` uint8 (từ UART2 hoặc DVP) & buffer nhận lệnh |
| `0x0002_0000` | 4 KB | `DDR_WORK_BOXES` | Danh sách ứng viên & kết quả box sau NMS (24 B/box) |
| `0x0003_0000` | 8 KB | `DDR_RESP_BUF` | Bộ đệm đóng gói phản hồi nhị phân gửi PC qua UART2 |
| `0x0004_0000` | 64 KB | `DDR_CPU_PING` | Buffer Ping cho chế độ suy luận `backend="cpu"` (đối chứng) |
| `0x0005_0000` | 64 KB | `DDR_CPU_PONG` | Buffer Pong cho chế độ suy luận `backend="cpu"` (đối chứng) |
| `0x0010_0000` | 256 KB | `DDR_TEST_256K` | Vùng tự kiểm tra ghi/đọc toàn vẹn DDR3 (`CMD_DDR_TEST`) |

---

## 4. Phân bổ vùng nhớ bên trong Khối tăng tốc CNN (`0x4000_0000`)

| Địa chỉ CPU | Kích thước | BSRAM sử dụng | Mô tả |
|---|---:|---:|---|
| `0x4000_0000 – 0x4000_00FF` | 256 B | 0 (FF) | Thanh ghi điều khiển & trạng thái MMIO (`CTRL`, `STATUS`, `CYCLE_CNT`...) |
| `0x4001_0000 – 0x4001_03FF` | 1 KB | 1 | **Descriptor RAM** (`32 lớp × 32 B`, lớp `0..5` = PlateNet-T+, `6..12` = PlateOCR_CTC) |
| `0x4002_0000 – 0x4002_FFFF` | 64 KB | 32 | **Ping Fmap BSRAM** (4 bank 8-bit, hỗ trợ R/W 8/16/32-bit; peak Det = `40.960 B`) |
| `0x4003_0000 – 0x4003_FFFF` | 64 KB | 32 | **Pong Fmap BSRAM** (4 bank 8-bit, hỗ trợ R/W 8/16/32-bit; peak OCR = `30.720 B`) |
| `0x4004_0000 – 0x4007_FFFF` | 256 KB | 128 | **Unified Weight & Q-Param BSRAM** (chứa ĐỒNG THỜI cả 2 mô hình: `222.368 B` = `84,83%`) |
| `0x4008_0000 – 0x4009_2BFF` | 76.800 B | 40 (`32+8` DPB) | **Live Camera `320×240` Framebuffer** (Port A: `HCLK` Camera ghi / AE350 đọc Gray8 BT.601 hoặc ghi HIL; Port B: `74,17 MHz` HDMI đọc độc lập) |
| `0x400A_0000 – 0x400A_00FF` | 256 B | 0 (FF) | **Video & HDMI OSD Control Registers** (`VID_CTRL`, `VID_STATUS=0xCA56xxxx`, `OSD_N_BOX`, 4 slot box + chữ biển số) |
