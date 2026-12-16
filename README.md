<div align="center">

# 🚗 LPR trên RISC-V AE350 + FPGA Tăng tốc CNN INT8

### Hệ thống Nhận diện & Đọc Biển số xe Thời gian thực trên **Sipeed Tang Mega 138K Pro**

*Single-Chip HW/SW Co-Design: Lõi cứng **RISC-V AE350 (400 MHz C1-safe)** · Bộ tăng tốc **CNN 16×9 PE (144 MAC/clk)** · Camera **OV5640** → **Native 720p60 HD RGB565 DDR3 VFB + 3×3 Sharpen + Dual-HDMI OSD** · Biên dịch trực tiếp **Python → RV32IM**.*

<p>
  <img src="https://img.shields.io/badge/FPGA-Gowin%20GW5AST--138B-0f62fe?style=for-the-badge" alt="FPGA">
  <img src="https://img.shields.io/badge/CPU-RISC--V%20AE350%20400MHz%20C1-198038?style=for-the-badge" alt="RISC-V AE350">
  <img src="https://img.shields.io/badge/CNN%20Accel-16x9%20PE%20%7C%20144%20MAC%2Fclk-8a3ffc?style=for-the-badge" alt="CNN Accel">
  <img src="https://img.shields.io/badge/Timing-0%20%2F%2072%2C812%20Setup%20Violations-24a148?style=for-the-badge" alt="Timing">
</p>
<p>
  <img src="https://img.shields.io/badge/Power-731.8%20mW%20%7C%20Tj%2033.9%C2%B0C-007d79?style=for-the-badge" alt="Power">
  <img src="https://img.shields.io/badge/Verification-100%25%20Bit--Exact%20(13%2F13%20Layers)-da1e28?style=for-the-badge" alt="Bit-Exact">
  <img src="https://img.shields.io/badge/Video-Native%20720p60%20RGB565%20%2B%203x3%20Sharpen-ff832b?style=for-the-badge" alt="Video">
</p>

<p>
  <a href="#highlights">Điểm nổi bật</a> •
  <a href="#architecture">Kiến trúc</a> •
  <a href="#ppa-ai">PPA & AI</a> •
  <a href="#flash-demo">Nạp Board & Demo</a> •
  <a href="#uart-log">Log UART2</a> •
  <a href="#structure">Cấu trúc</a> •
  <a href="#docs">Tài liệu</a>
</p>

</div>

---

<a id="highlights"></a>

## Nạp bản camera Live HD v2.1

Đã có `0x5293` và trọng số `0x33D52956` thì chỉ cập nhật firmware C tại `0x600000`. Để phân tích lại ảnh cũ, chỉ cần cập nhật công cụ PC. Chạy `python Compilation_Tools/board_capture.py --analyze board_20261216_084907.zip --truth 43AB22985` hoặc chụp mới với `--port COM12 --verify-raw`. Xem [báo cáo kiểm thử](ae350_customized_demo/release/reports/live_v2_1.md).

Chạy `make flash-kit` để tạo ZIP từ bản phát hành đã kiểm tra SHA-256. Xem [hướng dẫn nạp và kiểm tra UART](ae350_customized_demo/release/README.md). Bản C dùng **`Data/Models/live/lpr_weights.bin`**. Mô hình gốc ở thư mục cha vẫn dùng cho bài kiểm thử Python và đối chiếu.

## ✨ Điểm nổi bật

<table>
<tr>
<td width="50%" valign="top">

### ⚡ Tăng tốc CNN `16×9 PE` Cư trú kép trên Chip
- **144 phép MAC INT8 song song / chu kỳ** tích hợp qua bus **64-bit AHB-Lite (`0x0100_0000`)**.
- Chứa **đồng thời cả 2 mạng AI** (`PlateNet-T+` + `PlateOCR_CTC`) chỉ với **`222,4 KB / 256 KB`** Weight BSRAM (`84,83%`) — chuyển đổi Phát hiện ↔ Đọc chữ mất **`0 ms`** nạp trọng số.
- Tốc độ thực đo RTL: **`58,28 ms/khung` (`17,2 FPS` @ 50 MHz)** cho trọn `61,55M MAC`, **nhanh hơn `11×–16×`** so với CPU thuần.

</td>
<td width="50%" valign="top">

### 🎥 Luồng Native 720p60 HD RGB565 + Lọc nét 3×3 → Dual-HDMI OSD
- Cấu hình tự động **OV5640 720p30** qua **PMOD1 + PMOD2** (SCCB + watchdog phục hồi khi cắm lại).
- **Bốn bank `1280×720` RGB565** trên DDR3 với FIFO HDMI 4096 pixel. LCD lặp khung tốt gần nhất nếu camera gửi khung lỗi. Bộ lọc nét 3×3 dùng điểm ảnh chính giữa và giữ đúng tọa độ với khung OSD với cả ba mức hiển thị.
- Detector lấy mẫu và OCR cắt vùng biển từ cùng khung HD đang được giữ. UART2 nhận phím `0` (ảnh gốc), `1` (tăng nét ⅛), `2` (tăng nét ¼). Luồng HIL dùng framebuffer 320×240.
- Firmware C quét vùng giữa 640×360 trước. Khi trượt hoặc hộp sát mép, detector quét toàn cảnh trên cùng ảnh HD. HDMI cập nhật cả hộp và chữ cùng lúc.

</td>
</tr>
<tr>
<td width="50%" valign="top">

### 🐍 Firmware Biên dịch trực tiếp Python → RV32IM
- Trình biên dịch tự phát triển [`Compilation_Tools/py2bin.py`](Compilation_Tools/py2bin.py) biên dịch trực tiếp [`lpr_ae350_app.py`](Compilation_Tools/lpr_ae350_app.py) thành mã máy **RV32IM `.bin` (`40,9 KiB`)** — **không cần GCC**.
- Song hành cùng bản đối chứng **C bare-metal** ([`src_ae350/`](ae350_customized_demo/src_ae350/)) kích thước chỉ **`20,4 KiB`**.
- Chạy đồng thời **Standalone** (tự nạp trọng số từ Flash `@ 0x700000`, không cần PC), **PC HIL UART2 CRC16**, và **Log ASCII trực tiếp về Terminal** (`P15`/`N16`, `115200 8N1`).

</td>
<td width="50%" valign="top">

### 🔬 Kiểm chứng Bit-Exact 3 chiều & Đóng Timing 100%
- **Bit-Exact 100,00%** giữa `PyTorch INT8 Golden == Verilog RTL == C AE350`: **`400/400 B`** (`PlateNet-T+`) và **`3.840/3.840 B`** (`PlateOCR_CTC`) — **0 byte sai lệch** trên toàn bộ 13 lớp CNN.
- **Gowin 0x5293** ghi nhận 0 vi phạm setup/hold trên 74.469 điểm được phân tích. Xem [ghi chú phát hành](ae350_customized_demo/release/README.md) về cảnh báo định tuyến clock và phạm vi kiểm thử.

</td>
</tr>
</table>

---

<a id="architecture"></a>

## 🏗️ Kiến trúc Hệ thống

```mermaid
flowchart TB
    subgraph FLASH["SPI Flash 16 MB (XIP)"]
        F0["0x000000 · Bitstream FPGA (.fs)"]
        F1["0x600000 · Firmware AE350 (.bin)"]
        F2["0x700000 · Trọng số AI LPRW (218 KB)"]
    end

    subgraph CPU["Hard Core RISC-V AE350 · Andes A25 @ 400 MHz (C1-safe)"]
        CORE["ILM 64KB · DLM 64KB · I-Cache ON<br/>Resize / Crop · LUT+NMS · Greedy CTC 31 lớp<br/>Standalone Controller + HIL Protocol + UART2 Log"]
    end

    subgraph IO_HOST["Giao tiếp Ngoại vi"]
        UART["USB-C UART2 P15/N16 (115200 8N1)<br/>Terminal ASCII Log + PC HIL CRC16"]
        GPIO["LED[3:0] & KEY[2:0]"]
    end

    subgraph FPGA["FPGA Fabric · Gowin GW5AST-LV138FPG676AC1/I0"]
        BUS["ahb64_interconnect_2s (64-bit AHB @ 50 MHz)"]
        DDR["3-Lane DDR3 Arbiter · 1 GB @ 400 MHz<br/>AHB (0..16 MB) + 4 bank HD RGB565"]

        subgraph CNN["lpr_cnn_accel_top (0x0100_0000 .. 0x0107_FFFF)"]
            PE["16×9 PE Array (144 MAC/clk)<br/>LineBuf + MaxPool2 + Requant48"]
            MEM["Weight BSRAM 256 KB (PlateNet + OCR)<br/>Ping/Pong BSRAM 2×64 KB · Desc 4 KB"]
            PE <--> MEM
        end

        subgraph VID["lpr_video_hdmi_top (0x0108_0000 .. 0x010A_00FF)"]
            CAP["lpr_cam_capture<br/>SCCB OV5640 + Native 720p RGB565 + 4×3 AI"]
            VFB["lpr_ddr_vfb<br/>4 bank 1280×720 RGB565 trên DDR3"]
            FB["lpr_video_fb (40 DPB)<br/>HIL 320×240 Gray8"]
            OSD["lpr_sharpen_3x3 (4 SDPB) + lpr_hdmi_osd<br/>Unsharp 3×3 · Dual DVI_TX 720p60 · 4 Box & HUD"]
            CAP --> VFB --> OSD
            CAP --> FB
        end

        BUS -->|"HADDR[24]=0"| DDR
        BUS -->|"HADDR[24]=1"| CNN
        CNN <-->|"Sideband 0x0108..0x010A"| VID
        VFB <-->|"256-bit RD/WR"| DDR
    end

    CAM["📷 OV5640 Camera<br/>PMOD1 + PMOD2 (720p30)"]
    HDMI["🖥️ Dual HDMI0 / HDMI1<br/>720p60 + Green Box & Plate Text"]

    FLASH --> CORE
    CORE <--> UART
    CORE <--> GPIO
    CORE <-->|"64-bit AHB Master"| BUS
    CAM --> CAP
    OSD --> HDMI
```

### Phân công 2 Mô hình TinyCNN INT8 (cùng nằm trong `256 KB` Weight BSRAM)

| Giai đoạn | Mô hình | Kiến trúc (`Conv3×3` + BN gộp) | Tham số | Weight + Q-Param | Peak Feature Map | Chu kỳ RTL | Thời gian @ `50 MHz` |
|---|---|---|---:|---:|---:|---:|---:|
| **1. Phát hiện biển** | **`PlateNet-T+`** | `160×128×1 → 8→16→32→48→48→5` (`10×8×5`) | `42.861` | `48.784 B` | `40.960 B ≤ 64 KB` | `1.113.749` | **`22,27 ms`** (`44,9 FPS`) |
| **2. Đọc biển 1 & 2 dòng** | **`PlateOCR_CTC`** | `160×48×1 → 16→32→64×4→64` (`60` bước CTC, 31 ký tự) | `171.312` | `173.584 B` | `30.720 B ≤ 64 KB` | `1.800.352` | **`36,01 ms`** (`27,8 FPS`) |
| **Tổng cộng / khung** | **`LPRW v1.0`** | **13 lớp CNN · `61.551.360` phép MAC** | **`214.173`** | **`222.368 B` (`84,8%`)** | **2×64 KB Ping/Pong** | **`2.914.101`** | **`58,28 ms` (`17,2 FPS`)** |

---

<a id="ppa-ai"></a>

## 📊 Kết quả PPA, Hiệu năng & Độ chính xác AI

### 1. Tài nguyên và timing sau place-and-route (GW5AST-138B, checksum `0x5293`)

| Hạng mục | Kết quả |
|---|---:|
| Logic | 17.388 / 138.240 |
| Thanh ghi | 19.572 / 139.140 |
| DSP | 76 / 298 |
| BSRAM | 315 / 340 |
| Vi phạm setup / hold trên 74.469 điểm được phân tích | 0 / 0 |
| Công suất ước tính của Gowin | 731,8 mW |

<details>
<summary>📈 <b>Xem chi tiết Fmax từng miền xung & tiến hóa PPA qua 5 vòng thiết kế</b></summary>

| Miền xung | Mục tiêu (MHz) | Fmax sau định tuyến (MHz) |
|---|---:|---:|
| CNN và AHB DDR | 50,000 | 60,025 |
| DDR3 user | 100,000 | 121,718 |
| AHB | 50,000 | 84,751 |
| HDMI | 74,167 | 102,952 |
| PCLK camera | 85,034 | 210,030 |

Chi tiết 5 vòng tối ưu xem tại [`docs/PPA_REPORT.md`](docs/PPA_REPORT.md).

</details>

### 2. Độ chính xác mô hình gốc (`FP32` vs `INT8` trên tập Test độc lập Fold 0)

| Mô hình & Tập đánh giá | Chỉ số | FP32 | **INT8 (FPGA)** | Sai lệch lượng tử |
|---|---|---:|---:|---:|
| **`PlateNet-T+`** · `test_cam` clean (`n=260`) | `F1` / `IoU` | `86,14%` / `68,78%` | **`85,71%`** / **`68,37%`** | `−0,43%` |
| **`PlateNet-T+`** · `test_cam` camera nhiễu `sev=0.8` (`n=260`) | `F1` / `IoU` | `85,93%` / `68,12%` | **`84,21%`** / **`68,21%`** | `−1,72%` |
| **`PlateOCR_CTC`** · `test_real` biển thật (`n=91`) | `Char Acc` / `Exact` | `92,86%` / `76,92%` | **`92,99%`** / **`76,92%`** | **`+0,13%` / `0,00%`** |
| ↳ Biển 1 dòng (`n=47`) / Biển 2 dòng (`n=44`) | `Exact Match` | `78,7%` / `75,0%` | **`78,7%`** / **`75,0%`** | **`0,00%`** |
| **`PlateOCR_CTC`** · `val_synth31` đủ 31 ký tự VN (`n=1.000`) | `Char Acc` / `Exact` | `87,63%` / `65,70%` | **`87,66%`** / **`65,90%`** | **`+0,03%` / `+0,20%`** |

Bản Live HD v2.1 có [báo cáo riêng](Data/Models/live/README.md).

Đánh giá cũ của đường nhận diện từ ảnh 720p dùng 87 ảnh tĩnh ở fold 0, với 91 biển đã gán nhãn. Đường cũ định vị đúng 26 biển (IoU ≥ 0,50) và đọc đúng toàn chuỗi 4 biển. Đường HD mới đạt 60 và 34 biển tương ứng, với 93 lượt detector. Trong tập này, 90/91 tâm biển nằm trong vùng quét giữa. Chạy lại bằng `Software/Dataset/.venv/bin/python Software/Dataset/eval_native_hd.py --fold 0`.

### 3. Kết quả Kiểm chứng Tự động (100% PASS)

| Lớp kiểm chứng | Công cụ / Testbench | Kết quả |
|---|---|---|
| **RTL Bộ tăng tốc CNN** | `iverilog` + [`tb_lpr_cnn_accel.v`](ae350_customized_demo/sim/tb_lpr_cnn_accel.v) | **PASS** · `400/400 B` & `3.840/3.840 B` (**0 sai lệch** trên 13/13 lớp) |
| **RTL Camera + DDR3 VFB + 3×3 Sharpen + OSD** | `make sim-video` + [`tb_video_hdmi.v`](ae350_customized_demo/sim/tb_video_hdmi.v) | **PASS** · Loại khung lỗi, giữ đúng vị trí pixel sau khi DDR3 cấp chậm, quét đủ `921.600` pixel và kiểm tra căn chỉnh ở tâm và bốn góc. |
| **Firmware C Host Bit-Exact** | [`host_verify.c`](ae350_customized_demo/src_ae350/host_verify.c) | **PASS** · `400/400 B` & `3.840/3.840 B`, đọc chuẩn `'47A54453'` |
| **Firmware Python → RV32IM** | [`sim_rv32.py`](Compilation_Tools/sim_rv32.py) | **PASS** · `CMD_PING`, `DDR3 256 KB`, `CRC16`, `CMD_RUN_LPR`, `HDMI OSD(HIL)`, `STANDALONE CAM` (`59A85353`) |
| **PC HIL End-to-End** | [`hil_uart_demo.py`](Software/HIL/hil_uart_demo.py) `--sim` | **PASS** · `4/4` biển 1 & 2 dòng (`59A85353`, `29A12353`, `81A56753`, `60A27413`), **`100%` Exact**, `0` lỗi CRC16 |

---

<a id="flash-demo"></a>

## 🚀 Nạp Board & Chạy Demo

### 1. Kiểm chứng & Build nhanh từ Mã nguồn (1 lệnh)

```bash
make verify-all      # Kiểm chứng toàn bộ: RTL CNN + RTL Video/HDMI + C host + Python RV32IM + HIL
make unpack-fpga     # Giải nén & kiểm tra SHA-256 Bitstream release (0x5293) sẵn sàng nạp board
make fpga            # Tổng hợp & PnR lại Bitstream FPGA .fs từ RTL bằng Gowin EDA (gw_sh)
make fw              # Biên dịch cả Firmware Python (py2bin.py) và Firmware C (riscv64-elf-gcc)
make ai-export       # Xuất lại trọng số gốc dùng cho Python/HIL
make flash-kit       # Tạo gói nạp Live HD v2.1 từ bản phát hành
```

### 2. Nạp vào Flash SPI 16 MB bằng Gowin Programmer

> **Sẵn sàng nạp ngay sau khi `git clone`:** Thư mục [`ae350_customized_demo/release/`](ae350_customized_demo/release/) và [`Data/Models/`](Data/Models/) đã đóng gói sẵn đủ 3 tệp nhị phân kèm `SHA256SUMS` — chỉ cần chạy `make unpack-fpga` (hoặc `python3 ae350_customized_demo/release/unpack_bitstream.py`) để bung file `.fs` trước khi nạp trên Windows/macOS/Linux. Hướng dẫn chi tiết xem tại [`ae350_customized_demo/HUONG_DAN_AE350.md`](ae350_customized_demo/HUONG_DAN_AE350.md).

| Bước | Địa chỉ Flash | Operation trên Gowin Programmer | Tệp cần nạp | Kích thước | Vai trò |
|:---:|---|---|---|---:|---|
| **1** | **`0x000000`** | `exFlash Erase,Program Arora V` | `ae350_customized_demo/impl/pnr/ae350_customized_demo.fs` *(hoặc từ `release/`)* | `42,1 MB` *(~4,5 MB flash)* | Bitstream FPGA `0x5293` (AE350 + CNN + 720p60 DDR3 VFB + 3×3 Sharpen + Dual-HDMI) |
| **2** | **`0x600000`** | `exFlash C Bin Erase,Program,Verify Arora V` | `ae350_customized_demo/release/lpr_firmware_c.bin` | `20,4 KiB` | Firmware C Live HD v2.1 |
| **3** | **`0x700000`** | `exFlash C Bin Erase,Program,Verify Arora V` | `Data/Models/live/lpr_weights.bin` | `217,6 KiB` | Ảnh trọng số kép `LPRW v1.0` cho chế độ **Standalone** |

### 3. Kết nối Phần cứng trên Sipeed Tang Mega 138K Pro Dock

| Thiết bị | Cổng trên Dock | Ghi chú |
|---|---|---|
| **Nguồn + Nạp + Log UART2** | Cổng USB-C **`JTAG\|UART`** | Dùng chung cho Gowin Programmer, Terminal log (`115200 8N1`) và PC HIL |
| **Camera OV5640 (24-pin)** | **`PMOD1` + `PMOD2`** | `PMOD1`: `D2..D7, XCLK, PCLK` · `PMOD2`: `SIOC, SIOD, VSYNC, HREF, RST, PWDN, D0..D1` |
| **Màn hình HDMI 720p60** | **`HDMI0`** và/hoặc **`HDMI1`** | Xuất song song cả 2 cổng, hiển thị khung xanh + chữ biển số + thanh HUD |

### 4. Hai Chế độ Hoạt động (chuyển đổi tự động!)

> [!TIP]
> **Chế độ A — Standalone Camera → HDMI (Không cần máy tính)**  
> Sau khi nạp đủ 3 phân vùng Flash (`0x000000`, `0x600000`, `0x700000`), cắm OV5640 + cáp HDMI rồi bật nguồn. AE350 tự tải `lpr_weights.bin` từ Flash vào `256 KB` Weight BSRAM, đọc khung camera OV5640, suy luận trên FPGA và vẽ khung xanh + biển số trực tiếp lên màn hình 720p60, đồng thời xuất log ra `UART2`.

> [!NOTE]
> **Chế độ B — PC HIL qua UART2 (Kèm phản chiếu ảnh & OSD lên HDMI)**  
> Gửi tập ảnh kiểm thử từ PC xuống board thật (hoặc chạy mô phỏng RV32IM không cần board với `--sim`):
> ```bash
> # Chạy với board thật (bỏ --load-weights nếu đã nạp lpr_weights.bin vào Flash @ 0x700000)
> Software/Dataset/.venv/bin/python Software/HIL/hil_uart_demo.py \
>     --port /dev/cu.usbserial-0001 --baud 115200 --load-weights --n 20
>
> # Chỉ kiểm tra nhanh kết nối PING + DDR3 256 KB
> Software/Dataset/.venv/bin/python Software/HIL/hil_uart_demo.py \
>     --port /dev/cu.usbserial-0001 --ping-only
>
> # Chạy mô phỏng đầy đủ RV32IM trên máy tính (không cần board)
> Software/Dataset/.venv/bin/python Software/HIL/hil_uart_demo.py --sim --n 4
> ```

---

<a id="uart-log"></a>

## 🖥️ Xem Log Terminal (`UART2 · 115200 8N1`)

Cả 2 firmware đều xuất log ASCII rõ ràng qua đúng cổng USB-C `JTAG|UART` mà **không xung đột** với giao thức nhị phân HIL (`0xAA 0x55`):

```bash
# Tìm cổng serial trên macOS
ls /dev/cu.usbserial-*

# Mở terminal (chọn 1 trong 2 lệnh)
screen /dev/cu.usbserial-XXXX 115200
# hoặc: Software/Dataset/.venv/bin/python -m serial.tools.miniterm /dev/cu.usbserial-XXXX 115200
```

**Log thực tế thu từ binary RV32IM:**

```text
=== LPR RISC-V AE350 + FPGA GW5AST-138B (Python RV32IM) ===
[LPR-AE350] HW=0x01001009 VID=0xCA56011D i2c_done=1 i2c_err=0 tmds=1 cam=1 hd=1 fcnt=1 weights=1
[LPR-AE350] Ready (115200 8N1). Press 's' for status, or connect HIL.
[CAM #1] det=1 | 59A85353 (64,81)-(204,151) sc=209 | det=25ms ocr=35ms
```

- Nhấn phím **`s`** (hoặc **`S`**, **`?`**) ngay trên terminal bất kỳ lúc nào để truy vấn trạng thái sống (`HW`, `VID`, `i2c_done`, `i2c_err`, `tmds`, `cam`, `hd`, `fcnt`, `weights`).
- *(Đóng `screen`/`miniterm` trước khi chạy `hil_uart_demo.py --port ...` để không bị tranh cổng serial.)*

---

<a id="structure"></a>

## 📁 Cấu trúc Dự án

<details open>
<summary><b>Cây thư mục mã nguồn (sạch, tách lớp rõ ràng)</b></summary>

```text
riscv-ae350-cnn-fpga/
├── Makefile                          # Lệnh 1 bước: make verify-all / fpga / fw / ai-export
├── README.md                         # Tài liệu tổng quan dự án
├── docs/                             # Đặc tả kỹ thuật đồng bộ HW/SW
│   ├── ARCHITECTURE.md               # Kiến trúc SoC, HW/SW co-design & pipeline 2 mạng
│   ├── MEMORY_MAP.md                 # Bản đồ Flash 16 MB, CPU AE350, DDR3 & BSRAM
│   ├── FPGA_MMIO_SPEC.md             # Bảng thanh ghi MMIO 0x0100_0000 & giao thức UART2 CRC16
│   ├── MODEL_FORMAT.md               # Định dạng nhị phân LPRW v1.0 & số học INT8 bit-exact
│   └── PPA_REPORT.md                 # Báo cáo PPA Post-PnR, hiệu năng RTL & độ chính xác AI
├── Data/
│   ├── Models/                       # Trọng số LPRW INT8 (lpr_weights.bin), .pt & vector vàng RTL (.hex)
│   └── Samples/test_cam/             # 24 ảnh kiểm thử 320×240 cho HIL, RV32IM sim & Demo Studio
├── ae350_customized_demo/            # Dự án Gowin FPGA + Verilog RTL + Testbench + Firmware C
│   ├── ae350_customized_demo.gprj    # Project Gowin EDA (GW5AST-LV138FPG676AC1/I0)
│   ├── build_fpga.sh                 # Script build headless Synthesis + PnR -> .fs
│   ├── release/                      # Gói sản phẩm nhị phân nạp ngay (0x5293 .fs.gz, .bin, SHA256SUMS)
│   ├── HUONG_DAN_AE350.md            # Hướng dẫn nạp Gowin Programmer & chẩn đoán board
│   ├── src/
│   │   ├── ae350_customized_demo.v   # Top SoC: AE350 + 3-Lane DDR3 + AHB Interconnect + CNN + Video HD
│   │   ├── ae350_customized_demo.cst # Ràng buộc chân I/O, PMOD1/2, HDMI0/1, UART2 P15/N16 & PLL_R[0]
│   │   ├── ae350_customized_demo.sdc # Ràng buộc thời gian đa miền xung
│   │   ├── lpr_accel/                # 6 module RTL bộ tăng tốc CNN INT8 16×9 PE
│   │   │   ├── ahb64_interconnect_2s.v
│   │   │   ├── lpr_cnn_accel_top.v
│   │   │   ├── lpr_cnn_core.v
│   │   │   ├── lpr_cnn_mems.v
│   │   │   ├── lpr_cnn_pe_array.v
│   │   │   └── lpr_cnn_requant.v
│   │   └── video_hdmi/               # Luồng Native 720p60 HD DDR3 VFB + 3×3 Sharpen + Dual-HDMI OSD
│   │       ├── tmds_cam_pll.v        # 1 PLL tạo 370,8 MHz TMDS + 74,17 MHz 720p60 + 24,2 MHz XCLK
│   │       ├── lpr_cam_capture.v     # SCCB + xuất song song Native 720p RGB565 & 320×240 AI FIFO
│   │       ├── lpr_ddr_vfb.v         # Kiểm tra khung HD, giữ khung cho OCR và phục hồi khi FIFO HDMI hụt
│   │       ├── lpr_sharpen_3x3.v     # Bộ lọc tăng nét 3×3 Laplacian Unsharp Mask (4 SDPB, 0 DSP)
│   │       ├── lpr_video_fb.v        # Dual-Clock Framebuffer AI 320×240 (32+8 = 40 DPB)
│   │       ├── lpr_hdmi_osd.v        # Bộ tạo 720p60 + tích hợp 3×3 Sharpen + 4 khung xanh & HUD
│   │       ├── lpr_video_hdmi_top.v  # Sideband MMIO 0x0108..0x010A + Dual DVI_TX (HDMI0/1)
│   │       ├── ov5640_cfg.v, lut_ov5640_rgb565_1280_720.v, dvi_tx/, i2c_master/
│   ├── sim/
│   │   ├── tb_lpr_cnn_accel.v        # Testbench tự kiểm chứng bit-exact 13/13 lớp CNN
│   │   └── tb_video_hdmi.v           # Testbench Camera DVP -> DDR3 VFB -> 3×3 Sharpen -> HDMI OSD
│   └── src_ae350/                    # Firmware C bare-metal (20,4 KiB, FPGA MMIO + CPU baseline)
│       ├── Makefile, link.ld, start.S, ae350.h
│       └── lpr_luts.h, lpr_core.{h,c}, lpr_main.c, main.c, host_verify.c
├── Compilation_Tools/                # Trình biên dịch trực tiếp Python -> RV32IM .bin (zero-GCC)
│   ├── Makefile
│   ├── py2bin.py                     # Compiler Python -> RV32IM + .rodata + CSR
│   ├── lpr_ae350_app.py              # Firmware LPR hoàn chỉnh viết bằng Python thuần (40,9 KiB)
│   ├── led_blink.py                  # Firmware test LED blink
│   └── sim_rv32.py                   # Trình mô phỏng RV32IM thực thi trực tiếp file .bin
├── Software/
│   ├── Dataset/                      # Pipeline dữ liệu, huấn luyện PyTorch & xuất INT8
│   │   ├── models.py, train.py       # PlateNet-T+ & PlateOCR_CTC
│   │   ├── export_int8.py            # fuse_bn + lượng tử INT8 + Golden Model + xuất LPRW/.hex
│   │   └── augment.py, camera.py, synth_plates.py, fetch_external.py, package_exports.py
│   ├── Demo/                         # Ứng dụng Web Demo Ảnh tĩnh & Live Camera MacBook (INT8/FP32)
│   ├── HIL/
│   │   └── hil_uart_demo.py          # Công cụ PC HIL gửi ảnh qua UART2 / mô phỏng RV32IM
│   └── Labeling/                     # Công cụ web Flask+SQLite gán nhãn nội bộ
└── Documents/                        # Slide thuyết trình (VI/EN) & video hướng dẫn
```

</details>

---

<a id="docs"></a>

## 📚 Tài liệu Kỹ thuật

| Tài liệu | Nội dung chính |
|---|---|
| [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) | Kiến trúc tổng thể SoC, phân chia HW/SW, sơ đồ khối & pipeline 2 mạng CNN |
| [`docs/MEMORY_MAP.md`](docs/MEMORY_MAP.md) | Bản đồ địa chỉ SPI Flash 16 MB, AE350 ILM/DLM, DDR3 1 GB & 256 KB Weight BSRAM |
| [`docs/FPGA_MMIO_SPEC.md`](docs/FPGA_MMIO_SPEC.md) | Bảng thanh ghi MMIO `0x0100_0000..0x010A_00FF`, Descriptor 32B & giao thức UART2 CRC16 |
| [`docs/MODEL_FORMAT.md`](docs/MODEL_FORMAT.md) | Định dạng nhị phân `LPRW v1.0` & quy tắc số học nguyên bit-exact (`requant48`) |
| [`docs/PPA_REPORT.md`](docs/PPA_REPORT.md) | Báo cáo PPA Post-PnR 5 vòng tối ưu, đo công suất, chu kỳ RTL & độ chính xác AI |
| [`ae350_customized_demo/HUONG_DAN_AE350.md`](ae350_customized_demo/HUONG_DAN_AE350.md) | Hướng dẫn thao tác Gowin Programmer, vị trí chân PMOD/HDMI & xử lý sự cố board |

---

<div align="center">
  <sub>Thiết kế & Kiểm chứng trên <b>Sipeed Tang Mega 138K Pro (Gowin GW5AST-LV138FPG676AC1/I0)</b> · RISC-V AE350 + Verilog RTL + PyTorch INT8</sub>
</div>
