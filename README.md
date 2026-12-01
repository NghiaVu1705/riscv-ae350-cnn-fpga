<div align="center">

# 🚗 LPR trên RISC-V AE350 + FPGA Tăng tốc CNN INT8

### Hệ thống Nhận diện & Đọc Biển số xe Thời gian thực trên **Sipeed Tang Mega 138K Pro**

*Single-Chip HW/SW Co-Design: Lõi cứng **RISC-V AE350 (800 MHz)** · Bộ tăng tốc **CNN 16×9 PE (144 MAC/clk)** · Camera **OV5640 (PMOD1+PMOD2)** · **Dual-HDMI 720p60 OSD** · Biên dịch trực tiếp **Python → RV32IM**.*

<p>
  <img src="https://img.shields.io/badge/FPGA-Gowin%20GW5AST--138B-0f62fe?style=for-the-badge" alt="FPGA">
  <img src="https://img.shields.io/badge/CPU-RISC--V%20AE350%20800MHz-198038?style=for-the-badge" alt="RISC-V AE350">
  <img src="https://img.shields.io/badge/CNN%20Accel-16x9%20PE%20%7C%20144%20MAC%2Fclk-8a3ffc?style=for-the-badge" alt="CNN Accel">
  <img src="https://img.shields.io/badge/Timing-0%20%2F%2064%2C867%20Setup%20Violations-24a148?style=for-the-badge" alt="Timing">
</p>
<p>
  <img src="https://img.shields.io/badge/Power-750.2%20mW%20%7C%20Tj%2034.2%C2%B0C-007d79?style=for-the-badge" alt="Power">
  <img src="https://img.shields.io/badge/Verification-100%25%20Bit--Exact%20(13%2F13%20Layers)-da1e28?style=for-the-badge" alt="Bit-Exact">
  <img src="https://img.shields.io/badge/Video-OV5640%20%E2%86%92%20Dual--HDMI%20720p60%20OSD-ff832b?style=for-the-badge" alt="Video">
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

## ✨ Điểm nổi bật

<table>
<tr>
<td width="50%" valign="top">

### ⚡ Tăng tốc CNN `16×9 PE` Cư trú kép trên Chip
- **144 phép MAC INT8 song song / chu kỳ** tích hợp qua bus **64-bit AHB-Lite (`0x4000_0000`)**.
- Chứa **đồng thời cả 2 mạng AI** (`PlateNet-T+` + `PlateOCR_CTC`) chỉ với **`222,4 KB / 256 KB`** Weight BSRAM (`84,83%`) — chuyển đổi Phát hiện ↔ Đọc chữ mất **`0 ms`** nạp trọng số.
- Tốc độ thực đo RTL: **`58,28 ms/khung` (`17,2 FPS` @ 50 MHz)** cho trọn `61,55M MAC`, **nhanh hơn `11×–16×`** so với CPU thuần.

</td>
<td width="50%" valign="top">

### 🎥 Trọn luồng Camera OV5640 → Dual-HDMI 720p60 OSD
- Cấu hình tự động **OV5640 720p30** qua **PMOD1 + PMOD2** (SCCB + watchdog phục hồi khi cắm lại).
- Framebuffer Dual-Clock **`320×240` (`40 DPB`)** + Async CDC FIFO (`1 BSRAM`), xuất đồng thời **HDMI0 & HDMI1 `1280×720@60Hz`**.
- Lớp **OSD phần cứng (`0 BSRAM`)** vẽ tối đa 4 khung xanh, chữ biển số (font `8×8` LUT) & thanh trạng thái HUD thời gian thực; tự chuyển mẫu màu kiểm tra khi chưa cắm camera.

</td>
</tr>
<tr>
<td width="50%" valign="top">

### 🐍 Firmware Biên dịch trực tiếp Python → RV32IM
- Trình biên dịch tự phát triển [`Compilation_Tools/py2bin.py`](Compilation_Tools/py2bin.py) biên dịch trực tiếp [`lpr_ae350_app.py`](Compilation_Tools/lpr_ae350_app.py) thành mã máy **RV32IM `.bin` (`28,3 KB`)** — **không cần GCC**.
- Song hành cùng bản đối chứng **C bare-metal** ([`src_ae350/`](ae350_customized_demo/src_ae350/)) kích thước chỉ **`6,2 KB`**.
- Chạy đồng thời **Standalone** (tự nạp trọng số từ Flash `@ 0x700000`, không cần PC), **PC HIL UART2 CRC16**, và **Log ASCII trực tiếp về Terminal**.

</td>
<td width="50%" valign="top">

### 🔬 Kiểm chứng Bit-Exact 3 chiều & Đóng Timing 100%
- **Bit-Exact 100,00%** giữa `PyTorch INT8 Golden == Verilog RTL == C AE350`: **`400/400 B`** (`PlateNet-T+`) và **`3.840/3.840 B`** (`PlateOCR_CTC`) — **0 byte sai lệch** trên toàn bộ 13 lớp CNN.
- **Post-PnR sạch hoàn toàn** (`GW5AST-138B`, CheckSum `0xE516`): **`0 / 64.867` vi phạm setup** trên mọi miền xung, tiêu thụ chỉ **`750,2 mW` (`Tj = 34,2°C`)** không cần tản nhiệt.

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

    subgraph CPU["Hard Core RISC-V AE350 · Andes A25 @ 800 MHz"]
        CORE["ILM 64KB · DLM 64KB · I-Cache ON<br/>Resize / Crop · LUT+NMS · Greedy CTC 31 lớp<br/>Standalone Controller + HIL Protocol + UART2 Log"]
    end

    subgraph IO_HOST["Giao tiếp Ngoại vi"]
        UART["USB-C UART2 (115200 8N1)<br/>Terminal ASCII Log + PC HIL CRC16"]
        GPIO["LED[3:0] & KEY[2:0]"]
    end

    subgraph FPGA["FPGA Fabric · Gowin GW5AST-LV138FPG676AC1/I0"]
        BUS["ahb64_interconnect_2s (64-bit AHB @ 50 MHz)"]
        DDR["DDR3 Controller · 1 GB @ 400 MHz<br/>(0x0000_0000 .. 0x3FFF_FFFF)"]

        subgraph CNN["lpr_cnn_accel_top (0x4000_0000 .. 0x4007_FFFF)"]
            PE["16×9 PE Array (144 MAC/clk)<br/>LineBuf + MaxPool2 + Requant48"]
            MEM["Weight BSRAM 256 KB (PlateNet + OCR)<br/>Ping/Pong BSRAM 2×64 KB · Desc 4 KB"]
            PE <--> MEM
        end

        subgraph VID["lpr_video_hdmi_top (0x4008_0000 .. 0x400A_00FF)"]
            CAP["lpr_cam_capture<br/>SCCB OV5640 + 4×3 + CDC FIFO"]
            FB["lpr_video_fb<br/>Dual-Clock 320×240 (40 DPB)"]
            OSD["lpr_hdmi_osd + Dual DVI_TX<br/>1280×720@60Hz · 4 Box · Font 8×8 · HUD"]
            CAP --> FB --> OSD
        end

        BUS -->|"HADDR[30]=0"| DDR
        BUS -->|"HADDR[30]=1"| CNN
        CNN <-->|"Sideband 0x4008..0x400A"| VID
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

### 1. Tài nguyên, Timing & Công suất Post-PnR (`GW5AST-138B`, CheckSum `0xE516`)

| Hạng mục | Kết quả Thực đo Post-PnR | Giới hạn / Yêu cầu | Đánh giá |
|---|---:|---:|---|
| **Logic (`LUT + ALU`)** | `15.876` (`12%`) | `138.240` | Rất gọn, dư `88%` |
| **Registers (`FF`)** | `16.250` (`12%`) | `138.240` | Pipeline tối ưu |
| **DSP Blocks** | `76 / 298` (`26%`) | `298` | `0 DSP` cho khối Video/HDMI |
| **BSRAM (`18 Kb`)** | `323 / 340` (`95%`) | `340` | Trọn 2 mạng AI + Ping/Pong + FB `40 DPB`, dư `17` |
| **Setup Violated Endpoints** | **`0 / 64.867`** | `0` | **Đóng timing 100% toàn chip** |
| **Công suất toàn chip** | **`750,23 mW`** (`97,4` tĩnh + `652,8` động) | `Tj = 34,2°C` | **Chạy mát không cần quạt/tản nhiệt** |

<details>
<summary>📈 <b>Xem chi tiết Fmax từng miền xung & tiến hóa PPA qua 4 vòng thiết kế</b></summary>

| Miền xung | Mục tiêu | Fmax Post-PnR | Setup / Hold | Ghi chú tối ưu |
|---|---:|---:|---:|---|
| `ae350_ddr_clk` *(CNN + VFB)* | `50,00 MHz` | **`56,086 MHz`** | `0 / 0` | Đăng ký `gray8_q` cắt đường DPB→AE350 (`+2,17 ns` slack) |
| `ae350_ahb_clk` *(AHB/APB)* | `100,00 MHz` | **`100,092 MHz`** | `0 / 0` | Đạt chuẩn `100 MHz` |
| `hdmi_video_clk` *(720p60 OSD)* | `74,17 MHz` | **`86,341 MHz`** | `0 / 0` | Pipeline Stage 2b cắt `29 → 12` tầng logic (`+1,90 ns` slack) |
| `cmos_pclk` *(OV5640 PMOD)* | `85,03 MHz` | **`165,184 MHz`** | `0 / 0` | Dư gần **2×** tốc độ OV5640 720p30 |

Chi tiết 4 vòng tối ưu xem tại [`docs/PPA_REPORT.md`](docs/PPA_REPORT.md).

</details>

### 2. Độ chính xác Mô hình AI (`FP32` vs `INT8` trên tập Test độc lập Fold 0)

| Mô hình & Tập đánh giá | Chỉ số | FP32 | **INT8 (FPGA)** | Sai lệch lượng tử |
|---|---|---:|---:|---:|
| **`PlateNet-T+`** · `test_cam` clean (`n=260`) | `F1` / `IoU` | `86,14%` / `68,78%` | **`85,71%`** / **`68,37%`** | `−0,43%` |
| **`PlateNet-T+`** · `test_cam` camera nhiễu `sev=0.8` (`n=260`) | `F1` / `IoU` | `85,93%` / `68,12%` | **`84,21%`** / **`68,21%`** | `−1,72%` |
| **`PlateOCR_CTC`** · `test_real` biển thật (`n=91`) | `Char Acc` / `Exact` | `92,86%` / `76,92%` | **`92,99%`** / **`76,92%`** | **`+0,13%` / `0,00%`** |
| ↳ Biển 1 dòng (`n=47`) / Biển 2 dòng (`n=44`) | `Exact Match` | `78,7%` / `75,0%` | **`78,7%`** / **`75,0%`** | **`0,00%`** |
| **`PlateOCR_CTC`** · `val_synth31` đủ 31 ký tự VN (`n=1.000`) | `Char Acc` / `Exact` | `87,63%` / `65,70%` | **`87,66%`** / **`65,90%`** | **`+0,03%` / `+0,20%`** |

### 3. Kết quả Kiểm chứng Tự động (100% PASS)

| Lớp kiểm chứng | Công cụ / Testbench | Kết quả |
|---|---|---|
| **RTL Bộ tăng tốc CNN** | `iverilog` + [`tb_lpr_cnn_accel.v`](ae350_customized_demo/sim/tb_lpr_cnn_accel.v) | **PASS** · `400/400 B` & `3.840/3.840 B` (**0 sai lệch** trên 13/13 lớp) |
| **RTL Camera + Dual-HDMI OSD** | `iverilog` + [`tb_video_hdmi.v`](ae350_customized_demo/sim/tb_video_hdmi.v) | **PASS** · `921.600/921.600 px` 720p60, `6.112` px khung, `816` px chữ, `1.908` px HUD |
| **Firmware C Host Bit-Exact** | [`host_verify.c`](ae350_customized_demo/src_ae350/host_verify.c) | **PASS** · `400/400 B` & `3.840/3.840 B`, đọc chuẩn `'47A54453'` |
| **Firmware Python → RV32IM** | [`sim_rv32.py`](Compilation_Tools/sim_rv32.py) | **PASS** · `CMD_PING`, `DDR3 256 KB`, `CRC16`, `CMD_RUN_LPR`, `HDMI OSD(HIL)`, `STANDALONE CAM` (`59A85353`) |
| **PC HIL End-to-End** | [`hil_uart_demo.py`](Software/HIL/hil_uart_demo.py) `--sim` | **PASS** · `4/4` biển 1 & 2 dòng (`59A85353`, `29A12353`, `81A56753`, `60A27413`), **`100%` Exact**, `0` lỗi CRC16 |

---

<a id="flash-demo"></a>

## 🚀 Nạp Board & Chạy Demo

### 1. Kiểm chứng & Build nhanh từ Mã nguồn (1 lệnh)

```bash
make verify-all      # Kiểm chứng toàn bộ: RTL CNN + RTL Video/HDMI + C host + Python RV32IM + HIL
make fpga            # Tổng hợp & PnR Bitstream FPGA .fs bằng Gowin EDA (gw_sh)
make fw              # Biên dịch cả Firmware Python (py2bin.py) và Firmware C (riscv64-elf-gcc)
make ai-export       # Xuất lại trọng số INT8 (lpr_weights.bin + rtl_hex/)
```

### 2. Nạp vào Flash SPI 16 MB bằng Gowin Programmer

Hướng dẫn chi tiết xử lý lỗi kết nối xem tại [`ae350_customized_demo/HUONG_DAN_AE350.md`](ae350_customized_demo/HUONG_DAN_AE350.md).

| Bước | Địa chỉ Flash | Operation trên Gowin Programmer | Tệp cần nạp | Kích thước | Vai trò |
|:---:|---|---|---|---:|---|
| **1** | **`0x000000`** | `exFlash Erase,Program Arora V` | `ae350_customized_demo/impl/pnr/ae350_customized_demo.fs` | `41 MB` *(~4,5 MB flash)* | Bitstream FPGA (AE350 + CNN + OV5640 + Dual-HDMI) |
| **2** | **`0x600000`** | `exFlash C Bin Erase,Program,Verify Arora V` | `Compilation_Tools/out/lpr_ae350_app.bin` *(hoặc `src_ae350/build/lpr_firmware.bin`)* | `28,3 KB` *(hoặc `6,2 KB`)* | Firmware RISC-V AE350 XIP (`0x8000_0000`) |
| **3** | **`0x700000`** | `exFlash C Bin Erase,Program,Verify Arora V` | `Data/Models/lpr_weights.bin` | `217,7 KB` | Ảnh trọng số kép `LPRW v1.0` cho chế độ **Standalone** |

### 3. Kết nối Phần cứng trên Sipeed Tang Mega 138K Pro Dock

| Thiết bị | Cổng trên Dock | Ghi chú |
|---|---|---|
| **Nguồn + Nạp + Log UART2** | Cổng USB-C **`JTAG\|UART`** | Dùng chung cho Gowin Programmer, Terminal log (`115200 8N1`) và PC HIL |
| **Camera OV5640 (24-pin)** | **`PMOD1` + `PMOD2`** | `PMOD1`: `D2..D7, XCLK, PCLK` · `PMOD2`: `SIOC, SIOD, VSYNC, HREF, RST, PWDN, D0..D1` |
| **Màn hình HDMI 720p60** | **`HDMI0`** và/hoặc **`HDMI1`** | Xuất song song cả 2 cổng, hiển thị khung xanh + chữ biển số + thanh HUD |

### 4. Hai Chế độ Hoạt động (chuyển đổi tự động!)

> [!TIP]
> **Chế độ A — Standalone Camera → HDMI (Không cần máy tính)**  
> Sau khi nạp đủ 3 phân vùng Flash (`0x000000`, `0x600000`, `0x700000`), cắm OV5640 + cáp HDMI rồi bật nguồn. AE350 tự tải `lpr_weights.bin` từ Flash vào `256 KB` Weight BSRAM, đọc khung camera OV5640, suy luận trên FPGA và vẽ khung xanh + biển số trực tiếp lên màn hình 720p60 (~`17 FPS`), đồng thời xuất log ra `UART2`.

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
[LPR-AE350] HW=0x01001009 VID=0xCA56010D i2c_done=1 i2c_err=0 tmds=1 cam=1 fcnt=1 weights=1
[LPR-AE350] Ready (115200 8N1). Press 's' for status, or connect HIL.
[CAM #1] det=1 | 59A85353 (64,81)-(204,151) sc=209 | det=25ms ocr=35ms
```

- Nhấn phím **`s`** (hoặc **`S`**, **`?`**) ngay trên terminal bất kỳ lúc nào để truy vấn trạng thái sống (`HW`, `VID`, `i2c_done`, `i2c_err`, `tmds`, `cam`, `fcnt`, `weights`).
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
│   ├── FPGA_MMIO_SPEC.md             # Bảng thanh ghi MMIO 0x4000_0000 & giao thức UART2 CRC16
│   ├── MODEL_FORMAT.md               # Định dạng nhị phân LPRW v1.0 & số học INT8 bit-exact
│   └── PPA_REPORT.md                 # Báo cáo PPA Post-PnR, hiệu năng RTL & độ chính xác AI
├── ae350_customized_demo/            # Dự án Gowin FPGA + Verilog RTL + Testbench + Firmware C
│   ├── ae350_customized_demo.gprj    # Project Gowin EDA (GW5AST-LV138FPG676AC1/I0)
│   ├── build_fpga.sh                 # Script build headless Synthesis + PnR -> .fs
│   ├── HUONG_DAN_AE350.md            # Hướng dẫn nạp Gowin Programmer & chẩn đoán board
│   ├── src/
│   │   ├── ae350_customized_demo.v   # Top SoC: AE350 + DDR3 + AHB Interconnect + CNN + Video
│   │   ├── ae350_customized_demo.cst # Ràng buộc chân I/O, PMOD1/2, HDMI0/1 & PLL_R[0]
│   │   ├── ae350_customized_demo.sdc # Ràng buộc thời gian đa miền xung
│   │   ├── lpr_accel/                # 6 module RTL bộ tăng tốc CNN INT8 16×9 PE
│   │   │   ├── ahb64_interconnect_2s.v
│   │   │   ├── lpr_cnn_accel_top.v
│   │   │   ├── lpr_cnn_core.v
│   │   │   ├── lpr_cnn_mems.v
│   │   │   ├── lpr_cnn_pe_array.v
│   │   │   └── lpr_cnn_requant.v
│   │   └── video_hdmi/               # Luồng Camera OV5640 + 40-BSRAM FB + Dual-HDMI OSD
│   │       ├── tmds_cam_pll.v        # 1 PLL tạo 370,8 MHz TMDS + 74,17 MHz 720p60 + 24,2 MHz XCLK
│   │       ├── lpr_cam_capture.v     # SCCB + bắt 1280×720→320×240 + Async CDC FIFO (1 BSRAM)
│   │       ├── lpr_video_fb.v        # Dual-Clock Framebuffer 320×240 (32+8 = 40 DPB)
│   │       ├── lpr_hdmi_osd.v        # Bộ tạo 720p60 + vẽ 4 khung xanh & chữ biển số (0 BSRAM)
│   │       ├── lpr_video_hdmi_top.v  # Sideband MMIO 0x4008..0x400A + Dual DVI_TX (HDMI0/1)
│   │       ├── ov5640_cfg.v, lut_ov5640_rgb565_1280_720.v, dvi_tx/, i2c_master/
│   ├── sim/
│   │   ├── tb_lpr_cnn_accel.v        # Testbench tự kiểm chứng bit-exact 13/13 lớp CNN
│   │   └── tb_video_hdmi.v           # Testbench Camera DVP -> CDC -> FB -> HDMI OSD
│   └── src_ae350/                    # Firmware C bare-metal (6,2 KB, FPGA MMIO + CPU baseline)
│       ├── Makefile, link.ld, start.S, ae350.h
│       └── lpr_luts.h, lpr_core.{h,c}, lpr_main.c, main.c, host_verify.c
├── Compilation_Tools/                # Trình biên dịch trực tiếp Python -> RV32IM .bin (zero-GCC)
│   ├── Makefile
│   ├── py2bin.py                     # Compiler Python -> RV32IM + .rodata + CSR
│   ├── lpr_ae350_app.py              # Firmware LPR hoàn chỉnh viết bằng Python thuần (28,3 KB)
│   ├── led_blink.py                  # Firmware test LED blink
│   └── sim_rv32.py                   # Trình mô phỏng RV32IM thực thi trực tiếp file .bin
├── Software/
│   ├── Dataset/                      # Pipeline dữ liệu, huấn luyện PyTorch & xuất INT8
│   │   ├── models.py, train.py       # PlateNet-T+ & PlateOCR_CTC
│   │   ├── export_int8.py            # fuse_bn + lượng tử INT8 + Golden Model + xuất LPRW/.hex
│   │   └── augment.py, camera.py, synth_plates.py, fetch_external.py, package_exports.py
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
| [`docs/FPGA_MMIO_SPEC.md`](docs/FPGA_MMIO_SPEC.md) | Bảng thanh ghi MMIO `0x4000_0000..0x400A_00FF`, Descriptor 32B & giao thức UART2 CRC16 |
| [`docs/MODEL_FORMAT.md`](docs/MODEL_FORMAT.md) | Định dạng nhị phân `LPRW v1.0` & quy tắc số học nguyên bit-exact (`requant48`) |
| [`docs/PPA_REPORT.md`](docs/PPA_REPORT.md) | Báo cáo PPA Post-PnR 4 vòng tối ưu, đo công suất, chu kỳ RTL & độ chính xác AI |
| [`ae350_customized_demo/HUONG_DAN_AE350.md`](ae350_customized_demo/HUONG_DAN_AE350.md) | Hướng dẫn thao tác Gowin Programmer, vị trí chân PMOD/HDMI & xử lý sự cố board |

---

<div align="center">
  <sub>Thiết kế & Kiểm chứng trên <b>Sipeed Tang Mega 138K Pro (Gowin GW5AST-LV138FPG676AC1/I0)</b> · RISC-V AE350 + Verilog RTL + PyTorch INT8</sub>
</div>
