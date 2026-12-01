# Nhận diện & Đọc Biển số xe trên Lõi RISC-V AE350, Tăng tốc bằng FPGA

Hệ thống nhận diện biển số xe (LPR) thời gian thực trên một board duy nhất **Sipeed Tang Mega 138K Pro (`GW5AST-LV138FPG676AC1/I0`)**:
- **FPGA Fabric (Verilog RTL):** Bộ tăng tốc CNN `16×9 PE` (`144` phép MAC INT8 song song/chu kỳ) tích hợp qua bus **64-bit AHB-Lite (`0x4000_0000`)**, chứa **đồng thời cả 2 mạng AI** trong `256 KB` Weight BSRAM + `2×64 KB` Ping/Pong BSRAM, cùng luồng **Camera OV5640 (`PMOD1+PMOD2`, 720p30) → 40-BSRAM Dual-Clock Framebuffer (`320×240`) → Dual-HDMI `1280×720@60Hz` kèm lớp OSD vẽ khung xanh & chữ biển số thời gian thực**.
- **Lõi cứng RISC-V AE350 (Andes A25 @ 800 MHz):** Chạy trực tiếp firmware biên dịch từ **Python → mã máy RV32IM `.bin`** (`Compilation_Tools/py2bin.py`, không cần GCC) hoặc bản đối chứng **C bare-metal** (`src_ae350/`), hỗ trợ song song **chế độ Standalone Camera→HDMI (tự nạp trọng số từ Flash `@ 0x700000`, không cần PC)** và **chế độ UART2 HIL** (phản chiếu ảnh & OSD lên HDMI).
- **Hai mô hình TinyCNN INT8 (`LPRW v1.0`):** `PlateNet-T+` (`42.861` tham số, `160×128`) + `PlateOCR_CTC` (`171.312` tham số, `160×48`, đọc thẳng biển 1 dòng & 2 dòng phủ đủ 31 ký tự biển VN).

---

## Cấu trúc thư mục

```text
Final_Project/
├── Makefile                          # Lệnh tổng hợp 1 bước: make verify-all / fpga / fw / ai
├── README.md                         # Tài liệu tổng quan (tệp này)
├── docs/                             # Đặc tả kỹ thuật đồng bộ HW/SW
│   ├── ARCHITECTURE.md               # Kiến trúc SoC, phân chia HW/SW & pipeline 2 mô hình
│   ├── MEMORY_MAP.md                 # Bản đồ Flash 16 MB, CPU AE350, DDR3 & CNN BSRAM
│   ├── FPGA_MMIO_SPEC.md             # Bảng thanh ghi MMIO @ 0x4000_0000 & giao thức UART2 CRC16
│   ├── MODEL_FORMAT.md               # Đặc tả tệp nhị phân LPRW v1.0 & số học nguyên bit-exact
│   └── PPA_REPORT.md                 # Báo cáo PPA Post-PnR, hiệu năng RTL & độ chính xác AI
├── ae350_customized_demo/            # Dự án FPGA Gowin + RTL + Testbench + Firmware C
│   ├── ae350_customized_demo.gprj    # Project Gowin IDE (GW5AST-138B)
│   ├── build_fpga.sh                 # Script build headless Synthesis + PnR -> .fs
│   ├── HUONG_DAN_AE350.md            # Hướng dẫn nạp Gowin Programmer & chẩn đoán lỗi board
│   ├── impl/pnr/
│   │   └── ae350_customized_demo.fs  # Bitstream FPGA hoàn thiện (đã đóng timing 0 vi phạm setup)
│   ├── src/
│   │   ├── ae350_customized_demo.v   # Top SoC: AE350 + DDR3 + AHB Interconnect + CNN Accel
│   │   ├── ae350_customized_demo.cst # Ràng buộc chân & PLL_R[0] (bắt buộc giữ nguyên)
│   │   ├── ae350_customized_demo.sdc # Ràng buộc thời gian đa miền xung
│   │   ├── lpr_accel/                # 6 module Verilog RTL bộ tăng tốc CNN 16×9 PE
│   │   │   ├── ahb64_interconnect_2s.v
│   │   │   ├── lpr_cnn_accel_top.v
│   │   │   ├── lpr_cnn_core.v
│   │   │   ├── lpr_cnn_mems.v
│   │   │   ├── lpr_cnn_pe_array.v
│   │   │   └── lpr_cnn_requant.v
│   │   └── video_hdmi/               # Camera OV5640 (PMOD1+PMOD2) + 40-BSRAM FB + Dual-HDMI OSD
│   │       ├── tmds_cam_pll.v        # 1 PLL tạo 370,8 MHz TMDS + 74,17 MHz 720p60 + 24,2 MHz XCLK
│   │       ├── lpr_cam_capture.v     # SCCB + bắt 1280×720→320×240 + Async CDC FIFO (1 BSRAM)
│   │       ├── lpr_video_fb.v        # Dual-Clock Framebuffer 320×240 (32+8 = 40 BSRAM DPB)
│   │       ├── lpr_hdmi_osd.v        # Bộ tạo 720p60 + vẽ 4 khung xanh & chữ biển số (0 BSRAM)
│   │       ├── lpr_video_hdmi_top.v  # Kết nối AHB 0x4008..0x400A + Dual DVI_TX_Top (HDMI0/1)
│   │       ├── ov5640_cfg.v, lut_ov5640_rgb565_1280_720.v, dvi_tx/, i2c_master/
│   ├── sim/
│   │   ├── tb_lpr_cnn_accel.v        # Testbench tự kiểm chứng 100% bit-exact 13/13 lớp CNN
│   │   └── tb_video_hdmi.v           # Testbench kiểm chứng Camera DVP -> CDC -> FB -> HDMI OSD
│   └── src_ae350/                    # Firmware C bare-metal (FPGA MMIO + CPU baseline)
│       ├── Makefile, link.ld, start.S, ae350.h
│       ├── lpr_luts.h, lpr_core.{h,c}, lpr_main.c, main.c, host_verify.c
│       └── build/lpr_firmware.bin    # Ảnh firmware C (4,8 KB, nạp Flash @ 0x600000)
├── Compilation_Tools/                # Trình biên dịch trực tiếp Python -> RV32IM .bin
│   ├── Makefile
│   ├── py2bin.py                     # Compiler Python -> RV32IM + .rodata + CSR (zero-GCC)
│   ├── lpr_ae350_app.py              # Firmware LPR hoàn chỉnh viết bằng Python thuần
│   ├── led_blink.py                  # Firmware test LED blink
│   ├── sim_rv32.py                   # Trình mô phỏng RV32IM chạy thực thi file .bin
│   └── out/
│       ├── lpr_ae350_app.bin         # Ảnh firmware Python hoàn thiện (28 KB, nạp @ 0x600000)
│       └── led_blink.bin
├── Software/
│   ├── Dataset/                      # Pipeline dữ liệu, huấn luyện PyTorch & lượng tử INT8
│   │   ├── models.py, train.py       # PlateNet-T+ & PlateOCR_CTC (chuẩn hoá int8 không mất mát)
│   │   ├── export_int8.py            # fuse_bn + lượng tử INT8 + Golden Model + xuất LPRW/.hex
│   │   ├── augment.py, camera.py, synth_plates.py, fetch_external.py, package_exports.py
│   │   └── selftest.py, train_eval.py
│   ├── HIL/
│   │   └── hil_uart_demo.py          # Công cụ PC HIL gửi ảnh qua UART2 / mô phỏng RV32IM
│   └── Labeling/                     # Web Flask+SQLite gán nhãn nội bộ (437 ảnh / 855 biển)
├── Data/
│   ├── Models/                       # Checkpoint .pt, lpr_weights.bin, rtl_hex/, hil_report/
│   ├── Plate/, OCR/, Aug/, External/, Exports/, Proof/
└── Documents/                        # Slide thuyết trình (VI/EN) & video hướng dẫn gán nhãn
```

---

## Kiểm chứng nhanh toàn bộ hệ thống (1 lệnh)

```bash
make verify-all      # Chạy kiểm chứng: RTL bit-exact (iverilog) + C host bit-exact + Python RV32IM sim + HIL
make fpga            # Build lại Bitstream FPGA .fs bằng Gowin EDA (gw_sh)
make fw              # Biên dịch lại cả Firmware Python (py2bin.py) và Firmware C (riscv64-elf-gcc)
make ai-export       # Xuất lại trọng số INT8 (lpr_weights.bin + rtl_hex/)
```

---

## Nạp xuống Board Sipeed Tang Mega 138K Pro (Gowin Programmer)

Xem chi tiết tại [ae350_customized_demo/HUONG_DAN_AE350.md](ae350_customized_demo/HUONG_DAN_AE350.md).

1. **Nạp Bitstream FPGA vào Flash `@ 0x000000`** (`exFlash Erase,Program Arora V`):
   - Tệp: `ae350_customized_demo/impl/pnr/ae350_customized_demo.fs`
2. **Nạp Firmware AE350 vào Flash `@ 0x600000`** (`exFlash C Bin Erase,Program,Verify Arora V`):
   - Dùng firmware Python biên dịch bởi `py2bin.py`: `Compilation_Tools/out/lpr_ae350_app.bin`
   - Hoặc firmware C đối chứng (có thêm chế độ CPU baseline): `ae350_customized_demo/src_ae350/build/lpr_firmware.bin`
3. **Nạp trọng số AI vào Flash `@ 0x700000` (để chạy Standalone Camera OV5640 → HDMI không cần PC!):**
   - Operation `exFlash C Bin Erase,Program,Verify Arora V`, Start Address **`0x700000`** → `Data/Models/lpr_weights.bin`.
   - Cắm module **OV5640 vào PMOD1 + PMOD2** và cáp **HDMI vào cổng HDMI0 hoặc HDMI1** trên dock → tắt/bật nguồn → màn hình 720p60 hiển thị ngay camera + khung xanh & biển số nhận diện thời gian thực (`~17 FPS`).
4. **Hoặc chạy demo HIL qua UART2 từ PC** (ảnh HIL cũng tự động hiện kèm OSD trên HDMI!):
   ```bash
   Software/Dataset/.venv/bin/python Software/HIL/hil_uart_demo.py \
       --port /dev/cu.usbserial-0001 --baud 115200 --load-weights --n 20
   ```
   *(Nếu đã nạp `lpr_weights.bin` ở bước 3 vào Flash `@ 0x700000` thì bỏ `--load-weights`; chạy mô phỏng RV32IM không cần board: dùng `--sim`.)*
5. **Xem log ASCII trực tiếp về Terminal qua UART2 (`115200 8N1`, cùng cổng USB-C `JTAG|UART`):**
   ```bash
   screen /dev/cu.usbserial-0001 115200
   # hoặc: Software/Dataset/.venv/bin/python -m serial.tools.miniterm /dev/cu.usbserial-0001 115200
   ```
   Firmware tự in banner khởi động, trạng thái phần cứng/camera/HDMI (`HW`, `VID`, `i2c_done`, `tmds`, `cam`, `fcnt`, `weights`), kết quả nhận diện từng khung camera (`[CAM #N] det=... | <BIỂN SỐ> (x0,y0)-(x1,y1) sc=... | det=..ms ocr=..ms`), và hỗ trợ nhấn phím **`s`** / **`?`** bất kỳ lúc nào để xem lại trạng thái sống (không xung đột với giao thức nhị phân HIL).
5. **Xem log trực tiếp trên Terminal (UART2 `115200 8N1`, qua cùng cổng USB-C `JTAG|UART`):**
   ```bash
   Software/Dataset/.venv/bin/python -m serial.tools.miniterm /dev/cu.usbserial-0001 115200
   # hoặc: screen /dev/cu.usbserial-0001 115200   (thoát: Ctrl-A rồi K, Y)
   ```
   Bấm phím **`s`** (hoặc **`?`**) trong terminal để in trạng thái phần cứng (`HW`, `VID`, `i2c_done`, `tmds`, `cam`, `fcnt`, `weights`). Ở chế độ Standalone Camera, mỗi khung hình in ngay biển số, tọa độ và thời gian suy luận (`[CAM #1] det=1 | 59A85353 ...`).
5. **Xem log trực tiếp trên Terminal qua `UART2` (`115200 8N1`, cùng cổng USB-C `JTAG|UART`):**
   ```bash
   Software/Dataset/.venv/bin/python -m serial.tools.miniterm /dev/cu.usbserial-XXXX 115200
   # hoặc: screen /dev/cu.usbserial-XXXX 115200   (thoát: Ctrl-A rồi K, Y)
   ```
   Board tự in banner boot + trạng thái phần cứng (`HW`, `VID`, `i2c_done`, `tmds`, `cam`, `fcnt`, `weights`), log kết quả từng khung camera `[CAM #N] det=... | 59A85353 ... | det=..ms ocr=..ms`, và nhấn phím **`s`** (hoặc **`?`**) bất kỳ lúc nào để truy vấn trạng thái live. Không xung đột với giao thức nhị phân HIL (`0xAA 0x55`).

---

## Tóm tắt Kết quả Đạt được (chi tiết xem [docs/PPA_REPORT.md](docs/PPA_REPORT.md))

- **FPGA Post-PnR (`GW5AST-138B`, CheckSum `0xE516`):** `12%` Logic (`15.876`), `12%` FF (`16.250`), `26%` DSP (`76/298`), `95%` BSRAM (`323/340`), **`0` setup violations (`64.867` endpoints)**, `ae350_ddr_clk` Fmax **`56,09 MHz`** (`50 MHz`), `ae350_ahb_clk` **`100,09 MHz`** (`100 MHz`), `hdmi_video_clk` **`86,34 MHz`** (`74,17 MHz`), `cmos_pclk` **`165,18 MHz`** (`85,03 MHz`), tổng công suất **`750,2 mW` (`Tj = 34,2°C`)**.
- **Xác minh Bit-Exact 3 chiều (`PyTorch INT8 Golden == Verilog RTL == C AE350`):** **`400/400 B`** (`PlateNet-T+`, `1.113.749` chu kỳ) & **`3.840/3.840 B`** (`PlateOCR_CTC`, `1.800.352` chu kỳ) — **0 byte sai lệch trên toàn bộ 13 lớp CNN (`61,55M MAC`)**.
- **Mô hình AI INT8 (`test` Fold 0 độc lập):** `PlateNet-T+` `F1 = 85,71%` (clean) / `84,21%` (cam `sev=0.8`); `PlateOCR_CTC` `Char Acc = 92,99%`, `Exact = 76,92%` (1 dòng `78,7%`, 2 dòng `75,0%`, không suy giảm khi lượng tử INT8).
