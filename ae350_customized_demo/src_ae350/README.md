# AE350 Bare-Metal C Firmware (`lpr_firmware` & `led_blink`)

Firmware C bare-metal đối chứng bit-exact cho **Gowin RiscV_AE350_SOC** trên board **Tang Mega 138K Pro**, song hành cùng bản Firmware Python→RV32IM (`Compilation_Tools/lpr_ae350_app.py`).

> 📖 **Hướng dẫn đầy đủ (build FPGA + 3 phân vùng SPI Flash + chẩn đoán lỗi): xem [../HUONG_DAN_AE350.md](../HUONG_DAN_AE350.md)**.

Để chạy camera, nạp `Data/Models/live/lpr_weights.bin` tại `0x700000`. Xem [Live HD v2.1](../release/README.md).

## Output sau khi build (`make both`)

| File | Kích thước | Dùng để |
|------|-----------:|---------|
| `build/lpr_firmware.bin` | `20.864 B` | **Firmware LPR đầy đủ** (Standalone Native 720p HD Snapshot → CNN 16×9 PE → HDMI OSD + HIL UART2 + Log ASCII `115200 8N1`) — nạp Flash `@ 0x600000` *(bản build sẵn: `../release/lpr_firmware_c.bin`)* |
| `build/led_blink.bin` | `260 B` | Firmware tối thiểu nháy LED kiểm tra nhanh board — nạp Flash `@ 0x600000` *(bản build sẵn: `../release/led_blink.bin`)* |
| `build/*.elf`, `*.hex`, `*.map` | — | Debug / disasm / kiểm tra `.text` tại `0x80000000` |
| `build/host_verify` | — | Kiểm chứng C bit-exact 100% với Golden Model (`make host-test`: `400/400 B` & `3.840/3.840 B`, đọc `'47A54453'`) |

## Memory map (theo MUG1029, Table 3-1)

- **Code (XIP):** CPU đọc lệnh tại `0x80000000` — vùng này được SPI Flash controller
  map tới **offset `0x600000` của flash vật lý** (6 MB đầu dành cho bitstream FPGA,
  vì CPU dùng chung con flash cấu hình FPGA qua chân MSPI dual-purpose).
- **Data / stack:** `0xA0200000` (DLM 64 KB trong hardcore; `start.S` tự bật DLM qua CSR `mdlmb`).
- **GPIO:** `0xF0700000`; LED = GPIO bit `[2:0]` (RTL: `.GPIO({KEY, LED})`), LED trên dock là **active-low**.

## Build trên macOS

```bash
cd ae350_customized_demo/src_ae350
# Cần: riscv64-elf-gcc (Homebrew) hoặc riscv-none-elf-gcc (xPack)
make clean && make both
make host-test     # Kiểm chứng bit-exact 100% trên máy host với Data/Models/
```

Kiểm tra `build/lpr_firmware.map`: `.text` bắt đầu tại `0x80000000`.

## Nạp bằng Gowin Programmer

> ⚠️ Điểm hay nhầm: **`.fs` chỉ là FPGA design (phần cứng), KHÔNG chứa firmware.**
> Trong design này CPU boot kiểu XIP từ SPI flash — chưa nạp `.bin` vào flash thì CPU
> không có gì để chạy. Nạp `.bin` phải đúng **địa chỉ 0x600000** và đúng operation
> **"exFlash C Bin ..."** (không phải "exFlash Erase, Program" thường).

### Cách A — Nạp cả hai vào flash (bền, chạy lại sau khi mất điện) ✅

1. Mở Gowin Programmer (khuyên dùng bản standalone **V1.9.12 SP1+** trên Windows), scan ra `GW5AST-138B`.
2. **Nạp bitstream vào flash:**
   - Operation: `exFlash Erase, Program` (tùy version: `... 5A` / `... thru GAO-Bridge Arora V`)
   - File: `impl/pnr/ae350_customized_demo.fs`
   - Start Address: `0x000000`
3. **Nạp firmware vào flash:**
   - Operation: `exFlash C Bin Erase, Program` (tùy version: `... 5A` / `... thru GAO-Bridge Arora V`)
   - FW/Binary File: `src_ae350/build/led_blink.bin`
   - Start Address: **`0x600000`**  ← quan trọng, không phải 0x000000
4. **Tắt/bật nguồn** (power cycle). FPGA tự cấu hình từ flash → DDR3 init xong → CPU chạy firmware → LED chạy.

### Cách B — Bitstream trong SRAM (nhanh, mất khi tắt điện)

1. `SRAM Program` với `ae350_customized_demo.fs`.
2. `exFlash C Bin Erase, Program` với `led_blink.bin` @ `0x600000`.
3. Op ở bước 2 có thể nạp bridge làm **mất design trong SRAM** → chạy lại `SRAM Program` lần nữa.

### Kiểm tra kết quả

- 3 LED user (R26, L20, M25): sáng lần lượt LED0 → LED1 → LED2 → tất cả → tắt dần → lặp.
- Firmware chạy 2 pha (kéo cao rồi kéo thấp từng LED) nên LED active-low vẫn thấy nháy.

## Lưu ý về nút bấm / "LED nháy khi ấn nút"

- Nút **RSTN (G16)** reset DDR3 + CPU. Khi ấn, LED **DDR3_INIT (N23)** chớp một cái do DDR3
  init lại — **đây là logic RTL thuần, không phải firmware**. Thấy LED này nháy khi mới nạp
  `.fs` không có nghĩa firmware đang chạy.
- 3 nút KEY (K16, F15, G15) chỉ nối vào GPIO input của CPU — không có firmware thì ấn không có tác dụng.

## Nếu LED vẫn không chạy

1. Đúng operation `exFlash C Bin Erase, Program` + Start Address `0x600000`? (Log Programmer phải ghi "Programming Flash starts from 0x600000".)
2. Đã power cycle (cách A) hoặc nạp lại SRAM sau khi ghi flash (cách B)?
3. LED `DDR3_INIT` (N23) phải **tắt** sau khi cấp nguồn (DDR init OK) — CPU chỉ được nhả reset khi DDR3 init xong.
4. Xem `build/led_blink.map` — `.text` bắt đầu `0x80000000`.
5. Programmer trên macOS không ổn định với GW5AST — nên nạp bằng máy Windows.

## Ghi chú

1. **Không** add `.bin` vào project Verilog rồi "compile chung". Gowin build **FPGA**; `make` build **firmware**.
2. Firmware **tối giản** (không Andes BSP/FreeRTOS), đủ blink GPIO; chưa có UART/printf.
3. Tài liệu: Gowin **MUG1029** (Software Programming Manual — memory map, GPIO), **MUG1030** (Quick Start — flow nạp `exFlash C Bin` @ `0x600000`).

## Cấu trúc

```
src_ae350/
  ae350.h        # Memory map AE350 + UART2 (P15/N16) + GPIO + CNN Accel + Video/HDMI MMIO
  start.S        # Reset / bật I-cache, ILM, DLM / BSS / data copy / stack
  lpr_luts.h     # Bảng tra nguyên LUT Sigmoid/Exp & bảng chữ cái 31 ký tự biển số VN
  lpr_core.h/.c  # Tiền xử lý nguyên, HD RGB565 crop/downsample, NMS, CTC decode & CPU ref
  lpr_main.c     # Firmware LPR hoàn chỉnh (Standalone Flash@0x700000 + HIL CRC16 + UART2 Log)
  main.c         # Demo tối giản nháy LED
  host_verify.c  # Kiểm chứng bit-exact 100% trên PC với Data/Models/
  link.ld        # XIP Flash (0x80000000) + DLM (0xA0200000)
  Makefile
```
