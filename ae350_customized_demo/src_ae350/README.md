# AE350 LED Blink (bare-metal)

Firmware tối thiểu cho **Gowin RiscV_AE350_SOC** trên board **Tang Mega 138K Pro**, đi kèm design FPGA `ae350_customized_demo`.

> 📖 **Hướng dẫn đầy đủ (build FPGA + firmware + nạp + chẩn đoán lỗi): xem [../HUONG_DAN_AE350.md](../HUONG_DAN_AE350.md)** — quy trình đã xác minh chạy thành công.

## Output sau khi build

| File | Dùng để |
|------|---------|
| `build/led_blink.elf` | Debug / disasm |
| `build/led_blink.bin` | **Nạp SPI Flash @ 0x600000** (khuyên dùng) |
| `build/led_blink.hex` | Intel HEX (nếu Programmer yêu cầu) |
| `build/led_blink.map` | Memory map sau link |

## Memory map (theo MUG1029, Table 3-1)

- **Code (XIP):** CPU đọc lệnh tại `0x80000000` — vùng này được SPI Flash controller
  map tới **offset `0x600000` của flash vật lý** (6 MB đầu dành cho bitstream FPGA,
  vì CPU dùng chung con flash cấu hình FPGA qua chân MSPI dual-purpose).
- **Data / stack:** `0xA0200000` (DLM 64 KB trong hardcore; `start.S` tự bật DLM qua CSR `mdlmb`).
- **GPIO:** `0xF0700000`; LED = GPIO bit `[2:0]` (RTL: `.GPIO({KEY, LED})`), LED trên dock là **active-low**.

## Build trên macOS

```bash
cd src_ae350
# Cần: riscv64-elf-gcc (Homebrew) hoặc riscv-none-elf-gcc (xPack)
make clean && make
```

Kiểm tra `build/led_blink.map`: `.text` phải bắt đầu tại `0x80000000`.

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
  ae350.h      # Memory map + GPIO
  start.S      # Reset / bật ILM,DLM / BSS / data copy / stack
  main.c       # LED blink
  link.ld      # XIP + DLM
  Makefile
  build/       # .elf .bin .hex .map
```
