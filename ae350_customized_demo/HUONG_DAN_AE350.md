# Hướng dẫn sử dụng AE350 trên Tang Mega 138K Pro

> Đúc kết từ quá trình debug thực tế (07/2026) — demo `ae350_customized_demo` đã chạy thành công theo đúng quy trình trong file này.
>
> Board: Sipeed Tang Mega 138K Pro (GW5AST-138B, FCPBGA676A) — FPGA có nhân cứng RISC-V **AE350** (Andes A25, 800 MHz).

---

## 1. Kiến trúc tổng thể

Demo gồm **2 phần độc lập**, build bằng 2 tool khác nhau:

| Phần | Build bằng | Output | Nạp vào |
|------|-----------|--------|---------|
| FPGA design (SoC + DDR3 + PLL) | Gowin IDE / `gw_sh` | `impl/pnr/ae350_customized_demo.fs` | Flash @ `0x000000` hoặc SRAM |
| Firmware RISC-V (`src_ae350/`) | `make` (riscv64-elf-gcc) | `build/led_blink.bin` | Flash @ **`0x600000`** |

CPU chạy kiểu **XIP**: đọc lệnh trực tiếp từ SPI flash. **Cùng một con flash W25Q128 (16 MB)** chứa cả bitstream lẫn firmware — flash này nối vào chân config MSPI của FPGA (dual-purpose: CCLK/H13, MCS_N/P18, D00/R14, D01/R15, D02/P14, D03/N14).

```
Flash vật lý 16MB:  [0x000000: bitstream FPGA (~4.5MB)] [0x600000: firmware .bin] [...trống...]
CPU nhìn thấy:       0x80000000 ──map──> flash 0x600000
```

### Memory map (MUG1029, Table 3-1)

| Vùng CPU | Mô tả |
|----------|-------|
| `0x00000000` | DDR3 (data memory, qua AHB — design này dùng DDR3 customized) |
| `0x80000000` | **Flash instruction (XIP)** ↔ flash offset `0x600000` |
| `0xA0000000` | ILM 64 KB (trong hardcore) |
| `0xA0200000` | DLM 64 KB (trong hardcore) — firmware để stack/data ở đây |
| `0xF0100000` | SMU |
| `0xF0300000` | UART2 (TXD = U16, RXD = V16) |
| `0xF0700000` | GPIO — LED = bit [2:0], KEY = bit [5:3] |

### Nút bấm & LED trên dock

- **LED user (active-LOW):** LED0=R26, LED1=L20, LED2=M25 — GPIO[2:0] của CPU.
- **LED5 (N23) = `DDR3_INIT`:** **sáng liên tục = DDR3 init XONG** (CPU được nhả reset). Không sáng = DDR3 lỗi.
- **Nút RSTN (G16, nhãn S3):** reset DDR3 + CPU. Ấn → LED5 chớp tắt 1 nhịp (re-init) — **đây là RTL thuần, không phải firmware**.
- **3 nút KEY (K16, F15, G15):** chỉ là GPIO input [5:3] — không có firmware thì ấn không có tác dụng.

---

## 2. Ba cái bẫy chết người (đã dính đủ cả ba)

### ⚠️ Bẫy 1 — Constraint PLL bắt buộc (CPU chết im lặng nếu thiếu)

Trong `src/ae350_customized_demo.cst` **bắt buộc** phải có dòng này (repo gốc của Sipeed comment nó lại → demo không chạy):

```
INS_LOC "u_Gowin_PLL_AE350/PLL_inst" PLL_R[0];
```

CORE_CLK 800 MHz của hardcore AE350 được nối **cứng** từ `clkout1` của PLL tại site `PLL_R[0]` (MUG1030). PLL đặt site khác → CPU không có clock → mọi thứ khác vẫn chạy (DDR3 init OK, nạp flash OK) nhưng firmware im hoàn toàn. PLL của DDR3 giữ nguyên `PLL_L[0]`.

### ⚠️ Bẫy 2 — Địa chỉ flash của firmware là `0x600000`

- Nạp `.bin` bằng operation **`exFlash C Bin Erase,Program(,Verify) Arora V`**, Start Address **`0x600000`**.
- Gõ nhầm `0x6000000` (thừa số 0 = 96 MB) → warning *"exceeding the limit"* và **không ghi gì cả**.
- Log thành công phải có: `Programming Flash starts from 0x0600000` + `Program and Verify Flash successfully`.

### ⚠️ Bẫy 3 — Firmware phải tự bật I-cache và DLM

Sau reset, I-cache **tắt** (MUG1029 Table 6-3) → chạy XIP mỗi lệnh là một lần đọc SPI, chậm ~1000 lần (mỗi bước LED mất vài phút, tưởng như treo). DLM cũng không chắc bật sẵn. `start.S` của demo đã xử lý:

```asm
csrsi 0x7CA, 0x1        # mcache_ctl: IC_EN=1
li t0, 0xA0000001
csrw 0x7C0, t0          # milmb: bật ILM
li t0, 0xA0200001
csrw 0x7C1, t0          # mdlmb: bật DLM (stack nằm ở đây!)
```

---

## 3. Build FPGA design

**Cách 1 — Gowin IDE GUI:** mở `ae350_customized_demo.gprj` → Synthesize → Place & Route.

**Cách 2 — headless trên macOS** (gw_sh của bản Mac bị lỗi rpath, cần set thư viện):

```bash
export DYLD_LIBRARY_PATH=/Applications/GowinIDE.app/Contents/Resources/Gowin_EDA/IDE/lib
cat > /tmp/pnr.tcl <<'EOF'
open_project /đường/dẫn/ae350_customized_demo.gprj
run pnr
EOF
/Applications/GowinIDE.app/Contents/Resources/Gowin_EDA/IDE/bin/gw_sh /tmp/pnr.tcl
```

Ghi chú:
- Warning `VCCX is illegal ... set to default` và các warning `FLASH_SPI_CLK`/`PR1014` là vô hại (có sẵn từ design gốc).
- **UserCode/CheckSum** trong header file `.fs` (vd `0x3049`) dùng để xác nhận Programmer đang nạp đúng bản build — log SRAM Program sẽ in `User Code is: 0x0000xxxx`.

## 4. Build firmware

```bash
cd src_ae350
brew install riscv64-elf-gcc   # nếu chưa có
make clean && make
```

- Output: `build/led_blink.bin` (~280 byte). Kiểm tra `build/led_blink.map`: `.text` bắt đầu `0x80000000`.
- Sửa hành vi LED: chỉnh `main.c` (nhịp delay ~40 triệu ≈ 0.3–0.5 s ở 800 MHz có I-cache).
- **Không** add file firmware vào project Gowin — hai phần build riêng.

## 5. Nạp board (Gowin Programmer)

Quy tắc chung:
- JTAG chain hiện 2 hàng thiết bị → hàng 2 để **Bypass**; **mỗi lần chạy chỉ enable đúng 1 hàng/1 operation** (enable cả 2 → lỗi *"Gowin Device not found"*).
- Access Mode: `External Flash Mode Arora V` cho các op exFlash; file `.bin` chọn ở ô **FW/MCU/Binary Input Options**.

### Flow A — Bền (khuyên dùng; chạy lại sau khi mất điện)

| Bước | Operation | File | Start Address |
|------|-----------|------|---------------|
| 1 | `exFlash Erase,Program Arora V` | `impl/pnr/ae350_customized_demo.fs` | `0x000000` |
| 2 | `exFlash C Bin Erase,Program,Verify Arora V` | `src_ae350/build/led_blink.bin` | `0x600000` |
| 3 | **Tắt/bật nguồn** | — | — |

### Flow B — Nhanh (bitstream trong SRAM, mất khi tắt điện)

1. `exFlash C Bin Erase,Program,Verify Arora V` — `led_blink.bin` @ `0x600000`.
   *(Sau bước này FPGA bị xóa SRAM → tắt hết LED — bình thường.)*
2. `SRAM Program` — file `.fs` (kiểm tra User Code khớp bản build).

> Chỉ cần đổi firmware: chạy lại đúng 2 bước của Flow B (mỗi bước ~1 giây + ~24 giây).
> Chỉ cần đổi FPGA design: nạp lại `.fs` (firmware trong flash vẫn còn nguyên).

### Dấu hiệu chạy đúng

1. LED5 (`DDR3_INIT`) **sáng** vài trăm ms sau khi có bitstream → DDR3 OK, CPU chạy.
2. Cả 3 LED user sáng gần như ngay (GPIO kéo xuống 0, LED active-low).
3. LED chạy tuần tự: LED0→LED1→LED2→cả 3→tắt dần từng cái→lặp, nhịp ~0.3–0.5 s.

## 6. Bảng chẩn đoán nhanh

| Triệu chứng | Nguyên nhân | Xử lý |
|-------------|-------------|-------|
| Warning *"exceeding the limit"*, xong trong <1 s | Start Address gõ thừa số 0 (`0x6000000`) | Sửa thành `0x600000` |
| Nạp `.bin` xong tắt hết LED | Op exFlash xóa SRAM — bình thường | Nạp lại `.fs` (Flow B bước 2) |
| *"Gowin Device not found"* | Enable 2 operation cùng lúc | Mỗi lần chạy 1 op |
| LED5 không sáng | DDR3 init fail | Kiểm tra nguồn/board; ấn RSTN |
| LED5 sáng, flash verify OK, nhưng CPU im hoàn toàn | **Thiếu constraint `PLL_R[0]`** (Bẫy 1) | Bỏ comment dòng INS_LOC, chạy lại PnR |
| LED sáng nhưng "đứng im" rất lâu | I-cache chưa bật (Bẫy 3) | Dùng `start.S` của demo |
| User Code trong log ≠ CheckSum file `.fs` | Nạp nhầm file cũ | Chọn lại file trong Programming Options |

## 7. Phát triển tiếp

- **Đọc nút bấm:** KEY = GPIO bit [5:3], set hướng input (mặc định), đọc `GPIO_DATAIN` (offset `0x20`). Nút nhấn = mức 0 (pull-up ngoài).
- **UART2:** base `0xF0300000`, TXD ra chân U16 — thêm init UART nếu cần printf debug.
- **Dùng SDK đầy đủ của Gowin** (BSP + driver + FreeRTOS): tải RiscV_AE350_SOC_RDS từ Gowin, build mode `BUILD_XIP` (sag `ae350-xip.sag`), vẫn nạp `.bin` @ `0x600000` như trên.
- Debug JTAG CPU: dùng cổng JTAG AE350 (TCK Y21, TMS W21, TDI P23, TDO U14, TRST P21) với AndeSight RDS.

## 8. Tài liệu

- **MUG1029** — RiscV_AE350_SOC Software Programming Manual (memory map, cache, GPIO/UART registers): <https://www.gowinsemi.com/upload/database_doc/2688/document/67dd35b63d214.pdf>
- **MUG1030** — RiscV_AE350_SOC Quick Start (flow nạp, constraint PLL_R[0], địa chỉ 0x600000): <https://www.gowinsemi.com/upload/database_doc/2724/document/67dd368533185.pdf>
- Repo ví dụ Sipeed: <https://github.com/sipeed/TangMega-138KPro-example>
- Wiki board: <https://wiki.sipeed.com/hardware/en/tang/tang-mega-138k/mega-138k-pro.html>
