# Hướng dẫn sử dụng AE350 trên Tang Mega 138K Pro

> Đúc kết từ quá trình phát triển & debug thực tế — hệ thống LPR hoàn chỉnh (`ae350_customized_demo`, CheckSum `0xA4C6`) đã đóng timing 100% và chạy ổn định theo đúng quy trình trong file này.
>
> Board: Sipeed Tang Mega 138K Pro (`GW5AST-LV138FPG676AC1/I0`) — FPGA có nhân cứng RISC-V **AE350** (Andes A25 @ 400 MHz chuẩn C1, AHB/APB/DDR 50 MHz).

---

## 1. Kiến trúc tổng thể (3 phân vùng SPI Flash 16 MB)

Hệ thống gồm **3 phân vùng độc lập** trên cùng chip SPI Flash `W25Q128 (16 MB)` (cũng đã có sẵn bản build đóng gói tại `ae350_customized_demo/release/` và `Data/Models/`):

| Phân vùng | Build bằng / Nguồn sẵn có | Output | Nạp vào Flash |
|------|-----------|--------|---------|
| **1. Bitstream FPGA** (AE350 + CNN 16×9 PE + 720p60 DDR3 VFB + 3×3 Sharpen + Dual-HDMI) | `make fpga` (`gw_sh`) hoặc `make unpack-fpga` (từ `release/*.fs.gz`) | `impl/pnr/ae350_customized_demo.fs` (`0xA4C6`) | **`0x000000`** *(hoặc SRAM)* |
| **2. Firmware RISC-V** (Python→RV32IM hoặc C bare-metal) | `make fw` (`py2bin.py` / `riscv64-elf-gcc`) hoặc từ `release/*.bin` | `Compilation_Tools/out/lpr_ae350_app.bin` (`33,7 KiB`)<br>hoặc `src_ae350/build/lpr_firmware.bin` (`7,3 KiB`) | **`0x600000`** *(XIP `@ 0x80000000`)* |
| **3. Trọng số AI kép (`LPRW v1.0`)** (`PlateNet-T+` + `PlateOCR_CTC`) | `make ai-export` hoặc dùng sẵn trên Git | `Data/Models/lpr_weights.bin` (`217,6 KiB`) | **`0x700000`** *(XIP `@ 0x80100000`)* |

CPU chạy kiểu **XIP**: đọc lệnh trực tiếp từ SPI flash và khi bật nguồn tự động kiểm tra chữ ký `LPRW` tại `0x80100000` (Flash `0x700000`) để tải trọng số vào `256 KB` Weight BSRAM cho chế độ **Standalone Camera → HDMI**.

```
Flash vật lý 16MB:  [0x000000: bitstream .fs (~4.5MB)] [0x600000: firmware .bin] [0x700000: lpr_weights.bin (218KB)]
CPU nhìn thấy:       0x80000000 ──map──> flash 0x600000 | 0x80100000 ──map──> flash 0x700000
```

### Memory map (MUG1029 + Custom FPGA Slaves)

| Vùng CPU | Mô tả |
|----------|-------|
| `0x00000000 – 0x00FFFFFF` | DDR3 (data memory 16 MB + cửa sổ đọc khung HD RGB565 `0x00E00000..0x00FC1FFF` khi `VID_SNAPSHOT.ACK=1`) |
| `0x01000000 – 0x0107FFFF` | Khối tăng tốc **CNN INT8 16×9 PE** (`Regs`, `Desc`, `Ping/Pong 2×64 KB`, `Weight BSRAM 256 KB`) |
| `0x01080000 – 0x010A00FF` | **Camera OV5640 + Framebuffer HIL 320×240 + 4-Bank HD VFB + 3×3 Sharpen + Dual-HDMI OSD** |
| `0x80000000` / `0x80100000` | **Flash XIP**: Firmware (`0x600000`) & Trọng số AI `LPRW` (`0x700000`) |
| `0xA0000000` / `0xA0200000` | ILM 64 KB / DLM 64 KB (trong hardcore — firmware để stack/data ở DLM) |
| `0xF0300000` | **UART2** (`TXD = P15`, `RXD = N16` qua chip BL616 cổng USB-C `JTAG\|UART`, `115200 8N1`) |
| `0xF0700000` | GPIO — `LED[3:0]` (`R26, L20, M25, N21`), `KEY[2:0]` (`K16, F15, G15`) |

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

## 4. Build hoặc dùng sẵn Firmware & Bitstream

```bash
# Cách nhanh nhất sau khi clone từ Git (giải nén bitstream 0xA4C6 + build cả 2 firmware):
make unpack-fpga
make fw
```

- **Firmware Python → RV32IM (không cần GCC):** `Compilation_Tools/out/lpr_ae350_app.bin` (`34.527 B`, bản sao sẵn trong `ae350_customized_demo/release/lpr_ae350_app.bin`).
- **Firmware C bare-metal (cần `riscv64-elf-gcc`):** `ae350_customized_demo/src_ae350/build/lpr_firmware.bin` (`7.496 B`, bản sao sẵn trong `ae350_customized_demo/release/lpr_firmware_c.bin`) và `led_blink.bin` (`260 B`).
- **Không** add file firmware `.bin` vào project Gowin — FPGA và Firmware nạp vào các địa chỉ Flash tách biệt.

## 5. Nạp board (Gowin Programmer)

Quy tắc chung:
- JTAG chain hiện 2 hàng thiết bị → hàng 2 để **Bypass**; **mỗi lần chạy chỉ enable đúng 1 hàng/1 operation** (enable cả 2 → lỗi *"Gowin Device not found"*).
- Access Mode: `External Flash Mode Arora V` cho các op exFlash; file `.bin` chọn ở ô **FW/MCU/Binary Input Options**.

### Flow A — Bền, Standalone hoàn chỉnh (khuyên dùng; tự chạy lại sau khi mất điện)

| Bước | Operation | File | Start Address |
|------|-----------|------|---------------|
| 1 | `exFlash Erase,Program Arora V` | `ae350_customized_demo/impl/pnr/ae350_customized_demo.fs` (`0xA4C6`) | `0x000000` |
| 2 | `exFlash C Bin Erase,Program,Verify Arora V` | `ae350_customized_demo/release/lpr_ae350_app.bin` *(hoặc `lpr_firmware_c.bin`)* | `0x600000` |
| 3 | `exFlash C Bin Erase,Program,Verify Arora V` | `Data/Models/lpr_weights.bin` | `0x700000` |
| 4 | **Tắt/bật nguồn** | — | — |

### Flow B — Nhanh khi thử nghiệm đổi Firmware (bitstream trong SRAM)

1. `exFlash C Bin Erase,Program,Verify Arora V` — file `.bin` @ `0x600000`.
   *(Sau bước này FPGA bị xóa SRAM → tắt hết LED — bình thường.)*
2. `SRAM Program` — file `.fs` (kiểm tra `User Code is: 0x0000A4C6`).

### Dấu hiệu chạy đúng & Phím tắt Terminal UART2 (`115200 8N1`)

1. LED5 (`DDR3_INIT`, chân `N23`) **sáng** vài trăm ms sau khi có bitstream → DDR3 OK, CPU nhả reset.
2. LED3 (`N21`) & LED0 (`R26`) sáng báo boot thành công + sẵn sàng suy luận.
3. Mở Terminal Serial (`115200 8N1`) trên cổng USB-C `JTAG|UART` (`TXD=P15, RXD=N16`):
   - In banner khởi động kèm trạng thái `HW=0x01001009 VID=0xCA56.... weights=1`.
   - Nhấn **`s`** (hoặc `?`) để xem trạng thái sống (`i2c_done`, `tmds`, `cam`, `hd`, `fcnt`, `weights`).
   - Nhấn **`0`**, **`1`**, **`2`** để đổi bộ lọc nét phần cứng 3×3 (`0` = ảnh gốc, `1` = nét nhẹ ⅛, `2` = nét chuẩn ¼).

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
- **UART2 trên Dock:** base `0xF0300000`, nối qua chip BL616 USB-C `JTAG|UART` tại chân **`TXD = P15`, `RXD = N16`** (`115200 8N1`, `APB_CLK = 50 MHz`, `DIV = 27`).
- **Dùng SDK đầy đủ của Gowin** (BSP + driver + FreeRTOS): tải RiscV_AE350_SOC_RDS từ Gowin, build mode `BUILD_XIP` (sag `ae350-xip.sag`), vẫn nạp `.bin` @ `0x600000` như trên.
- Debug JTAG CPU: dùng cổng JTAG AE350 (TCK Y21, TMS W21, TDI P23, TDO U14, TRST P21) với AndeSight RDS.

## 8. Tài liệu

- **MUG1029** — RiscV_AE350_SOC Software Programming Manual (memory map, cache, GPIO/UART registers): <https://www.gowinsemi.com/upload/database_doc/2688/document/67dd35b63d214.pdf>
- **MUG1030** — RiscV_AE350_SOC Quick Start (flow nạp, constraint PLL_R[0], địa chỉ 0x600000): <https://www.gowinsemi.com/upload/database_doc/2724/document/67dd368533185.pdf>
- Repo ví dụ Sipeed: <https://github.com/sipeed/TangMega-138KPro-example>
- Wiki board: <https://wiki.sipeed.com/hardware/en/tang/tang-mega-138k/mega-138k-pro.html>
