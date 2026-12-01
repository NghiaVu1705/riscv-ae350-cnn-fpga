# Báo cáo Tối ưu hoá PPA (Power · Performance · Area) & Kiểm chứng

**Thiết bị đích:** Gowin Arora V `GW5AST-LV138FPG676AC1/I0` (Tang Mega 138K Pro, 22 nm)  
**Công cụ tổng hợp & PnR:** Gowin EDA (`gw_sh`, Timing-Driven PnR, Slow `0.873V / 0°C / C2`)  
**Mô phỏng kiểm chứng RTL:** Icarus Verilog (`iverilog 12`) + Verilator lint (`verilator 5.050`)

---

## 1. Tối ưu hoá Area & Timing qua 4 vòng thiết kế (Dữ liệu Post-PnR thực đo)

| Chỉ số | Vòng 0: SoC gốc | Vòng 2: CNN + LineBuf BSRAM | Vòng 3: CNN Fanout Opt | **Vòng 4 (Chốt cuối): + OV5640 PMOD + Dual-HDMI OSD** | Nhận xét tối ưu |
|---|---:|---:|---:|---:|---|
| **Logic (LUT+ALU)** | `6.492` (`5%`) | `11.842` (`9%`) | `11.827` (`9%`) | **`15.876` (`12%`)** | Thêm trọn Camera SCCB + 4×3 + Dual-HDMI 720p60 + 4-box OSD chỉ tốn `+3%` LUT |
| **Registers (FF)** | `10.223` (`8%`) | `14.175` (`11%`) | `14.252` (`11%`) | **`16.250` (`12%`)** | Thêm pipeline OSD & `gray8_q` (`+2.000 FF`, tăng `hdmi_video_clk` `+49%`) |
| **DSP (298 tổng)** | `0` (`0%`) | `76` (`26%`) | `76` (`26%`) | **`76` (`26%`)** | **0 DSP phát sinh** cho khối Video/HDMI (RGB332→Gray8 thuần dịch/cộng) |
| **BSRAM (340 tổng)** | `52` (`16%`) | `281` (`83%`) | `281` (`83%`) | **`323` (`95%`)** | Thêm `40 DPB` (FB `320×240`) + `1 SDPB` (CDC FIFO) + `1` misc, vẫn dư 17 BSRAM |
| **Setup Violated Endpoints** | `0` | `0 / 56.683` | `0 / 56.914` | **`0 / 64.867`** | **0 vi phạm setup toàn chip trên tất cả 14 miền xung!** |
| **`ae350_ddr_clk` Fmax** *(CNN+FB, 50 MHz)* | `136,1 MHz` | `51,332 MHz` | `57,031 MHz` | **`56,086 MHz`** | `0` setup, `0` hold (đăng ký `gray8_q` cắt đường DPB→AE350, dư `+2,17 ns`) |
| **`ae350_ahb_clk` Fmax** *(100 MHz)* | `100,72 MHz` | `100,451 MHz` | `100,271 MHz` | **`100,092 MHz`** | Đạt chuẩn `100 MHz` (`0` vi phạm) |
| **`hdmi_video_clk` Fmax** *(74,17 MHz)* | — | — | — | **`86,341 MHz`** | Pipeline OSD cắt 29→12 tầng logic (`0` setup, `0` hold, dư `+1,90 ns`) |
| **`cmos_pclk` Fmax** *(85,03 MHz)* | — | — | — | **`165,184 MHz`** | Dư gần **2×** tốc độ OV5640 720p30 PMOD (`0` setup, `0` hold) |
| **Tổng công suất toàn chip** | — | — | `640,95 mW` | **`750,23 mW`** | `97,4 mW` tĩnh + `652,8 mW` động (`Tj = 34,2°C`, không cần tản nhiệt) |

---

## 2. Phân tích Công suất Post-PnR (`ae350_customized_demo.power.html`)

Đo ở điều kiện điển hình (`25°C`, không tản nhiệt, toggle rate mặc định `12,5%`):

| Hạng mục | Công suất (mW) | Tỷ trọng | Ghi chú |
|---|---:|---:|---|
| **Tổng công suất toàn chip (AE350 + DDR3 + CNN + Camera + Dual-HDMI)** | **`750,23 mW`** | `100%` | **0,75 W** (`Tj = 34,2°C`, không cần tản nhiệt chủ động) |
| — Công suất tĩnh (Quiescent) | `97,40 mW` | `13,0%` | Rò tĩnh 22 nm GW5AST-138B |
| — Công suất động (Dynamic) | `652,84 mW` | `87,0%` | Gồm DDR3 PHY + Dual-HDMI TMDS (`OSER10×8`) + CNN + Camera + AE350 |
| — Khối Logic (LUT/FF) | `10,54 mW` | `1,4%` | Cực thấp nhờ enable-gating & pipeline ngắn |
| — Khối BSRAM (`323/340`) | `446,73 mW` | `59,5%` | Chứa trọn 2 mạng + Ping/Pong + FB Camera `40 DPB` |
| — Khối IO + PLL (`3 PLL`) | `111,06 mW` | `14,8%` | Gồm 2 cổng HDMI TMDS + OV5640 PMOD + DDR3 SSTL15 |

---

## 3. Hiệu năng Suy luận (Đo chính xác từng chu kỳ từ mô phỏng RTL)

Tất cả các con số chu kỳ dưới đây đo trực tiếp từ thanh ghi phần cứng `REG_CYCLE_CNT` (`0x4000_0010`) và `REG_MAC_CNT` (`0x4000_0014`) trong `tb_lpr_cnn_accel.v`:

| Giai đoạn | Tổng số phép MAC | Số chu kỳ RTL | Thời gian @ `50 MHz` *(board hiện tại)* | Thời gian @ `57 MHz` *(Fmax đo)* | Thời gian @ `100 MHz` *(tùy chọn PLL)* | Kiểm chứng Bit-Exact vs Golden |
|---|---:|---:|---:|---:|---:|---|
| **`PlateNet-T+`** (6 lớp, `160×128→10×8×5`) | `19.526.400` | `1.113.749` | **`22,27 ms`** (`44,9 FPS`) | `19,53 ms` | `11,14 ms` (`89,8 FPS`) | **`400/400 B` (0 sai lệch)** |
| **`PlateOCR_CTC`** (7 lớp, `160×48→64×2×30`) | `42.024.960` | `1.800.352` | **`36,01 ms`** (`27,8 FPS`) | `31,57 ms` | `18,00 ms` (`55,5 FPS`) | **`3.840/3.840 B` (0 sai lệch)** |
| **Tổng cộng 1 khung (1 Det + 1 OCR)** | **`61.551.360`** | **`2.914.101`** | **`58,28 ms`** (**`17,2 FPS`**) | **`51,10 ms`** (`19,6 FPS`) | **`29,14 ms`** (**`34,3 FPS`**) | **100,00% Bit-Exact (13/13 lớp)** |

*So sánh tốc độ với CPU thuần:* Thực thi 61,55M phép nhân-cộng + kiểm tra biên + tích luỹ trên lõi đơn RV32IM AE350 (ước tính ~8–12 chu kỳ/MAC ở 800 MHz ≈ `620–920 ms/khung`) so với `58,3 ms` trên FPGA @ 50 MHz → **tăng tốc ~11×–16×** (và **~21×–31×** ở 100 MHz), đồng thời giải phóng 100% CPU AE350 cho giao tiếp & điều phối.

---

## 4. Độ chính xác Mô hình AI (FP32 vs INT8 trên tập Test độc lập Fold 0)

| Mô hình & Tập đo | Độ đo | Baseline cũ (trước tối ưu) | Mô hình mới FP32 | **Mô hình mới INT8 (FPGA)** | Sai lệch lượng tử |
|---|---|---:|---:|---:|---:|
| **`PlateNet-T+`** — `val_cam` clean (`n=273`) | F1 (`R / P`) | ~0,75 | `0,945` (`94,8% / 94,2%`) | — | — |
| **`PlateNet-T+`** — `test_cam` clean (`n=260`) | F1 / IoU | `0,745` | `0,8614` / `0,6878` | **`0,8571`** / **`0,6837`** | `−0,43%` |
| **`PlateNet-T+`** — `test_cam` cam `sev=0.8` (`n=260`) | F1 / IoU | `0,749` | `0,8593` / `0,6812` | **`0,8421`** / **`0,6821`** | `−1,72%` |
| **`PlateOCR_CTC`** — `test_real` (`n=91`) | Char Acc / Exact | `92,03%` / `73,63%` | `92,86%` / `76,92%` | **`92,99%`** / **`76,92%`** | **`+0,13%` / `0,00%`** |
| — Tách 1 dòng (`n=47`) / 2 dòng (`n=44`) | Exact | `76,6%` / `70,5%` | `78,7%` / `75,0%` | **`78,7%` / `75,0%`** | **`0,00%`** |
| **`PlateOCR_CTC`** — `val_synth31` 31 lớp (`n=1.000`) | Char Acc / Exact | `87,77%` / `65,70%` | `87,63%` / `65,70%` | **`87,66%`** / **`65,90%`** | **`+0,03%` / `+0,20%`** |

---

## 5. Kích thước Firmware & Bộ nhớ Mô hình

| Thành phần | Tệp sản phẩm | Kích thước | Giới hạn phần cứng | Trạng thái |
|---|---|---:|---:|---|
| **Bitstream FPGA** | `ae350_customized_demo/impl/pnr/ae350_customized_demo.fs` (`0xE516`) | `41 MB` (ASCII `.fs`, ~4,5 MB flash) | `6 MB` Flash (`0x000000..0x5FFFFF`) | Đạt |
| **Firmware Python → `.bin`** | `Compilation_Tools/out/lpr_ae350_app.bin` | `28.980 B` (`28,3 KB`) | `1 MB` Flash XIP (`0x600000`) | Đạt (HIL + Standalone Cam→OSD + UART2 Log) |
| **Firmware C bare-metal** | `ae350_customized_demo/src_ae350/build/lpr_firmware.bin` | `6.340 B` (`6,2 KB`) | `1 MB` Flash XIP (`0x600000`) | Đạt (bit-exact 100% + UART2 Log) |
| **Ảnh trọng số hợp nhất** | `Data/Models/lpr_weights.bin` (`LPRW v1.0`) | `222.880 B` (`217,7 KB`) | Flash `@ 0x700000` → `256 KB` BSRAM (`84,83%`) | Đạt |
| **Peak Feature Map** | `PlateNet-T+` (`80×64×8`) / `PlateOCR_CTC` (`80×24×16`) | `40.960 B` / `30.720 B` | `64 KB` Ping/Pong BSRAM | Đạt |

---

## 6. Kiểm chứng End-to-End Firmware RV32IM & HIL UART2 (`hil_uart_demo.py --sim`)

Chạy trực tiếp mã máy RV32IM biên dịch từ Python (`Compilation_Tools/out/lpr_ae350_app.bin`, `28.980 B`) trên trình mô phỏng lõi AE350 + MMIO bộ tăng tốc CNN INT8 + Video/HDMI OSD qua đúng giao thức UART2 CRC16 (`Data/Models/hil_report/hil_summary.json`, `hil_preview_grid.jpg`) và chế độ Standalone Flash `@ 0x700000`:

- **`CMD_PING`:** `HW_VERSION = 0x01001009` (`v1.0, 16×9 PE`), `STATUS = 0xA3500000` — **PASS**
- **`CMD_DDR_TEST`:** Kiểm tra đọc/ghi `256 KB` DDR3 (`0x0010_0000`), `errors = 0` — **PASS**
- **`CMD_RUN_LPR` trên 4 ảnh `test_cam` (2 biển 1 dòng + 2 biển 2 dòng, kể cả biển nhỏ ở xa):**

| Khung ảnh (`test_cam`) | Kiểu biển | Biển thực tế | Firmware RV32IM đọc | Độ tin cậy | Kết quả |
|---|---|---|---|---:|---|
| `clean_00000.jpg` | 1 dòng | `59A-853.53` | **`59A85353`** | `209/255` | **Khớp 100%** |
| `clean_00065.jpg` | 2 dòng (xa) | `29A / 123.53` | **`29A12353`** | `245/255` | **Khớp 100%** |
| `clean_00130.jpg` | 1 dòng | `81A-567.53` | **`81A56753`** | `171/255` | **Khớp 100%** |
| `clean_00195.jpg` | 2 dòng | `60A / 274.13` | **`60A27413`** | `202/255` | **Khớp 100%** |

- **Tổng kết HIL:** `4/4` phát hiện trúng, `32/32` ký tự đúng (`100%` Exact), `0` lỗi giao thức CRC16.
