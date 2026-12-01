# Kiến trúc Hệ thống — LPR trên RISC-V AE350 + FPGA GW5AST-138B

## 1. Phân chia Phần cứng / Phần mềm (HW/SW Co-Design)

Hệ thống tách bạch rõ rệt theo nguyên tắc tối ưu PPA trên board **Sipeed Tang Mega 138K Pro (`GW5AST-LV138FPG676AC1/I0`)**:
- **Lõi cứng RISC-V AE350 (Andes A25 @ 800 MHz, XIP từ SPI Flash `@ 0x600000`):**
  - Chạy firmware biên dịch trực tiếp từ Python (`Compilation_Tools/py2bin.py` → `lpr_ae350_app.bin`) hoặc C bare-metal (`src_ae350/build/lpr_firmware.bin`).
  - Đảm nhiệm điều phối hệ thống: giao tiếp UART2 (giao thức nhị phân CRC16), tiền xử lý ảnh nguyên thuần (`resize 320×240→160×128`, `crop+resize→160×48`, zero-center `^ 0x80`), nạp/điều khiển khối tăng tốc CNN qua 64-bit AHB MMIO (`0x4000_0000`), giải mã hộp PlateNet (`LUT sigmoid/exp + NMS`), và giải mã chuỗi `PlateOCR_CTC` (greedy CTC 31 lớp).
- **Fabric FPGA Verilog RTL (`ae350_customized_demo/src/lpr_accel/` & `src/video_hdmi/`):**
  - **Bộ tăng tốc CNN (`0x4000_0000..0x4007_FFFF`):** Đảm nhiệm 100% phép nhân-cộng CNN (`61,55M MAC/khung` cho cả 2 mạng) với **16×9 PE song song (144 MAC/chu kỳ)**, bộ điều phối đa lớp tự trị, line-buffer BSRAM, on-the-fly MaxPool 2×2 và bộ requantize 48-bit chia sẻ 1 DSP.
  - **Luồng Camera OV5640 PMOD1+PMOD2 + Dual-HDMI 720p60 OSD (`0x4008_0000..0x400A_00FF`):** Cấu hình OV5640 720p30 tự động qua SCCB + watchdog phục hồi (`ov5640_cfg`), lấy mẫu `1280×720 → 320×240` RGB332 qua Async CDC FIFO (1 BSRAM) vào Dual-Clock Framebuffer **40 BSRAM (`32+8 DPB`)**; Port A cho AE350 đọc trực tiếp mức xám BT.601 (hoặc ghi ảnh HIL), Port B xuất **Dual-HDMI `1280×720@60Hz`** (`DVI_TX_Top` HDMI0 + HDMI1) kèm lớp **OSD thời gian thực** vẽ khung xanh + chữ biển số (`font 8×8` LUT, 0 BSRAM).

---

## 2. Sơ đồ khối SoC thực tế đã tổng hợp

```text
                       +-------------------------------------------+
  SPI Flash (16 MB) -->|  RiscV_AE350_SOC_Top (Andes A25 @ 800MHz) |--> UART2 (U16/V16)
  @ 0x000000: .fs      |  I-cache ON · ILM 64 KB · DLM 64 KB       |--> GPIO LED[3:0] / KEY[2:0]
  @ 0x600000: .bin     |  PLL_R[0] (800/100/50 MHz)                |
  @ 0x700000: LPRW     +---------------------+---------------------+
                                             | 64-bit AHB Master (DDR_HCLK = 50 MHz)
                                             v
                       +-------------------------------------------+
                       |      ahb64_interconnect_2s (Decoder/Mux)  |
                       +-------------+-----------------------------+
              HADDR[30]=0            |                             | HADDR[30]=1
        (0x0000_0000 - 0x3FFF_FFFF)  |                             | (0x4000_0000 - 0x400A_00FF)
                                     v                             v
                       +-------------------------+   +----------------------------------------+
                       |    gw_ahb_ddr3_top      |   |           lpr_cnn_accel_top            |
                       |   (1 GB DDR3 @ 400MHz)  |   |  + CNN Regs/Desc/Ping/Pong/Weight256K  |
                       |   PLL_L[0]              |   |  + lpr_cnn_core (16x9 PE, 144 MAC/clk) |
                       +-------------------------+   +--------------------+-------------------+
                                                                          | Sideband 0x4008..0x400A
                                                                          v
                       +-------------------------+   +----------------------------------------+
                       |  OV5640 (PMOD1 + PMOD2) |-->|          lpr_video_hdmi_top            |
                       |  720p30 RGB565 + SCCB   |   |  + tmds_cam_pll (370.8 / 74.2 / 24.2M) |
                       +-------------------------+   |  + lpr_cam_capture (4x3 + 1-BSRAM FIFO)|
                                                     |  + lpr_video_fb (40 BSRAM DPB 320x240) |
                                                     |  + lpr_hdmi_osd (4 box + text + HUD)   |
                                                     |  + Dual DVI_TX_Top -> HDMI0 & HDMI1    |
                                                     +----------------------------------------+
```

---

## 3. Pipeline 2 mô hình AI chạy trên cùng 1 khối tăng tốc

1. **Mô hình 1 — `PlateNet-T+` (`160×128×1 → 10×8×5`, 6 lớp `Conv3×3 SAME`, `42.861` tham số):**
   - `8 → 16 → 32 → 48` (mỗi tầng kèm `BN` đã gộp + `ReLU` + `MaxPool2`) → `48` (`Conv3×3 SAME + ReLU`) → Head `5` (tuyến tính có dấu).
   - Peak feature map: `80×64×8 = 40.960 B ≤ 64 KB`. Tổng trọng số + Q-param: `48.784 B`.
2. **Mô hình 2 — `PlateOCR_CTC` (`160×48×1 → 64×2×30 → 60 bước CTC`, 7 lớp `Conv3×3`, `171.312` tham số):**
   - `16 → 32` (`SAME + MaxPool2`) → `64 → 64 → 64 → 64` (`VALID + ReLU`) → Head `64` (`VALID`, tách 32 kênh hàng trên `y=0` + 32 kênh hàng dưới `y=1` = 60 bước CTC cho cả biển 1 dòng & 2 dòng, 31 ký tự + `blank=31`).
   - Peak feature map: `80×24×16 = 30.720 B ≤ 64 KB`. Tổng trọng số + Q-param: `173.584 B`.
3. **Tổng hợp bộ nhớ:** Cả hai mô hình chỉ chiếm **`222.368 B / 262.144 B` (`84,83%`)** trong Weight BSRAM 256 KB — **cư trú đồng thời trên chip**, chuyển đổi giữa Detection và OCR chỉ bằng ghi 2 thanh ghi `DESC_BASE` & `N_LAYER` (`0 ms` overhead nạp trọng số!).
