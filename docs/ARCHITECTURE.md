# Kiến trúc Hệ thống — LPR trên RISC-V AE350 + FPGA GW5AST-138B

## 1. Phân chia Phần cứng / Phần mềm (HW/SW Co-Design)

Hệ thống tách bạch rõ rệt theo nguyên tắc tối ưu PPA trên board **Sipeed Tang Mega 138K Pro (`GW5AST-LV138FPG676AC1/I0`)**:
- **Lõi cứng RISC-V AE350 (Andes A25 @ 400 MHz, AHB/APB/DDR = 50 MHz chuẩn C1, XIP từ SPI Flash `@ 0x600000`):**
  - Chạy firmware biên dịch trực tiếp từ Python (`Compilation_Tools/py2bin.py` → `lpr_ae350_app.bin`) hoặc C bare-metal (`src_ae350/build/lpr_firmware.bin`).
  - Đảm nhiệm điều phối hệ thống: giao tiếp UART2 (`P15`/`N16` qua USB-C BL616, `115200 8N1`), tiền xử lý ảnh nguyên thuần (`lấy mẫu detector 160×128`, `crop+resize→160×48`, zero-center `^ 0x80`), nạp/điều khiển khối tăng tốc CNN qua 64-bit AHB MMIO (`0x0100_0000`), giải mã hộp PlateNet (`LUT sigmoid/exp + NMS`), và giải mã chuỗi `PlateOCR_CTC` (greedy CTC 31 lớp).
- **Fabric FPGA Verilog RTL (`ae350_customized_demo/src/lpr_accel/`, `src/ddr3_memory/`, `src/video_hdmi/`):**
  - **Bộ tăng tốc CNN (`0x0100_0000..0x0107_FFFF`):** Đảm nhiệm 100% phép nhân-cộng CNN (`61,55M MAC/khung` cho cả 2 mạng) với **16×9 PE song song (144 MAC/chu kỳ)**, bộ điều phối đa lớp tự trị, line-buffer BSRAM, on-the-fly MaxPool 2×2 và bộ requantize 48-bit chia sẻ 1 DSP.
  - **Luồng hiển thị 720p RGB565 và lọc nét 3×3 (`lpr_ddr_vfb` + `lpr_sharpen_3x3`).** OV5640 ghi khung `1280×720` vào bốn bank trên DDR3. Trọng tài xét mức đầy FIFO để ưu tiên video khi cần và giới hạn số burst liên tiếp khi CPU chờ. HDMI đọc trước một dòng và một cột để đầu ra bộ lọc khớp tọa độ OSD đến cả các biên ảnh. Khung camera lỗi bị loại tại VSYNC, giữ khung hiển thị tốt gần nhất.
  - **Nhận diện trực tiếp.** AE350 giữ một khung RGB565 qua `VID_SNAPSHOT`, lấy mẫu đầu vào detector 160×128, rồi đổi tọa độ hộp sang ảnh 1280×720 và cắt ra đầu vào OCR 160×48. Giao diện HIL và bitstream thế hệ trước dùng ảnh 320×240.
  - **Lịch quét.** Ba trong bốn khung được xử lý ưu tiên cửa sổ 640×360 ở giữa. Khung thứ tư ưu tiên toàn cảnh. Nếu lượt đầu cho 0 hộp, detector thử góc nhìn còn lại trên cùng khung. Hộp ở vùng giữa được quy về tọa độ toàn cảnh trước khi OCR đọc pixel và OSD vẽ lên LCD.

---

## 2. Sơ đồ khối SoC thực tế đã tổng hợp

```text
                       +-------------------------------------------+
  SPI Flash (16 MB) -->|  RiscV_AE350_SOC_Top (Andes A25 @ 400MHz) |--> UART2 (P15/N16 BL616)
  @ 0x000000: .fs      |  I-cache ON · ILM 64 KB · DLM 64 KB       |--> GPIO LED[3:0] / KEY[2:0]
  @ 0x600000: .bin     |  PLL_R[0] (400/50/50/50/10 MHz C1-safe)   |
  @ 0x700000: LPRW     +---------------------+---------------------+
                                             | 64-bit AHB Master (DDR_HCLK = 50 MHz)
                                             v
                       +-------------------------------------------+
                       |      ahb64_interconnect_2s (Decoder/Mux)  |
                       +-------------+-----------------------------+
              HADDR[24]=0            |                             | HADDR[24]=1
         (0x0000_0000 - 0x00FF_FFFF) |                             | (0x0100_0000 - 0x010A_00FF)
                                     v                             v
                       +-------------------------+   +----------------------------------------+
                       | gw_ahb_ddr3_top (3-Lane)|   |           lpr_cnn_accel_top            |
                       | 1 GB DDR3 @ 400 MHz     |   |  + CNN Regs/Desc/Ping/Pong/Weight256K  |
                       | AHB (0..16M) + VFB HD   |   |  + lpr_cnn_core (16x9 PE, 144 MAC/clk) |
                       +------------+------------+   +--------------------+-------------------+
                                    ^ 256-bit VFB RD/WR (4 bank RGB565)     | Sideband 0x0108..0x010A
                                    v                                     v
                       +-------------------------+   +----------------------------------------+
                       |  OV5640 (PMOD1 + PMOD2) |-->|          lpr_video_hdmi_top            |
                       |  720p30 RGB565 + SCCB   |   |  + tmds_cam_pll (370.8 / 74.2 / 24.2M) |
                       +-------------------------+   |  + lpr_cam_capture (Native HD + 320x240)|
                                                     |  + lpr_ddr_vfb (4-bank HD VFB)      |
                                                     |  + lpr_video_fb (HIL 320x240, 40 DPB)   |
                                                     |  + lpr_sharpen_3x3 (Unsharp 3x3, 4 SDPB)|
                                                     |  + lpr_hdmi_osd + Dual DVI_TX -> HDMI  |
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
