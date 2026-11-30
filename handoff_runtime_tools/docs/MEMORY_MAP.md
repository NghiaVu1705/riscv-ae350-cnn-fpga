# MEMORY_MAP — AE350 (Tang Mega 138K Pro)

> Nguồn số liệu: README_3_Tool_Firmware_AE350.md. Các dòng ghi "giả định" chưa kiểm chứng trên board.

## 1. Địa chỉ CPU (theo MUG1029)

| Vùng | Địa chỉ CPU | Kích thước | Ghi chú |
|---|---|---|---|
| DDR3 | 0x00000000 | lớn | dữ liệu: ảnh, buffer, trọng số |
| Flash XIP | 0x80000000 | | ánh xạ từ Flash vật lý 0x600000 |
| ILM | 0xA0000000 | 64 KB | |
| DLM | 0xA0200000 | 64 KB | stack và biến nóng |
| GPIO | 0xF0700000 | | LED [2:0], KEY [5:3] |
| UART2 | 0xF0300000 | | |

## 2. DDR3 (từ 0x00100000; 0x00000000–0x000FFFFF để trống)

| Tên | Địa chỉ | Dành sẵn | Dùng thực | Ghi chú |
|---|---|---|---|---|
| PROTO_HDR | 0x000FFFF8 | 8 B | 8 B | cmd (1 B) + len (4 B), nằm ngay trước IMG |
| IMG_320x240 | 0x00100000 | 128 KB | 76.800 B | ảnh xám; payload gói UART rơi đúng vào đây |
| DET_IN_160x128 | 0x00120000 | 32 KB | 20.480 B | đầu vào Mô hình 1 (int8) |
| OCR_IN_160x48 | 0x00128000 | 32 KB | 7.680 B | đầu vào Mô hình 2 (int8) |
| PING_BUF | 0x00130000 | 64 KB | ≤ 41 KB | feature map (peak ≤ 41 KB theo README) |
| PONG_BUF | 0x00140000 | 64 KB | ≤ 41 KB | |
| RESULT_BUF (TXB) | 0x00150000 | 4 KB | | bộ đệm gửi gói trả lời, kết quả box và chuỗi biển |
| WEIGHTS_DET | 0x00200000 | 1 MB | | model_det.bin nạp từ Flash |
| WEIGHTS_OCR | 0x00300000 | 1 MB | | model_ocr.bin nạp từ Flash |
| DDR_TEST | 0x00400000 | 256 KB | | vùng cho bài kiểm tra DDR3 |

Giới hạn BSRAM trên FPGA là khoảng 765 KB cho cả hai mô hình và buffer, nên 1 MB mỗi mô hình là đủ chỗ.

## 3. Flash W25Q128 (16 MB)

| Vùng Flash | Nội dung | Địa chỉ CPU (giả định) |
|---|---|---|
| 0x000000–0x5FFFFF | Bitstream FPGA (~4,5 MB dùng) | |
| 0x600000–0x7FFFFF | Firmware .bin (tối đa 2 MB) | 0x80000000 |
| 0x800000 | model_det.bin (dành 1 MB) | 0x80200000 |
| 0x900000 | model_ocr.bin (dành 1 MB) | 0x80300000 |
| 0xA00000–0xFFFFFF | Trống | |

Giả định: Flash XIP ánh xạ tuyến tính, Flash vật lý `X` ứng với địa chỉ CPU `0x80000000 + (X − 0x600000)`.

## 4. Quy ước trong code firmware

IMG = 0x00100000
BUF = IMG - 8        (gói UART: cmd tại BUF, len tại BUF+4, payload tại IMG)
TXB = 0x00150000     (gói trả lời, tách khỏi ảnh)