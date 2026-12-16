# Nạp Live HD v2 lên Tang Mega 138K Pro

Giải nén toàn bộ ZIP trước khi mở Gowin Programmer. Nếu dùng mã nguồn, chạy `make unpack-fpga` ở thư mục gốc để giải nén và kiểm tra SHA-256 bitstream. Bản phát hành ngày 16/12/2026 có CheckSum `0x5293`.

| Flash | Tệp trong ZIP | Tệp tương ứng trong project |
|---|---|---|
| `0x000000` | `ae350_customized_demo.fs` | `ae350_customized_demo/release/ae350_customized_demo.fs` |
| `0x600000` | `lpr_firmware_c.bin` | `ae350_customized_demo/release/lpr_firmware_c.bin` |
| `0x700000` | `lpr_weights.bin` | `Data/Models/live/lpr_weights.bin` |

Trong External Flash Mode Arora V, dùng `exFlash Erase,Program Arora V` cho bước 1. Dùng `exFlash C Bin Erase,Program,Verify Arora V` cho bước 2 và 3. Chỉ bật một thao tác mỗi lần. Các tệp Python trong ZIP chỉ dành cho máy tính.

## Kiểm tra sau khi nạp

- Tắt và bật lại nguồn. Mở UART2 ở `115200 8N1`, nhấn `s`. Sau khi camera ổn định, kiểm tra `cam=1 hd=1 vote=1 weights=1 LPRW=0x33D52956 cnn_timeouts=0`. Nếu CRC trọng số khác, kiểm tra lại tệp ở bước 3. Bản `Data/Models/lpr_weights.bin` ở thư mục cha là bản đối chứng cũ.
- Khung xuất hiện khi dò được biển và được giữ tối đa ba lượt suy luận bị trượt. Chữ cần ít nhất hai lần đọc đồng thuận. Trong lúc chờ, UART có thể in `[raw=...]`. Nhấn `p` để xem ảnh OCR 160×48, `v` để chuyển chế độ bỏ phiếu, `b` để chuyển HD/BSRAM. Các phím `0`, `1`, `2` chỉ đổi độ nét HDMI.
- Đóng Terminal trước khi chạy các lệnh sau trong thư mục giải nén. Thay COM12 và biển mẫu cho khớp với phép thử.

```powershell
python -m pip install pyserial numpy opencv-python
python Compilation_Tools/board_capture.py --port COM12 --truth 43AB22985
```

Cài thêm `torch` nếu cần so sánh với mô hình INT8 trên PC. Lệnh chụp trả về một lần đọc thô. CRC16 kiểm tra 3.840 byte đầu ra OCR trước khi giải mã. Nếu bị ngắt giữa chừng, nhấn `x` trên UART để nhả khung.

## Phạm vi kiểm thử

Đã kiểm tra bằng mô phỏng và ảnh phát lại, chưa nạp thử trên board thật. Báo cáo Gowin ghi 0 vi phạm setup và hold trên 74.469 điểm phân tích. Công cụ vẫn cảnh báo về định tuyến clock và khai báo FLASH_SPI_CLK. Thư mục `Data/Models/live` lưu trọng số đã tinh chỉnh cho thẻ viết tay. Độ chính xác toàn chuỗi trên 91 ảnh biển thật đã cắt là 69/91 so với 70/91 của bản gốc.
