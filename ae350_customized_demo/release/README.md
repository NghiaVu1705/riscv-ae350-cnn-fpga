# Live HD v2.1 cho Tang Mega 138K Pro

Giải nén **toàn bộ ZIP** vào thư mục mới. Mở PowerShell trong thư mục chứa README này. Dùng công cụ đi kèm để tránh gọi lại bản cũ từ thư mục khác.

## Đã nạp bộ 0x5293

- Có thể phân tích ảnh cũ và chụp mới ngay bằng công cụ PC. Không cần nạp lại bo để sửa cảnh báo so sánh sai trọng số.
- Để giảm lượt quét thừa và đo thời gian chi tiết, chỉ cập nhật **`lpr_firmware_c.bin` tại `0x600000`** nếu bitstream đang là `0x5293` và trọng số đúng `LPRW=0x33D52956`. Firmware mới in `Live HD v2.1` khi bật nguồn.
- Dùng UART2 `115200 8N1`, nhấn `s` để xem `cam=1 hd=1 vote=1 weights=1 LPRW=0x33D52956 cnn_timeouts=0`. Nếu LPRW khác, kiểm tra và nạp đúng trọng số Live ở `0x700000`.

## Kiểm tra trên Windows

Đóng cửa sổ Terminal đang giữ COM12. Cài thư viện một lần, thay cổng COM và biển đúng với thực tế.

```powershell
python -m pip install pyserial numpy opencv-python torch
python Compilation_Tools/board_capture.py --version
python Compilation_Tools/board_capture.py --port COM12 --verify-raw --truth 43AB22985
```

Để kiểm tra bản chụp cũ, dùng thư mục đã giải nén hoặc đường dẫn tới ZIP.

```powershell
python Compilation_Tools/board_capture.py --analyze board_20261216_084907.zip --truth 43AB22985
```

- Công cụ tự chọn trọng số theo CRC32 đã kiểm tra. Nếu ảnh thiếu CRC32, công cụ đối chiếu cả hai bộ và ghi rõ chưa xác nhận phiên bản trên bo. Dùng `--weights đường_dẫn_tệp.bin` để chỉ định. `--truth` chỉ phục vụ đánh giá.
- Phần [A] so sánh trên đúng tensor OCR của bo. CRC16 kiểm tra lần suy luận lúc chụp. `--verify-raw` yêu cầu bo chạy lại tensor và trả 3.840 byte trước giải mã để so sánh từng byte. Lệnh này không ghi flash. Phần [B] kiểm tra resize, phần [C] quét toàn cảnh dựng lại từ thumbnail và ROI nên có thể khác chế độ center640.
- Chữ trên HDMI cần ít nhất hai lượt đồng thuận. Khung được giữ tối đa ba lượt dò bị trượt. Phím `p` xem ảnh OCR, `v` bật/tắt bỏ phiếu, `b` đổi HD/BSRAM, `x` nhả ảnh nếu phiên chụp bị gián đoạn. Các phím `0`, `1`, `2` chỉ đổi độ nét HDMI.

## Nạp đủ ba phân vùng cho bo mới

| Flash | Tệp trong ZIP | Tệp trong project |
|---|---|---|
| `0x000000` | `ae350_customized_demo.fs` | `ae350_customized_demo/release/ae350_customized_demo.fs` |
| `0x600000` | `lpr_firmware_c.bin` | `ae350_customized_demo/release/lpr_firmware_c.bin` |
| `0x700000` | `lpr_weights.bin` | `Data/Models/live/lpr_weights.bin` |

Trong Gowin Programmer, chọn External Flash Mode Arora V. Dùng `exFlash Erase,Program Arora V` cho bitstream. Dùng `exFlash C Bin Erase,Program,Verify Arora V` cho hai file .bin. Chỉ bật một thao tác mỗi lần. Tắt và bật lại nguồn sau khi nạp. **Không nạp tệp trong reference/**, đó là bộ đối chứng cũ.

Từ mã nguồn, chạy `make flash-kit` để tạo ZIP có SHA-256. Xem kết quả xác minh và giới hạn ở `reports/live_v2_1.md`.
