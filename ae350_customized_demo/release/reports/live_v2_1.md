# Kiểm tra Live HD v2.1

Bitstream 0x5293, firmware C 20.864 byte, gói Live CRC32 0x33D52956. Giữ nguyên RTL và cả hai mô hình so với commit 739a37f. Có thể quay về firmware v2 từ bản phát hành ở commit đó.

## Bản chụp 084907

Board báo 43AB22985, margin_q4 545. ZIP cũ chỉ lưu tensor đầu vào, thiếu CRC của trọng số và logits. Dưới đây là kết quả **tính trên PC**.

| Mô hình | CRC32 LPRW | Greedy và VN-CTC | margin_q4 | CRC16 logits |
|---|---|---|---:|---|
| Live | 0x33D52956 | 43AB22985 | 545 | 0x787D |
| Gốc | 0xEE7101F3 | 48A822985 | 483 | 0xF788 |

Mô hình gốc tái hiện cảnh báo sai lệch từ script cũ. Để xác minh trực tiếp cần chụp mới với công cụ v2.1. CRC16 chỉ kiểm tra dấu vết dữ liệu. Kết quả từng byte của lệnh CNN_RAW thuộc lượt chạy lại.

## Hiệu năng và kiểm thử

- Trên ảnh dựng lại (ROI gốc và ảnh thu nhỏ phóng to), hộp [351,265,611,428] đạt 228/255. Firmware v2 quét thêm toàn cảnh vì x0 ≤ 352. Bản v2.1 giảm biên ngang từ 32 xuống 16 pixel nếu điểm ≥ 217/255. Vẫn quét toàn cảnh khi trượt, sát biên hoặc có nguy cơ cắt trên/dưới.
- Cùng ảnh này, hai lượt detector giảm còn một. Số pixel RGB565 đọc giảm từ 165.260 xuống 83.340. Số này đếm pixel, một lần đọc AHB 32 bit có thể lấy hai pixel. Theo mô phỏng RTL, bỏ một lượt CNN detector tiết kiệm 1.113.749 chu kỳ (22,27 ms ở 50 MHz), chưa tính thời gian chuẩn bị ảnh. Không suy ra FPS thật từ mô phỏng CPU.
- Bản v2 ước tính thời gian từ tốc độ camera giả định 30 fps. Bản v2.1 dùng chu kỳ CPU 400 MHz và CNN 50 MHz theo PLL. Thời gian 93 ms detector và 34 ms OCR từ log cũ chưa thể dùng làm chuẩn chính xác.
- So sánh C v2/v2.1 trên 175 ảnh có nhãn (mỗi ảnh lặp hai lần) và 7 chuỗi phát lại (12 lượt/chuỗi có dịch ảnh và thay đổi sáng). Hộp cắt và chữ hiển thị giống nhau trên 434 lượt, giảm 8 lượt quét toàn cảnh. Các lần lặp không phải ảnh độc lập. Một bản chụp chỉ có thumbnail.
- Mô phỏng RV32IM của cùng mã nguồn C trên ảnh 084907 cho đúng chữ từ lượt hai. Đầu ra lượt chạy lại khớp 3.840/3.840 byte với PC. File nạp dùng RV32IMAC. Chưa chạy v2.1 trên bo thật.
- RTL khớp 400/400 byte detector và 3.840/3.840 byte OCR trên vector chuẩn. Camera, DDR3, HDMI, AHB và OSD qua mô phỏng. Báo cáo Gowin 0x5293 có 0 vi phạm setup/hold trên 74.469 điểm phân tích. Các cảnh báo định tuyến clock và khai báo FLASH_SPI_CLK vẫn cần được lưu ý khi thử trên bo.
