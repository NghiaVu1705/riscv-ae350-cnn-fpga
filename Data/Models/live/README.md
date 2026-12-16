# Mô hình Live HD v2

Bản camera dùng `lpr_weights.bin` trong thư mục này, CRC32 của phần dữ liệu LPRW là `33D52956`. Hai mạng giữ nguyên kiến trúc 13 lớp và dung lượng 222.848 byte kể cả header. Bản gốc ở thư mục cha dùng cho đối chiếu và Python HIL.

| Phép đo INT8 | Gốc | Live HD v2 |
|---|---:|---:|
| F1 detector trên 260 ảnh sạch | 85,71% | 86,04% |
| F1 detector trên 260 ảnh nhiễu | 84,21% | 84,91% |
| OCR đúng toàn chuỗi trên 91 ảnh biển đã cắt | 70/91 | 69/91 |
| Độ chính xác ký tự trên 91 ảnh đó | 92,99% | 92,99% |
| OCR đúng toàn chuỗi trên 529 biển 9 ký tự tổng hợp hai dòng | 72,40% | 76,94% |
| OCR đúng toàn chuỗi trên 1.000 ảnh tổng hợp cũ | 659/1.000 | 658/1.000 |

Xem [báo cáo xuất INT8](int8_export_report.json). Bộ ảnh thật cũ chỉ có nhãn 8 ký tự. Tập 529 mẫu là phần nhãn 9 ký tự của 1.600 ảnh xác thực tổng hợp (seed 4201). Độ chính xác ký tự trên phần này tăng từ 93,64% lên 94,81%. Các chỉ số OCR trên dùng giải mã greedy, chưa qua khâu bỏ phiếu.

## Dữ liệu và cách huấn luyện

- Bộ sinh `synth_plates.py` bổ sung chuỗi 9 ký tự gồm hai chữ số, một chữ cái, một chữ cái hoặc chữ số và năm chữ số cuối. Bộ trộn gồm 24.000 ảnh huấn luyện và 1.600 ảnh xác thực.
- `synth_cards.py` tạo thẻ hai dòng ngẫu nhiên trên nền sáng và tối. Có thể thêm thư mục ký tự viết tay bằng `--glyphs`. Mỗi thư mục con mang tên một ký tự và chứa PNG đơn ký tự tối trên nền sáng.
- Lần tinh chỉnh này dùng nét chữ tách từ ba ảnh chụp lúc 07:10:43, 07:12:42 và 07:49:57. Các ký tự được ghép ngẫu nhiên. Ảnh gốc và thư viện nét chữ riêng không nằm trong kho mã. Hai ảnh lúc 07:47:31 và 08:05:22 chỉ dùng khi thử nghiệm. Các ảnh có thể chụp cùng tấm biển nên đây là phép kiểm tra hồi quy.
- Detector khởi tạo từ checkpoint gốc, thêm 4.500 thẻ, huấn luyện 1.250 bước, batch 64, LR tối đa 0,00055. Ngưỡng đóng gói 0,55 khớp với firmware. Đầu ra detector dùng cùng thang với bảng tra C và Python.
- OCR khởi tạo từ checkpoint gốc, batch 96. Lượt 1 thêm 12.000 thẻ, 2.500 bước, LR tối đa 0,0005 và 65% ảnh tổng hợp. Lượt 2 thêm 16.000 thẻ với chữ viết tay xuất hiện thường xuyên hơn, 3.000 bước, LR tối đa 0,00032 và 60% ảnh tổng hợp. Checkpoint cuối nội suy 60% trọng số dấu phẩy động lượt 2 và 40% bản gốc để giữ khả năng đọc biển in. Các tệp `.pt` lưu kết quả sau nội suy.

## Chạy lại từ thư mục gốc

```sh
make sim-rtl
make sim-video sim-osd sim-snapshot-ahb
make -C ae350_customized_demo/src_ae350 host-test
Software/Dataset/.venv/bin/python Software/Dataset/replay_live.py captures --jitter
```

Công cụ phát lại ghép vùng ảnh gốc vào ảnh thu nhỏ đã phóng to. Nếu không có ROI thì chỉ còn ảnh thu nhỏ. Với `--jitter`, mỗi ảnh tạo 12 lượt đầu vào có thay đổi nhỏ về vị trí và độ sáng. Trong sáu ảnh đã thử, khung xuất hiện 72/72 lượt. Sau 2–3 lượt đầu, chữ ổn định trên cả sáu chuỗi. Đây là mô phỏng dùng C trên máy tính. Không suy ra tốc độ hay độ chính xác camera thực từ phép thử này.

Có thể xuất lại mô hình bằng `Software/Dataset/.venv/bin/python Software/Dataset/export_int8.py --models Data/Models/live` khi đã có dữ liệu hiệu chỉnh gốc trong `Data/Aug`. Cần kiểm tra lại vector và SHA-256 khi xuất lại.
