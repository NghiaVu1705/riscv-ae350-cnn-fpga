# Kịch Bản Thuyết Trình Báo Cáo Tiến Độ (Gọn Trong 10 Phút — 15 Slide)

- **Học phần:** Lập trình Python cho hệ thống nhúng
- **Đề tài:** Thiết kế mô hình AI nhận diện và đọc kí tự biển số trên FPGA
- **Thành viên:** Vũ Hiếu Nghĩa, Lê Quốc Tùng, Nguyễn Thị Nguyên, Thân Nguyễn Quỳnh Trâm
- **Thời lượng thực tế:** **~9 phút nói** (~1.350 âm tiết, tốc độ tự nhiên ~150 âm tiết/phút) + ~30–45 giây chuyển slide = **vừa tròn 9 phút 30 – 10 phút 00**

> **Gợi ý chia 4 lượt nói:**
> - **Người 1 (Slide 1–5 | `00:00 – 02:45`):** Mở đầu & Phần cứng FPGA
> - **Người 2 (Slide 6–7 | `02:45 – 04:15`):** Trình biên dịch `Python → RV32IM (.bin)`
> - **Người 3 (Slide 8–12 | `04:15 – 07:15`):** Hai mô hình AI & Thuật toán giải mã
> - **Người 4 (Slide 13–15 | `07:15 – 09:30`):** Đánh giá, Demo MacBook & Tiến độ

---

## Phần I: Mở đầu & Kiến trúc phần cứng FPGA (`00:00 – 02:45`)

### Slide 1 — Trang bìa (`00:00 – 00:20`)
Dạ em chào thầy và các bạn. Nhóm em gồm Vũ Hiếu Nghĩa, Lê Quốc Tùng, Nguyễn Thị Nguyên và Thân Nguyễn Quỳnh Trâm xin báo cáo tiến độ đề tài *Thiết kế mô hình AI nhận diện và đọc kí tự biển số trên FPGA*. Hiện nhóm đã xong phần cứng FPGA, 2 mô hình AI và demo camera MacBook; bước cuối đang làm là hoàn thiện firmware trên board.

### Slide 2 — Nội dung báo cáo & Thông số tổng quan (`00:20 – 00:50`)
Bài nói gồm 4 phần: phần cứng FPGA, trình biên dịch Python sang `.bin`, 2 mô hình AI và kết quả demo.

Nhìn nhanh Bảng 1 bên phải: hệ thống chạy trên chip Gowin `GW5AST-138B`, gộp 2 mạng AI chỉ khoảng 214 nghìn tham số — chiếm 222,4 KB INT8. Độ trễ RTL là 58,28 ms, tức 17,2 FPS ở 50 MHz, sai lệch đúng 0 byte trên 13 lớp và công suất chỉ hơn 0,8 W.

### Slide 3 — Sơ đồ khối phần cứng SoC (`00:50 – 01:35`)
Hình 1 là sơ đồ khối SoC nhóm đã viết xong trên FPGA.

Bên trái là lõi CPU RISC-V 32-bit AE350 chạy 400 MHz, hỗ trợ 48 lệnh IM, bộ nhớ ILM và DLM mỗi bên 64 KB, chạy XIP từ SPI Flash 16 MB — trong đó firmware chỉ 28,4 KB và trọng số AI 222,4 KB.

Ở giữa là bus AHB-Lite 64-bit chạy 50 MHz nối sang 2 nhánh bên phải. Nhánh trên là RAM DDR3 1 GB tốc độ 100 MHz đệm khung hình, xuất HDMI 720p 60 Hz có lọc nét 3×3 và vẽ OSD cứng. Nhánh dưới là bộ tăng tốc CNN 16×9 PE đạt 144 MAC mỗi chu kỳ, lấy trực tiếp ảnh xám 320×240 từ camera OV5640. Mạch đã đóng timing với 0 lỗi Setup.

### Slide 4 — Hệ thống phần cứng thực tế (`01:35 – 02:05`)
Hình 2 minh họa bố cục kết nối thực tế: board Tang Mega 138K Pro có chip `GW5AST-138B` và 1 GB DDR3. Camera CMOS OV5640 cắm song song qua PMOD thu ảnh 720p 30 FPS, xuất trực tiếp ra màn LCD HDMI 7 inch ở chuẩn 720p 60 Hz. Bitstream `0x5B08` *(không ích năm bê không tám)* đã xong, hiển thị live camera rõ nét và cả mạch chỉ ăn 0,8 W qua USB-C.

### Slide 5 — Bộ tăng tốc `lpr_cnn_core` & Tài nguyên (`02:05 – 02:45`)
Bên trong khối `lpr_cnn_core`: ảnh từ Bank A 64 KB qua Line Buffer 3×3 vào mảng 16×9 PE tính 144 MAC INT8 mỗi nhịp — đạt 7,2 GOPS ở 50 MHz; rồi qua Requant48 dùng 1 DSP, qua ReLU, MaxPool 2×2 và ghi sang Bank B theo cơ chế Ping-Pong.

Khối Weight BSRAM 256 KB chứa trọn cả 2 mạng là 222,4 KB nên không cần nạp lại từ DDR3. Theo Bảng 3, LUT chỉ dùng 13%, FF 14%, DSP 26%; BSRAM lên 99% vì tụi em đưa toàn bộ trọng số lên bộ nhớ nội chip.

*(Chuyển lời: "Mời bạn [Tên] nói tiếp phần trình biên dịch Python sang `.bin` ạ.")*

---

## Phần II: Trình biên dịch `Python → RV32IM (.bin)` (`02:45 – 04:15`)

### Slide 6 — Biên dịch trực tiếp `Python → RV32IM → .bin` (`02:45 – 03:35`)
Thay vì nhúng MicroPython nặng hay viết C bằng GCC, nhóm tự viết `py2bin.py` dịch thẳng Python sang mã máy RV32IM nạp lên Flash.

Ví dụ thật ở khung (1): lấy **6 dịch trái 8 bit rồi OR với 1** ra hằng `0x601` *(không ích sáu không một)*, rồi ghi xuống thanh ghi CNN ở địa chỉ `0x01000000` *(không ích không một, sáu số không)*. Bước (2) thư viện `ast` phân tích thành cây cú pháp `Assign`, nhánh phải đã gộp hằng thành `0x601`. Bước (3) sinh thẳng 5 lệnh: **`add-i`** nạp `0x601`, **`lu-i`** nạp địa chỉ nền, **`store word`** ghi xuống CNN, **`add-i`** gán kết quả và **`jal-r`** thoát hàm. Bước (4) đóng gói thành 5 từ mã máy Hex.

Phía dưới là tệp `lpr_ae350_app.bin` nặng 28,4 KB gồm 146 byte `STARTUP`, 16 byte `Entry`, vùng `.text` và `.rodata` — nạp Flash là CPU tự chạy.

### Slide 7 — Khuôn dạng RV32IM & Thuật toán `py2bin.py` (`03:35 – 04:15`)
Hình 5 bên trái là 6 khuôn dạng lệnh 32-bit chuẩn RISC-V từ R, I, S, B tới U và J. Hiện `py2bin.py` hỗ trợ 35 lệnh RV32IM và `csrrs`, chia 3 nhóm: tính toán ALU, đọc ghi bộ nhớ và nhảy rẽ nhánh.

Bên phải là Algorithm 1: nhận file Python và địa chỉ nền `0x80000000` *(không ích tám, bảy số không)*; ghi trước 146 byte `STARTUP`, phân tích AST, gom hằng vào `.rodata`, duyệt từng hàm sinh mã 32-bit, cuối cùng chạy backpatch vá toàn bộ độ lệch nhảy theo PC rồi xuất tệp `.bin`.

*(Chuyển lời: "Tiếp theo mời bạn [Tên] trình bày 2 mô hình AI ạ.")*

---

## Phần III: Hai mô hình AI & Thuật toán giải mã (`04:15 – 07:15`)

### Slide 8 — Pipeline AI & Lượng tử hóa INT8 (`04:15 – 04:50`)
Bài toán chia làm 2 giai đoạn chạy chung một bộ tăng tốc CNN: ảnh 320×240 vào mạng 1 `PlateNet-T+` tìm khung biển hết 22,27 ms; CPU RISC-V lọc NMS, cắt ảnh về 160×48 đưa qua mạng 2 `PlateOCR_CTC` hết 36,01 ms; rồi giải mã CTC 60 bước ra biển số.

Để bỏ hoàn toàn số thực trên FPGA, nhóm gộp Conv với BatchNorm rồi lượng tử hóa theo kênh ở phương trình (1)–(2). Lúc chạy ở phương trình (3)–(4), mạch chỉ tích lũy nguyên 32-bit, nhân $M_c$ và dịch phải $s_c$ bit. Bảng 4 cho thấy Python và RTL khớp 0 byte sai lệch trên cả 13 lớp.

### Slide 9 — Mô hình 1: `PlateNet-T+` (`04:50 – 05:25`)
Mô hình 1 là `PlateNet-T+` gồm 6 lớp Conv 3×3: 4 lớp đầu kèm ReLU và MaxPool 2×2 nén ảnh 128×160 xuống lưới 8×10; lớp 4 giữ kích thước; lớp cuối xuất 5 kênh dự đoán độ tin cậy và 4 tọa độ hộp.

Theo Bảng 6, mạng chỉ có 42.861 tham số, 48,8 KB INT8, 19,53 triệu MAC và chạy RTL hết 22,27 ms — gần 45 FPS. Đỉnh Fmap lớn nhất ở lớp L0 chỉ 40,96 KB, nhỏ hơn 64 KB BSRAM nên chạy hoàn toàn trên chip.

### Slide 10 — Giải mã `PlateNet-T+` & NMS (`05:25 – 06:00`)
Đầu ra 5×8×10 được RISC-V giải mã Anchor-Free theo phương trình (5)–(9): trên lưới 10×8 bước nhảy 16 pixel, tính xác suất $p$ qua sigmoid rồi suy ra tâm $(c_x, c_y)$ và kích thước $(w, h)$.

Ở Algorithm 2 bên phải, giữ các ô có độ tin cậy từ 0,55 trở lên, lọc NMS ngưỡng IoU 0,45 để bỏ khung trùng, tối đa 4 biển mỗi khung hình. Trước khi gửi sang OCR, hộp được nới rộng thêm 5% rồi chuẩn hóa về 160×48 để tránh mất chữ sát mép.

### Slide 11 — Mô hình 2: `PlateOCR_CTC` (`06:00 – 06:40`)
Mô hình 2 là `PlateOCR_CTC` thiết kế thuần 7 lớp Conv 3×3, không dùng LSTM để chạy chung đúng một bộ tăng tốc CNN với mạng 1.

Hai lớp đầu dùng SAME và MaxPool 2×2; 5 lớp sau dùng VALID nén chiều cao về đúng 2 hàng ở lớp L6, ra tensor 64×2×30. Như sơ đồ trên, 32 kênh đầu hàng trên đọc dòng trên, 32 kênh sau hàng dưới đọc dòng dưới — ghép thành 60 bước giúp đọc chung cả biển 1 dòng lẫn 2 dòng Việt Nam. Mạng có 171.312 tham số, 173,6 KB INT8 và chạy RTL hết 36,01 ms.

### Slide 12 — Giải mã Dual-Row CTC 60 bước (`06:40 – 07:15`)
Phương trình (10) ánh xạ tensor 64×2×30 thành chuỗi 60 bước: 30 bước đầu là hàng trên, 30 bước sau là hàng dưới. Phương trình (11) chọn nhãn lớn nhất từng bước rồi gộp ký tự lặp liên tiếp và bỏ nhãn blank số 31.

Từ điển gồm 31 ký tự biển số Việt Nam, đã loại I, J, O, Q, W. Vì tìm cực đại giữ nguyên thứ tự trên số nguyên, RISC-V so sánh thẳng trên INT8 không cần về float, nên cả Algorithm 3 chạy chưa tới 0,05 ms.

*(Chuyển lời: "Cuối cùng mời bạn [Tên] báo cáo phần đánh giá và demo ạ.")*

---

## Phần IV: Đánh giá, Demo & Tiến độ (`07:15 – 09:30`)

### Slide 13 — Đánh giá định lượng `FP32` vs `INT8` (`07:15 – 08:00`)
Hình 6 và Bảng 9 so sánh độ chính xác giữa bản gốc FP32 và bản INT8 chạy FPGA.

Với `PlateNet-T+`, F1 trên `test_clean` từ 86,14% xuống 85,71%, chỉ lệch 0,43%; trên ảnh camera giảm 1,72%. Với `PlateOCR_CTC`, trên tập thực tế đạt 93,0% theo ký tự và 76,9% đúng trọn biển — INT8 còn nhỉnh hơn FP32 nhẹ 0,13%; riêng biển 1 dòng đạt 94,2%, biển 2 dòng 91,8%. Tổng độ trễ RTL 2 mạng là 22,27 cộng 36,01 bằng 58,28 ms, đạt 17,2 FPS ở 50 MHz.

### Slide 14 — Demo thực tế: Ảnh & Video Camera MacBook (`08:00 – 08:35`)
Nhóm đã viết 2 phần mềm demo chạy trực tiếp tệp trọng số INT8 `lpr_weights.bin` giống hệt trên FPGA.

Hình 7 bên trái là `demo_image.py` xử lý ảnh tĩnh — cả biển 1 dòng lẫn 2 dòng đều bắt khung và đọc chính xác. Bên phải là video demo quay trực tiếp trên camera MacBook 1080p *(bấm phát video ngay trên slide)*: khi đưa xe mô hình biển 1 dòng như `82A-642.68` và biển 2 dòng như `60A-274.53` vào trước camera, hệ thống suy luận cả 2 mạng chỉ tốn khoảng 8 đến 11 ms ở tốc độ 25 đến 30 FPS và đọc đúng gần như tức thì.

### Slide 15 — Tiến độ hiện tại & Kế hoạch (`08:35 – 09:15`)
Tóm gọn lại, nhóm đã hoàn thành 3 cột mốc: phần cứng FPGA 0 lỗi timing, 2 mô hình AI INT8 khớp 0 byte sai lệch, lõi biên dịch `py2bin.py` và phần mềm demo MacBook.

Bước cuối đang tập trung làm là hoàn thiện firmware `lpr_ae350_app.py` để chạy trọn luồng OV5640 qua CNN rồi vẽ kết quả lên màn LCD HDMI trên board thật, đo FPS thực tế và viết báo cáo cuối kỳ.

Em cảm ơn thầy và các bạn đã lắng nghe, mong nhận được góp ý từ thầy ạ.

---

## Phụ lục: 5 câu Q&A nhanh (15–20 giây/câu)

1. **Sao không dùng MicroPython mà tự viết `py2bin.py`?**
   > Dạ ILM/DLM trên AE350 mỗi bên chỉ 64 KB; nhúng MicroPython rất nặng và chạy thông dịch chậm. Dịch thẳng sang mã máy RV32IM giúp file `.bin` chỉ 28,4 KB và chạy nhanh ngang C mà vẫn code bằng Python.
2. **Sao BSRAM dùng tới 99%?**
   > Dạ tụi em chủ động đưa toàn bộ 222,4 KB trọng số và 2×64 KB Fmap lên BSRAM nội chip để tránh nghẽn DDR3 đang gánh HDMI 720p60. Mạch đã đóng timing 0 lỗi, còn firmware dùng ILM/DLM nên không cần thêm BSRAM.
3. **Sao INT8 của OCR (93,0%) cao hơn FP32 (92,9%)?**
   > Dạ chênh 0,13% chỉ bằng 1–2 ký tự trên tập 91 biển; với mạng nhẹ, lượng tử hóa theo kênh đôi khi giúp triệt nhiễu nhỏ gần biên quyết định.
4. **Sao không dùng YOLO hay CRNN có LSTM?**
   > Dạ YOLO hay LSTM cần trọng số vài MB và toán tử tuần tự khó dùng chung phần cứng; mạng thuần Conv 3×3 giúp 2 mạng dùng chung 1 bộ tăng tốc CNN, chỉ tốn 13% LUT và đạt 17,2 FPS.
5. **Phần firmware trên board đang vướng gì?**
   > Dạ phần cứng đã test live camera OV5640 lên LCD HDMI và UART2 ổn định; nhóm đang ghép trọn luồng tiền xử lý cắt ảnh, gọi 2 mạng CNN liên tiếp và vẽ chuỗi lên Hardware OSD trong `lpr_ae350_app.py`.
