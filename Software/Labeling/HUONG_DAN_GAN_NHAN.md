# Hướng dẫn gán nhãn biển số (cho người gán)

Mục tiêu: mỗi ảnh có **box quanh từng dòng chữ của biển** + **chuỗi ký tự** + **vạch chia từng ký tự**. Dữ liệu này nuôi hai mạng:
PlateNet-T (tìm biển — cần box chuẩn) và CharNet-T (đọc ký tự — cần chuỗi đúng và vạch chia đúng).

> 🎬 **Video hướng dẫn (≈ 4 phút 23 giây)**: mở mục **Hướng dẫn** trên web (`/huong-dan`), hoặc file
> `Documents/Video_HuongDan/huong_dan_gan_nhan.mp4`. Nên xem một lần trước khi gán.

## Mỗi ảnh làm gì (≈ 1–2 phút)

1. Vào link người giữ server gửi → **nhập tên của bạn** (mỗi người một tên khác nhau) → **Bắt đầu gán ngay** (hệ thống tự giao ảnh chưa ai gán và khoá 30 phút cho bạn).
2. **Vẽ box** (phím `B`, kéo chuột; lăn chuột để phóng to): một box cho **mỗi dòng chữ** của biển.
   - Biển 1 dòng `47A-544.68` → **1 box**.
   - Biển 2 dòng `47A` / `544.53` → **2 box**: box trên ôm `47A`, box dưới ôm `544.53`.
   - Ảnh có nhiều xe → mỗi biển đọc được có box riêng.
3. **Gõ chuỗi** vào ô của box: chỉ **chữ HOA + số**, **bỏ dấu `-` và `.`** (vd `47A-544.68` → `47A54468`).
   Biển Việt Nam không có chữ **I J O Q W** — chữ giống `O` là số `0`.
4. Gõ xong, các **vạch cam tự căn thành đúng N ô** (N = số ký tự bạn gõ). **Nhìn crop và kiểm tra** mỗi vạch nằm giữa hai ký tự
   (dấu `-` `.` nằm trong ô của ký tự bên cạnh, không có ô riêng). Lệch thì **kéo vạch** cho đúng; muốn căn lại từ đầu bấm **↻ Căn vạch**.
5. Bấm **💾 Lưu** (hoặc `Enter`) cho từng box → khi xong bấm **✔ Hoàn tất & sang tiếp**.
   Ảnh được ghi ngay vào thư mục dữ liệu trên máy chủ.

## Box vẽ thế nào cho đúng

- **Ôm sát dòng chữ**, chừa lề rất nhỏ. Đừng lấy cả vệt đen của cản xe, viền biển, thân xe — những phần đó làm hỏng bước tách ký tự.
- **Không lẫn dòng kế bên**: box dòng trên dừng trước khi chạm chữ dòng dưới (và ngược lại).
- Tỉ lệ rộng/cao của một dòng thường 2,5 – 6; web sẽ cảnh báo nếu lệch chuẩn.
- Biển **nghiêng**: vẫn vẽ box hình chữ nhật bao dòng chữ; vạch kéo sao cho **cắt ít nhất vào nét chữ**. Nghiêng quá nhiều/mờ quá thì **Bỏ qua**.

## Khi nào chọn "Bỏ qua" (kèm lý do)

- Ảnh **trùng** (tên file hiển thị cạnh số ảnh ở đầu trang): `335.jpg`, `336.jpg`, `385.jpg` giống hệt từng byte với `334.jpg`, `334.jpg`, `384.jpg` → Bỏ qua, lý do "trùng".
- Ảnh **mờ nặng / không có biển / biển không đọc được**.
- **Quy tắc quan trọng:** đừng bấm Hoàn tất khi trong ảnh còn một biển *nhìn thấy nhưng chưa có box* — mô hình sẽ học rằng chỗ đó không phải biển.
  Biển nào đọc được thì gán; nếu có biển không đọc nổi, **Bỏ qua cả ảnh** (lý do "có biển không đọc được").

## Lưu ý

- Ảnh có chip 🔒 đang do người khác gán — đừng sửa. Đóng tab giữa chừng vẫn giữ box đã vẽ; sau 30 phút ảnh về hàng chờ.
- Gán nhầm? Vào **Kiểm tra** → ảnh "Đã gán" → mở lại sửa (tự đồng bộ lại), hoặc ↺ gán lại.
- **KHÔNG bấm 🗑 Xoá** ở trang Kiểm tra: nút đó chuyển file ảnh gốc vào `_trash` và gỡ ảnh khỏi dataset — chỉ người phụ trách được xoá.
- Không cần chia việc: mỗi người cứ bấm "Bắt đầu gán ngay", hệ thống tự không giao trùng.
- Trang **Thống kê** xem tiến độ từng người; trang **Xuất dataset** cho biết dữ liệu đã đồng bộ vào thư mục chưa.
