# Video hướng dẫn gán nhãn

`huong_dan_gan_nhan.mp4` — 1920×1080, 10 fps, H.264 + AAC, **4 phút 23 giây**, 8,7 MB. Giọng đọc tiếng Việt (giọng "Linh" của macOS `say`), chú thích tiếng Việt nằm sẵn trong hình.

Web gán nhãn phát video này ở **Hướng dẫn** (`/huong-dan`); đường dẫn file do `GUIDE_VIDEO` trong `Software/Labeling/app.py` chỉ tới. Xoá/đổi tên file thì trang vẫn mở, chỉ báo "Chưa có file video".

## Mốc thời gian

| Mốc | Phần | Mốc | Phần |
|---|---|---|---|
| 0:00 | Mở đầu | 2:37 | 7 · Biển hai dòng (có slide SAI/ĐÚNG) |
| 0:12 | Mỗi ảnh cần 3 việc | 3:13 | 8 · Nhiều biển trong ảnh |
| 0:33 | 1 · Đăng nhập, lấy ảnh | 3:26 | 9 · Khi nào bỏ qua |
| 0:57 | 2 · Giao diện | 3:44 | 10 · Sửa nhãn đã gán |
| 1:15 | 3 · Vẽ box | 3:57 | 11 · Lưu ý cuối |
| 1:31 | 4 · Gõ chuỗi ký tự | 4:15 | Kết |
| 1:59 | 5 · Kiểm tra vạch chia | | |
| 2:20 | 6 · Lưu và hoàn tất | | |

Các mốc này cũng nằm trong `Software/Labeling/templates/guide.html` (nút bấm tua). Dựng lại video thì cập nhật cả hai nơi.

## Video được làm thế nào (để dựng lại khi đổi giao diện)

Không phải ghi màn hình tay: `nguon/record.js` điều khiển trình duyệt (puppeteer-core + Brave, headless) thao tác **thật** trên một bản web chạy trong sandbox (`LPR_SANDBOX`, 3 ảnh thật chưa gán, DB tách hẳn nên không đụng dữ liệu thật), chụp từng khung; `nguon/compose.py` ghép khung + chú thích + con trỏ + các slide, đọc kịch bản bằng `say -v Linh` rồi mã hoá bằng ffmpeg. Lời thoại và thứ tự nằm trong `nguon/storyboard.py`.

Các script **đang trỏ cứng** vào `/tmp/video_build` và đường dẫn dự án trên máy dựng, nên dựng lại như sau:

```bash
mkdir -p /tmp/video_build && cp -R nguon/. /tmp/video_build/ && cd /tmp/video_build
npm install                                  # puppeteer-core
./run_record.sh                              # dựng sandbox + server cổng 8766 + quay khung -> frames/, frames.json
/path/to/Software/Labeling/.venv/bin/python compose.py     # cần opencv, numpy, pillow; ra huong_dan_gan_nhan.mp4
pkill -f "app.py --port 8766"
```

Cần: macOS (lệnh `say`, giọng Vietnamese "Linh"), `ffmpeg`, Node.js, Brave Browser (đường dẫn trong `record.js`). Xem trước nhanh bố cục: `compose.py --sheet`.
