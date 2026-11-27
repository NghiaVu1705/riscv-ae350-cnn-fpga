# -*- coding: utf-8 -*-
"""Kịch bản video hướng dẫn gán nhãn. kind=live: quay thao tác thật trên giao diện; kind=slide: thẻ vẽ bằng Python."""
import json

STORY = [
 dict(id="title", kind="slide", slide="title",
      text="Xin chào! Đây là video hướng dẫn gán nhãn biển số cho đồ án nhận dạng biển số xe đồ chơi. Mỗi ảnh chỉ mất khoảng một đến hai phút. Chúng ta bắt đầu nhé."),
 dict(id="goal", kind="slide", slide="goal",
      text="Với mỗi ảnh, bạn làm ba việc. Một: vẽ một box quanh mỗi dòng chữ của biển số. Hai: gõ chuỗi ký tự của dòng đó. Ba: kiểm tra các vạch chia để mỗi ký tự nằm gọn trong một ô. Dữ liệu này dùng để dạy hai mạng nơ-ron: một mạng tìm biển số, một mạng đọc từng ký tự."),
 dict(id="login1", kind="live", step="Đăng nhập", text="Đầu tiên, mở đường link người phụ trách gửi cho bạn."),
 dict(id="login2", kind="live", step="Đăng nhập", text="Nhập tên của bạn ở góc phải rồi bấm Vào. Mỗi người dùng một tên khác nhau, để hệ thống ghi nhận công việc."),
 dict(id="login3", kind="live", step="Đăng nhập", text="Sau đó bấm Bắt đầu gán ngay, rồi bấm Lấy ảnh kế tiếp."),
 dict(id="login4", kind="live", step="Đăng nhập", text="Hệ thống giao cho bạn một ảnh chưa ai làm, và giữ riêng ảnh đó cho bạn trong ba mươi phút."),
 dict(id="ui1", kind="live", step="Giao diện", text="Đây là trang gán nhãn. Phía trên là các công cụ: vẽ box, và kéo ảnh."),
 dict(id="ui2", kind="live", step="Giao diện", text="Ở giữa là ảnh. Bạn lăn chuột để phóng to hoặc thu nhỏ."),
 dict(id="ui3", kind="live", step="Giao diện", text="Bên phải sẽ hiện thẻ của từng box. Góc trên bên phải có hai nút: Bỏ qua, và Hoàn tất."),
 dict(id="draw1", kind="live", step="Vẽ box", text="Bấm phím B để vẽ box, rồi kéo chuột quanh dòng chữ của biển số."),
 dict(id="draw2", kind="live", step="Vẽ box", text="Box phải ôm sát dòng chữ, chỉ chừa một lề rất nhỏ. Đừng lấy cả vệt đen của cản xe hay viền biển, vì những phần đó làm hỏng bước tách ký tự."),
 dict(id="type1", kind="live", step="Gõ chuỗi ký tự", text="Thẻ của box xuất hiện bên phải. Gõ chuỗi ký tự vào ô bên dưới: chỉ dùng chữ in hoa và chữ số, bỏ dấu gạch ngang và dấu chấm."),
 dict(id="type2", kind="live", step="Gõ chuỗi ký tự", text="Ví dụ biển bốn bảy A, gạch ngang, năm bốn bốn, chấm, sáu tám, thì bạn gõ: bốn bảy A năm bốn bốn sáu tám."),
 dict(id="type3", kind="live", step="Gõ chuỗi ký tự", text="Biển Việt Nam không có các chữ I, J, O, Q, W. Chữ trông giống O chính là số không."),
 dict(id="lines1", kind="live", step="Kiểm tra vạch chia", text="Gõ xong, các vạch màu cam tự chia thành đúng bằng số ký tự bạn gõ."),
 dict(id="lines2", kind="live", step="Kiểm tra vạch chia", text="Hãy nhìn kỹ: mỗi vạch phải nằm giữa hai ký tự. Nếu lệch, kéo vạch cho đúng."),
 dict(id="lines3", kind="live", step="Kiểm tra vạch chia", text="Muốn căn lại từ đầu, bấm nút Căn vạch."),
 dict(id="lines4", kind="live", step="Kiểm tra vạch chia", text="Dấu gạch ngang và dấu chấm không có ô riêng. Chúng nằm trong ô của ký tự bên cạnh."),
 dict(id="save1", kind="live", step="Lưu và hoàn tất", text="Bấm Lưu, hoặc nhấn Enter."),
 dict(id="save2", kind="live", step="Lưu và hoàn tất", text="Khi mọi box đã lưu, bấm Hoàn tất và sang tiếp. Hệ thống sẽ hỏi xác nhận, bạn bấm đồng ý."),
 dict(id="save3", kind="live", step="Lưu và hoàn tất", text="Ảnh và nhãn được ghi ngay vào thư mục dữ liệu, rồi tự động chuyển sang ảnh kế tiếp."),
 dict(id="two1", kind="live", step="Biển hai dòng", text="Biển hai dòng thì vẽ hai box. Box trên ôm dòng trên, box dưới ôm dòng dưới."),
 dict(id="two2", kind="live", step="Biển hai dòng", text="Mỗi box gõ chuỗi riêng. Ví dụ dòng trên là sáu mươi mốt A, dòng dưới là một hai ba bốn năm."),
 dict(id="two3", kind="live", step="Biển hai dòng", text="Chú ý: box dòng trên phải dừng trước khi chạm vào chữ của dòng dưới, và ngược lại."),
 dict(id="compare", kind="slide", slide="compare", step="Biển hai dòng",
      text="So sánh nhé. Bên trái, box quá rộng, lẫn cả vệt đen của cản xe hoặc chữ của dòng kế bên. Bên phải, box ôm sát đúng dòng chữ. Hãy luôn vẽ như bên phải."),
 dict(id="two4", kind="live", step="Biển hai dòng", text="Lưu cả hai box, rồi bấm Hoàn tất."),
 dict(id="multi1", kind="live", step="Nhiều biển trong ảnh", text="Ảnh có nhiều xe thì mỗi biển đọc được có một box riêng."),
 dict(id="multi2", kind="live", step="Nhiều biển trong ảnh", text="Quan trọng: đừng bấm Hoàn tất khi trong ảnh còn biển nhìn thấy mà chưa có box, vì mô hình sẽ học rằng chỗ đó không phải biển."),
 dict(id="skip1", kind="live", step="Khi nào bỏ qua", text="Có những ảnh bạn nên bấm Bỏ qua, và ghi lý do."),
 dict(id="skip2", kind="live", step="Khi nào bỏ qua", text="Đó là ảnh trùng, ví dụ các file ba ba năm, ba ba sáu và ba tám năm; ảnh mờ nặng; ảnh không có biển; hoặc ảnh có biển nhưng không đọc nổi. Biển nghiêng quá nhiều cũng bỏ qua."),
 dict(id="review1", kind="live", step="Sửa nhãn đã gán", text="Gán nhầm thì vào trang Kiểm tra, chọn Đã gán, rồi bấm Mở để sửa. Hệ thống tự cập nhật lại."),
 dict(id="review2", kind="live", step="Sửa nhãn đã gán", text="Lưu ý: không bấm nút Xoá. Chỉ người phụ trách mới được xoá ảnh."),
 dict(id="tips", kind="slide", slide="tips", step="Lưu ý cuối",
      text="Vài lưu ý cuối. Ảnh có biểu tượng ổ khoá là của người khác, đừng sửa. Nếu lỡ đóng tab, box đã vẽ vẫn được giữ. Bạn xem tiến độ của mình ở trang Thống kê. Không cần chia việc: mỗi người cứ lấy ảnh kế tiếp, hệ thống không giao trùng."),
 dict(id="outro", kind="slide", slide="outro",
      text="Cảm ơn bạn đã giúp! Gặp lỗi hoặc ảnh khó, hãy nhắn cho người phụ trách. Chúc bạn gán nhãn thuận lợi."),
]

# Bảng thay thế CHỈ cho giọng đọc (phụ đề giữ nguyên): từ mượn / chữ cái để Linh đọc đúng
TTS_REPLACE = [
    ("I, J, O, Q, W", "i, gi, o, quy, vê kép"),
    ("phím B", "phím bê"),
    ("nơ-ron", "nơ ron"),
    ("Enter", "en tơ"),
    ("Box", "Bốc"), ("box", "bốc"),
]


def tts_text(text):
    for a, b in TTS_REPLACE:
        text = text.replace(a, b)
    return text


if __name__ == "__main__":
    json.dump(STORY, open("/tmp/video_build/storyboard.json", "w"), ensure_ascii=False, indent=1)
    print(len(STORY), "beats,", sum(1 for b in STORY if b["kind"] == "live"), "live,",
          "tổng", sum(len(b["text"].split()) for b in STORY), "từ lời đọc")
