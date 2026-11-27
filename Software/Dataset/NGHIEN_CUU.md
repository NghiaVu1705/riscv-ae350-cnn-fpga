# Ghi chú nghiên cứu — tăng cường dữ liệu & chứng minh "đủ dữ liệu"

Ngày 01/11/2026. Một agent nghiên cứu web đọc tài liệu gốc rồi tổng hợp; **tôi chỉ mở lại một phần nguồn**.

- ✔ = tôi đã mở trang nguồn và xác nhận đúng bài, đúng kết luận định tính.
- ⚠ = do agent tổng hợp, **chưa kiểm lại**. Các con số cụ thể (AP, %, điểm %) ở nguồn ⚠ — kể cả nguồn ✔ nếu con số
  không nằm trên trang tóm tắt — **tôi không trích lại ở đây**; cần mở bài gốc trước khi đưa vào báo cáo/bảo vệ.

## Bằng chứng đã kiểm (✔)

| Nguồn | Kết luận dùng được |
|---|---|
| Wu, Xu, Song, Zhang — *How many labeled license plates are needed?* [arXiv:1808.08410](https://arxiv.org/abs/1808.08410) | Kết hợp đồ hoạ máy tính + GAN + tăng cường cho nhận dạng biển số; **hiệu quả của dữ liệu sinh thêm lớn hơn khi số ảnh gán nhãn thật giảm**; mô hình huấn luyện trên dữ liệu trộn khái quát tốt dù chỉ có ít biển thật |
| Baek, Matsui, Aizawa — *What If We Only Use Real Datasets for Scene Text Recognition?* [arXiv:2103.04400](https://arxiv.org/abs/2103.04400) | Chỉ dữ liệu thật + tăng cường (+ bán giám sát) đã cạnh tranh được; không nhất thiết cần dữ liệu tổng hợp lớn |
| Hestness et al. — *Deep Learning Scaling is Predictable, Empirically* [arXiv:1712.00409](https://arxiv.org/abs/1712.00409) | Sai số khái quát giảm theo luật luỹ thừa khi tăng dữ liệu → cơ sở của learning curve |
| Barz & Denzler — *Do We Train on Test Data? Purging CIFAR of Near-Duplicates* [arXiv:1902.00423](https://arxiv.org/abs/1902.00423) | 3,3% (CIFAR-10) và 10% (CIFAR-100) ảnh test có bản sao gần trùng trong train → độ chính xác bị thổi phồng. Ảnh chụp liên tiếp của ta còn trùng nặng hơn |
| Wang et al. — *Real-ESRGAN* [arXiv:2107.10833](https://arxiv.org/abs/2107.10833) | Mô hình suy giảm bậc cao (mờ → thu nhỏ → nhiễu → nén, lặp) mô phỏng suy giảm thật tốt hơn một bước đơn |
| Ghiasi et al. — *Simple Copy-Paste* [arXiv:2012.07177](https://arxiv.org/abs/2012.07177) | Bài có thật (CVPR 2021); kết quả trên COCO/LVIS với mô hình lớn — **không** có bằng chứng cho detector 16K tham số |
| Grimmer et al. [arXiv:2510.23798](https://arxiv.org/abs/2510.23798) | Nhấn mạnh quy trình dựng dataset: ảnh âm tính và **rò rỉ theo thời gian** (khung liên tiếp của camera cố định) |

## Điểm chính agent báo cáo (⚠ chưa kiểm số liệu)

1. **Số mẫu ≠ độ đa dạng.** Tăng cường giúp nhiều nhất khi dữ liệu thật ít, và bão hoà khi dữ liệu thật nhiều; dữ liệu tổng hợp đơn lẻ thường kém dữ liệu thật cùng cỡ.
2. **Mạng nhỏ cần tăng cường nhẹ.** Các thí nghiệm trên mạng nhỏ (MobileNet, YOLOX-Nano…) cho thấy mixup/AutoAugment/RandAugment mạnh có thể làm giảm độ chính xác; mạng của ta nhỏ hơn 20–50 lần. → tinh chỉnh cường độ trên ảnh test thật (`--sev-hi`).
3. **Hình học/quang học:** mờ (blur) là nhóm hiệu quả nhất cho chữ; phát hiện biển (WPOD-NET) từng huấn luyện bằng ~196 ảnh với tăng cường tại chỗ: đổi cỡ biển, xoay 3D, tịnh tiến, HSV nhẹ. Phải khớp **phân bố cỡ biển lúc triển khai**.
4. **Mô phỏng camera đích** (Real-ESRGAN/BSRGAN; hiệu ứng cảm biến cho sim-to-real): mờ → thu nhỏ → nhiễu Poisson-Gauss → lượng tử; **bỏ JPEG** vì board không có JPEG; nên khớp tham số từ ≥ 50 khung thật của camera. Khác biệt cách thu nhỏ giữa huấn luyện và triển khai gây hao độ chính xác → ngẫu nhiên hoá cách thu nhỏ.
5. **Copy-paste / mosaic / mixup:** lợi ích đo trên mô hình lớn; detector dễ học vết dán; mosaic ở 160×128 làm biển nhỏ hơn cỡ triển khai → **không dùng**.
6. **Biển tổng hợp:** nhân lên rất tốt khi đã có lõi dữ liệu thật, yếu khi đứng một mình; không có tỉ lệ thật:tổng hợp phổ quát; hoán vị ký tự trong cùng một biển tạo tương quan giả. Nhóm sở hữu phông chữ/mẫu biển nên có thể sinh chuỗi mới cân bằng chữ cái rồi cho qua chuỗi camera (chưa làm).
7. **Ô 24×24:** elastic/morphology có lợi cho chữ viết tay nhưng chưa rõ cho chữ in → dùng rất nhẹ hoặc không; **Cutout nguy hiểm** với ô nhỏ; không lật ngang (trừ ký tự đối xứng); oversample lớp hiếm không làm CNN overfit; chưa thấy nghiên cứu về lệch ô/mảnh ký tự láng giềng → chạy đúng thuật toán tách ký tự trên crop có hộp lệch (ta đã làm).
8. **Offline 10k vs online:** bản offline cố định kém online một chút và bão hoà sớm; nên giữ 10k làm sản phẩm giao nộp nhưng huấn luyện bằng mẫu sinh tại chỗ hoặc nhiều seed nếu cần.
9. **Không hợp lệ:** lật ngang chữ, xoay > ~10°, cutout/erasing, mixup/cutmix trên ô, đổi màu trên ảnh xám; với detector, xoay làm hộp trục-thẳng phình ra.
10. **Chứng minh đủ dữ liệu:** learning curve + nhiều seed + khoảng tin cậy trung thực; ngoại suy luật luỹ thừa từ dữ liệu nhỏ không đáng tin; items cùng phiên tương quan nên dùng bootstrap theo cụm (CI có thể rộng gấp ~3).
11. **Rò rỉ:** chia **trước**, rồi mới tăng cường/sinh dữ liệu **chỉ trong train**; nhóm theo thời gian EXIF; với biển lặp lại nhiều lần nên cân nhắc thêm trục "giữ ngoài các chuỗi biển" (CharNet) bên cạnh "giữ ngoài phiên" (detector).
12. **Bẫy:** EXIF (OpenCV tự xoay, PIL thì không); biển nhỏ không gán nhãn trong khung làm hỏng huấn luyện detector (nên gán hết hoặc bỏ cả ảnh); khung nền/âm tính: ~0–10% là mặc định phổ biến nhưng tối ưu phụ thuộc dữ liệu, nên thêm khung đường trống chụp bằng đúng camera.

## Thiết kế thí nghiệm "đủ dữ liệu" agent đề xuất (áp dụng một phần trong `train_eval.py`)

- Test-A: giữ ngoài ~20–25% chuỗi biển/phiên, **đánh giá một lần**. Test-B (mạnh nhất): sau khi đóng băng mã và trọng số, in **~10–15 biển MỚI** phủ đủ 31 lớp, chụp ≥ 150 biển bằng camera trên board qua ≥ 2 phiên, đánh giá một lần.
- Các nhánh × nhiều seed: không tăng cường / +hình học-quang học / +mô phỏng camera / +tổng hợp; offline-10k vs online; chia ngẫu nhiên vs chia theo nhóm (để thấy mức rò rỉ).
- "Đủ" khi: cận dưới CI 95% của tỉ lệ đọc đúng cả biển trên Test-B ≥ mục tiêu; chênh Test-A↔Test-B ≤ 3–5 điểm; tăng từ 50% → 100% dữ liệu nằm trong độ lệch chuẩn giữa các seed; lớp kém nhất ≥ ~85% với ≥ 30 ô độc lập. **Chốt ngưỡng trước khi xem kết quả.**
- Chưa đủ: chỉ có kết quả chia ngẫu nhiên hoặc đo trên dữ liệu đã tăng cường, một seed, đường cong còn dốc, dùng lại test để chỉnh tham số, CI rộng hơn biên mục tiêu.

## Điều tài liệu KHÔNG ủng hộ

- Không có bằng chứng tăng cường thay thế được biển/phiên/camera mới (dữ liệu cho thấy ngược lại).
- Không có nghiên cứu hệ thống về tỉ lệ thật:tổng hợp; mọi tỉ lệ đều phụ thuộc dữ liệu.
- Bằng chứng copy-paste/mosaic/mixup là từ COCO/LVIS/VOC với mô hình ≥ 0,9M tham số, không phải detector 1 lớp 16K tham số.
- Bằng chứng elastic/stroke là chữ viết tay; chưa có nghiên cứu lệch ô.
- Lợi ích mô phỏng camera là từ sim-to-real (KITTI) và siêu phân giải; chưa có gì trực tiếp cho điện thoại → camera DVP.
- Khoảng tin cậy Wilson/quy tắc 3 giả định độc lập, mà ảnh chụp liên tiếp thì không; luật luỹ thừa không "chứng nhận" đủ dữ liệu.
