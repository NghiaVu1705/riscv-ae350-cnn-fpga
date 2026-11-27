# 🏷️ LPR Plate Labeler — Web gán nhãn biển số xe đồ chơi

Công cụ gán nhãn cho đề tài **"Lập trình Python trên lõi RISC-V nhúng điều khiển
pipeline xử lý ảnh tăng tốc bằng FPGA"**: thu dữ liệu cho 2 mạng neural
**PlateNet-T** (tìm biển) và **CharNet-T** (đọc ký tự 24×24, 31 lớp).

Viết bằng **Python (Flask + SQLite)**, một người chạy server, cả nhóm truy cập qua
trình duyệt — không cần cài gì thêm.

---

## Tính năng

| | |
|---|---|
| **PLATE** | Kéo chuột vẽ box ôm biển số → hệ thống **cắt crop ngay tức thì** (giữ nguyên DPI gốc) |
| **OCR** | Trên crop, gõ chuỗi (chỉ số + chữ, bỏ `-` `.`) → các vạch chia **tự căn thành đúng N ô** theo số ký tự đã gõ (nút **↻ Căn vạch** để căn lại); kéo vạch để tinh chỉnh |
| **2 người song song** | Hàng đợi *claim* + **khoá 30 phút** theo tên — không trùng ảnh, không ghi đè |
| **Nguồn ảnh** | Đồng bộ **Google Drive** (thư mục public) hoặc tải lên trực tiếp (jpg/png/webp/bmp) |
| **Đồng bộ Data/** | Bấm **Hoàn tất** là ảnh + nhãn được ghi **ngay** vào `Data/Plate` (YOLO) + `Data/OCR` (CharNet) trên máy chạy server; bỏ qua / gán lại / xoá thì gỡ ra. Có tải zip |
| **QA** | Thống kê theo người, cảnh báo vạch chia ≠ số ký tự, trang kiểm tra lại / gán lại |
| **Hướng dẫn** | Mục **Hướng dẫn** (`/huong-dan`): video ≈ 4 phút 23 giây có giọng đọc tiếng Việt + mốc thời gian bấm được + bảng tóm tắt quy tắc; xem được cả khi chưa nhập tên. File video: `Documents/Video_HuongDan/huong_dan_gan_nhan.mp4` (đổi giao diện thì dựng lại bằng `nguon/`) |

---

## Chạy nhanh

```bash
cd Software/Labeling
./run.sh                 # lần đầu tự venv + pip install, rồi chạy ở port 8000
# hoặc:
./run.sh --port 8000 --tunnel   # kèm mở Cloudflare tunnel (mục truy cập từ xa)
```

Server in ra console:

```
  LPR Plate Labeler — http://localhost:8000
  Trong cùng Wi-Fi:
      http://192.168.x.x:8000      ← bạn cùng phòng/Wi-Fi dùng địa chỉ này
```

Mỗi người vào trang, **nhập tên** (vd `nghia`, `tram`, `tung`) ở góc phải → bắt đầu.

### Thử không có ảnh

Trang **Dữ liệu** → nút *"Tạo 4 ảnh mẫu"* sinh ảnh biển số giả để đi hết quy trình
(vẽ box → crop → tách ký tự → xuất dataset).

---

## 🌐 Truy cập từ xa — dùng "miền" nào? (đã kiểm tra 10/2026)

Ảnh chưa chụp xong nên chưa cần thuê hosting thật; server chạy trên **laptop của một
người trong nhóm** và dùng tunnel để bạn còn lại truy cập:

| Phương án | Chi phí | URL | Ưu | Nhược | Khuyên dùng |
|---|---|---|---|---|---|
| **LAN trực tiếp** | 0 | `http://192.168.x.x:8000` | Nhanh nhất, không phụ thuộc Internet | Cùng Wi-Fi mới vào được | Gán nhãn tại phòng |
| **Cloudflare Quick Tunnel** | 0, **không cần tài khoản** | `https://xxxx.trycloudflare.com` | 1 lệnh, HTTPS sẵn; bản 2026.9.3+ nhận `--allowed-mail` để giới hạn bằng OTP email | URL **mỗi lần chạy khác nhau**; giới hạn ~200 request song song | Mặc định khi ở xa — `./run.sh --tunnel` |
| **ngrok Free** | 0 | `https://ten-cinh.ngrok-free.app` **cố định** (dev domain tặng theo tài khoản, không đổi khi restart) | URL ổn định, hợp cho nhóm dùng cả đợt | Trang "Visit Site" click-through 1 lần/7 ngày; giới hạn ~1 GB/tháng (dùng ảnh nhiều có thể chạm) | Cần URL không đổi ngày này qua ngày khác |
| **Tailscale** | 0 (free 3 user/100 máy) | `http://100.x.y.z:8000` (IP cố định) | Ổn định nhất, riêng tư, không lộ ra Internet | Cả 2 người phải cài app Tailscale | Nếu ngại URL công khai |
| **PythonAnywhere Free** | 0 | `ten.pythonanywhere.com` | Hosting thật 24/7, không cần mở laptop | Free tier **chặn kết nối ra ngoài** (không sync Drive được, phải upload tay); disk 512 MB | Sau này muốn "chấm dứt cảnh mở laptop" |
| **Domain riêng + Cloudflare Named Tunnel** | ~200–350k/năm (mua .com tại Porkbun/Cloudflare) | `label.tenban.com` | Đẹp, vĩnh viễn, còn dùng cho demo bảo vệ | Tốn tiền + tạo tài khoản Cloudflare | Chỉ cần khi muốn chuyên nghiệp |

**Lệnh cụ thể:**

```bash
# phương án 1 (khuyên dùng lúc này): quick tunnel, không cần gì cả
brew install cloudflared
./run.sh --port 8000 --tunnel
#  → console in ra https://xxxx-xxxx.trycloudflare.com → gửi cho bạn cùng nhóm

# phương án 2: ngrok free static domain (claim 1 lần trên dashboard)
brew install --cask ngrok
ngrok config add-authtoken <TOKEN_ở_dashboard.ngrok.com>
ngrok http 8000            # dùng đúng dev domain đã được cấp, cố định mãi
```

> **Gợi ý quy trình của nhóm:** trong phòng thì dùng LAN; chụp ảnh ở nơi khác →
> lập tức mở quick tunnel. Đợt chụp dài (>1 tuần, cần URL cố định để đăng tin nội bộ)
> → claim ngrok dev domain cho 1 người.

---

## 👫 Làm việc 2 người song song — quy tắc

1. Ai cũng phải **nhập tên** (cookie 30 ngày).
2. Bấm **"⚡ Lấy ảnh kế tiếp (Claim)"** → server cấp **một** ảnh chưa ai giữ và
   **khoá 30 phút** cho tên bạn (đang mở trang thì khoá tự gia hạn mỗi phút).
3. Ảnh của người khác có chip 🔒 xanh — đừng đụng (nút edit sẽ bị server từ chối).
4. Tắt tab / mất mạng quá 30 phút → khoá tự mở, ảnh quay về hàng chờ. **Box đã vẽ
   vẫn được giữ** — người claim sau thấy và sửa tiếp được.
5. Mỗi ảnh kết thúc bằng 1 trong 2 nút:
   * **✔ Hoàn tất & sang tiếp** — mọi box phải có chuỗi ký tự (server kiểm tra),
     xong tự claim ảnh mới → lăn xả liên tục;
   * **Bỏ qua** — ảnh mờ/trùng/không biển, ghi lý do (rất có giá trị khi thống kê).
6. Người phụ trách QA vào **Kiểm tra** mở lại ảnh "Đã gán", gán lại (↺) nếu nhãn sai.

Chia việc theo *hàng đợi*, không cần tự phân vân ảnh nào của ai — điều này tránh
tình trạng một người ngồi chờ file của người kia.

---

## 📷 Nguồn ảnh — Drive (ảnh chưa chụp xong)

> **Hiện trạng (01/11/2026 — đợt 2):** **443 ảnh** đã tải từ Drive về **`Data/Data_PreProcess/`**,
> đánh số `0.jpg … 442.jpg` (mapping gốc + `file_id` Drive trong `_manifest.csv`), đã đăng ký
> hết vào hàng chờ gán nhãn — chỉ cần `./run.sh` là claim được ngay:
> - `0…49`    — đợt 1: iPhone JPG (`IMG_0397…IMG_0448`, thiếu số 398 & 407);
> - `50…162`  — đợt 2: iPhone JPG mới (`IMG_0449…IMG_0521`);
> - `163…379` — đợt 2: iPhone **HEIC gốc đã chuyển sang JPG** bằng `sips` (giữ EXIF xoay chiều);
> - `380…442` — đợt 2: Android JPG (`IMG_2026MMDD_HHMMSS.jpg`);
> - phần nghi trùng do upload 2 lần: `334/335/336` (`IMG_3385`) và `384/385`
>   (`IMG_20261031_112106`) — nhóm xem nhanh, nếu trùng thì bỏ nhãn/đánh dấu xoá 1 tấm.
>
> **Lưu ý:** Drive chỉ nhúng ~50 file đầu/trang listing (gdown/web cũ bị cắt cụt).
> Nút **Dữ liệu → Đồng bộ từ Google Drive** giờ dùng luồng đầy đủ này, CLI cũng vậy:
> ```bash
> cd Software/Labeling
> .venv/bin/python drive_sync.py            # list đầy đủ → tải file mới → HEIC→JPG → đánh số tiếp → manifest + DB
> .venv/bin/python drive_sync.py <link-thư-mục-khác>   # (tùy chọn) đổi sang thư mục Drive khác
> ```
> Chạy tới đâu giữ tới đó (resume), chạy lại khi mạng chập chờn; ảnh cũ 0..N luôn giữ nguyên số.

Chụp xong đợt nào thì nhét vào 1 thư mục Google Drive:

1. Drive → **Chia sẻ** → *Mọi người có đường liên kết* = **Người xem**;
2. Copy link thư mục, dán vào trang **Dữ liệu → ① Đồng bộ từ Google Drive** —
   hoặc chạy lệnh `drive_sync.py` ở trên (đợt lớn nên dùng CLI);
3. Server tải về `data/raw/`, tự đăng ký ảnh mới (lần sau chỉ đăng phần chưa có);
4. Xuất hiện ngay trong **Gán nhãn**.

Cách khác nếu Drive bị chặn/giới hạn: tải zip về máy → **Tải lên** trực tiếp,
hoặc copy file vào `Software/Labeling/data/raw/` rồi bấm *Quét lại thư mục*.

> ảnh điện thoại: chụp JPEG (không HEIC) là gọn nhất; nếu vẫn phải dử dụng HEIC thì
> script tích hợp tự chuyển sang JPG (giữ EXIF xoay chiều, tool tự đọc để hiển thị đúng).

---

## 📦 Dataset xuất ra — khớp pipeline của đề tài

**Không cần bấm "xuất":** server (`datasync.py`) ghi vào `Data/` mỗi khi có thay đổi, và đối soát lại với DB mỗi lần mở server.
Trang **Xuất dataset** hiện trạng thái đồng bộ; nút "Đồng bộ lại toàn bộ" chỉ để sửa lệch (vd lỡ xoá file tay).
Chỉ file do chính tool ghi mới bị tool xoá; file lạ bạn tự đặt vào `Data/Plate`, `Data/OCR` không bị đụng.

```
Data/Plate/                     ← PlateNet-T (tìm biển)
  images/*.jpg                  ảnh ĐÃ XOAY ĐỨNG THẬT (không còn thẻ EXIF Orientation)
  labels/*.txt                  dòng: 0 cx cy w h   (chuẩn hoá 0..1 theo ảnh trong images/; mỗi dòng biển 1 box)
  dataset.yaml · train.txt · val.txt · test.txt   chia THEO PHIÊN CHỤP: test = fold 0, val = fold 1, train = fold 2-4
  meta.tsv                      mỗi ảnh: tên gốc, giờ chụp, phiên, fold, chuỗi biển, người gán

Data/OCR/                       ← CharNet-T (đọc ký tự, 24×24, 31 lớp)
  plates/{ảnh}_b{n}.png         crop biển nguyên DPI (khung sẽ resize 128×32)
  chars/…_{i}.png               từng ô ký tự theo vạch chia
  chars24/…_{i}.png             đúng 24×24 thang xám — nạp thẳng CharNet
  labels.tsv · chars.tsv        plate → chuỗi SẠCH (không có - .) · char_file → ký tự → plate → vị trí
  boxes.tsv                     toạ độ box + vạch chia từng dòng biển (để Dataset/ dựng lại crop từ khung suy giảm)
  bad.tsv                       box lệch số vạch ↔ số ký tự: có crop biển nhưng KHÔNG có ô ký tự (tránh nhãn sai)
  alphabet.json                 31 lớp: 0-9 + A-Z (bỏ I J O Q W)
Data/_sync_state.json           trạng thái đồng bộ + gán fold CỐ ĐỊNH (đừng xoá khi đang gán nhãn)
```

**Vì sao ảnh phải xoay đứng thật:** 379/443 ảnh có thẻ EXIF xoay (354 ảnh lưu pixel nằm ngang). Nhãn tính trên ảnh đã xoay đứng;
nếu copy nguyên file thì công cụ bỏ qua EXIF (PIL, torchvision, JAX…) thấy ảnh lệch hướng và box sai vị trí.

**Vì sao chia theo phiên chụp:** ảnh chụp liên tiếp cùng cảnh gần như trùng nhau; chia từng ảnh sẽ làm test "rò" sang train.
Ảnh cách nhau > 20 s (giờ chụp EXIF) mới sang phiên mới; mỗi phiên nằm trọn trong 1 fold (`splits.py`).

Tăng cường lên 10.000 mẫu và kiểm chứng "dữ liệu đủ tốt chưa": xem `../Dataset/README.md`.

*Tại sao không vẽ từng ký tự trên ảnh nguyên cỡ?* — vì firmware tách ký tự bằng
**Otsu + chiếu cột trên crop 128×32** rồi cắt ô 24×24 nhét CharNet; dataset của bạn
tái hiện đúng bước đó nên fine-tune được **khớp inference 1-1**.

---

## Phím tắt & mẹo

| Phím | Chức năng |
|---|---|
| `B` | chế độ vẽ box |
| `V` | chế độ pan/kéo |
| `Delete` | xoá box đang chọn |
| `Enter` (trong ô text) | lưu OCR |
| lăn chuột | thu/phóng |

> 📌 **Biển 2 dòng** (VD `47A / 544.53` như dữ liệu hiện tại): tách ký tự bằng chiếu
> cột chỉ đúng cho **1 dòng chữ**. Quy ước gán: **mỗi dòng 1 box** — box trên gõ `47A`,
> box dưới gõ `54453` (bỏ dấu chấm). Auto-split trên từng dòng sẽ chạy chuẩn.
> Khi hợp nhất biển, firmware nhóm 2 box chồng nhau theo chiều dọc rồi ghép chuỗi theo luật định dạng.

* Box nên ôm **sát** viền biển — về sau crop này resize thành ROI 128×32 cho
  CharNet; giữ lệch quá sẽ hỏng tách cột.
* Tỉ lệ D/R của box được nhấp nháy cạnh card — chuẩn của 1 hàng biển VN ~ 2.5–4.
* Chuỗi ký tự chỉ `0-9 A-Z` **không có I/J/O/Q/W** (CharNet 31 lớp), bỏ dấu `-` `.`.
* Gõ chuỗi xong, vạch chia tự căn thành đúng N ô — **kiểm tra bằng mắt** vạch nằm giữa các ký tự, kéo nhích nếu lệch; biển nghiêng mạnh hoặc mờ có thể cần chỉnh.
  Bấm **↻ Căn vạch** để căn lại từ đầu. (Ô tách ban đầu *trước khi gõ* chỉ là gợi ý và thường sai trên ảnh thật.)

## Cấu trúc thư mục

```
Software/Labeling/
  app.py            server Flask (các route + API)
  db.py             SQLite: images, boxes, settings (+data/labeling.db); LPR_SANDBOX=<thư mục> để test không đụng dữ liệu thật
  imutil.py         EXIF, crop chuẩn hoá, tách ký tự (v1 Otsu+chiếu cột · v2 · fit_splits theo N ký tự), cắt ô ký tự
  datasync.py       đồng bộ nhãn → Data/Plate + Data/OCR ngay khi gán xong; reconcile/status (CLI: python datasync.py)
  exporter.py       hàm ghi từng mục (ảnh xoay đứng, nhãn YOLO, crop, ô ký tự, chỉ mục)
  splits.py         chia train/val/test theo PHIÊN CHỤP (5 fold, gán cố định)
  drive_sync.py     gdown tải thư mục Drive public
  synth.py          sinh ảnh mẫu cho demo
  smoke_test.py     kiểm tra toàn bộ luồng trong sandbox tạm (KHÔNG đụng dữ liệu thật)
  HUONG_DAN_GAN_NHAN.md   hướng dẫn cho người gán nhãn (bản chữ; bản video: ../../Documents/Video_HuongDan)
  templates/ static/
  data/
    raw/            ảnh gốc (Drive/upload)
    display/        bản ≤1600px dùng cho canvas (tự sinh)
    crops/          crop biển theo từng box (tự sinh)
    labeling.db     dữ liệu nhãn — ĐÂY LÀ TÀI SẢN, nhớ backup!
    exports/        file zip tải về
```

Backup: chép `data/labeling.db` (1 file duy nhất) là đủ — `Data/Plate`, `Data/OCR` luôn tạo lại được từ DB (`python datasync.py --full`).
