"""Smoke test: luồng gán nhãn + ĐỒNG BỘ Data/ qua Flask test_client.

AN TOÀN: tự tạo thư mục tạm (LPR_SANDBOX) — DB, ảnh và Data/ đều nằm trong đó và bị xoá
ở cuối; KHÔNG đụng dữ liệu thật.

Chạy: .venv/bin/python smoke_test.py [--keep]
"""
import json
import os
import shutil
import sys
import tempfile
import threading

SANDBOX = tempfile.mkdtemp(prefix="lpr_smoke_")
os.environ["LPR_SANDBOX"] = SANDBOX                     # PHẢI đặt trước khi import db
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from PIL import Image, ImageOps                          # noqa: E402

from db import PROJECT, RAW, connect, init_db            # noqa: E402
import datasync                                          # noqa: E402
import synth                                             # noqa: E402

assert str(PROJECT).startswith(os.path.realpath(SANDBOX)), "sandbox không có hiệu lực!"
init_db()

from app import app                                      # noqa: E402

PLATE, OCR = datasync.PLATE_DIR, datasync.OCR_DIR


def mkclient(user="tester"):
    c = app.test_client()
    c.set_cookie("lb_user", user)
    return c


c = mkclient()


def jget(path, expect=200):
    r = c.get(path)
    assert r.status_code == expect, (path, r.status_code, r.data[:200])
    return r


def jpost(path, body=None, expect=200, client=None):
    r = (client or c).post(path, json=body or {}, content_type="application/json")
    assert r.status_code == expect, (path, r.status_code, r.data[:300])
    return r


def show(step, r):
    try:
        print(f"  {step}: {json.dumps(r.get_json(), ensure_ascii=False)[:230]}")
    except Exception:
        print(f"  {step}: {r.data[:120]}")


def equal_splits(n):
    return [round(i / n, 4) for i in range(n + 1)]


def label(iid, text, box=(0.5, 0.5, 0.3, 0.15), splits=None, client=None, submit=True):
    """Vẽ 1 box + gõ nhãn (+ nộp) cho ảnh iid; trả về (box_id, phản hồi submit)."""
    cl = client or c
    r = jpost(f"/api/boxes?image_id={iid}",
              dict(zip(("cx", "cy", "w", "h"), box)), client=cl)
    bid = r.get_json()["box"]["id"]
    clean = "".join(ch for ch in text.upper() if ch.isalnum())
    jpost(f"/api/boxes/{bid}/text",
          {"text": text, "splits": splits or equal_splits(len(clean))}, client=cl)
    rs = jpost(f"/api/images/{iid}/submit", client=cl) if submit else None
    return bid, rs


def stem_of(iid):
    return datasync.exporter.sanitize_stem(
        connect().execute("SELECT filename FROM images WHERE id=?", (iid,)).fetchone()[0])


def exists_all(root, rels):
    return all((root / r).exists() for r in rels)


def n_files(d):
    return sum(1 for p in d.iterdir() if p.is_file() and not p.name.startswith(".")) \
        if d.is_dir() else 0


def lines(p):
    t = p.read_text(encoding="utf8").splitlines() if p.exists() else []
    return [x for x in t if x.strip()]


try:
    c.post("/data", data={"act": "synth"})
    # ---- 0. dựng ảnh thử: 16 ảnh mẫu + 1 ảnh có EXIF xoay (pixel nằm ngang) ----
    synth.make_samples(RAW, n=16)
    U = Image.new("RGB", (240, 320), (200, 200, 200))     # ảnh ĐỨNG chuẩn
    U.paste((255, 0, 0), (0, 0, 40, 40))                  # đỏ ở góc trên-trái
    U.paste((0, 0, 255), (200, 280, 240, 320))            # xanh ở góc dưới-phải
    exif = Image.Exif()
    exif[274] = 6                                         # "xoay 90° CW để hiển thị đứng"
    U.rotate(90, expand=True).save(RAW / "ROT_06.jpg", "JPEG", quality=95, exif=exif)
    r = c.post("/data", data={"act": "rescan"})
    assert r.status_code == 200
    ids = {row["filename"]: row["id"] for row in connect().execute("SELECT id, filename FROM images")}
    print(f"[0] sandbox {SANDBOX} · {len(ids)} ảnh đăng ký (có ROT_06.jpg EXIF=6)")
    assert tuple(connect().execute(
        "SELECT width, height FROM images WHERE filename='ROT_06.jpg'").fetchone()) == (240, 320)

    # ---- 1. luồng cơ bản: claim -> box -> crop -> text -> submit ----
    r = jpost("/api/claim"); show("claim", r)
    iid = r.get_json()["image_id"]
    assert iid, "claim phải nhận được ảnh"
    jget(f"/label/{iid}"); jget(f"/api/image/{iid}/display")
    print(f"[1] trang /label/{iid} + ảnh hiển thị OK")
    r = jpost(f"/api/boxes?image_id={iid}", {"cx": 0.5, "cy": 0.5, "w": 0.2, "h": 0.1})
    bid = r.get_json()["box"]["id"]
    assert r.get_json()["box"]["crop_file"]
    jget(f"/api/crop/{bid}/crop.png")
    r = jpost(f"/api/boxes/{bid}/text", {"text": "43A-123.45", "splits": equal_splits(8)})
    assert r.get_json()["text_clean"] == "43A12345"
    jpost(f"/api/images/{iid}/ping")
    # căn vạch theo số ký tự: n ô theo cấu tạo, tăng dần chặt, bắt đầu 0 kết thúc 1; n sai -> 400
    for n in (1, 3, 8, 14):
        sp = jpost(f"/api/boxes/{bid}/fit", {"n": n}).get_json()["splits"]
        assert len(sp) == n + 1 and sp[0] == 0.0 and sp[-1] == 1.0 and all(b > a for a, b in zip(sp, sp[1:])), (n, sp)
    jpost(f"/api/boxes/{bid}/fit", {"n": 0}, expect=400)
    jpost(f"/api/boxes/{bid}/fit", {"n": 99}, expect=400)
    jpost("/api/boxes/999999/fit", {"n": 8}, expect=404)
    print("[2] tạo box + auto crop + lưu text (text_clean đúng quy tắc) + ping khoá + căn vạch theo N ký tự OK")

    # chưa submit thì chưa có gì trong Data/
    assert not (PLATE / "images").exists() or n_files(PLATE / "images") == 0
    rs = jpost(f"/api/images/{iid}/submit"); show("submit", rs)
    sy = rs.get_json()["sync"]
    assert sy["ok"] and sy["action"] == "written" and sy["chars"] == 8 and sy["bad"] == 0, sy
    stem = stem_of(iid)
    assert (PLATE / "images" / f"{stem}.jpg").exists() and (PLATE / "labels" / f"{stem}.txt").exists()
    assert (OCR / "plates" / f"{stem}_b{bid}.png").exists()
    assert n_files(OCR / "chars24") == 8 and lines(OCR / "chars.tsv").__len__() == 8
    assert lines(OCR / "labels.tsv") == [f"{stem}_b{bid}.png\t43A12345"]
    lab = lines(PLATE / "labels" / f"{stem}.txt")
    assert len(lab) == 1 and lab[0].startswith("0 0.500000 0.500000 0.200000 0.100000"), lab
    meta = lines(PLATE / "meta.tsv"); assert len(meta) == 2 and "43A12345" in meta[1], meta
    bx = lines(OCR / "boxes.tsv"); assert len(bx) == 2, bx          # header + 1 box
    f = bx[1].split("\t")
    assert f[1] == stem and abs(float(f[2]) - 0.5) < 1e-6 and f[6] == "43A12345" and f[7] == "1"
    assert json.loads(f[8]) == equal_splits(8), f[8]
    print("[3] submit -> NGAY LẬP TỨC có ảnh + nhãn YOLO + crop + 8 ô ký tự trong Data/ OK")

    # ---- 2. ảnh EXIF xoay: file xuất phải là pixel ĐỨNG, nhãn khớp ----
    bid_r, rs = label(ids["ROT_06.jpg"], "51A54668", box=(0.12, 0.10, 0.2, 0.1))
    out = PLATE / "images" / "ROT_06.jpg"
    with Image.open(out) as im:
        assert im.size == (240, 320), im.size
        assert (im.getexif().get(274, 1) or 1) == 1, "file xuất không được còn thẻ xoay"
        px_tl, px_br = im.convert("RGB").getpixel((10, 10)), im.convert("RGB").getpixel((230, 310))
    assert px_tl[0] > 200 and px_tl[1] < 80 and px_tl[2] < 80, ("góc trên-trái phải đỏ", px_tl)
    assert px_br[2] > 200 and px_br[0] < 80, ("góc dưới-phải phải xanh", px_br)
    print("[4] ảnh EXIF xoay -> file xuất ĐỨNG thật (đỏ trên-trái, xanh dưới-phải), không còn EXIF OK")

    # ---- 3. box lệch vạch/ký tự: có crop biển, KHÔNG có ô ký tự, ghi vào bad.tsv ----
    n24 = n_files(OCR / "chars24")
    bid_m, rs = label(ids["SAMPLE_03.jpg"], "59H88636", splits=[0, 0.3, 0.6, 1])
    sy = rs.get_json()["sync"]; assert sy["bad"] == 1 and sy["chars"] == 0, sy
    assert n_files(OCR / "chars24") == n24, "box lệch không được sinh ô ký tự"
    assert (OCR / "plates" / f"SAMPLE_03_b{bid_m}.png").exists()
    assert any(f"SAMPLE_03_b{bid_m}.png" in x for x in lines(OCR / "bad.tsv"))
    print("[5] box lệch vạch (3 ô ↔ 8 ký tự): giữ crop biển, bỏ ô ký tự, ghi bad.tsv OK")

    # ---- 4. sửa nhãn SAU khi đã hoàn tất -> Data/ cập nhật ----
    jpost(f"/api/boxes/{bid_m}/text", {"text": "59H88636", "splits": equal_splits(8)})
    assert any(x.startswith(f"SAMPLE_03_b{bid_m}.png\t59H88636") for x in lines(OCR / "labels.tsv"))
    assert not any(f"SAMPLE_03_b{bid_m}" in x for x in lines(OCR / "bad.tsv"))
    assert n_files(OCR / "chars24") == n24 + 8
    jpost(f"/api/boxes/{bid_m}/text", {"text": "59H88637", "splits": equal_splits(8)})
    assert any(x.startswith(f"SAMPLE_03_b{bid_m}.png\t59H88637") for x in lines(OCR / "labels.tsv"))
    print("[6] sửa vạch/nhãn sau khi hoàn tất -> Data/ cập nhật ngay (bad.tsv hết, 8 ô ký tự) OK")

    # ---- 5. thêm / xoá box trên ảnh đã hoàn tất ----
    b2, _ = label(ids["SAMPLE_03.jpg"], "12345", box=(0.4, 0.2, 0.2, 0.1), submit=False)
    assert len(lines(PLATE / "labels" / "SAMPLE_03.txt")) == 2
    rdel = c.delete(f"/api/boxes/{b2}"); assert rdel.status_code == 200
    assert len(lines(PLATE / "labels" / "SAMPLE_03.txt")) == 1
    assert not any(f"SAMPLE_03_b{b2}" in x for x in lines(OCR / "labels.tsv"))
    assert not list((OCR / "chars").glob(f"SAMPLE_03_b{b2}_*"))
    print("[7] thêm rồi xoá box trên ảnh đã hoàn tất -> nhãn YOLO + crop + ô ký tự theo kịp OK")

    # ---- 6. reset / skip / xoá ảnh -> gỡ khỏi Data/ ----
    jpost(f"/review/{ids['SAMPLE_03.jpg']}/reset")
    assert not (PLATE / "images" / "SAMPLE_03.jpg").exists()
    assert not (PLATE / "labels" / "SAMPLE_03.txt").exists()
    assert not list((OCR / "plates").glob("SAMPLE_03_*")) and not list((OCR / "chars24").glob("SAMPLE_03_*"))
    assert "SAMPLE_03" not in (PLATE / "meta.tsv").read_text()
    b4, _ = label(ids["SAMPLE_04.jpg"], "30A99999")
    assert (PLATE / "images" / "SAMPLE_04.jpg").exists()
    jpost(f"/api/images/{ids['SAMPLE_04.jpg']}/skip", {"reason": "test skip"})
    assert not (PLATE / "images" / "SAMPLE_04.jpg").exists()
    b5, _ = label(ids["SAMPLE_05.jpg"], "30A88888")
    jpost(f"/review/{ids['SAMPLE_05.jpg']}/delete")
    assert not (PLATE / "images" / "SAMPLE_05.jpg").exists()
    assert not list((OCR / "chars24").glob("SAMPLE_05_*"))
    print("[8] gán lại (reset) / bỏ qua (skip) / xoá ảnh -> file gỡ khỏi Data/ OK")

    # ---- 7. đối soát: file bị xoá tay thì tự ghi lại; file lạ không bị đụng ----
    keep = PLATE / "images" / "KEEP_ME.txt"; keep.write_text("của người dùng")
    (PLATE / "images" / "ROT_06.jpg").unlink()
    (OCR / "chars24" / sorted(os.listdir(OCR / "chars24"))[0]).unlink()
    st = datasync.status(); assert not st["in_sync"], st
    rr = datasync.reconcile(); assert rr["ok"] and rr["written"] >= 1, rr
    assert (PLATE / "images" / "ROT_06.jpg").exists()
    datasync.reconcile(full=True)
    assert keep.exists(), "file lạ của người dùng không được bị xoá"
    keep.unlink()
    assert datasync.status()["in_sync"]
    print("[9] reconcile: ghi bù file bị xoá tay; file lạ trong Data/ không bị đụng OK")

    # ---- 8. 4 người nộp CÙNG LÚC (luồng song song) ----
    todo = [ids[f"SAMPLE_{i:02d}.jpg"] for i in range(6, 16)]          # 10 ảnh
    errs = []

    def worker(k):
        cl = mkclient(f"u{k}")
        for iid_ in todo[k::4]:
            try:
                label(iid_, f"{10 + iid_ % 80}A{10000 + iid_ * 7:05d}", client=cl)
            except Exception as e:                                       # noqa: BLE001
                errs.append((iid_, repr(e)))
    th = [threading.Thread(target=worker, args=(k,)) for k in range(4)]
    [t.start() for t in th]; [t.join() for t in th]
    assert not errs, errs
    st = datasync.status()
    n_synced = st["synced"]
    assert st["in_sync"] and st["plate_images"] == n_synced == st["plate_labels"], st
    idx = sum(len(lines(PLATE / f"{k}.txt")) for k in ("train", "val", "test"))
    assert idx == n_synced, (idx, n_synced)
    assert len(lines(OCR / "chars.tsv")) == st["chars24"], (len(lines(OCR / "chars.tsv")), st["chars24"])
    assert len(lines(PLATE / "meta.tsv")) == n_synced + 1
    print(f"[10] 4 luồng nộp song song: {n_synced} ảnh, chỉ mục nhất quán "
          f"(train/val/test={st['split']}) OK")

    # ---- 9. zip + các trang + API trạng thái ----
    import io
    import zipfile
    zp = zipfile.ZipFile(io.BytesIO(jget("/export/plate.zip").data))
    zo = zipfile.ZipFile(io.BytesIO(jget("/export/ocr.zip").data))
    assert any(n.startswith("images/") for n in zp.namelist()) and "meta.tsv" in zp.namelist()
    assert "labels.tsv" in zo.namelist() and any(n.startswith("chars24/") for n in zo.namelist())
    for p in ("/", "/label", "/stats", "/review?st=labeled", "/review?st=skipped",
              "/export", "/export?done=1", "/data"):
        assert c.get(p).status_code == 200, p
    s = jget("/api/sync/status").get_json(); assert s["in_sync"], s
    rw = jpost("/export/write"); assert rw.get_json()["ok"]
    assert c.post("/export/write").status_code == 302                    # form HTML -> redirect
    print("[11] zip + 8 trang + /api/sync/status + nút 'Đồng bộ lại toàn bộ' OK")

    # ---- 10. trang hướng dẫn + video (hỗ trợ Range để tua qua tunnel) ----
    import app as app_mod
    anon = app.test_client()                                             # chưa nhập tên vẫn xem được
    g = anon.get("/huong-dan"); assert g.status_code == 200 and "Chưa có file video".encode() in g.data
    assert anon.get("/huong-dan/video.mp4").status_code == 404           # chưa có file -> 404, không lỗi 500
    app_mod.GUIDE_VIDEO.parent.mkdir(parents=True, exist_ok=True)
    blob = bytes(range(256)) * 400                                       # 102 400 byte giả làm video
    app_mod.GUIDE_VIDEO.write_bytes(blob)
    g = anon.get("/huong-dan"); assert b"<video" in g.data and b"/huong-dan/video.mp4" in g.data
    v = anon.get("/huong-dan/video.mp4"); assert v.status_code == 200 and v.data == blob
    assert v.headers["Content-Type"].startswith("video/mp4") and v.headers.get("Accept-Ranges") == "bytes"
    rg = anon.get("/huong-dan/video.mp4", headers={"Range": "bytes=1000-1999"})
    assert rg.status_code == 206 and rg.data == blob[1000:2000], (rg.status_code, len(rg.data))
    assert rg.headers["Content-Range"] == f"bytes 1000-1999/{len(blob)}"
    assert b"/huong-dan" in c.get("/").data                              # có đường dẫn từ trang chủ
    print("[12] /huong-dan: trang + video 200/404 + Range 206 OK")

    print("\n=== SMOKE TEST PASS ===")
finally:
    if "--keep" in sys.argv:
        print("giữ sandbox:", SANDBOX)
    else:
        shutil.rmtree(SANDBOX, ignore_errors=True)
