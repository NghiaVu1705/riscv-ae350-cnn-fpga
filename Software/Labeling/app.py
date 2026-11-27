"""Web gán nhãn biển số xe đồ chơi — LPR Final Project.

Chạy:        python app.py [--port 8000] [--tunnel]
--tunnel    tự mở Cloudflare Quick Tunnel (cần `brew install cloudflared`)
            để bạn bè ở xa truy cập; URL in trên console.
"""
from __future__ import annotations
import argparse
import json
import os
import re
import secrets
import shutil
import socket
import subprocess
import threading
import time
from functools import wraps
from pathlib import Path

from flask import (Flask, Response, abort, jsonify, make_response, redirect, render_template,
                   request, send_file, url_for)
from PIL import Image, ImageOps

from db import (BASE, DATA, RAW, DISPLAY, CROPS, EXPORTS, TRASH, LOCK_EXP,
                PROJECT, connect, init_db, get_setting, set_setting)
import datasync
import drive_sync
import exporter
import imutil
import synth

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 600 * 1024 * 1024  # 600 MB/upload
app.secret_key = os.urandom(16)

WRITE_LOCK = threading.Lock()
IMG_EXT = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".gif"}
CORE = re.compile(r"[^0-9A-Z]")
BANNED_LETTERS = set("IJOQW")
GUIDE_VIDEO = PROJECT / "Documents" / "Video_HuongDan" / "huong_dan_gan_nhan.mp4"

STATUS_VI = {
    "pending": ("Chờ gán", "amber"),
    "in_progress": ("Đang gán", "blue"),
    "labeled": ("Đã gán xong", "green"),
    "skipped": ("Bỏ qua", "gray"),
}


# ------------------------------------------------------------ helpers ----
def jok(**kw):
    return jsonify({"ok": True, **kw})


def jerr(msg: str, code: int = 400):
    return jsonify({"ok": False, "error": msg}), code


def current_user():
    name = request.cookies.get("lb_user", "")
    return name[:24] if name else None


def need_user_json(f):
    @wraps(f)
    def w(*a, **kw):
        if not current_user():
            return jerr("Bạn chưa nhập tên (F5 -> đăng nhập).", 401)
        return f(*a, **kw)
    return w


def db_image(iid: int):
    conn = connect()
    row = conn.execute("SELECT * FROM images WHERE id=? AND status!='deleted'",
                       (iid,)).fetchone()
    conn.close()
    return row


def boxes_of(iid: int):
    conn = connect()
    rows = conn.execute(
        "SELECT * FROM boxes WHERE image_id=? ORDER BY id", (iid,)).fetchall()
    conn.close()
    return rows


def raw_path(image) -> Path:
    return RAW / image["filename"]


def display_path(image) -> Path:
    stem = Path(image["filename"]).stem.replace("/", "__")
    return DISPLAY / (stem + ".jpg")


def ensure_display(image) -> Path:
    out = display_path(image)
    if not out.name.endswith(".jpg"):
        out = out.with_suffix(".jpg")
    src = raw_path(image)
    if not out.exists() or out.stat().st_mtime < src.stat().st_mtime:
        with WRITE_LOCK:
            if not out.exists() or out.stat().st_mtime < src.stat().st_mtime:
                imutil.make_display(src, out)
    return out


def register_file(path: Path, source: str):
    """Thêm ảnh mới vào DB (bỏ qua nếu trùng tên)."""
    rel = path.relative_to(RAW).as_posix()
    conn = connect()
    dup = conn.execute("SELECT id FROM images WHERE filename=?", (rel,)).fetchone()
    if dup:
        conn.close()
        return None
    try:
        w, h = imutil.image_dims(path)
    except Exception:
        conn.close()
        return None
    conn.execute(
        "INSERT INTO images(filename,width,height,source) VALUES(?,?,?,?)",
        (rel, w, h, source))
    conn.commit()
    conn.close()
    return rel


def make_crop(bid: int) -> bool:
    conn = connect()
    box = conn.execute("SELECT * FROM boxes WHERE id=?", (bid,)).fetchone()
    if box is None:
        conn.close()
        return False
    image = db_image(box["image_id"])
    if image is None:
        conn.close()
        return False
    crop = imutil.crop_norm(raw_path(image), box["cx"], box["cy"],
                            box["w"], box["h"])
    if crop is None:
        conn.close()
        return False
    name = f"b{bid}.png"
    crop.save(CROPS / name)
    conn.execute("UPDATE boxes SET crop_file=? WHERE id=?", (name, bid))
    conn.commit()
    conn.close()
    return True


def clean_text(s: str) -> str:
    return CORE.sub("", (s or "").upper())


def lock_ok(image, user: str) -> bool:
    """in_progress phải đúng người giữ khoá; đã gán/bỏ qua thì sửa được."""
    if image["status"] == "in_progress":
        return image["locked_by"] == user
    return True


def status_label(st: str):
    return STATUS_VI.get(st, (st, "gray"))


def safe_sync(iid: int) -> dict:
    """Ghi/gỡ file của 1 ảnh trong Data/. Lỗi ở đây KHÔNG làm hỏng thao tác gán nhãn
    (DB là nguồn sự thật; lần reconcile kế tiếp sẽ ghi bù)."""
    try:
        return datasync.sync_image(iid)
    except Exception as e:                      # noqa: BLE001
        app.logger.exception("đồng bộ Data/ thất bại (ảnh %s)", iid)
        datasync.note_error(f"ảnh {iid}: {e}")
        return {"ok": False, "error": str(e)}


# --------------------------------------------------------------- pages ----
@app.route("/")
def index():
    conn = connect()
    n = {}
    for row in conn.execute("SELECT status, COUNT(*) c FROM images GROUP BY status"):
        n[row["status"]] = row["c"]
    total = conn.execute("SELECT COUNT(*) c FROM images "
                         "WHERE status!='deleted'").fetchone()["c"]
    chars = conn.execute(
        "SELECT COALESCE(SUM(LENGTH(text_clean)),0) c FROM boxes").fetchone()["c"]
    boxes = conn.execute("SELECT COUNT(*) c FROM boxes").fetchone()["c"]
    recent = conn.execute(
        "SELECT id, status, submitted_by, submitted_at FROM images "
        "WHERE submitted_by IS NOT NULL ORDER BY submitted_at DESC LIMIT 5"
    ).fetchall()
    conn.close()
    return render_template("index.html", n=n, total=total, chars=chars,
                           boxes=boxes, recent=recent, user=current_user(),
                           label=status_label)


@app.route("/login", methods=["POST"])
def login():
    name = request.form.get("name", "").strip()
    name = re.sub(r"[^A-Za-z0-9_.\-àáảãạăằắẳẵặâầấẩẫậèéẻẽẹêềếểễệìíỉĩịòóỏõọôồốổỗộờớởỡợùúủũụưừứửữựỳýỷỹỵđ ]",
                  "", name)[:24]
    name = name.replace(" ", "_").strip("_")
    if not name:
        return redirect("/")
    resp = redirect(request.args.get("next") or "/")
    resp.set_cookie("lb_user", name, max_age=60 * 60 * 24 * 30)
    return resp


@app.route("/logout")
def logout():
    resp = redirect("/")
    resp.delete_cookie("lb_user")
    return resp


@app.route("/huong-dan")
def guide():
    """Video hướng dẫn + tóm tắt quy tắc (xem được cả khi chưa nhập tên)."""
    mb = GUIDE_VIDEO.stat().st_size / 1e6 if GUIDE_VIDEO.exists() else None
    return render_template("guide.html", user=current_user(), video_mb=mb)


@app.get("/huong-dan/video.mp4")
def guide_video():
    if not GUIDE_VIDEO.exists():
        abort(404)
    # conditional=True: trả 206 theo header Range, để tua video qua tunnel không phải tải lại từ đầu
    return send_file(GUIDE_VIDEO, mimetype="video/mp4", conditional=True, max_age=3600)


@app.route("/label")
def label_list():
    conn = connect()
    cut = time.time() - LOCK_EXP
    imgs = conn.execute(
        """SELECT i.*, (SELECT COUNT(*) FROM boxes b WHERE b.image_id=i.id) nbar,
                  (SELECT COUNT(*) FROM boxes b WHERE b.image_id=i.id
                   AND LENGTH(b.text_clean)>0) nbtext
           FROM images i WHERE i.status!='deleted'
           ORDER BY (i.status='in_progress') DESC, i.id""").fetchall()
    conn.close()
    imgv = []
    for r in imgs:
        d = dict(r)
        stale = r["status"] == "in_progress" and r["locked_at"] < cut
        d["stale"] = stale
        d["lock_live"] = r["status"] == "in_progress" and not stale
        d["st_vi"] = status_label(r["status"])
        imgv.append(d)
    r = make_response(render_template("label_list.html", imgs=imgv, user=current_user()))
    r.headers["Cache-Control"] = "no-store"
    return r


@app.route("/label/<int:iid>")
def label_page(iid: int):
    image = db_image(iid)
    if image is None:
        abort(404)
    if not current_user():
        return redirect("/?next=/label/%d" % iid)
    ensure_display(image)
    conn = connect()
    bx = conn.execute(
        "SELECT * FROM boxes WHERE image_id=? ORDER BY id", (iid,)).fetchall()
    conn.close()
    boot = {
        "user": current_user(),
        "image": {"id": iid, "name": image["filename"],
                  "w": image["width"], "h": image["height"],
                  "status": image["status"],
                  "locked_by": image["locked_by"]},
        "boxes": [dict(b) for b in bx],
    }
    rr = make_response(render_template("label.html", boot=json.dumps(boot),
                             image=image, user=current_user(),
                             label=status_label))
    rr.headers["Cache-Control"] = "no-store"
    return rr


# -------------------------------------------------------------- api ----
@app.get("/api/health")
def health():
    return jok(who=current_user())


@app.post("/api/claim")
@need_user_json
def claim():
    user = current_user()
    with WRITE_LOCK:
        conn = connect()
        cut = time.time() - LOCK_EXP
        row = conn.execute(
            "SELECT id FROM images WHERE status='in_progress' AND locked_by=? "
            "AND locked_at>? ORDER BY id LIMIT 1", (user, cut)).fetchone()
        if not row:
            row = conn.execute(
                "SELECT id FROM images WHERE status='pending' "
                "OR (status='in_progress' AND locked_at<?) ORDER BY id LIMIT 1",
                (cut,)).fetchone()
        if not row:
            conn.close()
            return jok(image_id=None)
        iid = row["id"]
        conn.execute("UPDATE images SET status='in_progress', locked_by=?, "
                     "locked_at=? WHERE id=?", (user, time.time(), iid))
        conn.commit()
        conn.close()
    return jok(image_id=iid)


@app.post("/api/images/<int:iid>/ping")
@need_user_json
def ping(iid: int):
    image = db_image(iid)
    if image is None:
        return jerr("Ảnh không tồn tại", 404)
    user = current_user()
    if image["status"] != "in_progress" or image["locked_by"] != user:
        return jerr("Khoá đã bị mất (ảnh đang gán bởi người khác).", 409)
    conn = connect()
    conn.execute("UPDATE images SET locked_at=? WHERE id=?",
                 (time.time(), iid))
    conn.commit()
    conn.close()
    return jok()


@app.post("/api/images/<int:iid>/release")
def release(iid: int):
    """Beacon khi tắt tab: trả ảnh về hàng chờ, giữ box đã vẽ."""
    image = db_image(iid)
    if image and image["status"] == "in_progress" \
            and image["locked_by"] == current_user():
        conn = connect()
        conn.execute("UPDATE images SET status='pending', locked_by=NULL, "
                     "locked_at=NULL WHERE id=?", (iid,))
        conn.commit()
        conn.close()
    return Response("", 204)


@app.post("/api/images/<int:iid>/skip")
@need_user_json
def skip(iid: int):
    image = db_image(iid)
    if image is None:
        return jerr("Không tìm thấy ảnh", 404)
    user = current_user()
    if not lock_ok(image, user):
        return jerr("Khoá đã bị mất, không thể bỏ qua.", 409)
    reason = (request.json or {}).get("reason", "").strip()[:200] or "Không nói lý do"
    conn = connect()
    conn.execute("UPDATE images SET status='skipped', locked_by=NULL, "
                 "locked_at=NULL, reason=?, submitted_by=?, submitted_at=? "
                 "WHERE id=?",
                 (reason, user,
                  time.strftime("%Y-%m-%d %H:%M:%S"), iid))
    conn.commit()
    conn.close()
    if image["status"] == "labeled":            # ảnh đã gán nay bị bỏ qua -> gỡ khỏi Data/
        safe_sync(iid)
    return jok()


@app.post("/api/images/<int:iid>/submit")
@need_user_json
def submit(iid: int):
    image = db_image(iid)
    if image is None:
        return jerr("Không tìm thấy ảnh", 404)
    user = current_user()
    if not lock_ok(image, user):
        return jerr("Khoá đã bị mất, không thể nộp.", 409)
    boxes = boxes_of(iid)
    missing = [b["id"] for b in boxes if not b["text_clean"]]
    if not boxes:
        return jerr("Chưa có box nào. Vẽ box biển số trước, hoặc dùng nút 'Bỏ qua'.")
    if missing:
        return jerr(f"Còn {len(missing)} box chưa gán ký tự ({', '.join(map(str, missing))}).")
    conn = connect()
    conn.execute("UPDATE images SET status='labeled', locked_by=NULL, "
                 "locked_at=NULL, submitted_by=?, submitted_at=? WHERE id=?",
                 (user, time.strftime("%Y-%m-%d %H:%M:%S"), iid))
    conn.commit()
    conn.close()
    return jok(sync=safe_sync(iid))             # ghi ngay vào Data/Plate + Data/OCR


@app.post("/api/boxes")
@need_user_json
def add_box():
    image = db_image(int(request.args.get("image_id", 0)))
    if image is None:
        return jerr("Ảnh không tồn tại", 404)
    user = current_user()
    if not lock_ok(image, user):
        return jerr("Khoá đã bị mất — tải lại trang.", 409)
    d = request.get_json(force=True)
    vals = [float(d.get(k, 0)) for k in ("cx", "cy", "w", "h")]
    if not all(0 <= v <= 1 for v in vals) or vals[2] < 0.01 or vals[3] < 0.01:
        return jerr("Box không hợp lệ (cx,cy,w,h phải chuẩn hoá, w/h > 1%).")
    vals = [round(v, 5) for v in vals]
    conn = connect()
    cur = conn.execute(
        "INSERT INTO boxes(image_id,cx,cy,w,h,labeled_by,updated_at) "
        "VALUES(?,?,?,?,?,?,datetime('now','localtime'))",
        (image["id"], *vals, user))
    bid = cur.lastrowid
    conn.commit()
    conn.close()
    if not make_crop(bid):
        conn = connect()
        conn.execute("DELETE FROM boxes WHERE id=?", (bid,))
        conn.commit()
        conn.close()
        return jerr("Không cắt được ảnh crop — box quá nhỏ hoặc ngoài khung.")
    if image["status"] == "labeled":
        safe_sync(image["id"])
    return jok(box=box_dict(bid))


@app.post("/api/boxes/<int:bid>")
@need_user_json
def update_box(bid: int):
    conn = connect()
    box = conn.execute("SELECT * FROM boxes WHERE id=?", (bid,)).fetchone()
    conn.close()
    if box is None:
        return jerr("Box không tồn tại", 404)
    image = db_image(box["image_id"])
    user = current_user()
    if image is None or not lock_ok(image, user):
        return jerr("Khoá đã bị mất — tải lại trang.", 409)
    d = request.get_json(force=True)
    vals = [round(float(d.get(k, 0)), 5) for k in ("cx", "cy", "w", "h")]
    if not (0 <= vals[0] <= 1 and 0 <= vals[1] <= 1 and 0.005 <= vals[2] <= 1
            and 0.005 <= vals[3] <= 1):
        return jerr("Box không hợp lệ.")
    conn = connect()
    conn.execute("UPDATE boxes SET cx=?, cy=?, w=?, h=?, splits=NULL, "
                 "updated_at=datetime('now','localtime') WHERE id=?",
                 (*vals, bid))
    conn.commit()
    conn.close()
    if not make_crop(bid):
        return jerr("Crop thất bại — box quá nhỏ.")
    if image["status"] == "labeled":
        safe_sync(image["id"])
    return jok(box=box_dict(bid), version=int(time.time()))


@app.delete("/api/boxes/<int:bid>")
@need_user_json
def del_box(bid: int):
    conn = connect()
    box = conn.execute("SELECT image_id FROM boxes WHERE id=?", (bid,)).fetchone()
    if box is None:
        conn.close()
        return jerr("Box không tồn tại", 404)
    conn.execute("DELETE FROM boxes WHERE id=?", (bid,))
    conn.commit()
    conn.close()
    p = CROPS / f"b{bid}.png"
    if p.exists():
        p.unlink()
    image = db_image(box["image_id"])
    if image is not None and image["status"] == "labeled":
        safe_sync(image["id"])
    return jok()


@app.post("/api/boxes/<int:bid>/text")
@need_user_json
def save_text(bid: int):
    conn = connect()
    box = conn.execute("SELECT * FROM boxes WHERE id=?", (bid,)).fetchone()
    conn.close()
    if box is None:
        return jerr("Box không tồn tại", 404)
    image = db_image(box["image_id"])
    if image is None or not lock_ok(image, current_user()):
        return jerr("Khoá đã bị mất — không lưu được.", 409)
    d = request.get_json(force=True)
    text = str(d.get("text", ""))[:40]
    splits = d.get("splits") or []
    try:
        splits = [float(s) for s in splits]
    except (TypeError, ValueError):
        return jerr("Vạch chia không hợp lệ.")
    if len(splits) < 2 or splits[0] > 0.02 or splits[-1] < 0.98:
        return jerr("Splits phải bắt đầu ~0 và kết thúc ~1.")
    if any(b <= a for a, b in zip(splits, splits[1:])):
        return jerr("Vạch chia phải tăng dần.")
    if len(splits) > 21:
        return jerr("Quá nhiều vạch chia (tối đa 20 ký tự).")
    conn = connect()
    conn.execute(
        "UPDATE boxes SET text=?, text_clean=?, splits=?, labeled_by=?, "
        "updated_at=datetime('now','localtime') WHERE id=?",
        (text, clean_text(text), json.dumps([round(s, 4) for s in splits]),
         current_user(), bid))
    conn.commit()
    conn.close()
    if image["status"] == "labeled":
        safe_sync(image["id"])
    return jok(text_clean=clean_text(text))


@app.post("/api/boxes/<int:bid>/fit")
@need_user_json
def fit_box(bid: int):
    """Gợi ý vạch chia: đặt n-1 vạch vào khe tốt nhất khi biết số ký tự n (chỉ ĐỌC, không ghi DB).
    Người gán gõ chuỗi xong là số ô khớp số ký tự theo cấu tạo; vẫn kéo vạch để tinh chỉnh."""
    conn = connect()
    box = conn.execute("SELECT crop_file FROM boxes WHERE id=?", (bid,)).fetchone()
    conn.close()
    if box is None or not box["crop_file"] or not (CROPS / box["crop_file"]).exists():
        return jerr("Box/crop không tồn tại", 404)
    try:
        n = int((request.get_json(silent=True) or {}).get("n", 0))
    except (TypeError, ValueError):
        n = 0
    if not 1 <= n <= 20:
        return jerr("Số ký tự không hợp lệ (1-20).")
    return jok(splits=imutil.fit_splits(imutil.load_oriented(CROPS / box["crop_file"]), n))


@app.get("/api/crop/<int:bid>/<name>")
def crop_png(bid: int, name: str):
    if name != "crop.png":
        abort(404)
    conn = connect()
    box = conn.execute("SELECT crop_file FROM boxes WHERE id=?", (bid,)).fetchone()
    conn.close()
    if box is None or not box["crop_file"]:
        abort(404)
    p = CROPS / box["crop_file"]
    if not p.exists():
        abort(404)
    return send_file(p, mimetype="image/png", max_age=10)


@app.get("/api/image/<int:iid>/display")
def img_display(iid: int):
    image = db_image(iid)
    if image is None:
        abort(404)
    try:
        p = ensure_display(image)
    except Exception:
        abort(500)
    resp = send_file(p, mimetype="image/jpeg")
    resp.headers["Cache-Control"] = "no-store, must-revalidate"   # đổi ảnh/cập nhật luôn mới
    return resp


@app.get("/api/image/<int:iid>/raw")
def img_raw(iid: int):
    image = db_image(iid)
    if image is None:
        abort(404)
    p = raw_path(image)
    if not p.exists():
        abort(404)
    mime = "image/png" if p.suffix.lower() == ".png" else "image/jpeg"
    return send_file(p, mimetype=mime)


def box_dict(bid: int) -> dict:
    conn = connect()
    row = conn.execute("SELECT * FROM boxes WHERE id=?", (bid,)).fetchone()
    conn.close()
    if row is None:
        return {}
    return {k: row[k] for k in
            ("id", "image_id", "cx", "cy", "w", "h", "text", "text_clean",
             "splits", "labeled_by", "crop_file")}


# ------------------------------------------------------------- pages ----
@app.route("/data", methods=["GET", "POST"])
def data_page():
    msg, sync_count = None, None
    if request.method == "POST":
        act = request.form.get("act")
        user = current_user()
        if not user:
            msg = "⚠️ Bạn cần nhập tên (đăng nhập) trước khi thao tác dữ liệu."
        elif act == "drive":
            link = request.form.get("link", "").strip()
            if link:
                set_setting("drive_link", link)
            link = link or get_setting("drive_link", "") or drive_sync.DEFAULT_LINK
            try:
                info = drive_sync.sync_full(link, progress=lambda *_: None)
                msg = (f"✅ Đồng bộ xong: Drive {info['listed']} ảnh; "
                       f"tải mới {info['downloaded']}; tích hợp {info['integrated']}"
                       + (f" (index {info['numbers'][0]}..{info['numbers'][1]})"
                          if info["numbers"][0] is not None else "")
                       + f"; thất bại {len(info['failed'])}.")
            except Exception as e:
                msg = f"❌ Sync Drive lỗi: {e}"
        elif act == "rescan":
            added = 0
            for p in sorted(RAW.rglob("*")):
                if p.suffix.lower() in IMG_EXT and register_file(p, "rescan"):
                    added += 1
            msg = f"✅ Quét lại thư mục raw: {added} ảnh mới."
        elif act == "synth":
            try:
                for name in synth.make_samples(RAW, n=4):
                    register_file(RAW / name, "sample")
                msg = "✅ Đã tạo 4 ảnh biển số mẫu để thử tool (SAMPLE_XX.jpg)."
            except Exception as e:
                msg = f"❌ Lỗi tạo ảnh mẫu: {e}"
    conn = connect()
    n_img = conn.execute("SELECT COUNT(*) c FROM images WHERE status!='deleted'").fetchone()["c"]
    n_req = conn.execute("SELECT COUNT(*) c FROM images WHERE status='pending'").fetchone()["c"]
    conn.close()
    return render_template("data.html", msg=msg, drive_link=get_setting("drive_link", "") or drive_sync.DEFAULT_LINK,
                           n_img=n_img, n_req=n_req, user=current_user())


@app.route("/data/upload", methods=["POST"])
def upload():
    user = current_user()
    if not user:
        return jerr("Đăng nhập trước.", 401)
    files = request.files.getlist("files")
    added, skipped = 0, 0
    allowed = IMG_EXT
    for f in files:
        name = f.filename or ""
        root, ext = os.path.splitext(name)
        ext = ext.lower()
        if ext not in allowed:
            skipped += 1
            continue
        safe = re.sub(r"[^A-Za-z0-9_\-. ]+", "_", root).strip() or "img"
        if ext == ".gif":
            skipped += 1
            continue
        out = RAW / f"{safe}{ext}"
        k = 1
        while out.exists():
            out = RAW / f"{safe}_{k}{ext}"
            k += 1
        f.save(out)
        if register_file(out, "upload"):
            added += 1
        else:
            skipped += 1
    return jok(added=added, skipped=skipped)


@app.route("/stats")
def stats():
    conn = connect()
    users = conn.execute(
        """SELECT submitted_by u, COUNT(*) n_images FROM images
           WHERE status='labeled' AND submitted_by IS NOT NULL
           GROUP BY submitted_by""").fetchall()
    lab = conn.execute(
        """SELECT labeled_by u, COUNT(*) n_boxes,
                  COALESCE(SUM(LENGTH(text_clean)),0) n_chars
           FROM boxes WHERE labeled_by IS NOT NULL GROUP BY labeled_by""").fetchall()
    skips = conn.execute(
        """SELECT submitted_by u, COUNT(*) n FROM images
           WHERE status='skipped' GROUP BY submitted_by""").fetchall()
    recent = conn.execute(
        """SELECT b.labeled_by u, b.text_clean t, i.filename f, b.updated_at ts
           FROM boxes b JOIN images i ON i.id=b.image_id
           WHERE b.text_clean IS NOT NULL AND LENGTH(b.text_clean)>0
           ORDER BY b.id DESC LIMIT 15""").fetchall()
    conn.close()
    s = {}
    for r in users + lab + skips:
        s.setdefault(r["u"], {"n_images": 0, "n_boxes": 0, "n_chars": 0,
                              "n_skips": 0})
    for r in users:
        s[r["u"]]["n_images"] = r["n_images"]
    for r in lab:
        s[r["u"]]["n_boxes"] = r["n_boxes"]
        s[r["u"]]["n_chars"] = r["n_chars"]
    for r in skips:
        s[r["u"]]["n_skips"] = r["n"]
    return render_template("stats.html", stat=s, recent=recent,
                           user=current_user())


@app.route("/review")
def review():
    st = request.args.get("st", "labeled")
    if st not in ("labeled", "skipped", "in_progress", "pending"):
        st = "labeled"
    conn = connect()
    imgs = conn.execute("SELECT * FROM images WHERE status=? ORDER BY id DESC",
                        (st,)).fetchall()
    conn.close()
    return render_template("review.html", imgs=imgs, st=st,
                           label=status_label, user=current_user())


@app.post("/review/<int:iid>/reset")
def review_reset(iid: int):
    if not current_user():
        return jerr("Đăng nhập trước.", 401)
    conn = connect()
    conn.execute("UPDATE images SET status='pending', locked_by=NULL, "
                 "locked_at=NULL, submitted_by=NULL, submitted_at=NULL, "
                 "reason=NULL WHERE id=?", (iid,))
    conn.commit()
    conn.close()
    safe_sync(iid)                              # không còn 'labeled' -> gỡ khỏi Data/
    return jok()


@app.post("/review/<int:iid>/delete")
def review_delete(iid: int):
    if not current_user():
        return jerr("Đăng nhập trước.", 401)
    image = db_image(iid)
    if image is None:
        return jerr("Không tìm thấy ảnh.", 404)
    try:
        datasync.purge_image(iid)
    except Exception as e:                      # noqa: BLE001
        app.logger.exception("gỡ file Data/ lỗi (ảnh %s)", iid)
        datasync.note_error(f"xoá ảnh {iid}: {e}")
    for src in (raw_path(image), display_path(image)):
        if Path(str(src)).exists():
            shutil.move(str(Path(str(src))), str(TRASH / Path(str(src)).name))
    conn = connect()
    conn.execute("DELETE FROM boxes WHERE image_id=?", (iid,))
    conn.execute("DELETE FROM images WHERE id=?", (iid,))
    conn.commit()
    conn.close()
    return jok()


# ------------------------------------------------------------ export ----
def collect_plate_items():
    conn = connect()
    imgs = conn.execute("SELECT * FROM images WHERE status='labeled'").fetchall()
    out = []
    for image in imgs:
        boxes = conn.execute(
            "SELECT * FROM boxes WHERE image_id=? ORDER BY id",
            (image["id"],)).fetchall()
        out.append((dict(image), [dict(b) for b in boxes]))
    conn.close()
    return out


def collect_ocr_pairs():
    conn = connect()
    rows = conn.execute(
        """SELECT i.filename imgname, b.id bid, b.text_clean, b.splits, b.crop_file
           FROM images i JOIN boxes b ON b.image_id=i.id
           WHERE i.status='labeled' AND LENGTH(b.text_clean)>0
           ORDER BY i.id, b.id""").fetchall()
    conn.close()
    out = []
    for r in rows:
        img = {"filename": r["imgname"]}
        box = {"id": r["bid"], "text_clean": r["text_clean"],
               "splits": r["splits"], "crop_file": r["crop_file"]}
        out.append((img, box))
    return out


@app.route("/export", methods=["GET"])
def export_page():
    plate_items = collect_plate_items()
    n_images = sum(1 for _, bs in plate_items if bs)
    n_boxes = sum(len(bs) for _, bs in plate_items)
    pairs = collect_ocr_pairs()
    mism = []
    for img, box in pairs:
        sp = json.loads(box["splits"]) if box["splits"] else None
        if not sp or (len(sp) - 1) != len(box["text_clean"]):
            mism.append((img["filename"], box["id"], box["text_clean"],
                         None if not sp else len(sp) - 1))
    conn = connect()
    plate_rows = conn.execute(
        "SELECT COUNT(*) c FROM boxes WHERE crop_file IS NOT NULL").fetchone()["c"]
    conn.close()
    return render_template("export.html", n_images=n_images, n_boxes=n_boxes,
                           n_crops=plate_rows, n_ocr=len(pairs), mism=mism,
                           sync=datasync.status(), done=request.args.get("done"),
                           user=current_user())


@app.post("/export/write")
def export_write():
    """Ghi lại TOÀN BỘ Data/Plate + Data/OCR từ DB (thường không cần: web đã tự đồng bộ
    mỗi khi bấm Hoàn tất; nút này để sửa lệch sau khi lỡ xoá/sửa file tay)."""
    try:
        res = datasync.reconcile(full=True)
    except Exception as e:                      # noqa: BLE001
        app.logger.exception("reconcile full lỗi")
        if request.is_json:
            return jerr(f"Đồng bộ thất bại: {e}")
        return redirect("/export?done=err")
    if request.is_json:
        return jok(sync=res, status=datasync.status(), where=str(PROJECT / "Data"))
    return redirect("/export?done=1")


@app.get("/api/sync/status")
def sync_status():
    return jsonify(datasync.status())


def _mksafe_dir() -> Path:
    return DATA / "tmp_export"


def _zip_export(which: str):
    tmp = _mksafe_dir()
    if tmp.exists():
        shutil.rmtree(tmp)
    datasync.export_all(tmp / "Plate", tmp / "OCR")
    src, name = (tmp / "Plate", "plate_yolo") if which == "plate" \
        else (tmp / "OCR", "ocr_charnet")
    zpath = EXPORTS / f"{name}.zip"
    if zpath.exists():
        zpath.unlink()
    shutil.make_archive(str(zpath.with_suffix("")), "zip", src)
    shutil.rmtree(tmp)
    return send_file(zpath, as_attachment=True, max_age=10)


@app.route("/export/plate.zip")
def export_plate_zip():
    return _zip_export("plate")


@app.route("/export/ocr.zip")
def export_ocr_zip():
    return _zip_export("ocr")


# ------------------------------------------------------------- tunnel ----
def start_tunnel(port: int) -> subprocess.Popen:
    exe = shutil.which("cloudflared")
    if not exe:
        print("\n[!] Chưa cài cloudflared. Cài bằng:  brew install cloudflared\n")
        return None
    p = subprocess.Popen(
        [exe, "tunnel", "--url", f"http://localhost:{port}",
         "--no-autoupdate"],
        stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
    regex = re.compile(r"https://[a-z0-9\-]+\.trycloudflare\.com")

    def watcher():
        url = None
        import time as _t
        for _ in range(300):
            line = p.stderr.readline()
            if not line:
                _t.sleep(0.2)
                continue
            m = regex.search(line)
            if m and not url:
                url = m.group(0)
                print("\n" + "=" * 56)
                print("  CLOUDFLARE TUNNEL SẴN SÀNG — chia sẻ URL này:")
                print(f"  {url}")
                print("=" * 56 + "\n")
        if not url:
            print("[!] Không lấy được URL tunnel (xem log cloudflared).")

    threading.Thread(target=watcher, daemon=True).start()
    return p


def lan_ip() -> str:
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        ip = s.getsockname()[0]
        s.close()
        return ip
    except OSError:
        return "127.0.0.1"


# ------------------------------------------------------------- main ----
def _boot_sync() -> None:
    """Mở server là đối soát Data/ với DB (phòng lần trước tắt giữa chừng)."""
    try:
        r = datasync.reconcile()
        print(f"[sync] Data/ <-> DB: {r['labeled']} ảnh đã gán · ghi {r['written']} · "
              f"gỡ {r['removed']}" + (f" · LỖI {len(r['errors'])}: {r['errors'][:2]}"
                                      if r["errors"] else " · khớp"))
    except Exception as e:                      # noqa: BLE001
        print("[sync] lỗi đối soát Data/:", e)
        datasync.note_error(f"khởi động: {e}")


def main():
    init_db()
    threading.Thread(target=_boot_sync, daemon=True).start()
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--tunnel", action="store_true",
                    help="mở Cloudflare Quick Tunnel (cần cloudflared)")
    args = ap.parse_args()
    ip = lan_ip()
    print("=" * 62)
    print("  LPR Plate Labeler  —  " + (f"http://localhost:{args.port}"))
    print(f"  Trong cùng Wi-Fi (thùng máy này giữ server):")
    print(f"      http://{ip}:{args.port}")
    print("=" * 62)
    if args.tunnel:
        start_tunnel(args.port)
    app.run(host="0.0.0.0", port=args.port, threaded=True)


if __name__ == "__main__":
    main()
