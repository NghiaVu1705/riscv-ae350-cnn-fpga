"""Google Drive: LIỆT KÊ ĐẦY ĐỦ + TẢI + TÍCH HỢP vào tool — một file duy nhất.

Tại sao không dùng gdown? gdown parse trang thư mục Drive mà Drive chỉ nhúng
~50 file đầu; thư mục lớn hơn thì bị cắt cụt im lặng. Ở đây tự listing qua
endpoint "embedded folderview" (đủ hết, có đệ quy thư mục con), rồi một luồng
duy nhất:

  1. liệt kê toàn bộ file ảnh của thư mục;
  2. đối chiếu `_manifest.csv` (+ `file_id`) → chỉ tải file CHƯA có ở máy;
  3. tải vào `_download` theo ID (có retry), map id→tên để xử lý trùng tên;
  4. HEIC/HEIF → chuyển JPG bằng `sips` (giữ EXIF xoay chiều);
  5. đánh số TIẾP TỤC từ index kế tiếp, giữ nguyên 0..N cũ (nhãn không vỡ);
  6. append `_manifest.csv` (cột file_id), đăng ký DB (status pending);
  7. dọn staging, in tổng kết.

DÙNG Ở ĐÂU: CLI `.venv/bin/python drive_sync.py [link]` — hoặc nút
"Dữ liệu → Đồng bộ từ Google Drive" cùng gọi hàm `sync_full()` nên hai đường
luôn nhất quán.

Kiểm tra an toàn: nếu các file cũ (0..N) trong manifest không khớp thứ tự
Drive, script dừng ngay (không đổi số) — nhãn đã gán không bao giờ lệch.
"""
from __future__ import annotations
import csv
import json
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path, PurePath
from typing import Callable, Dict, List, Optional, Tuple

import requests

from db import RAW, connect, get_setting, set_setting
import imutil

DEFAULT_LINK = "https://drive.google.com/drive/folders/1_-8TylWO4lSzpn3_u3OO1bZk-ol4ibKN"

FOLDER_URL_RE = re.compile(r"https://drive\.google\.com/drive/folders/([A-Za-z0-9_-]{10,})")
FILE_ID_RE = re.compile(r"https://drive\.google\.com/file/d/([A-Za-z0-9_-]{10,})")
ENTRY_RE = re.compile(
    r'id="entry-([A-Za-z0-9_-]{10,})".*?href="([^"]*)".*?'
    r'class="flip-entry-title">([^<]*)</div>', re.S)

UA = {"User-Agent":
      "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 "
      "(KHTML, like Gecko) Chrome/120.0 Safari/537.36"}

IMG_EXT = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".heic", ".heif"}


# --------------------------------------------------------- listing ----
def folder_id(link: str) -> str:
    m = FOLDER_URL_RE.search(link.strip())
    if not m:
        raise ValueError(f"Không phải link thư mục Google Drive: {link}")
    return m.group(1)


def list_folder(fid: str, sess: Optional[requests.Session] = None) -> Dict[str, Tuple[str, str]]:
    """Liệt kê ĐẦY ĐỦ (cả thư mục con). Trả về {file_id: (tên, loại)}."""
    sess = sess or requests.Session()
    out: Dict[str, Tuple[str, str]] = {}
    stacks = [fid]
    while stacks:
        cur = stacks.pop()
        r = sess.get("https://drive.google.com/embeddedfolderview?id=" + cur,
                     headers=UA, timeout=60)
        r.raise_for_status()
        for eid, href, name in ENTRY_RE.findall(r.text):
            name = name.strip()
            if eid in out:
                continue
            m = FOLDER_URL_RE.search(href)
            if m and m.group(1) == eid:
                out[eid] = (name, "folder")
                stacks.append(eid)
                continue
            m = FILE_ID_RE.search(href)
            if m and m.group(1) == eid:
                out[eid] = (name, "file")
                continue
            out[eid] = (name, "file")
    return out


# -------------------------------------------------------- download ----
def is_image(name: str) -> bool:
    return PurePath(name).suffix.lower() in IMG_EXT


def download_by_id(fid: str, out_path: Path, sess: Optional[requests.Session] = None) -> Path:
    """Tải 1 file Drive public theo id (tương đương uc?id=...)."""
    sess = sess or requests.Session()
    url = f"https://drive.usercontent.google.com/download?id={fid}&export=download&confirm=t"
    with sess.get(url, headers=UA, stream=True, timeout=120) as r:
        r.raise_for_status()
        ct = r.headers.get("content-type", "")
        if "text/html" in ct:      # trang chuyển hướng (virus-scan/quota)
            raise RuntimeError("Drive từ chối tải (trả về HTML)")
        out_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = out_path.with_suffix(out_path.suffix + ".part")
        with open(tmp, "wb") as f:
            for chunk in r.iter_content(1 << 20):
                f.write(chunk)
        tmp.rename(out_path)
    return out_path


# ------------------------------------------------------- tích hợp ----
def _sortkey(name: str):
    """(khoảng, số-photo, ưu tiên-jpg) — thứ tự chuẩn: iPhone IMG_NNNN trước
    (JPG trước HEIC cùng số), tiếp Android IMG_YYYYMMDD_HHMMSS, cuối tên khác."""
    n = name.lower()
    m = re.match(r"img_(\d{4})(?: \(\d\))?\.(jpg|jpeg)$", n)
    if m:
        return (0, int(m.group(1)), 0)
    m = re.match(r"img_(\d{4})(?: \(\d\))?\.hei[cf]$", n)
    if m:
        return (0, int(m.group(1)), 1)
    m = re.match(r"img_(\d{8})_(\d{6})\.jpg$", n)
    if m:
        return (1, int(m.group(1)) * 1000000 + int(m.group(2)), 0)
    return (2, 0, 0)


def _load_manifest(root: Path):
    mpath = root / "_manifest.csv"
    rows: List[dict] = []
    if mpath.exists():
        with open(mpath, newline="") as f:
            rows = list(csv.DictReader(f))
    fields = ["index", "new_name", "original_name", "width", "height", "bytes", "file_id"]
    return mpath, rows, fields


def sync_full(link: str, progress: Optional[Callable[[str], None]] = None) -> dict:
    """Đồng bộ thư mục Drive vào tool: tải mới + HEIC→JPG + đánh số + manifest + DB.

    progress = hàm nhận thông báo string (mặc định print). Trả về dict tổng kết:
    listed, downloaded, integrated, numbers, failed, note.
    """
    say = progress or (lambda s: print(s, flush=True))
    root = RAW.resolve()                          # symlink data/raw → Data_PreProcess

    fid_folder = folder_id(link)
    sess = requests.Session()
    say("Liệt kê thư mục Drive (đầy đủ, có đệ quy)...")
    inv = list_folder(fid_folder, sess)
    files = [(i, v[0]) for i, v in inv.items() if v[1] == "file" and is_image(v[0])]
    files.sort(key=lambda x: (_sortkey(x[1]), x[0]))
    say(f"Drive có {len(files)} file ảnh.")

    mpath, old_rows, fields = _load_manifest(root)
    old_lower = [r["original_name"].lower() for r in old_rows]
    if old_rows:
        prefix = [name.lower() for _, name in files[:len(old_rows)]]
        if prefix != old_lower:
            raise RuntimeError(
                f"Manifest hiện có {len(old_rows)} ảnh nhưng cùng số file đầu theo "
                "thứ tự Drive KHÔNG khớp — không đổi số để bảo toàn nhãn. "
                "Kiểm tra manifest/thư mục Drive rồi thử lại.")
    known_ids = {r["file_id"] for r in old_rows if r.get("file_id")}
    local_lower = set(old_lower)

    # bỏ qua HEIC khi Drive (hoặc máy) đã có bản JPG cùng tên
    jpg_stems_drive = {PurePath(n).stem.lower() for _, n in files
                       if PurePath(n).suffix.lower() in {".jpg", ".jpeg"}}
    local_jpg_stems = {PurePath(n).stem.lower() for n in local_lower
                       if PurePath(n).suffix.lower() in {".jpg", ".jpeg"}}

    todo: List[Tuple[str, str]] = []
    skipped_twin = 0
    for fid, name in files:
        stem, ext = PurePath(name).stem.lower(), PurePath(name).suffix.lower()
        if fid in known_ids:
            continue                                   # đã tích hợp (theo id)
        if name.lower() in local_lower:
            continue                                   # đã có ở máy (theo tên)
        if ext in {".heic", ".heif"} and (stem in jpg_stems_drive or stem in local_jpg_stems):
            skipped_twin += 1                          # Drive/máy đã có JPG cùng tên
            continue
        todo.append((fid, name))
    say(f"Cần tải mới: {len(todo)} file.")

    # ---- tải file mới vào staging (resume: map id→tên nằm cùng thư mục) ----
    stage = root / "_download"
    stage.mkdir(exist_ok=True)
    for p in stage.glob("*.part"):                     # dọn rác tải dở
        p.unlink()
    map_path = stage / "_stage_map.json"
    stage_map: Dict[str, str] = json.load(open(map_path)) if map_path.exists() else {}
    stage_map = {k: v for k, v in stage_map.items() if (stage / v).exists()}
    used_names = set(stage_map.values()) | {p.name for p in stage.glob("*")
                                            if p.name != "_stage_map.json"}

    downloaded, failed = 0, []
    for fid, name in todo:
        if fid in stage_map:
            continue
        staged, k = name, 2
        while staged in used_names:                    # trùng tên → thêm hậu số
            p = PurePath(name)
            staged = f"{p.stem}__d{k}{p.suffix}"
            k += 1
        ok = False
        for attempt in (1, 2, 3):
            try:
                download_by_id(fid, stage / staged, sess)
                stage_map[fid] = staged
                json.dump(stage_map, open(map_path, "w"))
                used_names.add(staged)
                downloaded += 1
                say(f"  ✓ [{downloaded}/{len(todo)}] {name}")
                ok = True
                break
            except Exception as e:
                if attempt == 3:
                    failed.append(name)
                    say(f"  ✗ {name}: {e}")
                else:
                    time.sleep(4 * attempt)
        time.sleep(0.3)

    # ---- tích hợp: HEIC→JPG, đánh số tiếp, copy về root ----
    new_rows: List[dict] = []
    if todo:
        nxt = len(old_rows)
        for fid, name in todo:
            staged_name = stage_map.get(fid)
            if staged_name is None:
                continue                               # chưa tải được — lần sau
            src = stage / staged_name
            dst = root / f"{nxt}.jpg"
            if src.suffix.lower() in {".heic", ".heif"}:
                tmp = dst.with_suffix(".conv.jpg")
                subprocess.run(["sips", "-s", "format", "jpeg", str(src), "--out", str(tmp)],
                               check=True, capture_output=True)
                tmp.rename(dst)
            else:
                shutil.copyfile(src, dst)
            w, h = imutil.image_dims(dst)
            new_rows.append({
                "index": nxt, "new_name": dst.name, "original_name": name,
                "width": w, "height": h, "bytes": dst.stat().st_size, "file_id": fid,
            })
            nxt += 1

    if new_rows:
        # ---- manifest (thêm cột file_id cho cả dòng cũ nếu thiếu) ----
        by_name = {name.lower(): i for i, name in files[:len(old_rows)]}
        shutil.copyfile(mpath, mpath.with_suffix(".csv.bak"))
        with open(mpath, "w", newline="") as f:
            wcsv = csv.DictWriter(f, fieldnames=fields)
            wcsv.writeheader()
            for r in old_rows:
                if not r.get("file_id"):
                    r["file_id"] = by_name.get(r["original_name"].lower(), "")
                wcsv.writerow(r)
            for r in new_rows:
                wcsv.writerow(r)

        # ---- đăng ký DB (trùng tên bỏ qua) ----
        conn = connect()
        for r in new_rows:
            if conn.execute("SELECT id FROM images WHERE filename=?",
                            (r["new_name"],)).fetchone():
                continue
            conn.execute("INSERT INTO images(filename,width,height,source) VALUES(?,?,?,?)",
                         (r["new_name"], r["width"], r["height"], "drive"))
        conn.commit()
        conn.close()

        # ---- dọn staged đã tích hợp ----
        for r in new_rows:
            sp = stage_map.pop(r["file_id"], None)
            if sp:
                (stage / sp).unlink(missing_ok=True)
        json.dump(stage_map, open(map_path, "w"))

    if stage.exists() and not any(stage.iterdir()):
        stage.rmdir()

    lo, hi = (new_rows[0]["index"], new_rows[-1]["index"]) if new_rows else (None, None)
    note = (f"Drive {len(files)} ảnh; tải mới {downloaded}; tích hợp {len(new_rows)}"
            + (f" (index {lo}..{hi})" if new_rows else "")
            + (f"; bỏ qua {skipped_twin} HEIC trùng JPG" if skipped_twin else "")
            + (f"; THẤT BẠI {len(failed)}: {', '.join(failed[:5])}" if failed else ""))
    say("— " + note)
    return {"listed": len(files), "downloaded": downloaded, "integrated": len(new_rows),
            "failed": failed, "numbers": (lo, hi), "note": note}


def main() -> int:
    link = sys.argv[1] if len(sys.argv) > 1 else (get_setting("drive_link", "") or DEFAULT_LINK)
    if len(sys.argv) > 1:
        set_setting("drive_link", sys.argv[1])         # nút web sẽ dùng cùng link
    info = sync_full(link)
    return 1 if info["failed"] else 0


if __name__ == "__main__":
    sys.exit(main())
