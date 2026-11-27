"""Đồng bộ nhãn -> Data/Plate + Data/OCR NGAY khi gán xong (không cần bấm "Xuất").

Nguồn sự thật là DB (data/labeling.db). Thư mục Data/ chỉ là bản phản chiếu:
  - ảnh vừa `labeled`            -> ghi ảnh (xoay đứng) + nhãn YOLO + crop + ô ký tự
  - sửa box của ảnh đã `labeled` -> ghi lại ảnh đó
  - bỏ qua / gán lại / xoá ảnh   -> gỡ file của ảnh đó khỏi Data/
  - mở server                    -> reconcile(): đối soát lại toàn bộ DB <-> Data/
Mọi chỉ mục (train/val/test, meta.tsv, labels.tsv, chars.tsv) tạo lại sau mỗi lần ghi.

Chỉ xoá file do chính module này đã ghi (theo Data/_sync_state.json); file lạ do người
dùng tự đặt vào Data/Plate hay Data/OCR không bao giờ bị đụng tới.

CLI:  python datasync.py            # reconcile (chỉ ghi phần thay đổi)
      python datasync.py --full     # ghi lại toàn bộ
      python datasync.py --status   # so sánh DB với Data/
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import fcntl
import hashlib
import json
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Dict, List, Optional

import exporter
import imutil
import splits
from db import CROPS, PROJECT, RAW, connect

DATA_ROOT = PROJECT / "Data"
PLATE_DIR = DATA_ROOT / "Plate"
OCR_DIR = DATA_ROOT / "OCR"
STATE_PATH = DATA_ROOT / "_sync_state.json"
LOCK_PATH = DATA_ROOT / ".sync.lock"
VERSION = 1            # tăng khi đổi định dạng xuất -> reconcile ghi lại toàn bộ

_TLOCK = threading.RLock()
_depth = threading.local()


@contextmanager
def locked():
    """Khoá luồng (RLock) + khoá tiến trình (flock) — CLI và server không ghi chồng."""
    with _TLOCK:
        first = getattr(_depth, "n", 0) == 0
        _depth.n = getattr(_depth, "n", 0) + 1
        fh = None
        try:
            if first:
                DATA_ROOT.mkdir(parents=True, exist_ok=True)
                fh = open(LOCK_PATH, "a+")
                fcntl.flock(fh, fcntl.LOCK_EX)
            yield
        finally:
            _depth.n -= 1
            if fh is not None:
                fcntl.flock(fh, fcntl.LOCK_UN)
                fh.close()


# ------------------------------------------------------------ trạng thái ----
def _load_state() -> dict:
    try:
        s = json.loads(STATE_PATH.read_text(encoding="utf8"))
    except (OSError, ValueError):
        s = {}
    for k in ("images", "times", "folds", "sessions"):
        s.setdefault(k, {})
    if s.get("version") != VERSION:
        for e in s["images"].values():
            e["sig"] = ""                      # định dạng đổi -> buộc ghi lại
        s["version"] = VERSION
    return s


def _save_state(s: dict) -> None:
    s["updated"] = dt.datetime.now().isoformat(timespec="seconds")
    exporter.atomic_write_text(STATE_PATH, json.dumps(s, ensure_ascii=False))


def note_error(msg: str) -> None:
    try:
        with locked():
            s = _load_state()
            s["last_error"] = {"at": dt.datetime.now().isoformat(timespec="seconds"),
                               "msg": msg[:500]}
            _save_state(s)
    except Exception:
        pass


_MAN: dict = {"mtime": None, "map": {}}


def _manifest() -> Dict[str, str]:
    """new_name -> tên file gốc (_manifest.csv do drive_sync ghi trong thư mục ảnh)."""
    p = RAW / "_manifest.csv"
    try:
        mt = p.stat().st_mtime
    except OSError:
        return {}
    if _MAN["mtime"] != mt:
        m: Dict[str, str] = {}
        with open(p, encoding="utf8", newline="") as f:
            for r in csv.DictReader(f):
                m[r.get("new_name", "")] = r.get("original_name", "")
        _MAN.update(mtime=mt, map=m)
    return _MAN["map"]


def _stem_map(conn) -> Dict[int, str]:
    """id ảnh -> stem tên file xuất (ảnh đăng ký trước giữ tên gốc, trùng thì thêm _id)."""
    out, seen = {}, set()
    for r in conn.execute("SELECT id, filename FROM images WHERE status!='deleted' "
                          "ORDER BY id"):
        base = exporter.sanitize_stem(r["filename"])
        stem = base if base not in seen else f"{base}_{r['id']}"
        seen.add(base)
        out[r["id"]] = stem
    return out


def _update_folds(state: dict, conn, stems: Dict[int, str]) -> None:
    """Giờ chụp -> phiên -> fold cho TẤT CẢ ảnh đã đăng ký (không phụ thuộc đã gán chưa)."""
    man = _manifest()
    cache = state["times"]
    times: Dict[str, Optional[dt.datetime]] = {}
    for r in conn.execute("SELECT id, filename FROM images WHERE status!='deleted'"):
        stem, fn = stems[r["id"]], r["filename"]
        p = RAW / fn
        try:
            st = p.stat()
            sig = f"{st.st_size}:{st.st_mtime_ns}"
        except OSError:
            times[stem] = None
            continue
        c = cache.get(fn)
        if not c or c.get("sig") != sig:
            t = splits.capture_time(p, man.get(fn, ""))
            c = {"sig": sig, "t": t.isoformat() if t else None}
            cache[fn] = c
        times[stem] = dt.datetime.fromisoformat(c["t"]) if c["t"] else None
    sessions = splits.cluster_sessions(times)
    folds = splits.assign_folds(sessions, state["folds"])
    state["sessions"] = sessions
    state["folds"] = {**state["folds"], **folds}      # fold đã gán không bao giờ đổi


def _signature(image, boxes, src: Path) -> str:
    try:
        st = src.stat()
        sz, mt = st.st_size, st.st_mtime_ns
    except OSError:
        sz = mt = -1
    payload = [VERSION, image["filename"], sz, mt,
               [(b["id"], b["cx"], b["cy"], b["w"], b["h"], b["text_clean"], b["splits"])
                for b in boxes]]
    return hashlib.sha1(json.dumps(payload).encode()).hexdigest()[:16]


# -------------------------------------------------------------- ghi 1 ảnh ----
def _write_image(image, boxes, stem: str, plate_dir: Path, ocr_dir: Path) -> dict:
    src = RAW / image["filename"]
    if not src.exists():
        raise FileNotFoundError(f"không thấy ảnh gốc {src}")
    pl = exporter.write_plate_item(plate_dir, stem, src, boxes)
    ocr_files: List[str] = []
    plate_rows, char_rows, bad, box_rows = [], [], [], []
    for b in boxes:
        text = b["text_clean"] or ""
        if not text:
            continue
        cp = CROPS / b["crop_file"] if b["crop_file"] else None
        if cp is not None and cp.exists():
            crop = imutil.load_oriented(cp)
        else:                                       # mất file crop -> cắt lại từ ảnh gốc
            cp = None
            crop = imutil.crop_norm(src, b["cx"], b["cy"], b["w"], b["h"])
        if crop is None:
            bad.append((f"{stem}_b{b['id']}.png", -1, len(text)))
            continue
        r = exporter.write_ocr_box(ocr_dir, stem, b["id"], text, b["splits"], crop, cp,
                                   box={k: b[k] for k in ("cx", "cy", "w", "h")})
        ocr_files += r["files"]
        box_rows.append(r["box_row"])
        plate_rows.append((r["plate_file"], text))
        char_rows += r["chars"]
        if r["bad"]:
            bad.append((r["plate_file"], r["bad"][0], r["bad"][1]))
    return {"image": pl["image"], "plate_files": [pl["image"], pl["label"]],
            "ocr_files": ocr_files, "plate_rows": plate_rows,
            "char_rows": char_rows, "bad": bad, "box_rows": box_rows}


def _meta(state: dict, image, boxes, stem: str) -> dict:
    fn = image["filename"]
    return {"stem": stem, "file": fn, "orig_name": _manifest().get(fn, ""),
            "width": image["width"], "height": image["height"],
            "capture_time": (state["times"].get(fn) or {}).get("t") or "",
            "n_boxes": len(boxes),
            "texts": "|".join(b["text_clean"] or "" for b in boxes),
            "labeled_by": image["submitted_by"] or "",
            "submitted_at": image["submitted_at"] or ""}


def _sync_one(state: dict, image, boxes, stem: str) -> dict:
    """Ghi 1 ảnh + dọn file cũ không còn dùng; cập nhật state['images'][stem]."""
    sig = _signature(image, boxes, RAW / image["filename"])
    w = _write_image(image, boxes, stem, PLATE_DIR, OCR_DIR)
    old = state["images"].get(stem)
    if old:
        exporter.remove_files(PLATE_DIR, [f for f in old.get("plate_files", [])
                                          if f not in set(w["plate_files"])])
        exporter.remove_files(OCR_DIR, [f for f in old.get("ocr_files", [])
                                        if f not in set(w["ocr_files"])])
    state["images"][stem] = {"id": image["id"], "sig": sig, "meta": _meta(state, image, boxes, stem),
                             **w}
    return w


def _purge_stem(state: dict, stem: str) -> int:
    e = state["images"].pop(stem, None)
    if not e:
        return 0
    return (exporter.remove_files(PLATE_DIR, e.get("plate_files", [])) +
            exporter.remove_files(OCR_DIR, e.get("ocr_files", [])))


def _rebuild_indexes(state: dict, plate_dir: Path = PLATE_DIR,
                     ocr_dir: Path = OCR_DIR) -> None:
    entries, plate_rows, char_rows, bad, box_rows = [], [], [], [], []
    for stem, e in sorted(state["images"].items(), key=lambda kv: kv[1].get("id", 0)):
        fold = state["folds"].get(stem, 0)
        row = dict(e["meta"])
        row.update(image=e["image"], session=state["sessions"].get(stem, ""),
                   fold=fold, split=splits.role_of(fold))
        entries.append(row)
        plate_rows += [tuple(x) for x in e["plate_rows"]]
        char_rows += [tuple(x) for x in e["char_rows"]]
        bad += [tuple(x) for x in e["bad"]]
        box_rows += [tuple(x) for x in e.get("box_rows", [])]
    exporter.write_plate_indexes(plate_dir, entries)
    exporter.write_ocr_indexes(ocr_dir, plate_rows, char_rows, bad, box_rows)


def _boxes(conn, iid: int):
    return conn.execute("SELECT * FROM boxes WHERE image_id=? ORDER BY id",
                        (iid,)).fetchall()


# ------------------------------------------------------------- API chính ----
def sync_image(iid: int) -> dict:
    """Gọi sau MỌI thay đổi liên quan tới 1 ảnh. Trả về {ok, action, ...}."""
    t0 = time.time()
    with locked():
        state = _load_state()
        conn = connect()
        try:
            stems = _stem_map(conn)
            image = conn.execute("SELECT * FROM images WHERE id=?", (iid,)).fetchone()
            stem = stems.get(iid) or next(
                (s for s, e in state["images"].items() if e.get("id") == iid), None)
            if stem is None:
                return {"ok": True, "action": "noop"}
            boxes = _boxes(conn, iid) if image is not None else []
            _update_folds(state, conn, stems)
            if image is None or image["status"] != "labeled" or not boxes:
                n = _purge_stem(state, stem)
                _rebuild_indexes(state)
                _save_state(state)
                return {"ok": True, "action": "removed" if n else "noop", "stem": stem}
            w = _sync_one(state, image, boxes, stem)
            _rebuild_indexes(state)
            state.pop("last_error", None)
            _save_state(state)
            fold = state["folds"].get(stem, 0)
            return {"ok": True, "action": "written", "stem": stem, "boxes": len(boxes),
                    "chars": len(w["char_rows"]), "bad": len(w["bad"]),
                    "split": splits.role_of(fold), "ms": int((time.time() - t0) * 1000)}
        finally:
            conn.close()


def purge_image(iid: int) -> dict:
    """Gọi TRƯỚC khi xoá ảnh khỏi DB: gỡ file của ảnh đó khỏi Data/."""
    with locked():
        state = _load_state()
        stem = next((s for s, e in state["images"].items() if e.get("id") == iid), None)
        n = _purge_stem(state, stem) if stem else 0
        _rebuild_indexes(state)
        _save_state(state)
        return {"ok": True, "removed": n}


def reconcile(full: bool = False) -> dict:
    """Đối soát toàn bộ DB <-> Data/: ghi phần thiếu/đổi, gỡ phần không còn `labeled`."""
    t0 = time.time()
    with locked():
        state = _load_state()
        conn = connect()
        try:
            stems = _stem_map(conn)
            _update_folds(state, conn, stems)
            expected = {}
            for image in conn.execute("SELECT * FROM images WHERE status='labeled' "
                                      "ORDER BY id").fetchall():
                boxes = _boxes(conn, image["id"])
                if boxes:
                    expected[stems[image["id"]]] = (image, boxes)
            removed = 0
            for stem in list(state["images"]):
                if stem not in expected:
                    _purge_stem(state, stem)
                    removed += 1
            written, errors = 0, []
            for stem, (image, boxes) in expected.items():
                e = state["images"].get(stem)
                sig = _signature(image, boxes, RAW / image["filename"])
                missing = bool(e) and (
                    any(not (PLATE_DIR / r).exists() for r in e.get("plate_files", [])) or
                    any(not (OCR_DIR / r).exists() for r in e.get("ocr_files", [])))
                if full or e is None or e.get("sig") != sig or missing:
                    try:
                        _sync_one(state, image, boxes, stem)
                        written += 1
                    except Exception as ex:                  # 1 ảnh lỗi không chặn cả lượt
                        errors.append({"stem": stem, "error": str(ex)})
            _rebuild_indexes(state)
            if errors:
                state["last_error"] = {"at": dt.datetime.now().isoformat(timespec="seconds"),
                                       "msg": json.dumps(errors, ensure_ascii=False)[:500]}
            else:
                state.pop("last_error", None)
            _save_state(state)
            return {"ok": not errors, "labeled": len(expected), "written": written,
                    "removed": removed, "errors": errors,
                    "ms": int((time.time() - t0) * 1000)}
        finally:
            conn.close()


def export_all(plate_dir: Path, ocr_dir: Path) -> dict:
    """Ghi TOÀN BỘ ảnh `labeled` vào thư mục tuỳ chọn (dùng cho tải zip)."""
    with locked():
        state = _load_state()
        conn = connect()
        try:
            stems = _stem_map(conn)
            _update_folds(state, conn, stems)
            tmp = {"images": {}, "times": state["times"], "folds": state["folds"],
                   "sessions": state["sessions"]}
            for image in conn.execute("SELECT * FROM images WHERE status='labeled' "
                                      "ORDER BY id").fetchall():
                boxes = _boxes(conn, image["id"])
                if not boxes:
                    continue
                stem = stems[image["id"]]
                w = _write_image(image, boxes, stem, plate_dir, ocr_dir)
                tmp["images"][stem] = {"id": image["id"], "meta": _meta(tmp, image, boxes, stem), **w}
            _rebuild_indexes(tmp, plate_dir, ocr_dir)
            _save_state({**state, "folds": tmp["folds"], "sessions": tmp["sessions"]})
            return {"images": len(tmp["images"])}
        finally:
            conn.close()


def status() -> dict:
    """So sánh DB với Data/: thiếu file, nhãn đổi mà chưa ghi, ảnh không còn `labeled`."""
    state = _load_state()
    conn = connect()
    try:
        stems = _stem_map(conn)
        expected = {}
        for image in conn.execute("SELECT * FROM images WHERE status='labeled'").fetchall():
            boxes = _boxes(conn, image["id"])
            if boxes:
                expected[stems[image["id"]]] = (image, boxes)
    finally:
        conn.close()
    missing = outdated = 0
    for stem, (image, boxes) in expected.items():
        e = state["images"].get(stem)
        if e is None or e.get("sig") != _signature(image, boxes, RAW / image["filename"]):
            outdated += 1
            continue
        if (any(not (PLATE_DIR / r).exists() for r in e.get("plate_files", [])) or
                any(not (OCR_DIR / r).exists() for r in e.get("ocr_files", []))):
            missing += 1
    extra = sum(1 for stem in state["images"] if stem not in expected)

    def count(d: Path, exts=None) -> int:
        return sum(1 for p in d.iterdir()
                   if p.is_file() and not p.name.startswith(".")
                   and (exts is None or p.suffix.lower() in exts)) if d.is_dir() else 0
    folds: Dict[str, int] = {}
    for stem in state["images"]:
        sp = splits.role_of(state["folds"].get(stem, 0))
        folds[sp] = folds.get(sp, 0) + 1
    return {"db_labeled": len(expected), "synced": len(state["images"]),
            "plate_images": count(PLATE_DIR / "images", {".jpg", ".jpeg", ".png"}),
            "plate_labels": count(PLATE_DIR / "labels", {".txt"}),
            "ocr_plates": count(OCR_DIR / "plates", {".png"}),
            "chars24": count(OCR_DIR / "chars24", {".png"}),
            "bad_boxes": sum(len(e.get("bad", [])) for e in state["images"].values()),
            "split": folds, "updated": state.get("updated"),
            "last_error": state.get("last_error"),
            "missing_files": missing, "outdated": outdated, "extra": extra,
            "in_sync": not (missing or outdated or extra),
            "where": str(DATA_ROOT)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--full", action="store_true", help="ghi lại toàn bộ")
    ap.add_argument("--status", action="store_true", help="chỉ in trạng thái")
    args = ap.parse_args()
    if not args.status:
        print("reconcile:", json.dumps(reconcile(full=args.full), ensure_ascii=False))
    print("status   :", json.dumps(status(), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
