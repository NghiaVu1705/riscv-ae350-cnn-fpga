"""SQLite helpers cho web gán nhãn."""
import os
import sqlite3
from pathlib import Path

BASE = Path(__file__).resolve().parent
# LPR_SANDBOX=<thư mục tạm>: dùng cho test — DB, ảnh và Data/ đều nằm trong thư mục
# đó, TUYỆT ĐỐI không đụng dữ liệu thật (smoke_test.py tự đặt biến này).
_SANDBOX = os.environ.get("LPR_SANDBOX")
if _SANDBOX:
    DATA = Path(_SANDBOX).resolve() / "labeling_data"
    PROJECT = Path(_SANDBOX).resolve() / "project"
else:
    DATA = BASE / "data"
    PROJECT = BASE.parents[1]   # .../Final_Project
RAW = DATA / "raw"          # ảnh gốc (sync Drive / upload)
DISPLAY = DATA / "display"  # bản co giãn ≤1600px dùng cho canvas
CROPS = DATA / "crops"      # crop biển số (PNG gốc độ phân giải)
EXPORTS = DATA / "exports"  # zip xuất về
TRASH = DATA / "_trash"     # ảnh đã xoá
DB_PATH = DATA / "labeling.db"

KHOA_PHUT = 30              # giữ khoá tối đa 30 phút (tự refresh)
LOCK_EXP = KHOA_PHUT * 60

SCHEMA = """
CREATE TABLE IF NOT EXISTS images(
  id          INTEGER PRIMARY KEY AUTOINCREMENT,
  filename    TEXT UNIQUE NOT NULL,     -- tương đối với data/raw
  width       INTEGER, height INTEGER,  -- kích thước SAU khi bù EXIF
  source      TEXT,                     -- drive|upload|sample
  status      TEXT DEFAULT 'pending',   -- pending|in_progress|labeled|skipped
  locked_by   TEXT, locked_at REAL,
  submitted_by TEXT, submitted_at TEXT,
  reason      TEXT,
  created_at  TEXT DEFAULT (datetime('now','localtime'))
);
CREATE TABLE IF NOT EXISTS boxes(
  id         INTEGER PRIMARY KEY AUTOINCREMENT,
  image_id   INTEGER NOT NULL REFERENCES images(id) ON DELETE CASCADE,
  cx REAL, cy REAL, w REAL, h REAL,    -- chuẩn hoá 0..1 (YOLO uy tâm)
  crop_file  TEXT,                     -- tên file trong data/crops
  text       TEXT,                     -- chuỗi như gõ (có thể có - . )
  text_clean TEXT,                     -- CHỮ/SỐ hoa sạch -> nhãn CharNet
  splits     TEXT,                     -- JSON [0, b1, ... ,1] vạch tách ký tự
  labeled_by TEXT,
  updated_at TEXT
);
CREATE TABLE IF NOT EXISTS settings(
  k TEXT PRIMARY KEY, v TEXT
);
CREATE INDEX IF NOT EXISTS idx_images_status ON images(status);
CREATE INDEX IF NOT EXISTS idx_boxes_image ON boxes(image_id);
"""


def connect() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH, timeout=20)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys=ON")
    return conn


def init_db() -> None:
    for d in (DATA, RAW, DISPLAY, CROPS, EXPORTS, TRASH):
        d.mkdir(parents=True, exist_ok=True)
    conn = connect()
    conn.executescript(SCHEMA)
    conn.execute("PRAGMA journal_mode=WAL")
    conn.commit()
    conn.close()


def get_setting(key: str, default=None):
    conn = connect()
    row = conn.execute("SELECT v FROM settings WHERE k=?", (key,)).fetchone()
    conn.close()
    return row["v"] if row else default


def set_setting(key: str, value: str) -> None:
    conn = connect()
    conn.execute(
        "INSERT INTO settings(k,v) VALUES(?,?) "
        "ON CONFLICT(k) DO UPDATE SET v=excluded.v", (key, value))
    conn.commit()
    conn.close()
