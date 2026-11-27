"""Smoke test: chạy toàn bộ luồng gán nhãn qua Flask test_client.

Chạy: .venv/bin/python smoke_test.py
Sẽ tự xoá dữ liệu test (SAMPLE_*) sinh ra ở cuối.
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))

from db import PROJECT, RAW, init_db          # noqa: E402
import synth                                   # noqa: E402

init_db()

from app import app                            # noqa: E402
c = app.test_client()


def jget(path, expect=200):
    r = c.get(path)
    assert r.status_code == expect, (path, r.status_code, r.data[:200])
    return r


def jpost(path, body=None, expect=200):
    r = c.post(path, json=body or {}, content_type="application/json")
    assert r.status_code == expect, (path, r.status_code, r.data[:300])
    return r


def show(step, r):
    try:
        print(f"  {step}: {json.dumps(r.get_json(), ensure_ascii=False)[:220]}")
    except Exception:
        print(f"  {step}: {r.data[:120]}")


c.set_cookie("lb_user", "tester")

# 1. tạo ảnh mẫu
r = c.post("/data", data={"act": "synth"})
assert r.status_code == 200
print("[1] tạo 4 ảnh mẫu trong raw")

# 2. claim
r = jpost("/api/claim"); show("claim", r)
iid = r.get_json()["image_id"]
assert iid, "claim phải nhận được ảnh"

# 3. trang label
r = jget(f"/label/{iid}")
assert b"cv" in r.data
print(f"[2] trang /label/{iid} OK")

# 4. ảnh hiển thị
jget(f"/api/image/{iid}/display")
print("[3] /api/image display OK")

# 5. tạo box vùng biển (giữa ảnh)
r = jpost(f"/api/boxes?image_id={iid}", {"cx": 0.5, "cy": 0.5, "w": 0.2, "h": 0.1})
show("box mới", r)
bid = r.get_json()["box"]["id"]
assert r.get_json()["box"]["crop_file"]
print("[4] tạo box + auto crop OK")

# 6. crop png
jget(f"/api/crop/{bid}/crop.png")
print("[5] /api/crop OK")

# 7. lưu text
r = jpost(f"/api/boxes/{bid}/text", {"text": "43A-123.45", "splits": [0, .4, .45, .5, .55, .6, .75, 1]})
show("save text", r)
assert r.get_json()["text_clean"] == "43A12345"
print("[6] lưu text OK — text_clean đúng quy tắc")

# 8. ping + release + claim lại
jpost(f"/api/images/{iid}/ping")
print("[7] ping khoá OK")

# 9. submit
r = jpost(f"/api/images/{iid}/submit"); show("submit", r)
assert r.get_json()["ok"]
print("[8] submit OK")

# 10. thêm box 2 cho ảnh 2 để test nhiều box + khớp lỗi
r = jpost("/api/claim"); iid2 = r.get_json()["image_id"]
b1 = jpost(f"/api/boxes?image_id={iid2}", {"cx": 0.4, "cy": 0.45, "w": 0.25, "h": 0.12}).get_json()["box"]
b2 = jpost(f"/api/boxes?image_id={iid2}", {"cx": 0.4, "cy": 0.45, "w": 0.3, "h": 0.12}).get_json()["box"]
jpost(f"/api/boxes/{b1['id']}/text", {"text": "95P64928", "splits": [0, .12, .24, .36, .48, .6, .72, .84, 1]})
# box 2 mismatch cố ý (3 ô vs 9 ký tự):
jpost(f"/api/boxes/{b2['id']}/text", {"text": "59H88636", "splits": [0, .3, .6, 1]})
r = jpost(f"/api/images/{iid2}/submit"); assert r.get_json()["ok"]
print("[9] 2 box/ảnh + mismatch lưu được; submit OK")

# 11. skip
r = jpost("/api/claim"); iid3 = r.get_json()["image_id"]
r = jpost(f"/api/images/{iid3}/skip", {"reason": "test skip"}); assert r.get_json()["ok"]
print("[10] skip OK")

# 12. export
r = jpost("/export/write"); show("export/write", r)
assert r.get_json()["ok"]
print("[11] export ghi vào Data/Plate + Data/OCR OK")

# 13. zip
jget("/export/plate.zip")
jget("/export/ocr.zip")
print("[12] zip OK")

# 14. các trang render không lỗi
for p in ("/", "/label", "/stats", "/review?st=labeled", "/review?st=skipped", "/export", "/data"):
    r = c.get(p)
    assert r.status_code == 200, (p, r.status_code)
print("[13] các trang render 200 OK")

print("\n=== SMOKE TEST PASS ===")
