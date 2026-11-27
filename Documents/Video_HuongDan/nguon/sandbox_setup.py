"""Sandbox cho quay video: 3 ảnh THẬT chưa gán; DB tách biệt hoàn toàn (LPR_SANDBOX)."""
import os, sys, shutil, pathlib
SB = "/tmp/lpr_video_sandbox"
shutil.rmtree(SB, ignore_errors=True); os.makedirs(SB)
os.environ["LPR_SANDBOX"] = SB
sys.path.insert(0, "/Users/m1/Documents/VKU/Python_ES/Final_Project/Software/Labeling")
import db, imutil; db.init_db()
REAL = pathlib.Path("/Users/m1/Documents/VKU/Python_ES/Final_Project/Data/Data_PreProcess")
conn = db.connect()
for idx in (72, 36, 126):                      # id 1, 2, 3
    fn = f"{idx}.jpg"; shutil.copyfile(REAL / fn, db.RAW / fn)
    w, h = imutil.image_dims(db.RAW / fn)
    conn.execute("INSERT INTO images(filename,width,height,source) VALUES(?,?,?,?)", (fn, w, h, "video-demo"))
conn.commit(); conn.close(); print("sandbox ready")
