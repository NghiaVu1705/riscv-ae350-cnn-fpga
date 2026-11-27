# -*- coding: utf-8 -*-
"""Dựng video hướng dẫn: khung hình thật (record.js) + chú thích/nhấn mạnh/con trỏ + giọng đọc Linh (say) -> MP4."""
import json, math, re, subprocess, sys, wave
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

sys.path.insert(0, "/tmp/video_build")
from storyboard import STORY, tts_text

W, H, FPS = 1920, 1080, 10
BASE = Path("/tmp/video_build"); AUDIO = BASE / "audio"; AUDIO.mkdir(exist_ok=True)
REAL = Path("/Users/m1/Documents/VKU/Python_ES/Final_Project/Data/Data_PreProcess")
FONT = "/System/Library/Fonts/Supplemental/Arial.ttf"; FONTB = "/System/Library/Fonts/Supplemental/Arial Bold.ttf"
BG, BG2, ACC, GREEN, WARN, BAD, TX, TX2 = (14, 17, 22), (21, 26, 33), (76, 194, 255), (53, 180, 95), (255, 184, 77), (255, 107, 107), (221, 228, 238), (147, 161, 181)
HEX = lambda h: tuple(int(h.lstrip('#')[i:i + 2], 16) for i in (0, 2, 4))


def font(size, bold=False):
    return ImageFont.truetype(FONTB if bold else FONT, size)


# ------------------------------------------------------------------ giọng đọc ----
def split_sentences(text):
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]


def wav_dur(p):
    with wave.open(str(p)) as w:
        return w.getnframes() / w.getframerate()


def synth_all():
    info = {}
    for b in STORY:
        lst = []
        for i, s in enumerate(split_sentences(b["text"])):
            wav = AUDIO / f"{b['id']}_{i}.wav"
            if not wav.exists():
                aiff = AUDIO / f"{b['id']}_{i}.aiff"
                subprocess.run(["say", "-v", "Linh", "-r", "168", "-o", str(aiff), tts_text(s)], check=True)
                subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(aiff), "-ar", "44100", "-ac", "1",
                                "-sample_fmt", "s16", str(wav)], check=True)
            lst.append((wav, wav_dur(wav), s))
        info[b["id"]] = lst
    return info


# ------------------------------------------------------------------- vẽ phụ trợ ----
def rgba(c, a=255):
    return (c[0], c[1], c[2], int(a))


def wrap(draw, text, fnt, maxw):
    lines = []
    for para in text.split("\n"):
        cur = ""
        for w in para.split(" "):
            t = (cur + " " + w).strip()
            if draw.textlength(t, font=fnt) <= maxw or not cur:
                cur = t
            else:
                lines.append(cur); cur = w
        lines.append(cur)
    return lines


def caption(layer, text):
    d = ImageDraw.Draw(layer)
    f = font(40, True)
    lines = wrap(d, text, f, 1640)[:3]
    lh = 52; hbox = lh * len(lines) + 30
    y0 = H - hbox - 34
    d.rounded_rectangle([110, y0, W - 110, y0 + hbox], 18, fill=rgba((8, 10, 14), 215))
    for i, ln in enumerate(lines):
        w = d.textlength(ln, font=f)
        d.text(((W - w) / 2, y0 + 15 + i * lh), ln, font=f, fill=rgba((255, 255, 255)))


def badge(layer, k, n, title):
    d = ImageDraw.Draw(layer)
    t = f"BƯỚC {k}/{n}  ·  {title}"
    f = font(30, True); w = d.textlength(t, font=f)
    x0 = 940; d.rounded_rectangle([x0, 14, x0 + w + 44, 56], 21, fill=rgba(ACC, 235))
    d.text((x0 + 22, 18), t, font=f, fill=rgba((8, 20, 30)))


def pill(d, x, y, text, color, fnt=None, above=True):
    fnt = fnt or font(28, True)
    w = d.textlength(text, font=fnt)
    y0 = y - 44 if above else y + 6
    d.rounded_rectangle([x, y0, x + w + 24, y0 + 38], 12, fill=rgba(color, 245))
    d.text((x + 12, y0 + 3), text, font=fnt, fill=rgba((10, 12, 16)))


def note(layer, nt):
    if not nt: return
    d = ImageDraw.Draw(layer)
    col = HEX(nt["color"]) if nt.get("color") else WARN
    f = font(44, True)
    lines = wrap(d, nt["text"], f, 1500)
    lh = 60; wbox = max(d.textlength(l, font=f) for l in lines) + 70; hbox = lh * len(lines) + 40
    x0 = (W - wbox) / 2
    y0 = 92 if nt.get("pos") == "top" else (H - hbox) / 2 - 40
    d.rounded_rectangle([x0, y0, x0 + wbox, y0 + hbox], 22, fill=rgba((10, 13, 18), 232), outline=rgba(col), width=5)
    for i, ln in enumerate(lines):
        d.text((x0 + 35, y0 + 18 + i * lh), ln, font=f, fill=rgba((255, 255, 255)) if i or len(lines) == 1 else rgba(col))


def cursor(layer, x, y, click):
    d = ImageDraw.Draw(layer)
    if click:
        d.ellipse([x - 30, y - 30, x + 30, y + 30], outline=rgba(WARN), width=6)
    pts = [(x, y), (x, y + 38), (x + 10, y + 29), (x + 18, y + 46), (x + 26, y + 42), (x + 18, y + 26), (x + 31, y + 26)]
    d.polygon(pts, fill=rgba((255, 255, 255)), outline=rgba((0, 0, 0)))


# ------------------------------------------------------------- khung hình thật ----
def live_frame(fm, meta, t, cap, step):
    img = cv2.imread(fm["file"])
    dsf = meta["DSF"]
    z = fm.get("zoom")
    if z:
        zx, zy, zw, zh = [v * dsf for v in z]
        x0, y0 = int(round(zx)), int(round(zy)); x1, y1 = int(round(zx + zw)), int(round(zy + zh))
        crop = img[max(0, y0):y1, max(0, x0):x1]
        img = cv2.resize(crop, (W, H), interpolation=cv2.INTER_CUBIC)
        s = W / zw; tx = lambda x: (x * dsf - zx) * s; ty = lambda y: (y * dsf - zy) * s; sc = s
    else:
        tx = lambda x: x * dsf; ty = lambda y: y * dsf; sc = dsf
    if img.shape[:2] != (H, W):                       # ảnh chụp có thể lệch 1 điểm ảnh do hệ số tỉ lệ lẻ
        img = cv2.resize(img, (W, H), interpolation=cv2.INTER_AREA)
    base = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)).convert("RGBA")
    layer = Image.new("RGBA", (W, H), (0, 0, 0, 0)); d = ImageDraw.Draw(layer)
    pulse = 0.72 + 0.28 * math.sin(2 * math.pi * 1.4 * t)
    for hl in fm.get("hl") or []:
        x, y, w, h = hl["rect"]; col = HEX(hl["color"])
        X0, Y0, X1, Y1 = tx(x), ty(y), tx(x + w), ty(y + h)
        d.rounded_rectangle([X0, Y0, X1, Y1], 10, outline=rgba(col, 255 * pulse), width=max(3, int(round(4 * min(sc, 2)))))
        if hl.get("text"):
            above = Y0 > 70
            pill(d, max(8, min(X0, W - 520)), Y0 if above else Y1, hl["text"], col, above=above)
    note(layer, fm.get("note"))
    if fm.get("mouse"):
        cursor(layer, tx(fm["mouse"][0]), ty(fm["mouse"][1]), fm.get("click"))
    if step: badge(layer, *step)
    caption(layer, cap)
    return cv2.cvtColor(np.asarray(Image.alpha_composite(base, layer).convert("RGB")), cv2.COLOR_RGB2BGR)


# ------------------------------------------------------------------------ thẻ ----
def canvas():
    im = Image.new("RGB", (W, H), BG); d = ImageDraw.Draw(im)
    for y in range(0, H, 4):                                   # nền chuyển sắc nhẹ
        c = int(14 + 14 * y / H); d.rectangle([0, y, W, y + 4], fill=(c, c + 3, c + 8))
    return im, d


def plate(d, x, y, w, h, lines, boxes=True):
    d.rounded_rectangle([x, y, x + w, y + h], 18, fill=(246, 246, 242), outline=(30, 30, 30), width=5)
    ys = [y + h * 0.20, y + h * 0.58] if len(lines) == 2 else [y + h * 0.30]
    sz = [int(h * 0.30), int(h * 0.26)] if len(lines) == 2 else [int(h * 0.36)]
    for ln, yy, s in zip(lines, ys, sz):
        while d.textlength(ln, font=font(s, True)) > w * 0.78 and s > 20:   # chữ luôn nằm gọn trong biển
            s -= 4
        f = font(s, True); tw = d.textlength(ln, font=f)
        d.text((x + (w - tw) / 2, yy), ln, font=f, fill=(20, 20, 20))
        if boxes:
            d.rectangle([x + (w - tw) / 2 - 12, yy - 2, x + (w + tw) / 2 + 12, yy + s * 1.05], outline=WARN, width=5)


def slide_title():
    im, d = canvas()
    d.text((140, 250), "ĐỒ ÁN  ·  NHẬN DẠNG BIỂN SỐ XE ĐỒ CHƠI", font=font(34, True), fill=ACC)
    d.text((140, 330), "Hướng dẫn gán nhãn", font=font(104, True), fill=(255, 255, 255))
    d.text((140, 460), "biển số xe", font=font(104, True), fill=(255, 255, 255))
    d.text((140, 660), "Vẽ box  ·  gõ chuỗi ký tự  ·  kiểm tra vạch chia", font=font(46), fill=TX2)
    d.text((140, 740), "Video khoảng 5 phút — làm theo từng bước", font=font(36), fill=TX2)
    plate(d, 1290, 330, 480, 360, ["47A", "544.68"])
    return im


def slide_goal():
    im, d = canvas()
    t = "Mỗi ảnh cần 3 việc"; f = font(86, True); d.text(((W - d.textlength(t, font=f)) / 2, 90), t, font=f, fill=(255, 255, 255))
    items = [("1", "VẼ BOX", "một box ôm sát\nmỗi dòng chữ của biển", WARN),
             ("2", "GÕ CHUỖI", "chữ in hoa + số,\nbỏ dấu  -  và  .", ACC),
             ("3", "KIỂM TRA VẠCH", "mỗi ký tự nằm gọn\ntrong một ô", GREEN)]
    for i, (n, h1, body, col) in enumerate(items):
        x = 120 + i * 590
        d.rounded_rectangle([x, 270, x + 540, 770], 28, fill=BG2, outline=col, width=5)
        d.ellipse([x + 40, 310, x + 130, 400], fill=col); d.text((x + 68, 318), n, font=font(70, True), fill=(10, 14, 18))
        d.text((x + 160, 335), h1, font=font(46, True), fill=col)
        for k, ln in enumerate(body.split("\n")):
            d.text((x + 44, 470 + k * 64), ln, font=font(44), fill=TX)
    t2 = "Dữ liệu này dạy 2 mạng:   PlateNet-T (tìm biển)   ·   CharNet-T (đọc ký tự)"; f2 = font(38)
    w2 = d.textlength(t2, font=f2); d.rounded_rectangle([(W - w2) / 2 - 30, 840, (W + w2) / 2 + 30, 910], 20, fill=BG2)
    d.text(((W - w2) / 2, 853), t2, font=f2, fill=TX2)
    return im


def real_crop(idx, region, width):
    with Image.open(REAL / f"{idx}.jpg") as im:
        im = ImageOps.exif_transpose(im).convert("RGB")
    Wi, Hi = im.size; u0, v0, u1, v1 = region
    c = im.crop((int(u0 * Wi), int(v0 * Hi), int(u1 * Wi), int(v1 * Hi)))
    s = width / c.width
    return c.resize((width, int(c.height * s)), Image.LANCZOS)


def draw_box_on(crop, region, box, color, label):
    u0, v0, u1, v1 = region; w, h = crop.size
    d = ImageDraw.Draw(crop)
    xs = [(box[0] - u0) / (u1 - u0) * w, (box[2] - u0) / (u1 - u0) * w]; ys = [(box[1] - v0) / (v1 - v0) * h, (box[3] - v0) / (v1 - v0) * h]
    d.rectangle([xs[0], ys[0], xs[1], ys[1]], outline=color, width=6)


def slide_compare():
    im, d = canvas()
    f = font(54, True)
    d.text((150, 66), "SAI: box quá rộng", font=f, fill=BAD); d.text((1030, 66), "ĐÚNG: ôm sát dòng chữ", font=f, fill=GREEN)
    r1 = (0.34, 0.53, 0.73, 0.66)                          # biển 1 dòng (có cản xe)
    for col, box, x in ((BAD, (0.352, 0.545, 0.712, 0.652), 110), (GREEN, (0.406, 0.572, 0.664, 0.616), 1000)):
        c = real_crop(72, r1, 720); draw_box_on(c, r1, box, col, ""); im.paste(c, (x, 140))
    r2 = (0.38, 0.435, 0.58, 0.535)                        # biển 2 dòng (dòng trên)
    for col, box, x in ((BAD, (0.435, 0.450, 0.517, 0.505), 110), (GREEN, (0.435, 0.450, 0.517, 0.484), 1000)):
        c = real_crop(36, r2, 440); draw_box_on(c, r2, box, col, ""); im.paste(c, (x + 140, 520))
    d.text((120, 466), "lẫn vệt đen của cản xe", font=font(34), fill=BAD)
    d.text((1010, 466), "chỉ dòng chữ + lề rất nhỏ", font=font(34), fill=GREEN)
    d.text((120, 835), "lẫn chữ của dòng dưới", font=font(34), fill=BAD)
    d.text((1010, 835), "dòng trên dừng trước dòng dưới", font=font(34), fill=GREEN)
    return im


def slide_tips():
    im, d = canvas()
    t = "Lưu ý cuối"; f = font(86, True); d.text(((W - d.textlength(t, font=f)) / 2, 80), t, font=f, fill=(255, 255, 255))
    rows = [("Ảnh có biểu tượng ổ khoá là của người khác — đừng sửa", ACC),
            ("Lỡ đóng tab: box đã vẽ vẫn được giữ; sau 30 phút ảnh về hàng chờ", ACC),
            ("Xem tiến độ của mình ở trang Thống kê", GREEN),
            ("Không cần chia việc: mỗi người cứ lấy ảnh kế tiếp, hệ thống không giao trùng", GREEN),
            ("KHÔNG bấm nút Xoá ở trang Kiểm tra — chỉ người phụ trách xoá ảnh", BAD)]
    for i, (txt, col) in enumerate(rows):
        y = 250 + i * 135
        d.rounded_rectangle([160, y, W - 160, y + 100], 22, fill=BG2, outline=col, width=4)
        d.ellipse([190, y + 28, 234, y + 72], fill=col)
        d.text((270, y + 26), txt, font=font(42, i == 4), fill=TX if i < 4 else (255, 190, 190))
    return im


def slide_outro():
    im, d = canvas()
    d.text((140, 330), "Cảm ơn bạn!", font=font(130, True), fill=(255, 255, 255))
    d.text((140, 520), "Gặp lỗi hoặc ảnh khó — nhắn cho người phụ trách.", font=font(44), fill=TX2)
    d.text((140, 600), "Chúc bạn gán nhãn thuận lợi.", font=font(48), fill=GREEN)
    plate(d, 1300, 380, 520, 210, ["59C-123.45"], boxes=True)
    return im


SLIDES = dict(title=slide_title, goal=slide_goal, compare=slide_compare, tips=slide_tips, outro=slide_outro)


def slide_frame(sid, cap, step):
    im = SLIDES[sid]().convert("RGBA")
    layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    if step: badge(layer, *step)
    caption(layer, cap)
    return cv2.cvtColor(np.asarray(Image.alpha_composite(im, layer).convert("RGB")), cv2.COLOR_RGB2BGR)


# ------------------------------------------------------------------------ dựng ----
def main():
    sheet = "--sheet" in sys.argv
    meta = json.load(open(BASE / "frames.json")); man = meta["manifest"]
    audio = synth_all()
    steps = []
    for b in STORY:
        if b.get("step") and b["step"] not in steps: steps.append(b["step"])
    LEAD, GAP, TAIL = 0.30, 0.20, 0.45
    plan = []; t_cursor = 0.0
    for b in STORY:
        sents = audio[b["id"]]
        T_audio = sum(d for _, d, _ in sents) + GAP * (len(sents) - 1)
        n_live = len(man.get(b["id"], [])) if b["kind"] == "live" else 1
        n_out = max(int(math.ceil((LEAD + T_audio + TAIL) * FPS)), n_live)
        plan.append(dict(b=b, sents=sents, n_out=n_out, t0=t_cursor, n_live=n_live))
        t_cursor += n_out / FPS
    total = t_cursor
    print(f"tổng thời lượng {total:.1f}s ({int(total // 60)}:{int(total % 60):02d}), {int(total * FPS)} khung")
    # ---- âm thanh ----
    sr = 44100; track = np.zeros(int(total * sr) + sr, np.int16)
    for p in plan:
        t = p["t0"] + LEAD
        for wav, dur, _ in p["sents"]:
            with wave.open(str(wav)) as w:
                a = np.frombuffer(w.readframes(w.getnframes()), np.int16)
            i0 = int(t * sr); track[i0:i0 + len(a)] = np.clip(track[i0:i0 + len(a)].astype(np.int32) + a, -32768, 32767).astype(np.int16)
            t += dur + GAP
    with wave.open(str(BASE / "narration.wav"), "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(sr); w.writeframes(track.tobytes())
    # ---- hình ----
    out = BASE / ("preview_sheet.jpg" if sheet else "video_silent.mp4")
    proc = None
    if not sheet:
        proc = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
                                 "-c:v", "libx264", "-preset", "medium", "-crf", "24", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out)], stdin=subprocess.PIPE)
    thumbs = []
    for p in plan:
        b = p["b"]; step = (steps.index(b["step"]) + 1, len(steps), b["step"]) if b.get("step") else None
        starts = []; t = LEAD
        for _, d_, s in p["sents"]:
            starts.append((t, t + d_ + GAP, s)); t += d_ + GAP
        for i in range(p["n_out"]):
            ti = i / FPS
            cap = next((s for a, bnd, s in starts if a <= ti < bnd), starts[-1][2] if ti >= starts[-1][0] else "")
            if b["kind"] == "live":
                fm = man[b["id"]][min(i, p["n_live"] - 1)]
                fr = live_frame(fm, meta, ti, cap, step)
            else:
                fr = slide_frame(b["slide"], cap, step)
            if sheet:
                if i == p["n_out"] // 2: thumbs.append(cv2.resize(fr, (640, 360), interpolation=cv2.INTER_AREA))
            else:
                proc.stdin.write(fr.tobytes())
        print(f"  {b['id']:9s} {p['n_out'] / FPS:5.1f}s  ({p['n_live']} khung quay)", flush=True)
    if sheet:
        while len(thumbs) % 4: thumbs.append(np.zeros_like(thumbs[0]))
        cv2.imwrite(str(out), np.vstack([np.hstack(thumbs[i:i + 4]) for i in range(0, len(thumbs), 4)]), [cv2.IMWRITE_JPEG_QUALITY, 88])
        print("sheet:", out); return
    proc.stdin.close(); proc.wait()
    final = BASE / "huong_dan_gan_nhan.mp4"
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(out), "-i", str(BASE / "narration.wav"), "-c:v", "copy",
                    "-c:a", "aac", "-b:a", "128k", "-shortest", "-movflags", "+faststart", str(final)], check=True)
    print("XONG:", final, f"{final.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
