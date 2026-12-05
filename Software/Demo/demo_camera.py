#!/usr/bin/env python3
"""demo_camera.py — Software 2: MacBook Live Camera LPR Demo App.

Real-time Vietnamese License Plate Detection & Recognition using MacBook's camera
with PlateNet-T+ & PlateOCR_CTC (INT8 FPGA Bit-Exact or FP32 PyTorch):

  1. Native macOS Desktop Window (Default — OpenCV Cocoa + AVFoundation @ 1280x720):
       Software/Dataset/.venv/bin/python Software/Demo/demo_camera.py
     Controls:
       [M] Switch INT8 FPGA Bit-Exact <-> FP32 PyTorch
       [+]/[-] Adjust detection confidence threshold
       [V] Toggle temporal majority-vote stabilizer
       [F] Toggle mirror display (inference always runs un-mirrored so text is upright)
       [C] Switch camera index (0 -> 1 -> 2, e.g. MacBook FaceTime / Continuity Cam)
       [SPACE] Freeze / Unfreeze frame
       [S] Save annotated snapshot + cropped plate into Software/Demo/captures/
       [Q] / [ESC] Quit

  2. Browser Live Camera Mode (zero Terminal permission friction, Chrome/Safari getUserMedia):
       Software/Dataset/.venv/bin/python Software/Demo/demo_camera.py --web
"""
from __future__ import annotations

import argparse
import base64
import json
import sys
import threading
import time
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Dict, Optional, Tuple
from urllib.parse import urlparse

import cv2
import numpy as np

DEMO_DIR = Path(__file__).resolve().parent
CAPTURES_DIR = DEMO_DIR / "captures"
if str(DEMO_DIR) not in sys.path:
    sys.path.insert(0, str(DEMO_DIR))

from lpr_engine import (  # noqa: E402
    InferenceResult,
    LPREngine,
    PlateDetection,
    PlateStabilizer,
    draw_detections,
)


def _bgr_to_data_url(bgr: np.ndarray, ext: str = ".png") -> str:
    ok, buf = cv2.imencode(ext, bgr)
    if not ok:
        return ""
    mime = "image/png" if ext == ".png" else "image/jpeg"
    return f"data:{mime};base64," + base64.b64encode(buf.tobytes()).decode("ascii")


def _draw_camera_overlay(
    frame_bgr: np.ndarray,
    res: Optional[InferenceResult],
    fps: float,
    backend: str,
    conf_thr: float,
    stabilizer: PlateStabilizer,
    use_stab: bool,
    stable_pair: Optional[Tuple[str, float]],
    mirror_display: bool,
    frozen: bool,
    cam_idx: int,
    save_toast_until: float,
) -> np.ndarray:
    """Compose sleek native HUD + PiP plate crop card + history on the camera frame."""
    h, w = frame_bgr.shape[:2]

    if mirror_display:
        vis = cv2.flip(frame_bgr, 1)
        # Mirror box coordinates onto flipped frame so labels remain upright
        if res is not None:
            mirrored_dets = []
            for d in res.detections:
                x0, y0, x1, y1 = d.box_xyxy
                mirrored_dets.append(
                    PlateDetection(
                        box_xyxy=(w - 1 - x1, y0, w - 1 - x0, y1),
                        det_score=d.det_score,
                        raw_text=d.raw_text,
                        formatted_text=d.formatted_text,
                        ocr_conf=d.ocr_conf,
                        crop_bgr=d.crop_bgr,
                        ocr_input_u8=d.ocr_input_u8,
                    )
                )
            draw_res = InferenceResult(
                backend=res.backend,
                det_ms=res.det_ms,
                ocr_ms=res.ocr_ms,
                total_ms=res.total_ms,
                image_w=res.image_w,
                image_h=res.image_h,
                conf_thr=res.conf_thr,
                nms_iou=res.nms_iou,
                direct_ocr=res.direct_ocr,
                detections=mirrored_dets,
            )
        else:
            draw_res = None
    else:
        vis = frame_bgr.copy()
        draw_res = res

    stab_txt = stable_pair[0] if (use_stab and stable_pair is not None) else None
    extra = f"FPS {fps:.1f}  |  Thr {conf_thr:.2f}  |  Cam#{cam_idx}  |  Vote {'ON' if use_stab else 'OFF'}"
    if frozen:
        extra += "  |  FROZEN"

    if draw_res is not None:
        vis = draw_detections(vis, draw_res, show_hud=True, hud_extra=extra, stabilized_text=stab_txt)
    else:
        # Minimal top bar while first frame warms up
        bar = vis[0:40, 0:w]
        cv2.addWeighted(np.full_like(bar, (15, 20, 26)), 0.80, bar, 0.20, 0, bar)
        cv2.putText(
            vis,
            f"LPR MacBook Camera Demo  |  Warming up ({backend.upper()})...",
            (14, 27),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.58,
            (130, 245, 175),
            1,
            cv2.LINE_AA,
        )

    # Top-right Picture-in-Picture (PiP) card: magnified plate crop + plaque + history
    panel_w = min(310, max(230, w // 4))
    has_det = bool(res is not None and res.detections)
    hist_list = list(stabilizer.history)[:5]
    panel_h = 152 if has_det else 66
    if hist_list:
        panel_h += 28 + len(hist_list) * 24

    px0 = w - panel_w - 14
    py0 = 48
    px1 = w - 14
    py1 = min(h - 44, py0 + panel_h)
    if px0 > 10 and py1 > py0 + 30:
        roi = vis[py0:py1, px0:px1]
        cv2.addWeighted(np.full_like(roi, (14, 20, 28)), 0.84, roi, 0.16, 0, roi)
        cv2.rectangle(vis, (px0, py0), (px1, py1), (56, 90, 120), 1, cv2.LINE_AA)

        cy = py0 + 22
        if has_det and res is not None:
            top = res.detections[0]
            disp = stab_txt or top.formatted_text or top.raw_text or "?"
            # White Vietnamese plate plaque inside PiP
            cv2.rectangle(vis, (px0 + 12, py0 + 10), (px1 - 12, py0 + 54), (245, 248, 252), -1)
            cv2.rectangle(vis, (px0 + 12, py0 + 10), (px1 - 12, py0 + 54), (30, 41, 59), 2, cv2.LINE_AA)
            cv2.putText(
                vis,
                disp,
                (px0 + 22, py0 + 42),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.86,
                (15, 23, 42),
                2,
                cv2.LINE_AA,
            )
            # Magnified crop thumbnail
            crop_w = panel_w - 24
            crop_h = 64
            if py0 + 62 + crop_h < py1:
                crop_resized = cv2.resize(top.crop_bgr, (crop_w, crop_h), interpolation=cv2.INTER_LINEAR)
                vis[py0 + 62 : py0 + 62 + crop_h, px0 + 12 : px0 + 12 + crop_w] = crop_resized
                cv2.rectangle(
                    vis,
                    (px0 + 12, py0 + 62),
                    (px0 + 12 + crop_w, py0 + 62 + crop_h),
                    (72, 232, 118),
                    1,
                )
            cv2.putText(
                vis,
                f"Det {top.det_score*100:.0f}%  |  OCR {top.ocr_conf*100:.0f}%  |  RAW: {top.raw_text}",
                (px0 + 12, py0 + 144),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.44,
                (150, 210, 245),
                1,
                cv2.LINE_AA,
            )
            cy = py0 + 168
        else:
            cv2.putText(
                vis,
                "Scanning for license plate...",
                (px0 + 14, py0 + 36),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.50,
                (148, 168, 192),
                1,
                cv2.LINE_AA,
            )
            cy = py0 + 74

        if hist_list and cy + 16 < py1:
            cv2.line(vis, (px0 + 10, cy - 12), (px1 - 10, cy - 12), (42, 60, 82), 1)
            cv2.putText(
                vis,
                "RECENT PLATES",
                (px0 + 12, cy + 4),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.43,
                (130, 155, 182),
                1,
                cv2.LINE_AA,
            )
            cy += 24
            for t_str, fmt_txt, conf in hist_list:
                if cy > py1 - 6:
                    break
                cv2.putText(
                    vis,
                    f"{t_str}  {fmt_txt}  ({conf*100:.0f}%)",
                    (px0 + 12, cy),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.46,
                    (134, 239, 172),
                    1,
                    cv2.LINE_AA,
                )
                cy += 23

    # Bottom keyboard shortcut bar
    b_h = 32
    bot = vis[h - b_h : h, 0:w]
    if bot.size > 0:
        cv2.addWeighted(np.full_like(bot, (12, 16, 22)), 0.80, bot, 0.20, 0, bot)
    help_line = "[M] INT8/FP32   [+/-] Thr   [V] Stabilizer   [F] Mirror   [C] Switch Cam   [SPACE] Freeze   [S] Save   [Q] Quit"
    cv2.putText(
        vis,
        help_line,
        (14, h - 10),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.46,
        (185, 202, 220),
        1,
        cv2.LINE_AA,
    )

    if time.time() < save_toast_until:
        cv2.rectangle(vis, (14, 50), (320, 84), (20, 83, 45), -1)
        cv2.rectangle(vis, (14, 50), (320, 84), (74, 222, 128), 1)
        cv2.putText(
            vis,
            "Saved snapshot to Software/Demo/captures/",
            (24, 72),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.46,
            (236, 253, 245),
            1,
            cv2.LINE_AA,
        )
    return vis


def run_native_camera(engine: LPREngine, args: argparse.Namespace) -> None:
    """Run native macOS Cocoa + AVFoundation live webcam demo."""
    backend = args.backend
    if backend == "int8" and not engine.has_int8:
        backend = "fp32"
    if backend == "fp32" and not engine.has_fp32:
        backend = "int8"

    conf_thr = engine.det_thr if args.thr is None else float(args.thr)
    cam_idx = args.camera
    mirror_display = args.mirror
    use_stab = True
    frozen = False
    frozen_frame: Optional[np.ndarray] = None
    save_toast_until = 0.0

    def open_cam(idx: int) -> cv2.VideoCapture:
        cap_obj = cv2.VideoCapture(idx, cv2.CAP_AVFOUNDATION)
        if not cap_obj.isOpened():
            cap_obj = cv2.VideoCapture(idx)
        if cap_obj.isOpened():
            cap_obj.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
            cap_obj.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
            cap_obj.set(cv2.CAP_PROP_FPS, 30)
            cap_obj.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        return cap_obj

    cap = open_cam(cam_idx)
    if not cap.isOpened():
        raise SystemExit(
            f"[LPR-CAM] Không mở được camera #{cam_idx} qua AVFoundation!\n"
            "  Nguyên nhân thường gặp trên macOS:\n"
            "    1. Terminal chưa được cấp quyền Camera: vào System Settings -> Privacy & Security -> Camera -> bật Terminal.\n"
            "    2. Hoặc chạy chế độ trình duyệt (tự hỏi quyền Camera ngay trên Chrome/Safari):\n"
            "       ./Software/Demo/run_camera_demo.sh --web"
        )

    # Background inference worker keeps preview silky smooth at 30 FPS
    state_lock = threading.Lock()
    latest_frame: Dict[str, Optional[np.ndarray]] = {"bgr": None}
    latest_result: Dict[str, Optional[InferenceResult]] = {"res": None}
    latest_stable: Dict[str, Optional[Tuple[str, float]]] = {"pair": None}
    cfg = {"backend": backend, "thr": conf_thr, "use_stab": use_stab}
    stabilizer = PlateStabilizer(window=7, min_votes=2)
    stop_evt = threading.Event()

    def worker() -> None:
        while not stop_evt.is_set():
            with state_lock:
                frame = latest_frame["bgr"]
                latest_frame["bgr"] = None
                be = str(cfg["backend"])
                thr = float(cfg["thr"])
                st_on = bool(cfg["use_stab"])
            if frame is None:
                time.sleep(0.005)
                continue
            res = engine.run_image(frame, backend=be, conf_thr=thr, nms_iou=0.45)
            pair = stabilizer.update(res.detections) if st_on else None
            with state_lock:
                latest_result["res"] = res
                latest_stable["pair"] = pair

    t_worker = threading.Thread(target=worker, daemon=True)
    t_worker.start()

    win_name = "LPR MacBook Camera Demo (PlateNet-T+ & PlateOCR_CTC)"
    cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(win_name, 1180, 664)

    print(f"[LPR-CAM] Opened MacBook Camera #{cam_idx} ({args.width}x{args.height}) · backend={backend.upper()}")
    print("[LPR-CAM] Keys: [M] INT8/FP32 | [+/-] Thr | [V] Vote | [F] Mirror | [C] Switch Cam | [SPACE] Freeze | [S] Save | [Q] Quit")

    fps = 30.0
    t_prev = time.perf_counter()
    try:
        while True:
            if not frozen:
                ok, frame = cap.read()
                if not ok or frame is None:
                    time.sleep(0.02)
                    continue
                frozen_frame = frame
            else:
                frame = frozen_frame
                if frame is None:
                    continue

            with state_lock:
                if latest_frame["bgr"] is None:
                    latest_frame["bgr"] = frame.copy()
                cur_res = latest_result["res"]
                cur_pair = latest_stable["pair"]

            t_now = time.perf_counter()
            dt = max(1e-4, t_now - t_prev)
            fps = fps * 0.88 + (1.0 / dt) * 0.12
            t_prev = t_now

            vis = _draw_camera_overlay(
                frame,
                cur_res,
                fps,
                str(cfg["backend"]),
                float(cfg["thr"]),
                stabilizer,
                bool(cfg["use_stab"]),
                cur_pair,
                mirror_display,
                frozen,
                cam_idx,
                save_toast_until,
            )
            cv2.imshow(win_name, vis)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q"), 27):
                break
            elif key in (ord("m"), ord("M")):
                if engine.has_int8 and engine.has_fp32:
                    new_be = "fp32" if cfg["backend"] == "int8" else "int8"
                    with state_lock:
                        cfg["backend"] = new_be
                    stabilizer.reset()
                    print(f"[LPR-CAM] Switched backend -> {new_be.upper()}")
            elif key in (ord("+"), ord("=")):
                with state_lock:
                    cfg["thr"] = min(0.90, round(float(cfg["thr"]) + 0.05, 2))
            elif key in (ord("-"), ord("_")):
                with state_lock:
                    cfg["thr"] = max(0.20, round(float(cfg["thr"]) - 0.05, 2))
            elif key in (ord("v"), ord("V")):
                with state_lock:
                    cfg["use_stab"] = not bool(cfg["use_stab"])
                stabilizer.reset()
            elif key in (ord("f"), ord("F")):
                mirror_display = not mirror_display
            elif key == ord(" "):
                frozen = not frozen
            elif key in (ord("c"), ord("C")):
                next_idx = (cam_idx + 1) % 3
                new_cap = open_cam(next_idx)
                if new_cap.isOpened():
                    cap.release()
                    cap = new_cap
                    cam_idx = next_idx
                    stabilizer.reset()
                    print(f"[LPR-CAM] Switched to Camera #{cam_idx}")
                else:
                    new_cap.release()
                    if cam_idx != 0:
                        new_cap = open_cam(0)
                        if new_cap.isOpened():
                            cap.release()
                            cap = new_cap
                            cam_idx = 0
            elif key in (ord("s"), ord("S")):
                CAPTURES_DIR.mkdir(parents=True, exist_ok=True)
                ts = time.strftime("%Y%m%d_%H%M%S")
                out_p = CAPTURES_DIR / f"cam_{ts}.png"
                cv2.imwrite(str(out_p), vis)
                if cur_res and cur_res.detections:
                    cv2.imwrite(str(CAPTURES_DIR / f"cam_{ts}_plate.png"), cur_res.detections[0].crop_bgr)
                save_toast_until = time.time() + 2.5
                print(f"[LPR-CAM] Saved snapshot -> {out_p}")
    finally:
        stop_evt.set()
        t_worker.join(timeout=1.0)
        cap.release()
        cv2.destroyAllWindows()


WEB_CAM_HTML = r"""<!DOCTYPE html>
<html lang="vi">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>LPR MacBook Live Camera Demo · PlateNet-T+ &amp; PlateOCR_CTC</title>
<style>
  :root {
    --bg: #0a0e14; --panel: #111822; --panel2: #161f2c; --border: #243247;
    --text: #e6edf5; --muted: #8fa3bc; --accent: #22c55e; --cyan: #38bdf8;
    --mono: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
    --sans: -apple-system, BlinkMacSystemFont, "SF Pro Text", "Segoe UI", Roboto, sans-serif;
  }
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body { background: radial-gradient(circle at top left, #102030, var(--bg) 55%); color: var(--text); font-family: var(--sans); min-height: 100vh; }
  header {
    display: flex; align-items: center; justify-content: space-between; padding: 14px 24px;
    border-bottom: 1px solid var(--border); background: rgba(10,14,20,.9);
  }
  .brand { display: flex; align-items: center; gap: 12px; }
  .logo { width: 38px; height: 38px; border-radius: 10px; background: linear-gradient(135deg,#22c55e,#0ea5e9); color: #05110a; font-weight: 800; display: grid; place-items: center; }
  .brand h1 { font-size: 16px; } .brand p { font-size: 12px; color: var(--muted); }
  main { display: grid; grid-template-columns: 1fr 360px; gap: 18px; max-width: 1460px; margin: 0 auto; padding: 18px 24px 32px; }
  @media (max-width: 980px) { main { grid-template-columns: 1fr; } }
  .card { background: var(--panel); border: 1px solid var(--border); border-radius: 14px; padding: 15px; }
  .card + .card { margin-top: 14px; }
  .stage { position: relative; background: #04070b; border: 1px solid var(--border); border-radius: 12px; overflow: hidden; aspect-ratio: 16 / 9; }
  video, canvas#overlay { position: absolute; inset: 0; width: 100%; height: 100%; object-fit: contain; }
  video.mirror { transform: scaleX(-1); }
  .toolbar { display: flex; flex-wrap: wrap; gap: 8px; margin-top: 12px; align-items: center; }
  button {
    border: 1px solid var(--border); background: var(--panel2); color: var(--text);
    padding: 8px 13px; border-radius: 9px; font-size: 12px; font-weight: 600; cursor: pointer;
  }
  button.primary { background: linear-gradient(135deg,#22c55e,#16a34a); color: #041309; border: none; }
  button.active { border-color: var(--accent); color: #86efac; background: rgba(34,197,94,.14); }
  .plaque {
    background: linear-gradient(180deg,#fff,#eef2f7); color: #0f172a; border: 3px solid #1e293b;
    border-radius: 10px; padding: 10px 16px; text-align: center;
    font-family: var(--mono); font-size: 30px; font-weight: 900; letter-spacing: .07em;
  }
  .meta-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 8px; margin-top: 12px; }
  .stat { background: var(--panel2); border: 1px solid var(--border); border-radius: 9px; padding: 8px 10px; }
  .stat span { display: block; font-size: 11px; color: var(--muted); }
  .stat b { font-family: var(--mono); font-size: 17px; color: #4ade80; }
  .crop-box { margin-top: 12px; background: #06090e; border: 1px solid var(--border); border-radius: 10px; padding: 8px; text-align: center; }
  .crop-box img { width: 100%; height: 74px; object-fit: contain; display: block; }
  .hist { margin-top: 10px; max-height: 240px; overflow-y: auto; font-family: var(--mono); font-size: 12px; }
  .hist-row { display: flex; justify-content: space-between; padding: 6px 8px; border-bottom: 1px solid var(--border); }
  .ctrl-row { margin-top: 12px; font-size: 12px; color: var(--muted); }
  input[type=range] { width: 100%; accent-color: var(--accent); }
  select { background: var(--panel2); color: var(--text); border: 1px solid var(--border); border-radius: 8px; padding: 7px 10px; font-size: 12px; }
</style>
</head>
<body>
<header>
  <div class="brand">
    <div class="logo">CAM</div>
    <div>
      <h1>LPR MacBook Live Camera Demo</h1>
      <p>Nhận diện biển số thời gian thực từ Camera MacBook · INT8 FPGA Bit-Exact &amp; FP32 PyTorch</p>
    </div>
  </div>
  <div style="font-family:var(--mono); font-size:12px; color:#86efac;" id="liveStatus">Sẵn sàng</div>
</header>

<main>
  <div class="card">
    <div class="stage">
      <video id="video" autoplay playsinline muted></video>
      <canvas id="overlay"></canvas>
    </div>
    <div class="toolbar">
      <button class="primary" id="startBtn">▶ Bật Camera MacBook</button>
      <button id="pauseBtn" disabled>⏸ Đóng băng</button>
      <button id="snapBtn" disabled>📸 Lưu ảnh</button>
      <button id="mirrorBtn">🪞 Lật gương</button>
      <select id="camSelect"></select>
      <select id="resSelect" title="Độ phân giải camera">
        <option value="1920x1080" selected>1080p Full HD</option>
        <option value="1280x720">720p HD</option>
        <option value="3840x2160">4K / Tối đa</option>
      </select>
      <div style="margin-left:auto; display:flex; gap:6px;">
        <button id="btnInt8" class="active">INT8 FPGA</button>
        <button id="btnFp32">FP32 PyTorch</button>
      </div>
    </div>
  </div>

  <div>
    <div class="card">
      <div style="font-size:11px; text-transform:uppercase; letter-spacing:.08em; color:var(--muted); margin-bottom:10px;">Biển số đang nhận diện</div>
      <div class="plaque" id="bigPlaque">— — —</div>
      <div class="crop-box" id="cropWrap" style="display:none;">
        <img id="cropImg" alt="Plate crop" />
      </div>
      <div class="meta-grid">
        <div class="stat"><span>Tốc độ suy luận</span><b id="stMs">-- ms</b></div>
        <div class="stat"><span>FPS xử lý</span><b id="stFps" style="color:var(--cyan);">--</b></div>
        <div class="stat"><span>Độ tin cậy Det</span><b id="stDet">--</b></div>
        <div class="stat"><span>Độ tin cậy OCR</span><b id="stOcr">--</b></div>
      </div>
      <div class="ctrl-row">
        <div style="display:flex; justify-content:space-between;"><span>Ngưỡng phát hiện (Conf)</span><b id="thrLbl" style="color:var(--text);">0.55</b></div>
        <input type="range" id="thrSlider" min="0.20" max="0.90" step="0.05" value="0.55" />
      </div>
    </div>

    <div class="card">
      <div style="font-size:11px; text-transform:uppercase; letter-spacing:.08em; color:var(--muted);">Lịch sử biển số đã đọc</div>
      <div class="hist" id="histList"><div style="padding:12px 0; color:var(--muted);">Đưa biển số xe vào trước camera...</div></div>
    </div>
  </div>
</main>

<script>
const $ = id => document.getElementById(id);
const video = $("video"), overlay = $("overlay"), ctx = overlay.getContext("2d");
const capCanvas = document.createElement("canvas"), capCtx = capCanvas.getContext("2d");
let stream = null, running = false, paused = false, mirror = false, backend = "int8";
let inflight = false, fpsSmooth = 0, lastT = performance.now();

async function populateCameras() {
  const devs = (await navigator.mediaDevices.enumerateDevices()).filter(d => d.kind === "videoinput");
  $("camSelect").innerHTML = devs.map((d, i) => `<option value="${d.deviceId}">${d.label || 'Camera #' + (i+1)}</option>`).join("");
}

async function startCamera(deviceId = null) {
  if (stream) stream.getTracks().forEach(t => t.stop());
  const [rw, rh] = $("resSelect").value.split("x").map(Number);
  const baseVideo = { width: { ideal: rw }, height: { ideal: rh } };
  const constraints = { video: deviceId ? { ...baseVideo, deviceId: { exact: deviceId } } : baseVideo };
  try {
    stream = await navigator.mediaDevices.getUserMedia(constraints);
    video.srcObject = stream;
    await video.play();
    await populateCameras();
    running = true; paused = false;
    $("startBtn").textContent = "⏹ Tắt Camera";
    $("pauseBtn").disabled = false; $("snapBtn").disabled = false;
    $("liveStatus").textContent = "LIVE · " + video.videoWidth + "×" + video.videoHeight;
    loop();
  } catch (e) {
    alert("Không truy cập được Camera MacBook: " + e.message);
  }
}

function stopCamera() {
  running = false;
  if (stream) { stream.getTracks().forEach(t => t.stop()); stream = null; }
  ctx.clearRect(0, 0, overlay.width, overlay.height);
  $("startBtn").textContent = "▶ Bật Camera MacBook";
  $("pauseBtn").disabled = true; $("snapBtn").disabled = true;
  $("liveStatus").textContent = "Đã dừng";
}

function drawOverlay(dets, stabText) {
  const w = video.videoWidth || 1280, h = video.videoHeight || 720;
  if (overlay.width !== w || overlay.height !== h) { overlay.width = w; overlay.height = h; }
  ctx.clearRect(0, 0, w, h);
  dets.forEach((d, idx) => {
    let [x0, y0, x1, y1] = d.box;
    if (mirror) { const nx0 = w - x1, nx1 = w - x0; x0 = nx0; x1 = nx1; }
    const col = idx === 0 ? "#22c55e" : "#f59e0b";
    ctx.strokeStyle = col; ctx.lineWidth = 3;
    ctx.strokeRect(x0, y0, x1 - x0, y1 - y0);
    const label = `${(idx === 0 && stabText) ? stabText : (d.formatted_text || d.raw_text || "?")}  ${Math.round(d.det_score * 100)}%`;
    ctx.font = "bold 24px ui-monospace, Menlo, monospace";
    const tw = ctx.measureText(label).width + 20;
    const bx = Math.max(4, Math.min(w - tw - 4, x0));
    const by = y0 > 46 ? y0 - 40 : y1 + 8;
    ctx.fillStyle = "rgba(15, 23, 34, 0.88)";
    ctx.fillRect(bx, by, tw, 34);
    ctx.strokeStyle = col; ctx.lineWidth = 1.5;
    ctx.strokeRect(bx, by, tw, 34);
    ctx.fillStyle = "#ecfdf5";
    ctx.fillText(label, bx + 10, by + 25);
  });
}

async function loop() {
  if (!running) return;
  if (!paused && !inflight && video.readyState >= 2) {
    inflight = true;
    const w = video.videoWidth, h = video.videoHeight;
    // Send sharp 1280px-wide JPEG (keeps cropped distant plates crisp for 160x48 OCR!)
    const sw = Math.min(w, 1280), sh = Math.round(sw * h / w);
    capCanvas.width = sw; capCanvas.height = sh;
    capCtx.drawImage(video, 0, 0, sw, sh);
    const jpeg = capCanvas.toDataURL("image/jpeg", 0.88);
    try {
      const resp = await fetch("/api/frame", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ image_b64: jpeg, backend, conf_thr: Number($("thrSlider").value) }),
      });
      const data = await resp.json();
      const now = performance.now();
      fpsSmooth = fpsSmooth ? fpsSmooth * 0.8 + (1000 / Math.max(1, now - lastT)) * 0.2 : 15;
      lastT = now;

      // Rescale boxes back to full video resolution
      const sx = w / sw, sy = h / sh;
      const scaled = data.detections.map(d => ({
        ...d,
        box: [Math.round(d.box[0]*sx), Math.round(d.box[1]*sy), Math.round(d.box[2]*sx), Math.round(d.box[3]*sy)],
      }));
      drawOverlay(scaled, data.stabilized_text);

      $("stMs").textContent = `${data.total_ms.toFixed(1)} ms`;
      $("stFps").textContent = `${fpsSmooth.toFixed(1)} FPS`;
      if (scaled.length) {
        const t = scaled[0];
        $("bigPlaque").textContent = data.stabilized_text || t.formatted_text || t.raw_text || "—";
        $("stDet").textContent = `${(t.det_score*100).toFixed(1)}%`;
        $("stOcr").textContent = `${(t.ocr_conf*100).toFixed(1)}%`;
        if (t.crop_url) { $("cropWrap").style.display = "block"; $("cropImg").src = t.crop_url; }
      }
      if (data.history && data.history.length) {
        $("histList").innerHTML = data.history.map(r =>
          `<div class="hist-row"><span style="color:#86efac;font-weight:700;">${r.plate}</span><span style="color:var(--muted);">${r.time} · ${Math.round(r.conf*100)}%</span></div>`
        ).join("");
      }
    } catch (_) {}
    inflight = false;
  }
  requestAnimationFrame(loop);
}

$("startBtn").addEventListener("click", () => running ? stopCamera() : startCamera($("camSelect").value || null));
$("pauseBtn").addEventListener("click", () => {
  paused = !paused;
  if (paused) video.pause(); else video.play();
  $("pauseBtn").textContent = paused ? "▶ Tiếp tục" : "⏸ Đóng băng";
});
$("mirrorBtn").addEventListener("click", () => {
  mirror = !mirror;
  video.classList.toggle("mirror", mirror);
  $("mirrorBtn").classList.toggle("active", mirror);
});
$("snapBtn").addEventListener("click", () => {
  const c = document.createElement("canvas");
  c.width = video.videoWidth; c.height = video.videoHeight;
  const g = c.getContext("2d");
  if (mirror) { g.translate(c.width, 0); g.scale(-1, 1); }
  g.drawImage(video, 0, 0);
  if (mirror) { g.setTransform(1,0,0,1,0,0); }
  g.drawImage(overlay, 0, 0);
  const a = document.createElement("a");
  a.href = c.toDataURL("image/png");
  a.download = `lpr_macbook_${Date.now()}.png`;
  a.click();
});
$("camSelect").addEventListener("change", () => { if (running) startCamera($("camSelect").value); });
$("resSelect").addEventListener("change", () => { if (running) startCamera($("camSelect").value || null); });
$("btnInt8").addEventListener("click", () => { backend = "int8"; $("btnInt8").classList.add("active"); $("btnFp32").classList.remove("active"); });
$("btnFp32").addEventListener("click", () => { backend = "fp32"; $("btnFp32").classList.add("active"); $("btnInt8").classList.remove("active"); });
$("thrSlider").addEventListener("input", e => $("thrLbl").textContent = Number(e.target.value).toFixed(2));
</script>
</body>
</html>
"""


def run_web_camera(engine: LPREngine, args: argparse.Namespace) -> None:
    """Run Browser-based MacBook Live Camera Demo (getUserMedia -> local Python inference)."""
    stabilizer = PlateStabilizer(window=6, min_votes=2)
    infer_lock = threading.Lock()

    class CamHandler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args) -> None:
            return

        def do_GET(self) -> None:
            if urlparse(self.path).path == "/":
                raw = WEB_CAM_HTML.encode("utf-8")
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
                return
            self.send_error(HTTPStatus.NOT_FOUND)

        def do_POST(self) -> None:
            if urlparse(self.path).path != "/api/frame":
                self.send_error(HTTPStatus.NOT_FOUND)
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(length).decode("utf-8"))
                img_b64 = body.get("image_b64", "")
                if "," in img_b64:
                    img_b64 = img_b64.split(",", 1)[1]
                arr = np.frombuffer(base64.b64decode(img_b64), dtype=np.uint8)
                bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                if bgr is None:
                    self.send_error(HTTPStatus.BAD_REQUEST)
                    return
                backend = body.get("backend", "int8")
                conf_thr = float(body.get("conf_thr", engine.det_thr))
                with infer_lock:
                    res = engine.run_image(bgr, backend=backend, conf_thr=conf_thr, nms_iou=0.45)
                    pair = stabilizer.update(res.detections)
                    hist = [
                        {"time": t, "plate": p, "conf": round(c, 3)} for (t, p, c) in stabilizer.history
                    ]
                dets = []
                for idx, d in enumerate(res.detections):
                    dets.append(
                        {
                            "box": list(d.box_xyxy),
                            "det_score": round(d.det_score, 4),
                            "raw_text": d.raw_text,
                            "formatted_text": d.formatted_text or d.raw_text,
                            "ocr_conf": round(d.ocr_conf, 4),
                            "crop_url": _bgr_to_data_url(d.crop_bgr, ".png") if idx == 0 else "",
                        }
                    )
                payload = json.dumps(
                    {
                        "det_ms": round(res.det_ms, 2),
                        "ocr_ms": round(res.ocr_ms, 2),
                        "total_ms": round(res.total_ms, 2),
                        "stabilized_text": pair[0] if pair else "",
                        "detections": dets,
                        "history": hist,
                    }
                ).encode("utf-8")
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)
            except Exception as exc:
                raw = json.dumps({"error": str(exc)}).encode("utf-8")
                self.send_response(HTTPStatus.INTERNAL_SERVER_ERROR)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

    server = ThreadingHTTPServer((args.host, args.port), CamHandler)
    url = f"http://{args.host}:{args.port}"
    print(f"[LPR MacBook Camera Demo (Web Mode)] Running at {url}")
    print("  Click '▶ Bật Camera MacBook' in your browser. Press Ctrl+C to stop.")
    if not args.no_browser:
        threading.Timer(0.6, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[LPR MacBook Camera Demo] Stopped.")
    finally:
        server.server_close()


def main() -> None:
    ap = argparse.ArgumentParser(description="LPR MacBook Live Camera Demo App")
    ap.add_argument("--web", action="store_true", help="Launch Browser Camera Mode (getUserMedia on localhost)")
    ap.add_argument("--camera", type=int, default=0, help="Camera index for native AVFoundation mode (default: 0)")
    ap.add_argument("--width", type=int, default=1920)
    ap.add_argument("--height", type=int, default=1080)
    ap.add_argument("--backend", choices=["int8", "fp32"], default="int8")
    ap.add_argument("--thr", type=float, default=None)
    ap.add_argument("--mirror", action="store_true", help="Start with mirrored selfie preview")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8766)
    ap.add_argument("--no-browser", action="store_true")
    args = ap.parse_args()

    engine = LPREngine()
    if args.web:
        run_web_camera(engine, args)
    else:
        run_native_camera(engine, args)


if __name__ == "__main__":
    main()
