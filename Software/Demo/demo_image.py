#!/usr/bin/env python3
"""demo_image.py — Software 1: LPR Image Upload & Processing Demo Studio.

Local Web Application (zero external dependencies beyond torch/cv2/numpy) for demoing
PlateNet-T+ & PlateOCR_CTC on any uploaded image:
  - Drag & drop, file picker, clipboard paste (Cmd+V), or 1-click sample gallery
  - Switch live between: INT8 FPGA Bit-Exact (lpr_weights.bin), FP32 PyTorch (.pt),
    or Compare Both (INT8 vs FP32 side-by-side)
  - Full Pipeline (Detect -> Crop -> OCR) or Direct Plate OCR mode
  - Adjustable confidence threshold & NMS IoU sliders
  - Visual Vietnamese plate plaque, color crop + 160x48 CNN input preview, download annotated PNG

Usage:
  Software/Dataset/.venv/bin/python Software/Demo/demo_image.py
  Software/Dataset/.venv/bin/python Software/Demo/demo_image.py --port 8765
  Software/Dataset/.venv/bin/python Software/Demo/demo_image.py --image photo.jpg --out result.png
"""
from __future__ import annotations

import argparse
import base64
import json
import sys
import threading
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Dict, List, Optional
from urllib.parse import parse_qs, urlparse

import cv2
import numpy as np

DEMO_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = DEMO_DIR.parents[1]
if str(DEMO_DIR) not in sys.path:
    sys.path.insert(0, str(DEMO_DIR))

from lpr_engine import InferenceResult, LPREngine, draw_detections  # noqa: E402


def _bgr_to_data_url(bgr: np.ndarray, ext: str = ".jpg", quality: int = 92) -> str:
    params = [cv2.IMWRITE_JPEG_QUALITY, quality] if ext == ".jpg" else []
    ok, buf = cv2.imencode(ext, bgr, params)
    if not ok:
        return ""
    mime = "image/png" if ext == ".png" else "image/jpeg"
    return f"data:{mime};base64," + base64.b64encode(buf.tobytes()).decode("ascii")


def _discover_samples() -> List[Dict[str, str]]:
    """Collect a curated list of built-in demo images from Data/."""
    samples: List[Dict[str, str]] = []
    test_cam_dir = PROJECT_ROOT / "Data" / "Aug" / "plate" / "test_cam" / "images"
    if not test_cam_dir.exists():
        test_cam_dir = PROJECT_ROOT / "Data" / "Samples" / "test_cam" / "images"
    preferred = [
        ("clean_00000.jpg", "Test Clean #1 (1 dòng)"),
        ("clean_00065.jpg", "Test Clean #2 (2 dòng)"),
        ("clean_00130.jpg", "Test Clean #3 (1 dòng)"),
        ("clean_00195.jpg", "Test Clean #4 (2 dòng)"),
        ("cam_00000.jpg", "Test Cam nhiễu #1"),
        ("cam_00065.jpg", "Test Cam nhiễu #2"),
        ("cam_00130.jpg", "Test Cam nhiễu #3"),
        ("cam_00195.jpg", "Test Cam nhiễu #4"),
    ]
    if test_cam_dir.exists():
        for fname, label in preferred:
            p = test_cam_dir / fname
            if p.exists():
                samples.append({"id": f"test_cam/{fname}", "name": label, "path": str(p)})
    plate_dir = PROJECT_ROOT / "Data" / "Plate" / "images"
    if plate_dir.exists():
        extra = sorted(plate_dir.glob("*.jpg"))[:6]
        for p in extra:
            samples.append({"id": f"plate/{p.name}", "name": f"Ảnh thực tế {p.stem}", "path": str(p)})
    return samples


def _serialize_result(bgr: np.ndarray, res: InferenceResult) -> Dict:
    vis = draw_detections(bgr, res, show_hud=True)
    dets = []
    for d in res.detections:
        ocr_vis = cv2.cvtColor(d.ocr_input_u8, cv2.COLOR_GRAY2BGR)
        dets.append(
            {
                "box": list(d.box_xyxy),
                "det_score": round(d.det_score, 4),
                "raw_text": d.raw_text,
                "formatted_text": d.formatted_text or d.raw_text,
                "ocr_conf": round(d.ocr_conf, 4),
                "crop_url": _bgr_to_data_url(d.crop_bgr, ".png"),
                "ocr_in_url": _bgr_to_data_url(ocr_vis, ".png"),
            }
        )
    return {
        "backend": res.backend,
        "det_ms": round(res.det_ms, 2),
        "ocr_ms": round(res.ocr_ms, 2),
        "total_ms": round(res.total_ms, 2),
        "image_w": res.image_w,
        "image_h": res.image_h,
        "conf_thr": res.conf_thr,
        "nms_iou": res.nms_iou,
        "direct_ocr": res.direct_ocr,
        "annotated_url": _bgr_to_data_url(vis, ".png"),
        "original_url": _bgr_to_data_url(bgr, ".jpg", quality=92),
        "detections": dets,
    }


HTML_PAGE = r"""<!DOCTYPE html>
<html lang="vi">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>LPR Image Demo Studio · PlateNet-T+ &amp; PlateOCR_CTC</title>
<style>
  :root {
    --bg: #0a0e14;
    --panel: #111822;
    --panel2: #161f2c;
    --border: #243247;
    --text: #e6edf5;
    --muted: #8fa3bc;
    --accent: #22c55e;
    --accent-dim: rgba(34, 197, 94, 0.14);
    --cyan: #38bdf8;
    --amber: #f59e0b;
    --danger: #ef4444;
    --mono: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
    --sans: -apple-system, BlinkMacSystemFont, "SF Pro Text", "Segoe UI", Roboto, sans-serif;
  }
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body {
    background: radial-gradient(circle at top right, #122133 0%, var(--bg) 52%);
    color: var(--text);
    font-family: var(--sans);
    min-height: 100vh;
    line-height: 1.45;
  }
  header {
    display: flex; align-items: center; justify-content: space-between; gap: 16px;
    padding: 14px 24px;
    border-bottom: 1px solid var(--border);
    background: rgba(10, 14, 20, 0.88);
    backdrop-filter: blur(10px);
    position: sticky; top: 0; z-index: 20;
  }
  .brand { display: flex; align-items: center; gap: 12px; }
  .logo {
    width: 38px; height: 38px; border-radius: 10px;
    background: linear-gradient(135deg, #22c55e, #0ea5e9);
    display: grid; place-items: center; font-weight: 800; color: #05110a; font-size: 15px;
    box-shadow: 0 4px 16px rgba(34, 197, 94, 0.25);
  }
  .brand h1 { font-size: 16px; font-weight: 700; letter-spacing: -0.01em; }
  .brand p { font-size: 12px; color: var(--muted); }
  .badges { display: flex; gap: 8px; flex-wrap: wrap; }
  .badge {
    font-family: var(--mono); font-size: 11px; padding: 4px 10px; border-radius: 999px;
    border: 1px solid var(--border); background: var(--panel); color: var(--muted);
  }
  .badge.ok { border-color: rgba(34,197,94,.45); color: #86efac; background: var(--accent-dim); }

  main {
    display: grid; grid-template-columns: 370px 1fr; gap: 20px;
    max-width: 1480px; margin: 0 auto; padding: 20px 24px 36px;
  }
  @media (max-width: 980px) { main { grid-template-columns: 1fr; } }

  .card {
    background: var(--panel); border: 1px solid var(--border); border-radius: 14px;
    padding: 16px; box-shadow: 0 10px 30px rgba(0, 0, 0, 0.28);
  }
  .card + .card { margin-top: 14px; }
  .card-title {
    font-size: 12px; font-weight: 700; text-transform: uppercase; letter-spacing: 0.08em;
    color: var(--muted); margin-bottom: 12px; display: flex; justify-content: space-between; align-items: center;
  }

  .dropzone {
    border: 2px dashed #314563; border-radius: 12px; padding: 26px 16px;
    text-align: center; cursor: pointer; transition: all .18s ease;
    background: rgba(22, 31, 44, 0.6);
  }
  .dropzone:hover, .dropzone.drag {
    border-color: var(--accent); background: rgba(34, 197, 94, 0.08);
  }
  .dropzone .icon { font-size: 32px; margin-bottom: 6px; }
  .dropzone strong { display: block; font-size: 14px; margin-bottom: 4px; }
  .dropzone span { font-size: 12px; color: var(--muted); }

  .seg { display: grid; grid-template-columns: repeat(3, 1fr); gap: 6px; margin-bottom: 12px; }
  .seg button {
    border: 1px solid var(--border); background: var(--panel2); color: var(--muted);
    padding: 8px 6px; border-radius: 9px; cursor: pointer; font-size: 12px; font-weight: 600;
    transition: all .15s ease;
  }
  .seg button.active {
    border-color: var(--accent); color: #ecfdf5; background: var(--accent-dim);
  }
  .seg.two { grid-template-columns: 1fr 1fr; }

  .ctrl-row { margin-top: 10px; }
  .ctrl-head { display: flex; justify-content: space-between; font-size: 12px; color: var(--muted); margin-bottom: 4px; }
  .ctrl-head b { font-family: var(--mono); color: var(--text); }
  input[type=range] { width: 100%; accent-color: var(--accent); cursor: pointer; }

  .btn-primary {
    width: 100%; margin-top: 14px; padding: 11px 14px; border: none; border-radius: 10px;
    background: linear-gradient(135deg, #22c55e, #16a34a); color: #041309;
    font-weight: 700; font-size: 13px; cursor: pointer; transition: transform .1s ease, filter .15s ease;
  }
  .btn-primary:hover { filter: brightness(1.08); }
  .btn-primary:active { transform: scale(0.99); }
  .btn-primary:disabled { opacity: 0.45; cursor: not-allowed; }

  .samples { display: grid; grid-template-columns: repeat(2, 1fr); gap: 8px; max-height: 290px; overflow-y: auto; }
  .sample-btn {
    border: 1px solid var(--border); background: var(--panel2); border-radius: 10px;
    overflow: hidden; cursor: pointer; text-align: left; padding: 0; color: var(--text);
    transition: border-color .15s ease, transform .12s ease;
  }
  .sample-btn:hover { border-color: var(--cyan); transform: translateY(-1px); }
  .sample-btn img { width: 100%; height: 68px; object-fit: cover; display: block; background: #070a0f; }
  .sample-btn span { display: block; font-size: 11px; padding: 5px 7px; color: var(--muted); white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }

  .kpis { display: grid; grid-template-columns: repeat(4, 1fr); gap: 10px; margin-bottom: 14px; }
  @media (max-width: 700px) { .kpis { grid-template-columns: repeat(2, 1fr); } }
  .kpi {
    background: var(--panel2); border: 1px solid var(--border); border-radius: 11px; padding: 10px 12px;
  }
  .kpi .k { font-size: 11px; color: var(--muted); }
  .kpi .v { font-family: var(--mono); font-size: 20px; font-weight: 700; margin-top: 2px; color: #f8fafc; }
  .kpi .v.green { color: #4ade80; }
  .kpi .v.cyan { color: var(--cyan); }

  .viewer-bar {
    display: flex; justify-content: space-between; align-items: center; gap: 10px; margin-bottom: 10px; flex-wrap: wrap;
  }
  .pill-group { display: flex; gap: 6px; }
  .btn-ghost {
    border: 1px solid var(--border); background: var(--panel2); color: var(--text);
    padding: 6px 11px; border-radius: 8px; font-size: 12px; cursor: pointer; text-decoration: none;
  }
  .btn-ghost.active { border-color: var(--cyan); color: var(--cyan); }
  .btn-ghost:hover { border-color: #4b6587; }

  .viewport {
    background: #06090e; border: 1px solid var(--border); border-radius: 12px;
    min-height: 340px; display: flex; align-items: center; justify-content: center;
    overflow: hidden; position: relative;
  }
  .viewport img { max-width: 100%; max-height: 540px; object-fit: contain; display: block; }
  .empty-state { text-align: center; color: var(--muted); padding: 40px 20px; }
  .empty-state h3 { color: var(--text); font-size: 15px; margin-bottom: 6px; }

  .plates-grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(300px, 1fr)); gap: 12px; margin-top: 14px; }
  .plate-card {
    background: var(--panel2); border: 1px solid var(--border); border-radius: 12px; padding: 14px;
  }
  .plaque-wrap { display: flex; align-items: center; justify-content: space-between; gap: 10px; margin-bottom: 12px; }
  .vn-plaque {
    background: linear-gradient(180deg, #ffffff 0%, #eef2f7 100%);
    color: #0f172a; border: 3px solid #1e293b; border-radius: 8px;
    padding: 6px 14px; font-family: var(--mono); font-size: 24px; font-weight: 900;
    letter-spacing: 0.06em; box-shadow: 0 3px 10px rgba(0,0,0,0.4);
  }
  .raw-chip { font-family: var(--mono); font-size: 11px; color: var(--muted); }
  .crop-pair { display: grid; grid-template-columns: 1fr 1fr; gap: 8px; margin-bottom: 10px; }
  .crop-box { background: #070a0f; border: 1px solid var(--border); border-radius: 8px; padding: 6px; text-align: center; }
  .crop-box img { width: 100%; height: 54px; object-fit: contain; display: block; }
  .crop-box span { display: block; font-size: 10px; color: var(--muted); margin-top: 4px; }

  .bar-row { display: flex; align-items: center; gap: 8px; font-size: 12px; margin-top: 5px; }
  .bar-row .lbl { width: 76px; color: var(--muted); }
  .bar-track { flex: 1; height: 7px; border-radius: 99px; background: #0b111a; overflow: hidden; }
  .bar-fill { height: 100%; border-radius: 99px; background: linear-gradient(90deg, #22c55e, #38bdf8); }
  .bar-row .val { width: 48px; text-align: right; font-family: var(--mono); font-size: 11px; }

  table.cmp { width: 100%; border-collapse: collapse; margin-top: 10px; font-size: 12px; }
  table.cmp th, table.cmp td {
    padding: 8px 10px; border-bottom: 1px solid var(--border); text-align: left; font-family: var(--mono);
  }
  table.cmp th { color: var(--muted); font-family: var(--sans); font-weight: 600; }
  .match-pill {
    display: inline-block; padding: 2px 8px; border-radius: 999px; font-size: 11px; font-weight: 700;
    background: var(--accent-dim); color: #86efac; border: 1px solid rgba(34,197,94,.4);
  }
  .diff-pill {
    display: inline-block; padding: 2px 8px; border-radius: 999px; font-size: 11px; font-weight: 700;
    background: rgba(245,158,11,.15); color: #fcd34d; border: 1px solid rgba(245,158,11,.4);
  }

  .history { display: flex; gap: 8px; overflow-x: auto; padding-top: 6px; }
  .hist-item {
    min-width: 116px; border: 1px solid var(--border); background: var(--panel2); border-radius: 9px;
    overflow: hidden; cursor: pointer; flex-shrink: 0;
  }
  .hist-item img { width: 116px; height: 64px; object-fit: cover; display: block; }
  .hist-item div { font-family: var(--mono); font-size: 11px; padding: 4px 6px; color: #86efac; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
  .spinner {
    position: absolute; inset: 0; background: rgba(10,14,20,0.72); display: none;
    align-items: center; justify-content: center; font-weight: 600; color: var(--accent);
  }
  .spinner.show { display: flex; }
</style>
</head>
<body>
<header>
  <div class="brand">
    <div class="logo">LPR</div>
    <div>
      <h1>LPR Image Demo Studio</h1>
      <p>PlateNet-T+ (6L) &amp; PlateOCR_CTC (7L) · Bit-Exact INT8 FPGA &amp; FP32 PyTorch</p>
    </div>
  </div>
  <div class="badges" id="statusBadges">
    <span class="badge ok">Loading models...</span>
  </div>
</header>

<main>
  <section>
    <div class="card">
      <div class="card-title"><span>1. Chọn hoặc Kéo thả Ảnh</span><span style="font-weight:500;">Ctrl/Cmd+V</span></div>
      <div class="dropzone" id="dropzone">
        <div class="icon">🖼️</div>
        <strong>Kéo thả ảnh vào đây hoặc nhấn để chọn</strong>
        <span>Hỗ trợ JPG, PNG, WEBP, BMP · Hoặc dán ảnh từ clipboard (Cmd+V)</span>
        <input type="file" id="fileInput" accept="image/*" hidden />
      </div>

      <div class="card-title" style="margin-top:16px;"><span>2. Cấu hình Mô hình</span></div>
      <div class="seg" id="backendSeg">
        <button data-val="int8" class="active">INT8 FPGA</button>
        <button data-val="fp32">FP32 PyTorch</button>
        <button data-val="both">So sánh cả 2</button>
      </div>
      <div class="seg two" id="modeSeg">
        <button data-val="full" class="active">Full: Detect + OCR</button>
        <button data-val="ocr">Chỉ OCR (đã cắt)</button>
      </div>

      <div class="ctrl-row">
        <div class="ctrl-head"><span>Ngưỡng phát hiện (Conf Threshold)</span><b id="thrVal">0.55</b></div>
        <input type="range" id="thrSlider" min="0.20" max="0.90" step="0.05" value="0.55" />
      </div>
      <div class="ctrl-row">
        <div class="ctrl-head"><span>Ngưỡng NMS IoU</span><b id="iouVal">0.45</b></div>
        <input type="range" id="iouSlider" min="0.20" max="0.70" step="0.05" value="0.45" />
      </div>

      <button class="btn-primary" id="rerunBtn" disabled>⚡ Chạy lại trên ảnh hiện tại</button>
    </div>

    <div class="card">
      <div class="card-title"><span>3. Ảnh mẫu kiểm thử nhanh (1-Click)</span><span id="sampleCount"></span></div>
      <div class="samples" id="sampleGrid"></div>
    </div>
  </section>

  <section>
    <div class="kpis">
      <div class="kpi"><div class="k">Phát hiện (PlateNet-T+)</div><div class="v cyan" id="kpiDet">--</div></div>
      <div class="kpi"><div class="k">Đọc ký tự (PlateOCR)</div><div class="v cyan" id="kpiOcr">--</div></div>
      <div class="kpi"><div class="k">Tổng thời gian xử lý</div><div class="v green" id="kpiTotal">--</div></div>
      <div class="kpi"><div class="k">Biển số phát hiện</div><div class="v" id="kpiCount">0</div></div>
    </div>

    <div class="card">
      <div class="viewer-bar">
        <div class="pill-group">
          <button class="btn-ghost active" id="viewAnnBtn">Ảnh kết quả (Box + Biển số)</button>
          <button class="btn-ghost" id="viewOrigBtn">Ảnh gốc</button>
        </div>
        <div class="pill-group">
          <span class="badge" id="imgMeta">Chưa có ảnh</span>
          <a class="btn-ghost" id="downloadBtn" download="lpr_result.png" style="display:none;">⬇ Tải ảnh PNG</a>
        </div>
      </div>
      <div class="viewport">
        <div class="empty-state" id="emptyState">
          <h3>Sẵn sàng nhận diện biển số Việt Nam (1 dòng &amp; 2 dòng)</h3>
          <p>Kéo thả ảnh vào khung bên trái, nhấn <b>Cmd+V</b> để dán ảnh, hoặc chọn 1 ảnh mẫu để xem kết quả ngay.</p>
        </div>
        <img id="mainImg" style="display:none;" alt="LPR Output" />
        <div class="spinner" id="spinner">Đang suy luận mô hình...</div>
      </div>

      <div id="compareBox" style="display:none; margin-top:14px;"></div>
      <div class="plates-grid" id="platesGrid"></div>
    </div>

    <div class="card" id="historyCard" style="display:none;">
      <div class="card-title"><span>Lịch sử phiên làm việc</span></div>
      <div class="history" id="historyStrip"></div>
    </div>
  </section>
</main>

<script>
let currentImageDataUrl = null;
let currentImageName = "";
let lastResponse = null;
let viewMode = "annotated";
let selectedBackend = "int8";
let directOcr = false;
const historyItems = [];

const $ = (id) => document.getElementById(id);

async function init() {
  const info = await fetch("/api/info").then(r => r.json());
  const badges = [];
  if (info.has_int8) badges.push(`<span class="badge ok">INT8 LPRW (${(info.lprw_bytes/1024).toFixed(1)} KB)</span>`);
  if (info.has_fp32) badges.push(`<span class="badge ok">FP32 PyTorch</span>`);
  badges.push(`<span class="badge">FPGA Ref: 58.3 ms @ 50 MHz</span>`);
  $("statusBadges").innerHTML = badges.join("");
  $("thrSlider").value = info.default_thr.toFixed(2);
  $("thrVal").textContent = info.default_thr.toFixed(2);

  $("sampleCount").textContent = `${info.samples.length} ảnh`;
  $("sampleGrid").innerHTML = info.samples.map(s => `
    <button class="sample-btn" data-id="${s.id}" data-name="${s.name}">
      <img src="/api/sample?id=${encodeURIComponent(s.id)}&thumb=1" loading="lazy" alt="${s.name}" />
      <span>${s.name}</span>
    </button>
  `).join("");
  $("sampleGrid").querySelectorAll(".sample-btn").forEach(btn => {
    btn.addEventListener("click", () => runSample(btn.dataset.id, btn.dataset.name));
  });
}

function bindSegments() {
  $("backendSeg").querySelectorAll("button").forEach(b => {
    b.addEventListener("click", () => {
      $("backendSeg").querySelectorAll("button").forEach(x => x.classList.remove("active"));
      b.classList.add("active");
      selectedBackend = b.dataset.val;
      if (currentImageDataUrl) runInference();
    });
  });
  $("modeSeg").querySelectorAll("button").forEach(b => {
    b.addEventListener("click", () => {
      $("modeSeg").querySelectorAll("button").forEach(x => x.classList.remove("active"));
      b.classList.add("active");
      directOcr = (b.dataset.val === "ocr");
      if (currentImageDataUrl) runInference();
    });
  });
  $("thrSlider").addEventListener("input", e => $("thrVal").textContent = Number(e.target.value).toFixed(2));
  $("iouSlider").addEventListener("input", e => $("iouVal").textContent = Number(e.target.value).toFixed(2));
  $("thrSlider").addEventListener("change", () => { if (currentImageDataUrl) runInference(); });
  $("iouSlider").addEventListener("change", () => { if (currentImageDataUrl) runInference(); });
  $("rerunBtn").addEventListener("click", () => { if (currentImageDataUrl) runInference(); });

  $("viewAnnBtn").addEventListener("click", () => { viewMode = "annotated"; updateViewport(); });
  $("viewOrigBtn").addEventListener("click", () => { viewMode = "original"; updateViewport(); });
}

function loadFile(file) {
  if (!file || !file.type.startsWith("image/")) return;
  const reader = new FileReader();
  reader.onload = () => {
    currentImageDataUrl = reader.result;
    currentImageName = file.name || "clipboard.png";
    $("rerunBtn").disabled = false;
    runInference();
  };
  reader.readAsDataURL(file);
}

async function runSample(sampleId, sampleName) {
  const resp = await fetch(`/api/sample?id=${encodeURIComponent(sampleId)}`);
  const blob = await resp.blob();
  const reader = new FileReader();
  reader.onload = () => {
    currentImageDataUrl = reader.result;
    currentImageName = sampleName;
    $("rerunBtn").disabled = false;
    runInference();
  };
  reader.readAsDataURL(blob);
}

async function runInference() {
  if (!currentImageDataUrl) return;
  $("spinner").classList.add("show");
  try {
    const res = await fetch("/api/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        image_b64: currentImageDataUrl,
        backend: selectedBackend,
        conf_thr: Number($("thrSlider").value),
        nms_iou: Number($("iouSlider").value),
        direct_ocr: directOcr,
      }),
    });
    const data = await res.json();
    if (data.error) { alert(data.error); return; }
    lastResponse = data;
    renderResult(data);
    pushHistory(data);
  } finally {
    $("spinner").classList.remove("show");
  }
}

function updateViewport() {
  if (!lastResponse) return;
  const primary = lastResponse.primary;
  $("viewAnnBtn").classList.toggle("active", viewMode === "annotated");
  $("viewOrigBtn").classList.toggle("active", viewMode === "original");
  $("mainImg").src = (viewMode === "annotated") ? primary.annotated_url : primary.original_url;
}

function renderResult(data) {
  const p = data.primary;
  $("emptyState").style.display = "none";
  $("mainImg").style.display = "block";
  updateViewport();
  $("downloadBtn").href = p.annotated_url;
  $("downloadBtn").style.display = "inline-block";
  $("imgMeta").textContent = `${currentImageName} · ${p.image_w}×${p.image_h}`;

  $("kpiDet").textContent = `${p.det_ms.toFixed(1)} ms`;
  $("kpiOcr").textContent = `${p.ocr_ms.toFixed(1)} ms`;
  $("kpiTotal").textContent = `${p.total_ms.toFixed(1)} ms`;
  $("kpiCount").textContent = `${p.detections.length}`;

  // Comparison panel
  if (data.compare) {
    const a = data.compare.int8;
    const b = data.compare.fp32;
    const ta = a.detections.map(d => d.raw_text).join(", ") || "(không thấy)";
    const tb = b.detections.map(d => d.raw_text).join(", ") || "(không thấy)";
    const same = (ta === tb);
    $("compareBox").style.display = "block";
    $("compareBox").innerHTML = `
      <div class="card-title" style="margin-bottom:6px;">
        <span>So sánh INT8 FPGA Bit-Exact vs FP32 PyTorch</span>
        <span class="${same ? 'match-pill' : 'diff-pill'}">${same ? 'KHỚP 100%' : 'CÓ KHÁC BIỆT NHẸ'}</span>
      </div>
      <table class="cmp">
        <thead><tr><th>Mô hình</th><th>Biển đọc được</th><th>Det</th><th>OCR</th><th>Tổng</th><th>Điểm cao nhất</th></tr></thead>
        <tbody>
          <tr><td>INT8 FPGA (lpr_weights.bin)</td><td style="color:#4ade80;font-weight:700;">${ta}</td><td>${a.det_ms} ms</td><td>${a.ocr_ms} ms</td><td>${a.total_ms} ms</td><td>${a.detections[0] ? (a.detections[0].det_score*100).toFixed(1)+'%' : '-'}</td></tr>
          <tr><td>FP32 PyTorch (*.pt)</td><td style="color:#38bdf8;font-weight:700;">${tb}</td><td>${b.det_ms} ms</td><td>${b.ocr_ms} ms</td><td>${b.total_ms} ms</td><td>${b.detections[0] ? (b.detections[0].det_score*100).toFixed(1)+'%' : '-'}</td></tr>
        </tbody>
      </table>`;
  } else {
    $("compareBox").style.display = "none";
  }

  // Plate cards
  if (!p.detections.length) {
    $("platesGrid").innerHTML = `
      <div class="plate-card" style="grid-column:1/-1; text-align:center; color:var(--muted);">
        Không phát hiện biển số nào ở ngưỡng <b>${p.conf_thr.toFixed(2)}</b>. Hãy thử giảm thanh trượt <b>Conf Threshold</b> hoặc chuyển sang chế độ <b>Chỉ OCR</b> nếu ảnh đã cắt sát biển số.
      </div>`;
    return;
  }

  $("platesGrid").innerHTML = p.detections.map((d, i) => `
    <div class="plate-card">
      <div class="plaque-wrap">
        <div class="vn-plaque">${d.formatted_text || "—"}</div>
        <div style="text-align:right;">
          <div class="raw-chip">RAW: ${d.raw_text || "?"}</div>
          <div class="raw-chip">#${i+1} · [${d.box.join(", ")}]</div>
        </div>
      </div>
      <div class="crop-pair">
        <div class="crop-box"><img src="${d.crop_url}" alt="Crop" /><span>Vùng biển đã cắt (màu)</span></div>
        <div class="crop-box"><img src="${d.ocr_in_url}" alt="160x48" /><span>Đầu vào OCR (160×48 Gray8)</span></div>
      </div>
      <div class="bar-row">
        <span class="lbl">Detect conf</span>
        <div class="bar-track"><div class="bar-fill" style="width:${Math.round(d.det_score*100)}%"></div></div>
        <span class="val">${(d.det_score*100).toFixed(1)}%</span>
      </div>
      <div class="bar-row">
        <span class="lbl">OCR conf</span>
        <div class="bar-track"><div class="bar-fill" style="width:${Math.round(d.ocr_conf*100)}%"></div></div>
        <span class="val">${(d.ocr_conf*100).toFixed(1)}%</span>
      </div>
    </div>
  `).join("");
}

function pushHistory(data) {
  const p = data.primary;
  const label = p.detections[0] ? p.detections[0].formatted_text : "No plate";
  historyItems.unshift({ name: currentImageName, label, dataUrl: currentImageDataUrl, response: data });
  if (historyItems.length > 10) historyItems.pop();
  $("historyCard").style.display = "block";
  $("historyStrip").innerHTML = historyItems.map((h, idx) => `
    <div class="hist-item" data-idx="${idx}">
      <img src="${h.response.primary.annotated_url}" alt="${h.label}" />
      <div>${h.label}</div>
    </div>
  `).join("");
  $("historyStrip").querySelectorAll(".hist-item").forEach(el => {
    el.addEventListener("click", () => {
      const h = historyItems[Number(el.dataset.idx)];
      currentImageDataUrl = h.dataUrl;
      currentImageName = h.name;
      lastResponse = h.response;
      renderResult(h.response);
    });
  });
}

// Dropzone & paste events
const dz = $("dropzone");
dz.addEventListener("click", () => $("fileInput").click());
$("fileInput").addEventListener("change", e => loadFile(e.target.files[0]));
dz.addEventListener("dragover", e => { e.preventDefault(); dz.classList.add("drag"); });
dz.addEventListener("dragleave", () => dz.classList.remove("drag"));
dz.addEventListener("drop", e => {
  e.preventDefault(); dz.classList.remove("drag");
  if (e.dataTransfer.files.length) loadFile(e.dataTransfer.files[0]);
});
window.addEventListener("paste", e => {
  for (const item of (e.clipboardData?.items || [])) {
    if (item.type.startsWith("image/")) { loadFile(item.getAsFile()); break; }
  }
});

bindSegments();
init();
</script>
</body>
</html>
"""


def make_handler(engine: LPREngine, samples: List[Dict[str, str]]):
    sample_map = {s["id"]: Path(s["path"]) for s in samples}
    infer_lock = threading.Lock()

    class DemoHandler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args) -> None:
            return  # keep terminal clean

        def _send_json(self, obj: Dict, code: int = 200) -> None:
            raw = json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            if parsed.path == "/":
                raw = HTML_PAGE.encode("utf-8")
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
                return

            if parsed.path == "/api/info":
                self._send_json(
                    {
                        "has_int8": engine.has_int8,
                        "has_fp32": engine.has_fp32,
                        "lprw_bytes": engine.lprw_bytes,
                        "default_thr": engine.det_thr,
                        "samples": [{"id": s["id"], "name": s["name"]} for s in samples],
                    }
                )
                return

            if parsed.path == "/api/sample":
                qs = parse_qs(parsed.query)
                sid = qs.get("id", [""])[0]
                p = sample_map.get(sid)
                if p is None or not p.exists():
                    self.send_error(HTTPStatus.NOT_FOUND)
                    return
                if qs.get("thumb", ["0"])[0] == "1":
                    img = cv2.imread(str(p))
                    if img is not None:
                        img = cv2.resize(img, (200, 120), interpolation=cv2.INTER_AREA)
                        _, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 80])
                        raw = buf.tobytes()
                    else:
                        raw = p.read_bytes()
                else:
                    raw = p.read_bytes()
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "image/jpeg")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
                return

            self.send_error(HTTPStatus.NOT_FOUND)

        def do_POST(self) -> None:
            parsed = urlparse(self.path)
            if parsed.path != "/api/predict":
                self.send_error(HTTPStatus.NOT_FOUND)
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(length).decode("utf-8"))
                img_b64 = body.get("image_b64", "")
                if "," in img_b64:
                    img_b64 = img_b64.split(",", 1)[1]
                raw_bytes = base64.b64decode(img_b64)
                arr = np.frombuffer(raw_bytes, dtype=np.uint8)
                bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                if bgr is None:
                    self._send_json({"error": "Không giải mã được định dạng ảnh."}, 400)
                    return

                backend = body.get("backend", "int8")
                conf_thr = float(body.get("conf_thr", engine.det_thr))
                nms_iou = float(body.get("nms_iou", 0.45))
                direct_ocr = bool(body.get("direct_ocr", False))

                with infer_lock:
                    if backend == "both" and engine.has_int8 and engine.has_fp32:
                        r_int8 = engine.run_image(bgr, "int8", conf_thr, nms_iou, direct_ocr=direct_ocr)
                        r_fp32 = engine.run_image(bgr, "fp32", conf_thr, nms_iou, direct_ocr=direct_ocr)
                        s_int8 = _serialize_result(bgr, r_int8)
                        s_fp32 = _serialize_result(bgr, r_fp32)
                        self._send_json({"primary": s_int8, "compare": {"int8": s_int8, "fp32": s_fp32}})
                    else:
                        use_be = backend if backend in ("int8", "fp32") else ("int8" if engine.has_int8 else "fp32")
                        res = engine.run_image(bgr, use_be, conf_thr, nms_iou, direct_ocr=direct_ocr)
                        self._send_json({"primary": _serialize_result(bgr, res), "compare": None})
            except Exception as exc:
                self._send_json({"error": str(exc)}, 500)

    return DemoHandler


def main() -> None:
    ap = argparse.ArgumentParser(description="LPR Image Upload & Processing Demo Studio")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--no-browser", action="store_true", help="Do not auto-open web browser")
    ap.add_argument("--image", type=Path, default=None, help="Optional CLI one-shot image path")
    ap.add_argument("--out", type=Path, default=None, help="Save annotated CLI output image")
    ap.add_argument("--backend", choices=["int8", "fp32"], default="int8")
    ap.add_argument("--thr", type=float, default=None)
    ap.add_argument("--direct-ocr", action="store_true")
    args = ap.parse_args()

    engine = LPREngine()

    # Optional CLI one-shot mode
    if args.image is not None:
        bgr = cv2.imread(str(args.image))
        if bgr is None:
            raise SystemExit(f"Cannot read image: {args.image}")
        res = engine.run_image(bgr, backend=args.backend, conf_thr=args.thr, direct_ocr=args.direct_ocr)
        print(
            f"[LPR-IMG] {args.image.name} ({res.image_w}x{res.image_h}) [{res.backend}] "
            f"det={res.det_ms:.1f}ms ocr={res.ocr_ms:.1f}ms total={res.total_ms:.1f}ms"
        )
        for i, d in enumerate(res.detections, 1):
            print(
                f"  #{i}: {d.formatted_text} (raw={d.raw_text}) "
                f"det={d.det_score*100:.1f}% ocr={d.ocr_conf*100:.1f}% box={d.box_xyxy}"
            )
        if args.out is not None:
            vis = draw_detections(bgr, res, show_hud=True)
            args.out.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(args.out), vis)
            print(f"[LPR-IMG] Saved annotated image -> {args.out}")
        return

    samples = _discover_samples()
    server = ThreadingHTTPServer((args.host, args.port), make_handler(engine, samples))
    url = f"http://{args.host}:{args.port}"
    print(f"[LPR Image Demo Studio] Running at {url}")
    print(f"  Models loaded: INT8={'OK' if engine.has_int8 else 'NO'} | FP32={'OK' if engine.has_fp32 else 'NO'} | Samples={len(samples)}")
    print("  Press Ctrl+C to stop.")
    if not args.no_browser:
        threading.Timer(0.6, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[LPR Image Demo Studio] Stopped.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
