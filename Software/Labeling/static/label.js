/* LPR Plate Labeler — canvas vẽ box + trình tách ký tự mini cho OCR. */
/* Script nạp trong <head>, nên đợi DOM đầy đủ mới chạy (không thì #cv là null,
   cả tool gãy im im —(canvas đen không tin nhắn). */
document.addEventListener("DOMContentLoaded", () => {
"use strict";
const boot = JSON.parse(document.getElementById("boot").textContent);
const IMG = boot.image;

const cv = document.getElementById("cv");
const ctx = cv.getContext("2d");
const wrap = document.getElementById("cwrap");
const cardsEl = document.getElementById("cards");
const dpr = Math.min(2, window.devicePixelRatio || 1);

const S = {
  img: null, nw: 0, nh: 0,
  zoom: 1, px: 0, py: 0,   // px,py: toạ độ ảnh (display px) tại góc trên trái khung
  mode: "draw",            // draw | pan
  boxes: boot.boxes,
  sel: null,
  drag: null,
  needDraw: true,
};
const VN_LETTERS = "ABCDEFGHKLMNPRSTUVXYZ";
const BANNED = "IJOQW";
const cards = new Map();
const fmt = n => (Math.round(n * 100) / 100);

/* ================= helpers ================= */
const $ = s => document.querySelector(s);
function toast(msg, ms = 2600) {
  let t = $("#toast");
  if (!t) {
    t = document.createElement("div");
    t.id = "toast";
    t.style.cssText = "position:fixed;bottom:22px;left:50%;transform:translateX(-50%);background:#223043;color:#dde4ee;padding:10px 18px;border-radius:10px;z-index:200;box-shadow:0 6px 24px rgba(0,0,0,.4);font-weight:600;border:1px solid #35506e;";
    document.body.appendChild(t);
  }
  t.textContent = msg;
  t.style.display = "block";
  clearTimeout(t._h);
  t._h = setTimeout(() => t.style.display = "none", ms);
}
async function api(url, method = "POST", body = null) {
  const opt = { method, headers: {} };
  if (body !== null) { opt.headers["Content-Type"] = "application/json"; opt.body = JSON.stringify(body); }
  let r;
  try { r = await fetch(url, opt); }
  catch (e) { return { ok: false, error: "Lỗi mạng: " + e }; }
  if (r.status === 401) return { ok: false, error: "Hết phiên — tải lại trang để đăng nhập." };
  try { return await r.json(); } catch { return { ok: false, error: "Phản hồi lạ từ server" }; }
}
const clean = t => (t || "").toUpperCase().replace(/[^0-9A-Z]/g, "");

/* ================= canvas ================= */
function resizeCanvas() {
  const w = Math.min(wrap.clientWidth, 1700);
  const fitH = Math.min(w * S.nh / S.nw, window.innerHeight * 0.80);
  cv.width = Math.round(w * dpr);
  cv.height = Math.round(fitH * dpr);
  cv.style.height = Math.round(fitH) + "px";
  const cw = cv.width / dpr, chh = cv.height / dpr;
  S.zoom = Math.min(cw / S.nw, chh / S.nh);
  S.px = (S.nw * S.zoom - cw) / 2;   // căn giữa (i2s(0) = −px → origin ảnh ở +offset)
  S.py = (S.nh * S.zoom - chh) / 2;
  S.needDraw = true;
}
function i2s(x, y) { return [x * S.zoom - S.px, y * S.zoom - S.py]; }
function s2i(sx, sy) { return [(sx + S.px) / S.zoom, (sy + S.py) / S.zoom]; }
function boxRect(b) {
  return [(b.cx - b.w / 2) * S.nw, (b.cy - b.h / 2) * S.nh,
          (b.cx + b.w / 2) * S.nw, (b.cy + b.h / 2) * S.nh];
}
function draw() {
  if (!S.needDraw || !S.img) return;
  S.needDraw = false;
  ctx.save();
  ctx.scale(dpr, dpr);
  const W = cv.width / dpr, H = cv.height / dpr;
  ctx.fillStyle = "#000"; ctx.fillRect(0, 0, W, H);
  ctx.drawImage(S.img, -S.px, -S.py, S.nw * S.zoom, S.nh * S.zoom);
  S.boxes.forEach((b, i) => {
    const [x0, y0, x1, y1] = boxRect(b);
    const [sx0, sy0, sx1, sy1] = [...i2s(x0, y0), ...i2s(x1, y1)];
    const on = S.sel === b;
    ctx.lineWidth = on ? 3 : 2;
    ctx.strokeStyle = b.text_clean ? "#35b45f" : (on ? "#4cc2ff" : "#ffb84d");
    ctx.strokeRect(sx0, sy0, sx1 - sx0, sy1 - sy0);
    const label = "#" + (i + 1) + (b.text_clean ? " " + b.text_clean : "");
    ctx.font = "600 13px 'Segoe UI', system-ui";
    const tw = ctx.measureText(label).width + 10;
    ctx.fillStyle = "rgba(10,16,22,.82)";
    ctx.fillRect(sx0 - 1, sy0 - 20, tw, 18);
    ctx.fillStyle = ctx.strokeStyle;
    ctx.fillText(label, sx0 + 4, sy0 - 6);
    if (on && !S.drag) {
      ctx.fillStyle = "#fff";
      [[sx0, sy0], [sx1, sy0], [sx0, sy1], [sx1, sy1]].forEach(([hx, hy]) => {
        ctx.fillRect(hx - 5, hy - 5, 10, 10);
      });
    }
  });
  if (S.drag && S.drag.type === "new") {
    const [gx0, gy0] = i2s(Math.min(S.drag.x0, S.drag.x1), Math.min(S.drag.y0, S.drag.y1));
    const [gx1, gy1] = i2s(Math.max(S.drag.x0, S.drag.x1), Math.max(S.drag.y0, S.drag.y1));
    ctx.strokeStyle = "#4cc2ff"; ctx.lineWidth = 2;
    ctx.setLineDash([6, 4]);
    ctx.strokeRect(gx0, gy0, gx1 - gx0, gy1 - gy0);
    ctx.setLineDash([]);
  }
  ctx.restore();
}
(function loop() { draw(); requestAnimationFrame(loop); })();

function clampPan() {
  const vw = cv.width / dpr, vh = cv.height / dpr;
  const iw = S.nw * S.zoom, ih = S.nh * S.zoom;
  const lox = iw <= vw ? -(vw - iw) / 2 : -40;
  const hix = iw <= vw ? (vw - iw) / 2 : S.nw - vw + 40;
  const loy = ih <= vh ? -(vh - ih) / 2 : -40;
  const hiy = ih <= vh ? (vh - ih) / 2 : S.nh - vh + 40;
  S.px = Math.max(lox, Math.min(hix, S.px));
  S.py = Math.max(loy, Math.min(hiy, S.py));
  S.needDraw = true;
}
cv.addEventListener("wheel", e => {
  e.preventDefault();
  const f = Math.exp(-e.deltaY * 0.0012);
  const [ix, iy] = s2i(e.offsetX, e.offsetY);
  S.zoom = Math.max(0.05, Math.min(12, S.zoom * f));
  S.px = ix * S.zoom - e.offsetX;      // giữ đúng điểm dưới con trỏ khi thu/phóng
  S.py = iy * S.zoom - e.offsetY;
  clampPan();
}, { passive: false });

/* ================= pointer ================= */
function hitHandle(sx, sy) {
  if (!S.sel) return null;
  const [x0, y0, x1, y1] = boxRect(S.sel);
  for (const [hx, hy] of [[x0, y0], [x1, y0], [x0, y1], [x1, y1]]) {
    const [px, py] = i2s(hx, hy);
    if (Math.abs(px - sx) < 10 && Math.abs(py - sy) < 10) return { hx, hy };
  }
  return null;
}
function hitBox(ix, iy) {
  for (let i = S.boxes.length - 1; i >= 0; i--) {
    const [x0, y0, x1, y1] = boxRect(S.boxes[i]);
    if (ix >= x0 - 2 && ix <= x1 + 2 && iy >= y0 - 2 && iy <= y1 + 2) return S.boxes[i];
  }
  return null;
}
cv.addEventListener("pointerdown", e => {
  if (!S.img) return;
  cv.setPointerCapture(e.pointerId);
  const sx = e.offsetX, sy = e.offsetY;
  const [ix, iy] = s2i(sx, sy);
  const h = hitHandle(sx, sy);           // handle của box đang chọn có ưu tiên tuyệt đối
  if (h) {
    S.drag = { type: "resize", h, orig: { ...S.sel } };
  } else {
    const b = hitBox(ix, iy);
    if (b) {
      S.sel = b; updateCardIndex();
      S.drag = { type: "move", b, ox: ix, oy: iy, orig: { ...b } };
    } else if (S.mode === "pan") {
      S.sel = null; updateCardIndex();
      S.drag = { type: "pan", sx, sy, px: S.px, py: S.py };
      cv.classList.add("panning");
    } else {
      S.drag = { type: "new", x0: ix, y0: iy, x1: ix, y1: iy };
    }
  }
  S.needDraw = true;
});
cv.addEventListener("pointermove", e => {
  if (!S.img) return;
  const sx = e.offsetX, sy = e.offsetY;
  const [ix, iy] = s2i(sx, sy);
  if (!S.drag) {
    const h = hitHandle(sx, sy);
    cv.className = h ? "resize" : (hitBox(ix, iy) ? "move" : (S.mode === "pan" ? "pan" : ""));
    return;
  }
  const d = S.drag;
  if (d.type === "pan") {
    S.px = d.px + (d.sx - sx);
    S.py = d.py + (d.sy - sy);
    clampPan();
  } else if (d.type === "new") {
    d.x1 = ix; d.y1 = iy; S.needDraw = true;
  } else if (d.type === "move" && d.b) {
    d.b.cx = Math.max(0, Math.min(1, d.orig.cx + (ix - d.ox) / S.nw));
    d.b.cy = Math.max(0, Math.min(1, d.orig.cy + (iy - d.oy) / S.nh));
    S.needDraw = true;
  } else if (d.type === "resize" && S.sel) {
    const b = S.sel;
    const L = Math.min(d.h.hx, ix) / S.nw, R = Math.max(d.h.hx, ix) / S.nw;
    const T = Math.min(d.h.hy, iy) / S.nh, B = Math.max(d.h.hy, iy) / S.nh;
    b.w = Math.max(0.01, R - L); b.h = Math.max(0.005, B - T);
    b.cx = (L + R) / 2; b.cy = (T + B) / 2;
    S.needDraw = true;
  }
});
cv.addEventListener("pointerup", () => {
  cv.classList.remove("panning");
  const d = S.drag; S.drag = null;
  if (!d) return;
  if (d.type === "new") {
    const x0 = Math.min(d.x0, d.x1), x1 = Math.max(d.x0, d.x1);
    const y0 = Math.min(d.y0, d.y1), y1 = Math.max(d.y0, d.y1);
    if ((x1 - x0) / S.nw < 0.02 || (y1 - y0) / S.nh < 0.01) { S.needDraw = true; toast("Box quá nhỏ — kéo to hơn"); return; }
    createBox((x0 + x1) / 2 / S.nw, (y0 + y1) / 2 / S.nh, (x1 - x0) / S.nw, (y1 - y0) / S.nh);
  } else if (d.type === "move" && d.b) {
    pushGeometry(d.b);
  } else if (d.type === "resize" && S.sel) {
    pushGeometry(S.sel);
  }
  S.needDraw = true;
});

/* ================= box API ================= */
async function createBox(cx, cy, w, h) {
  const r = await api(`/api/boxes?image_id=${IMG.id}`, "POST", { cx, cy, w, h });
  if (!r.ok) return toast("✋ " + r.error, 4000);
  S.boxes.push(r.box); S.sel = r.box;
  S.needDraw = true;                                 // box vừa thêm (bất đồng bộ) -> phải vẽ lại canvas
  ensureCard(r.box);
  refreshCounts();
}
async function pushGeometry(b) {
  const r = await api(`/api/boxes/${b.id}`, "POST", { cx: b.cx, cy: b.cy, w: b.w, h: b.h });
  if (!r.ok) return toast("✋ " + r.error, 4000);
  const c = cards.get(b.id);
  if (c) { c.dirty = true; ensureCard(b); }
  toast("Đã cập nhật box + cắt lại crop (vạch chia tự sinh lại).", 3200);
}
function refreshCounts() {
  const done = S.boxes.filter(b => b.text_clean).length;
  $("#boxcount").textContent = `Box: ${done}/${S.boxes.length} đã gán ký tự`;
}

/* ================= card OCR ================= */
let cropSeq = 0;
function ensureCard(b) {
  let c = cards.get(b.id);
  if (!c) {
    const el = document.createElement("div");
    el.className = "pcard";
    el.innerHTML = `
      <div class="pchead">
        <span class="tag"></span><span class="m"></span>
        <button class="btn danger small" style="padding:3px 8px;" title="Xoá box">🗑</button>
      </div>
      <div class="cropwrap"><canvas class="cropcv"></canvas></div>
      <div class="chips"></div>
      <div class="trow">
        <input class="textin" maxlength="14" placeholder="43A12345" spellcheck="false" autocomplete="off">
        <button class="btn refitbtn" title="Căn lại các vạch chia theo số ký tự đã gõ">↻ Căn vạch</button>
        <button class="btn savebtn">💾 Lưu</button>
      </div>
      <div class="hints"></div>
      <div class="savedat"></div>`;
    el.querySelector(".pchead .btn").onclick = async () => {
      if (!confirm("Xoá box này (kèm crop và nhãn)?")) return;
      const r = await api(`/api/boxes/${b.id}`, "DELETE");
      if (r.ok) {
        cards.delete(b.id); el.remove();
        S.boxes = S.boxes.filter(x => x.id !== b.id);
        if (S.sel === b) S.sel = null;
        S.needDraw = true;                           // box đã xoá phải biến mất khỏi canvas
        refreshCounts(); updateCardIndex();
      } else toast("✋ " + r.error);
    };
    el.querySelector(".savebtn").onclick = () => saveCard(b);
    el.querySelector(".refitbtn").onclick = () => refit(b, c, true);
    el.querySelector(".textin").oninput = e => { b.text = e.target.value; renderChips(b, c); renderHints(b, c); scheduleFit(b, c); };
    el.querySelector(".textin").onkeydown = e => { if (e.key === "Enter") saveCard(b); };
    cardsEl.appendChild(el);
    c = { el, b, img: null, splits: null, drag: null, dirty: false };
    cards.set(b.id, c);
    setupCropCanvas(b, c);
  }
  if (c.dirty) {
    c.img = null; c.splits = null; b.splits = null; c.dirty = false;
    c.el.querySelector(".savedat").textContent = "";
  }
  if (!c.img) loadCrop(b, c);
  c.el.querySelector(".textin").value = b.text || "";
  updateCardIndex();
}
/* --- căn vạch theo số ký tự đã gõ: số ô == số ký tự theo cấu tạo (server tính, xem imutil.fit_splits) --- */
const fitTimers = new Map();
function scheduleFit(b, c) {
  clearTimeout(fitTimers.get(b.id));
  fitTimers.set(b.id, setTimeout(() => refit(b, c, false), 350));
}
async function refit(b, c, force) {
  const n = clean(b.text || "").length;
  if (n < 1 || !c.img) return;
  const cells = c.splits ? c.splits.length - 1 : 0;
  if (!force && cells === n) return;                 // đã khớp: giữ nguyên vạch người gán đã kéo
  const r = await api(`/api/boxes/${b.id}/fit`, "POST", { n });
  if (r.ok && Array.isArray(r.splits) && r.splits.length === n + 1) {
    c.splits = r.splits;
    drawCrop(b, c);
    c.el.querySelector(".savedat").textContent = `↻ Đã căn ${n} ô theo số ký tự — kiểm tra bằng mắt, kéo vạch nếu lệch`;
  } else if (force) toast("✋ " + (r.error || "Không căn được vạch"));
}
function loadCrop(b, c) {
  const img = new Image();
  img.onload = () => {
    c.img = img;
    if (!c.splits && b.splits) {
      try { c.splits = JSON.parse(b.splits); } catch { c.splits = null; }
    }
    if (!c.splits) c.splits = autoSplit(img);
    drawCrop(b, c);
    if (clean(b.text || "").length >= 2) refit(b, c, false);   // đã có chuỗi mà chưa khớp ô -> căn luôn
  };
  img.onerror = () => toast("Không tải được crop của box #" + b.id);
  c.seq = ++cropSeq;
  img.src = `/api/crop/${b.id}/crop.png?v=q${cropSeq}`;
}
function updateCardIndex() {
  S.boxes.forEach((b, i) => {
    const c = cards.get(b.id); if (!c) return;
    c.el.querySelector(".tag").textContent = `Box #${i + 1}`;
    const ratio = (b.w * IMG.w) / Math.max(1, b.h * IMG.h);
    const wr = ratio > 6.5 || ratio < 1.6;
    c.el.querySelector(".m").textContent =
      `${Math.round(b.w * IMG.w)}×${Math.round(b.h * IMG.h)}px · D/R ≈ ${fmt(ratio)}${wr ? " (⚠ quét khung lệch chuẩn)" : ""}`;
    c.el.style.borderColor = S.sel === b ? "var(--acc)" : "";
    c.el.classList.toggle("saved", /^$/.test(b.text_clean || "") ? false : !!b.text_clean);
  });
}

/* --- tách ký tự Otsu + chiếu cột — GIỐNG hệt imutil.py của server --- */
function autoSplit(img) {
  const W = img.naturalWidth, H = img.naturalHeight;
  if (!W || !H) return [0, 1];
  const oc = document.createElement("canvas");
  oc.width = W; oc.height = H;
  const octx = oc.getContext("2d");
  octx.drawImage(img, 0, 0);
  const px = octx.getImageData(0, 0, W, H).data;
  const gray = new Uint8Array(W * H);
  const hist = new Float64Array(256);
  for (let i = 0, p = 0; i < gray.length; i++, p += 4) {
    const g = (px[p] * 77 + px[p + 1] * 151 + px[p + 2] * 28) >> 8;
    gray[i] = g; hist[g]++;
  }
  /* Otsu */
  let total = W * H, sumAll = 0, sumB = 0, wB = 0, best = 0, th = 128;
  for (let t = 0; t < 256; t++) sumAll += t * hist[t];
  for (let t = 0; t < 256; t++) {
    wB += hist[t];
    if (!wB) continue;
    const wF = total - wB;
    if (!wF) break;
    sumB += t * hist[t];
    const mB = sumB / wB, mF = (sumAll - sumB) / wF;
    const between = wB * wF * (mB - mF) * (mB - mF);
    if (between > best) { best = between; th = t; }
  }
  /* "mực" ký tự là lớp thiểu số */
  let dark = 0;
  for (let i = 0; i < gray.length; i++) if (gray[i] < th) dark++;
  const fgDark = dark <= total - dark;
  const cols = new Uint16Array(W);
  for (let y = 0; y < H; y++) {
    const row = y * W;
    for (let x = 0; x < W; x++) {
      if ((gray[row + x] < th) === fgDark) cols[x]++;
    }
  }
  const MIN_INK = 2, MIN_RUN = 2;
  const runs = [];
  let x = 0;
  while (x < W) {
    if (cols[x] >= MIN_INK) {
      let j = x;
      while (j < W && cols[j] >= MIN_INK) j++;
      if (j - x >= MIN_RUN) runs.push([x, j]);
      x = j;
    } else x++;
  }
  if (!runs.length) return [0, 1];
  const bounds = [0];
  for (let i = 0; i + 1 < runs.length; i++)
    bounds.push(+((runs[i][1] + runs[i + 1][0]) / 2 / W).toFixed(4));
  bounds.push(1);
  return bounds;
}

function drawCrop(b, c) {
  const el = c.el.querySelector(".cropcv");
  const img = c.img;
  if (!img) return;
  const cw = el.parentElement.clientWidth || 360;
  const scale = Math.min(cw / img.naturalWidth, 4);
  el.width = Math.max(2, Math.round(img.naturalWidth * scale * dpr));
  el.height = Math.max(2, Math.round(img.naturalHeight * scale * dpr));
  el.style.width = Math.round(img.naturalWidth * scale) + "px";
  const g = el.getContext("2d");
  g.imageSmoothingEnabled = scale < 1.02;
  g.drawImage(img, 0, 0, el.width, el.height);
  g.scale(dpr, dpr);
  const dw = img.naturalWidth * scale;
  c.el.dataset.w = img.naturalWidth;
  const sp = c.splits || [0, 1];
  for (let i = 0; i + 1 < sp.length; i++) {
    const x0 = (sp[i] || 0) * dw, x1 = (sp[i + 1] || 1) * dw;
    g.fillStyle = i % 2 ? "rgba(76,194,255,.14)" : "rgba(53,180,95,.14)";
    g.fillRect(x0, 0, x1 - x0, img.naturalHeight * scale);
  }
  sp.slice(1, -1).forEach(s => {
    const x = s * dw;
    g.strokeStyle = "#ffb84d"; g.lineWidth = 2;
    g.beginPath(); g.moveTo(x, 0); g.lineTo(x, img.naturalHeight * scale); g.stroke();
  });
  renderChips(b, c);
  renderHints(b, c);
}
function setupCropCanvas(b, c) {
  const el = c.el.querySelector(".cropcv");
  el.addEventListener("pointerdown", e => {
    if (!c.splits || c.splits.length < 3) return;
    el.setPointerCapture(e.pointerId);
    const rect = el.getBoundingClientRect();
    const fr = (e.clientX - rect.left) / rect.width;
    let bi = -1, bd = 1;
    c.splits.forEach((s, i) => {
      if (i === 0 || i === c.splits.length - 1) return;
      const d = Math.abs(s - fr);
      if (d < bd) { bd = d; bi = i; }
    });
    if (bi < 1 || bd * rect.width > 14) return;
    c.drag = { bi };
  });
  el.addEventListener("pointermove", e => {
    if (!c.drag) return;
    const rect = el.getBoundingClientRect();
    let fr = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width));
    const lo = c.splits[c.drag.bi - 1] + 0.02, hi = c.splits[c.drag.bi + 1] - 0.02;
    c.splits[c.drag.bi] = Math.min(hi, Math.max(lo, fr));
    drawCrop(b, c);
  });
  el.addEventListener("pointerup", () => { c.drag = null; });
}
function renderChips(b, c) {
  const el = c.el.querySelector(".chips");
  el.innerHTML = "";
  const cells = c.splits ? c.splits.length - 1 : 0;
  const text = clean(b.text);
  const match = cells === text.length;
  const n = Math.min(Math.max(cells, text.length), 22);
  for (let i = 0; i < n; i++) {
    const s = document.createElement("span");
    s.className = "c" + (match ? "" : " bad");
    s.textContent = text[i] || "□";
    el.appendChild(s);
  }
  if (!cells) {
    const w = document.createElement("span");
    w.className = "c bad"; w.textContent = "chưa tách được ô (nền trắng? kéo tay 2 vạch)";
    el.appendChild(w);
  }
}
function renderHints(b, c) {
  const el = c.el.querySelector(".hints");
  const t = clean(b.text || "");
  const cells = c.splits ? c.splits.length - 1 : 0;
  const hs = [`Ô tách: <b>${cells}</b> · Đã gõ: <b>${t.length}</b>`];
  if (!t.length) {
    hs.push(`<span class="warn">Gõ chuỗi ký tự (VD 43A12345)</span>`);
  } else {
    if (t.length < 7 || t.length > 10)
      hs.push(`<span class="warn">${t.length} ký tự — biển VN thường 7–10</span>`);
    else hs.push(`<span class="ok">${t.length} ký tự ✓</span>`);
    if (!/^[0-9]{2}[A-Z]/.test(t))
      hs.push(`<span class="warn">2 số đầu + 1 chữ (43A...)</span>`);
    for (const ch of t)
      if (BANNED.includes(ch)) { hs.push(`<span class="warn">CharNet không dùng ${ch} (I/J/O/Q/W)</span>`); break; }
    if (cells && cells !== t.length)
      hs.push(`<span class="bad">Vạch chia ${cells} ≠ ${t.length} ký tự — kéo vạch để khớp</span>`);
    else if (cells === t.length && cells)
      hs.push(`<span class="ok">Khớp vạch chia ✓</span>`);
  }
  el.innerHTML = hs.map(h => `<span class="h">${h}</span>`).join(" ");
}
async function saveCard(b) {
  const c = cards.get(b.id);
  const textRaw = c.el.querySelector(".textin").value;
  if (!c.splits) { toast("Chưa có vạch chia (crop chưa nạp) — Thử lại sau."); return; }
  clearTimeout(fitTimers.get(b.id));
  await refit(b, c, false);                          // bấm Lưu khi chưa kịp debounce -> căn trước khi kiểm tra
  if (!clean(textRaw)) {
    if (!confirm("Nội dung trống! Lưu box KHÔNG nhãn?")) return;
  } else if (c.splits.length - 1 !== clean(textRaw).length) {
    if (!confirm("Vạch chia không khớp số ký tự — vẫn lưu? (ảnh này sẽ bị thiếu/mismatch khi xuất OCR)")) return;
  }
  const r = await api(`/api/boxes/${b.id}/text`, "POST", { text: textRaw, splits: c.splits });
  if (!r.ok) return toast("✋ " + r.error, 4000);
  b.text = textRaw; b.text_clean = r.text_clean; b.splits = JSON.stringify(c.splits);
  c.el.querySelector(".savedat").textContent = "✓ Đã lưu · " + new Date().toLocaleTimeString("vi-VN");
  updateCardIndex(); refreshCounts();
  S.needDraw = true;                                 // box đã lưu đổi sang viền xanh + hiện chuỗi
  toast("Đã lưu nhãn OCR.");
}

/* ================= toolbar ================= */
const mDraw = $("#mDraw"), mPan = $("#mPan");
function setMode(m) {
  S.mode = m;
  if (m === "draw") { mDraw.classList.add("tact"); mPan.classList.remove("tact"); }
  else { mPan.classList.add("tact"); mDraw.classList.remove("tact"); }
  cv.className = m === "pan" ? "pan" : "";
}
mDraw.onclick = () => setMode("draw");
mPan.onclick = () => setMode("pan");

window.addEventListener("keydown", e => {
  if (e.target.tagName === "INPUT") {
    if (e.key === "Escape") e.target.blur();
    return;
  }
  if (e.key === "Escape" && S.drag) { S.drag = null; S.needDraw = true; }
  const k = e.key.toLowerCase();
  if (k === "b") setMode("draw");
  if (k === "v") setMode("pan");
  if ((e.key === "Delete" || e.key === "Backspace") && S.sel) {
    const c = cards.get(S.sel.id);
    if (c) c.el.querySelector(".pchead .btn").click();
  }
});

/* ================= nút trên ================= */
$("#btnSubmit").onclick = async () => {
  const missing = S.boxes.filter(b => !b.text_clean);
  if (missing.length) {
    if (!confirm(`Còn ${missing.length} box chưa gán ký tự — vẫn hoàn tất? (box thiếu nhãn sẽ KHÔNG vào dataset OCR)`)) return;
  } else if (S.boxes.length) {
    if (!confirm("Hoàn tất ảnh này và chuyển sang ảnh kế tiếp?")) return;
  }
  const r = await api(`/api/images/${IMG.id}/submit`);
  if (!r.ok) return toast("✋ " + r.error, 4500);
  const sy = r.sync || {};
  toast(sy.ok === false
    ? "⚠ Hoàn tất, nhưng ghi vào Data/ lỗi: " + sy.error + " (server tự ghi bù lần sau)"
    : `✔ Hoàn tất — đã ghi vào Data/ (${sy.chars || 0} ô ký tự${sy.bad ? ", " + sy.bad + " box lệch vạch" : ""}). Đang claim ảnh kế tiếp...`, 3500);
  const c = await api("/api/claim");
  if (c.ok && c.image_id) location.href = "/label/" + c.image_id;
  else location.href = "/label";
};
$("#btnSkip").onclick = async () => {
  const why = prompt("Lý do bỏ qua (ảnh mờ, trùng, không thấy biển...):", "ảnh mờ");
  if (why === null) return;
  const r = await api(`/api/images/${IMG.id}/skip`, "POST", { reason: why });
  if (!r.ok) return toast("✋ " + r.error, 4500);
  toast("Đã bỏ qua — claim ảnh kế tiếp...");
  const c = await api("/api/claim");
  if (c.ok && c.image_id) location.href = "/label/" + c.image_id;
  else location.href = "/label";
};
window.addEventListener("beforeunload", () => {
  if (IMG.status === "in_progress")
    navigator.sendBeacon(`/api/images/${IMG.id}/release`);
});

/* ================= giữ khoá ================= */
setInterval(async () => {
  if (IMG.status !== "in_progress" || IMG.locked_by !== boot.user) return; // không phải ảnh mình — không nhịp
  const r = await api(`/api/images/${IMG.id}/ping`);
  if (!r.ok) $("#lostlock").style.display = "flex";
}, 60000);

/* ================= boot ================= */
const img = new Image();
const IMG_STATE = { loaded: false, failed: false };

/* Khung "Đang tải ảnh…" cho tới khi ảnh hiện xong — không để nền đen kỳ bí,
   lỗi thì cho phép nhấp thử lại (dù tunnel đang chậm hay cache cũ). */
function bootLayout() {
  const w = Math.min(wrap.clientWidth || 720, 1700);
  const fitH = Math.min(w * 3 / 4, window.innerHeight * 0.80);
  cv.width = Math.round(w * dpr);
  cv.height = Math.round(fitH * dpr);
  cv.style.height = Math.round(fitH) + "px";
}
function paintLoader() {
  if (IMG_STATE.loaded) return;
  bootLayout();
  ctx.save(); ctx.scale(dpr, dpr);
  const W = cv.width / dpr, H = cv.height / dpr;
  ctx.fillStyle = "#0b1420"; ctx.fillRect(0, 0, W, H);
  ctx.textAlign = "center";
  if (!IMG_STATE.failed) {
    ctx.fillStyle = "#9fb6d8"; ctx.font = "600 18px 'Segoe UI', system-ui";
    ctx.fillText("⏳ Đang tải ảnh…", W / 2, H / 2);
  } else {
    ctx.fillStyle = "#e26b6b"; ctx.font = "600 18px 'Segoe UI', system-ui";
    ctx.fillText("Không tải được ảnh hiển thị", W / 2, H / 2 - 12);
    ctx.fillStyle = "#dde4ee"; ctx.font = "500 14px 'Segoe UI', system-ui";
    ctx.fillText("NHẤP vào khung này để thử lại (hoặc F5 để nạp trang mới).", W / 2, H / 2 + 16);
  }
  ctx.restore();
  setTimeout(paintLoader, 150);
}

img.onload = () => {
  IMG_STATE.loaded = true;
  S.img = img; S.nw = img.naturalWidth; S.nh = img.naturalHeight;
  resizeCanvas();
  S.boxes.forEach(ensureCard);
  refreshCounts();
};
img.onerror = () => {
  IMG_STATE.failed = true;
  toast("Không tải được ảnh hiển thị — nhấp vào khung ảnh để thử lại.");
};
cv.addEventListener("click", () => {
  if (IMG_STATE.failed) {                     // người dùng chủ động thử lại
    IMG_STATE.failed = false;
    img.src = `/api/image/${IMG.id}/display?r=${Date.now()}`;   // né cache cũ
  }
});
paintLoader();
img.src = `/api/image/${IMG.id}/display`;
setMode("draw");
window.__LBL = S;   // cột mốc debug; không ảnh hưởng logic
if (!S.boxes.length)
  $("#lockinfo").textContent =
    IMG.status === "in_progress" ? `🔒 khoá cho ${IMG.locked_by}` : "chưa claim (xem chung)";
setTimeout(() => { if (!S.boxes.length) toast("Kéo chuột trên ảnh để vẽ box biển số!", 5000); }, 900);
});
