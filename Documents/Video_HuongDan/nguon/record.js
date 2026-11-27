// Quay thao tác THẬT trên giao diện gán nhãn (server sandbox) -> chuỗi ảnh + manifest cho compose.py
const puppeteer = require('puppeteer-core');
const fs = require('fs');
const BASE = 'http://localhost:8766';
const OUT = '/tmp/video_build/frames';
const W = 1400, Hh = 788, DSF = 1920 / 1400;
const story = JSON.parse(fs.readFileSync('/tmp/video_build/storyboard.json', 'utf8'));
const until = process.argv.includes('--until') ? process.argv[process.argv.indexOf('--until') + 1] : null;
const sleep = ms => new Promise(r => setTimeout(r, ms));

let page, mouse = null, cur = null, lastBoxId = null, clickFlag = false;
const manifest = {};

async function snap(o = {}) {
  const arr = manifest[cur];
  const file = `${OUT}/${cur}/${String(arr.length).padStart(4, '0')}.jpg`;
  await page.screenshot({ path: file, type: 'jpeg', quality: 90 });
  arr.push({ file, mouse: mouse ? [...mouse] : null, hl: o.hl || [], zoom: o.zoom || null,
             note: o.note || null, click: clickFlag || !!o.click });
  clickFlag = false;
}
async function rectOf(sel, nth = 0) {
  const r = await page.evaluate((s, n) => {
    const e = document.querySelectorAll(s)[n]; if (!e) return null;
    const b = e.getBoundingClientRect(); return [b.x, b.y, b.width, b.height];
  }, sel, nth);
  if (!r) throw new Error('không thấy phần tử ' + sel + '#' + nth);
  return r;
}
async function H(sel, text, color = '#ffd34d', nth = 0, pad = 6) {
  const [x, y, w, h] = await rectOf(sel, nth);
  return { rect: [x - pad, y - pad, w + 2 * pad, h + 2 * pad], text, color };
}
const mv = async (x, y) => { mouse = [x, y]; await page.mouse.move(x, y); };
async function glide(x1, y1, steps = 8, o = {}) {
  const [x0, y0] = mouse || [x1 - 120, y1 - 80];
  for (let i = 1; i <= steps; i++) {
    const t = i / steps, e = t * t * (3 - 2 * t);
    await mv(x0 + (x1 - x0) * e, y0 + (y1 - y0) * e); await snap(o);
  }
}
const center = r => [r[0] + r[2] / 2, r[1] + r[3] / 2];
async function clickAt(x, y, nav = false) {
  clickFlag = true; await snap({});
  if (nav) await Promise.all([page.waitForNavigation({ waitUntil: 'load' }), page.mouse.click(x, y)]);
  else await page.mouse.click(x, y);
}
async function imgPoint(u, v) {                    // toạ độ chuẩn hoá của ảnh -> toạ độ trang (CSS px), chưa zoom
  return page.evaluate((u, v) => {
    const cv = document.getElementById('cv'), r = cv.getBoundingClientRect();
    const im = JSON.parse(document.getElementById('boot').textContent).image;
    const a = im.h / im.w, cw = r.width, ch = r.height;
    const iw = Math.min(cw, ch / a), ih = iw * a;
    return [r.left + (cw - iw) / 2 + u * iw, r.top + (ch - ih) / 2 + v * ih];
  }, u, v);
}
async function drawBox(u0, v0, u1, v1, hlSel) {
  const [x0, y0] = await imgPoint(u0, v0), [x1, y1] = await imgPoint(u1, v1);
  await glide(x0, y0, 9);
  await page.mouse.down(); await snap({});
  const n = 12;
  for (let i = 1; i <= n; i++) { const t = i / n; await mv(x0 + (x1 - x0) * t, y0 + (y1 - y0) * t); await snap({}); }
  await page.mouse.up(); await sleep(700);
  await snap({});
}
function zoomAround(x0, y0, x1, y1, minW = 520) {  // vùng 16:9 (CSS px) quanh (x0,y0)-(x1,y1)
  let w = Math.max((x1 - x0) * 3.4, minW), h = w * 9 / 16;
  let cx = (x0 + x1) / 2, cy = (y0 + y1) / 2;
  cx = Math.min(Math.max(cx, w / 2), W - w / 2); cy = Math.min(Math.max(cy, h / 2), Hh - h / 2);
  return [cx - w / 2, cy - h / 2, w, h];
}
async function typeText(text, inputRect, o = {}) {
  const [cx, cy] = center(inputRect);
  await glide(cx, cy, 6, o); await clickAt(cx, cy);
  for (const ch of text) { await page.keyboard.type(ch); await sleep(110); await snap(o); }
}
async function scrollToCard(nth) {
  await page.evaluate(n => document.querySelectorAll('.pcard')[n].scrollIntoView({ block: 'center', behavior: 'instant' }), nth);
  await sleep(350);
}
async function scrollTop() { await page.evaluate(() => window.scrollTo(0, 0)); await sleep(350); }
async function fitSplits(bid, n) {
  return page.evaluate(async (bid, n) => (await (await fetch(`/api/boxes/${bid}/fit`, {
    method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ n }) })).json()).splits, bid, n);
}
async function dragLine(bid, n, k, dx, cardNth = 0) {  // kéo vạch trong thẻ (k = chỉ số vạch bên trong, 1..n-1)
  const sp = await fitSplits(bid, n); const [rx, ry, rw, rh] = await rectOf('.pcard .cropcv', cardNth);
  const x = rx + sp[k] * rw, y = ry + rh / 2;
  await glide(x, y, 6);
  await page.mouse.down(); await snap({});
  for (let i = 1; i <= 8; i++) { await mv(x + dx * i / 8, y); await snap({}); }
  await page.mouse.up(); await sleep(250); await snap({});
}

// ------------------------------------------------------------------ các beat ------
const ACT = {
  async login1() {
    await page.goto(BASE + '/'); await sleep(700);
    const note = { text: 'Link do người phụ trách gửi cho bạn  (vd: https://…trycloudflare.com)', pos: 'top' };
    for (let i = 0; i < 4; i++) await snap({ note });
  },
  async login2() {
    const r = await rectOf('header input[name=name]'); const [cx, cy] = center(r);
    await snap({ hl: [await H('header .user', 'Nhập tên ở góc phải')] });
    await glide(cx, cy, 8); await clickAt(cx, cy);
    for (const ch of 'minh_anh') { await page.keyboard.type(ch); await sleep(100); await snap({ hl: [await H('header .user', 'Nhập tên ở góc phải')] }); }
    const b = center(await rectOf('header form button'));
    await glide(b[0], b[1], 6, { hl: [await H('header form button', 'Bấm "Vào"')] });
    await clickAt(b[0], b[1], true); await sleep(600);
    await snap({ hl: [await H('.uname', 'Tên của bạn')] }); await snap({ hl: [await H('.uname', 'Tên của bạn')] });
  },
  async login3() {
    const g = center(await rectOf('#golabel'));
    await glide(g[0], g[1], 8, { hl: [await H('#golabel', 'Bắt đầu gán ngay')] });
    await clickAt(g[0], g[1], true); await sleep(600);
    const c = center(await rectOf('#claim'));
    await snap({ hl: [await H('#claim', 'Lấy ảnh kế tiếp')] });
    await glide(c[0], c[1], 8, { hl: [await H('#claim', 'Lấy ảnh kế tiếp')] });
    await clickAt(c[0], c[1], true);
    await page.waitForSelector('#cv'); await sleep(1500);
    await snap({});
  },
  async login4() {
    const hl = [await H('.stagebar', 'Ảnh đang được giữ riêng cho bạn trong 30 phút', '#4cc2ff', 0, 8)];
    for (let i = 0; i < 3; i++) await snap({ hl });
  },
  async ui1() {
    const hl = [await H('.toolbar', 'Công cụ: Vẽ box (phím B) · Kéo ảnh (phím V)')];
    for (let i = 0; i < 3; i++) await snap({ hl });
  },
  async ui2() {
    const r = await rectOf('#cv'); const [cx, cy] = center(r);
    const hl = [await H('#cv', 'Ảnh cần gán — lăn chuột để phóng to / thu nhỏ', '#ffd34d', 0, 2)];
    await glide(cx, cy, 6, { hl });
    for (let i = 0; i < 4; i++) { await page.mouse.wheel({ deltaY: -200 }); await sleep(120); await snap({ hl }); }
    await snap({ hl });
    for (let i = 0; i < 4; i++) { await page.mouse.wheel({ deltaY: 200 }); await sleep(120); await snap({ hl }); }
    await page.reload(); await page.waitForSelector('#cv'); await sleep(1300);   // về lại khung ban đầu
    mouse = null; await snap({ hl });
  },
  async ui3() {
    const side = await H('.side', 'Thẻ của từng box hiện ở đây', '#35b45f', 0, 4);
    await snap({ hl: [side] }); await snap({ hl: [side] });
    const hl2 = [await H('#btnSkip', 'Bỏ qua ảnh'), await H('#btnSubmit', 'Hoàn tất ảnh', '#35b45f')];
    for (let i = 0; i < 3; i++) await snap({ hl: hl2 });
  },
  async draw1() {
    await snap({ hl: [await H('#mDraw', 'Chế độ vẽ box (phím B)')] });
    await page.keyboard.press('b'); await snap({ hl: [await H('#mDraw', 'Chế độ vẽ box (phím B)')] });
    await drawBox(0.406, 0.572, 0.664, 0.616);
  },
  async draw2() {
    const [x0, y0] = await imgPoint(0.406, 0.572), [x1, y1] = await imgPoint(0.664, 0.616);
    const zoom = zoomAround(x0, y0, x1, y1);
    const note = { text: 'Box ÔM SÁT dòng chữ  ·  không lấy vệt đen cản xe / viền biển', pos: 'top' };
    for (let i = 0; i < 4; i++) await snap({ zoom, note });
  },
  async type1() {
    const hl = [await H('.pcard', 'Thẻ của box', '#4cc2ff', 0, 4)];
    await snap({ hl });
    await typeText('47A54468', await rectOf('.pcard .textin'), { hl: [await H('.pcard .textin', 'Gõ chuỗi ký tự')] });
    await sleep(900);
    await snap({ hl: [await H('.pcard .textin', 'Chữ in hoa + số, bỏ  -  và  .')] });
  },
  async type2() {
    const note = { text: 'Biển  47A-544.68   →   gõ   47A54468', pos: 'center' };
    for (let i = 0; i < 3; i++) await snap({ note, hl: [await H('.pcard .textin', '')] });
  },
  async type3() {
    const note = { text: 'KHÔNG dùng các chữ:  I   J   O   Q   W', pos: 'center', color: '#ff6b6b' };
    for (let i = 0; i < 3; i++) await snap({ note });
  },
  async lines1() {
    const hl = [await H('.pcard .cropcv', 'Vạch cam = ranh giữa các ký tự', '#ffb84d', 0, 3), await H('.pcard .chips', 'Số ô = số ký tự', '#35b45f')];
    const r = await rectOf('.pcard');
    const zoom = zoomAround(r[0], r[1], r[0] + r[2], r[1] + r[3] * 0.55, 560);
    for (let i = 0; i < 3; i++) await snap({ hl, zoom });
  },
  async lines2() {
    const r = await rectOf('.pcard'); const zoom = zoomAround(r[0], r[1], r[0] + r[2], r[1] + r[3] * 0.55, 560);
    const hl = [await H('.pcard .cropcv', 'Mỗi vạch phải nằm GIỮA hai ký tự', '#ffb84d', 0, 3)];
    await snap({ hl, zoom });
    await dragLine(lastBoxId, 8, 3, 22);                 // làm lệch một vạch
    await snap({ hl: [await H('.pcard .cropcv', 'Vạch bị lệch → kéo lại cho đúng', '#ff6b6b', 0, 3)], zoom });
    await snap({ hl: [await H('.pcard .cropcv', 'Vạch bị lệch → kéo lại cho đúng', '#ff6b6b', 0, 3)], zoom });
    await dragLine(lastBoxId, 8, 3, -22);                // kéo về đúng chỗ
    await snap({ hl: [await H('.pcard .cropcv', 'Đã đúng', '#35b45f', 0, 3)], zoom });
  },
  async lines3() {
    const r = await rectOf('.pcard'); const zoom = zoomAround(r[0], r[1], r[0] + r[2], r[1] + r[3] * 0.7, 600);
    await dragLine(lastBoxId, 8, 5, -26);                // lại làm lệch
    await snap({ zoom });
    const b = center(await rectOf('.pcard .refitbtn'));
    await glide(b[0], b[1], 7, { zoom, hl: [await H('.pcard .refitbtn', 'Căn lại vạch', '#4cc2ff')] });
    await clickAt(b[0], b[1]); await sleep(900);
    for (let i = 0; i < 3; i++) await snap({ zoom, hl: [await H('.pcard .cropcv', 'Vạch đã được căn lại', '#35b45f', 0, 3)] });
  },
  async lines4() {
    const r = await rectOf('.pcard .cropcv'); const zoom = zoomAround(r[0], r[1], r[0] + r[2], r[1] + r[3], 480);
    const note = { text: 'Dấu  -  và  .  nằm trong ô của ký tự bên cạnh (không có ô riêng)', pos: 'top' };
    for (let i = 0; i < 4; i++) await snap({ zoom, note });
  },
  async save1() {
    const b = center(await rectOf('.pcard .savebtn'));
    const hl = [await H('.pcard .savebtn', 'Lưu (hoặc nhấn Enter)', '#35b45f')];
    await glide(b[0], b[1], 8, { hl }); await clickAt(b[0], b[1]); await sleep(700);
    for (let i = 0; i < 3; i++) await snap({ hl: [await H('.pcard .savedat', 'Đã lưu', '#35b45f')] });
  },
  async save2() {
    const b = center(await rectOf('#btnSubmit'));
    const hl = [await H('#btnSubmit', 'Hoàn tất & sang tiếp', '#35b45f')];
    await snap({ hl }); await glide(b[0], b[1], 8, { hl });
    await clickAt(b[0], b[1], false);                    // hộp thoại xác nhận được tự đồng ý
    await page.waitForNavigation({ waitUntil: 'load', timeout: 15000 }); await sleep(1500);
    mouse = null; await snap({});
  },
  async save3() {
    const note = { text: 'Đã ghi ảnh + nhãn vào thư mục dữ liệu — sang ảnh kế tiếp', pos: 'top', color: '#35b45f' };
    for (let i = 0; i < 4; i++) await snap({ note });
  },
  async two1() {
    await drawBox(0.435, 0.450, 0.517, 0.484);
    await drawBox(0.410, 0.486, 0.538, 0.515);
  },
  async two2() {
    await typeText('61A', await rectOf('.pcard .textin', 0), { hl: [await H('.pcard .textin', 'Box trên: 61A', '#ffd34d', 0)] });
    await sleep(800);
    await scrollToCard(1);
    const n2 = { text: 'Box thứ hai nằm phía dưới — cuộn xuống để gõ', pos: 'top' };
    await snap({ note: n2 }); await snap({ note: n2 });
    await typeText('12345', await rectOf('.pcard .textin', 1), { hl: [await H('.pcard .textin', 'Box dưới: 12345', '#ffd34d', 1)] });
    await sleep(900); await snap({});
    await scrollTop(); await snap({});
  },
  async two3() {
    const [x0, y0] = await imgPoint(0.410, 0.450), [x1, y1] = await imgPoint(0.538, 0.515);
    const zoom = zoomAround(x0, y0, x1, y1, 480);
    const note = { text: 'Hai box KHÔNG chồng lên chữ của nhau', pos: 'top' };
    for (let i = 0; i < 4; i++) await snap({ zoom, note });
  },
  async two4() {
    let b = center(await rectOf('.pcard .savebtn', 0));
    await glide(b[0], b[1], 6, { hl: [await H('.pcard .savebtn', 'Lưu', '#35b45f', 0)] });
    await clickAt(b[0], b[1]); await sleep(600); await snap({});
    await scrollToCard(1);
    b = center(await rectOf('.pcard .savebtn', 1));
    await glide(b[0], b[1], 6, { hl: [await H('.pcard .savebtn', 'Lưu', '#35b45f', 1)] });
    await clickAt(b[0], b[1]); await sleep(600); await snap({});
    await scrollTop();
    const s = center(await rectOf('#btnSubmit'));
    await glide(s[0], s[1], 6, { hl: [await H('#btnSubmit', 'Hoàn tất', '#35b45f')] });
    await clickAt(s[0], s[1], false);
    await page.waitForNavigation({ waitUntil: 'load', timeout: 15000 }); await sleep(1500);
    mouse = null; await snap({});
  },
  async multi1() {                                       // ảnh 3 xe: dựng sẵn 3 box + nhãn rồi tải lại để minh hoạ kết quả
    const specs = [[0.172, 0.383, 0.392, 0.445, '59C12345'], [0.493, 0.375, 0.700, 0.490, '59A85339'], [0.329, 0.726, 0.558, 0.775, '47A54489']];
    const iid = await page.evaluate(() => JSON.parse(document.getElementById('boot').textContent).image.id);
    for (const [x0, y0, x1, y1, t] of specs) {
      await page.evaluate(async (iid, x0, y0, x1, y1, t) => {
        const post = (u, b) => fetch(u, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(b) }).then(r => r.json());
        const r = await post(`/api/boxes?image_id=${iid}`, { cx: (x0 + x1) / 2, cy: (y0 + y1) / 2, w: x1 - x0, h: y1 - y0 });
        const fit = await post(`/api/boxes/${r.box.id}/fit`, { n: t.length });
        await post(`/api/boxes/${r.box.id}/text`, { text: t, splits: fit.splits });
      }, iid, x0, y0, x1, y1, t);
    }
    await page.reload(); await page.waitForSelector('.pcard .chips .c'); await sleep(1500);
    const [ax, ay] = await imgPoint(0.172, 0.375), [bx, by] = await imgPoint(0.700, 0.775);
    const zoom = zoomAround(ax, ay, bx, by, 560);
    for (let i = 0; i < 3; i++) await snap({ zoom, note: { text: 'Mỗi biển đọc được có MỘT box riêng', pos: 'top', color: '#35b45f' } });
  },
  async multi2() {
    const [ax, ay] = await imgPoint(0.172, 0.375), [bx, by] = await imgPoint(0.700, 0.775);
    const zoom = zoomAround(ax, ay, bx, by, 560);
    const note = { text: 'Còn biển nhìn thấy mà CHƯA có box → ĐỪNG bấm Hoàn tất', pos: 'top', color: '#ff6b6b' };
    for (let i = 0; i < 4; i++) await snap({ note, zoom });
  },
  async skip1() {
    const hl = [await H('#btnSkip', 'Bỏ qua (kèm lý do)', '#ffd34d')];
    for (let i = 0; i < 3; i++) await snap({ hl });
  },
  async skip2() {
    const note = { text: 'BỎ QUA khi:\n• ảnh trùng: 335.jpg · 336.jpg · 385.jpg\n• ảnh mờ nặng / không có biển\n• có biển nhưng không đọc nổi\n• biển nghiêng quá nhiều', pos: 'center', color: '#ffb84d' };
    for (let i = 0; i < 4; i++) await snap({ note, hl: [await H('#btnSkip', '', '#ffd34d')] });
  },
  async review1() {
    await page.goto(BASE + '/review?st=labeled'); await sleep(900);
    const hl = [await H('.grid .card:first-child a.btn', 'Mở để sửa', '#35b45f')];
    const o = center(await rectOf('.grid .card:first-child a.btn'));
    await glide(o[0], o[1], 8, { hl }); await snap({ hl }); await snap({ hl });
  },
  async review2() {
    const hl = [await H('.grid .card:first-child button.danger', 'KHÔNG bấm Xoá', '#ff6b6b')];
    const d = center(await rectOf('.grid .card:first-child button.danger'));
    await glide(d[0], d[1] - 18, 6, { hl });
    for (let i = 0; i < 3; i++) await snap({ hl });
  },
};

(async () => {
  const browser = await puppeteer.launch({
    executablePath: '/Applications/Brave Browser.app/Contents/MacOS/Brave Browser',
    headless: true, args: ['--no-sandbox', `--window-size=${W},${Hh}`],
    defaultViewport: { width: W, height: Hh, deviceScaleFactor: DSF } });
  page = await browser.newPage();
  page.on('dialog', async d => { await d.accept(); });
  page.on('pageerror', e => console.log('   [PAGE ERROR]', e.message));
  page.on('response', async r => {
    try { if (r.request().method() === 'POST' && /\/api\/boxes\?image_id/.test(r.url())) lastBoxId = (await r.json()).box.id; } catch (e) {}
  });
  const live = story.filter(b => b.kind === 'live');
  for (const b of live) {
    cur = b.id; manifest[cur] = []; fs.mkdirSync(`${OUT}/${cur}`, { recursive: true });
    await ACT[b.id]();
    console.log(`beat ${b.id}: ${manifest[cur].length} khung`);
    fs.writeFileSync('/tmp/video_build/frames.json', JSON.stringify({ W, H: Hh, DSF, manifest }));
    if (until && b.id === until) break;
  }
  await browser.close();
  console.log('XONG quay:', Object.values(manifest).reduce((a, x) => a + x.length, 0), 'khung');
})().catch(e => { console.error('LỖI QUAY', e); process.exit(2); });
