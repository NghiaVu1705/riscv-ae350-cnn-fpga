"""Generate random two-line cards for local OCR adaptation.

Optional --glyphs contains subfolders named 0..9, A..Z with tightly cropped
dark-on-light glyphs. No whole reference cards or plate strings are used.
Validation uses separate fonts and excludes all local glyphs.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from common import ALPHABET
from synth_plates import discover_fonts


def glyph_bank(fonts, folder):
    bank = {ch: [] for ch in ALPHABET}
    for path in fonts:
        font = ImageFont.truetype(path, 52)
        for ch in bank:
            img = Image.new("L", (100, 100))
            ImageDraw.Draw(img).text((4, 4), ch, font=font, fill=255)
            bank[ch].append(np.array(img.crop(img.getbbox())))
    local = {}
    if folder:
        for path in sorted(folder.glob("*/*.png")):
            ch = path.parent.name
            if ch in bank:
                local.setdefault(ch, []).append(255 - cv2.imread(str(path), 0))
    return bank, local


def sample(rng, bank, local, detector=False):
    u = rng.uniform
    letters = ALPHABET[10:]
    # Sample optional local letters often enough to learn their strokes.
    local_letters = [ch for ch in local if ch in letters]
    def letter():
        if local_letters and rng.random() < .52:
            return rng.choice(local_letters)
        return rng.choice(list(letters))

    series = letter()
    if rng.random() < .72:
        series += letter() if rng.random() < .65 else rng.choice(list(ALPHABET[:10]))
    head = str(rng.integers(10, 100)) + "-" + series
    tail = f"{rng.integers(1000):03d}.{rng.integers(100):02d}"
    font = rng.integers(len(bank["0"]))
    height, width = 160, int(u(195, 296))
    paper = int(u(140, 237))
    card = np.full((height, width), paper, np.uint8)
    ink = int(u(5, min(106, paper - 63)))
    for row, line in enumerate((head, tail)):
        h = int(u(30, 52) if not row else u(40, 57))
        line_width = int(width * (u(.50,.87) if not row else u(.68,.94)))
        w = line_width / (len(line) - .55)
        x = (width - line_width) / 2 + u(-.025,.025)*width
        y = (42 if not row else 110) + u(-6, 6)
        for ch in line:
            if ch in "-.":
                if ch == ".":
                    cv2.circle(card, (int(x + .22*w), int(y+.36*h)), int(u(.07,.14)*h), ink, -1)
                elif rng.random() < .67:
                    cv2.line(card, (int(x), int(y)), (int(x+.43*w), int(y+u(-4,4))), ink, int(u(3,8)))
                x += w*.45
                continue
            g = bank[ch][font]
            if ch in local and rng.random() < .86:
                g = local[ch][rng.integers(len(local[ch]))]
            gw, gh = round(w*u(.65,.94)), round(h*u(.88,1.09))
            left, top = int(x + (w-gw)/2), int(y-gh/2+u(-3,3))
            patch = cv2.resize(g,(gw,gh)).astype(np.float32)/255
            card[top:top+gh, left:left+gw] = paper - patch*(paper-ink)
            x += w
    # Hands and backdrop only appear outside the label.
    scene = np.full((400, 560), int(u(70, 245)), np.uint8)
    for _ in range(5):
        cv2.ellipse(scene,(int(u(80,480)), int(u(15,385))), (int(u(20,72)), int(u(50,188))),
                    u(-30,30),0,360,int(u(24,161)),-1)
    center = (280,200)
    scene[120:280,280-width//2:280-width//2+width] = card
    angle = np.clip(rng.normal(0, 8),-22,22)
    rot = cv2.getRotationMatrix2D(center, angle, 1)
    rot[0,1] += u(-.06,.06)
    rot[0,2] = 280 - rot[0,0]*280 - rot[0,1]*200
    if detector:
        # Label the paper corners in the detector's non-square pixel grid.
        w = u(21, 82)
        h = w * height / width * (1280/160) / (720/128)
        cx, cy = u(w/2+2, 158-w/2), u(h/2+2, 126-h/2)
        rot[0] *= w / width
        rot[1] *= h / height
        rot[0,2] += cx - 280*w/width
        rot[1,2] += cy - 200*h/height
        bw, bh = np.abs(rot[:, :2]) @ np.array([width, height])
        img = cv2.warpAffine(scene,rot,(160,128),borderMode=cv2.BORDER_REPLICATE)
        if rng.random() < .2:
            img = cv2.flip(img, -1)
            cx, cy = 159-cx, 127-cy
        img = cv2.GaussianBlur(img,(3,3),u(.28,.91))
        return img, [cx/160,cy/128,bw/160,bh/128]
    # Jitter around both tight and loose detections.
    zoom = u(1.02, 1.90)
    sx, sy = zoom*width/160, (zoom+u(-.14,.22))*height/48
    rot[0] /= sx
    rot[1] /= sy
    rot[0,2] += 80 - 280/sx + u(-10,10)
    rot[1,2] += 24 - 200/sy + u(-3.2,3.2)
    img = cv2.warpAffine(scene,rot,(160,48),borderMode=cv2.BORDER_REPLICATE)
    img = cv2.GaussianBlur(img,(5,3),u(.42,1.3),sigmaY=u(.25,.65))
    return img, head.replace("-","")+tail.replace(".","")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--glyphs",type=Path)
    parser.add_argument("--synth-dir",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--count",type=int,default=12000)
    parser.add_argument("--detector", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    for i,(name,fonts) in enumerate(zip(("train_synth","val_synth31"), discover_fonts())):
        bank,local = glyph_bank(fonts, None if i else args.glyphs)
        rng = np.random.default_rng(2765+i)
        n = args.count if not i else 500
        if args.detector:
            imgs, boxes = zip(*(sample(rng,bank,local,True) for _ in range(n)))
            np.savez(args.out/(name+"_det.npz"), x=imgs, boxes=boxes)
            continue
        path = name + "_160x48.npz"
        base = np.load(args.synth_dir/path)
        imgs, texts = zip(*(sample(rng,bank,local) for _ in range(n)))
        np.savez(args.out/path, x=np.concatenate((base["x"],imgs)),
                 text=np.concatenate((base["text"],texts)),
                 is_2line=np.concatenate((base["is_2line"],np.ones(n,np.uint8))))


if __name__ == "__main__":
    main()
