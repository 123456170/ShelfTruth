"""
ShelfTruth — Open-set product recognition for planogram compliance from walk-by video.
Single-file Streamlit demo: seeded synthetic walk-by video, live pipeline simulation,
planogram alignment, price-tag OCR, staff task generation, review tools and analytics.
No API keys. No external assets. Everything renders locally from a seeded RNG.
"""
from __future__ import annotations

import base64
import colorsys
import io
import json
import math
import random
from datetime import datetime, timezone
from functools import lru_cache

import numpy as np
import plotly.graph_objects as go
import streamlit as st
from PIL import Image, ImageDraw, ImageFilter, ImageFont

st.set_page_config(page_title="ShelfTruth · Live Shelf Intelligence", page_icon="🛒",
                   layout="wide", initial_sidebar_state="expanded")

HAS_FRAG = hasattr(st, "fragment")
HAS_PILLS = hasattr(st, "pills")
HAS_TOGGLE = hasattr(st, "toggle")

# ---------------------------------------------------------------- palette / constants
C = dict(bg="#0B1220", surface="#101A2C", surface2="#152238", line="#22304A",
         text="#E9EFF7", mut="#93A0B4", teal="#2EE6A6", cyan="#35C8FF",
         violet="#8B5CF6", amber="#FFB020", red="#FF4D5E", magenta="#FF3DA6",
         lime="#B6F09C", yellow="#F5D90A", slate="#5B6B85")
CHART8 = [C["teal"], C["cyan"], C["violet"], C["amber"], C["red"], C["magenta"], C["lime"], C["yellow"]]

END = 150
FPS = 12.0
PW, PH = 2200, 1000
LEFT, RIGHT, TOP, ROW_H, COLS, ROWS = 90, 2110, 210, 158, 10, 4
CW = (RIGHT - LEFT) // COLS

# name, start, end, color, module, runtime, p50ms, p95ms
STAGES = [
    ("Quality gate",      0,  16, C["cyan"],    "walk_by_video",           "OpenCV QC",   6,  11),
    ("Facings detector", 16,  54, C["teal"],    "facings_detector",        "ONNX INT8",  41,  68),
    ("SKU retrieval",    54,  86, C["violet"],  "sku_embedding_retrieval", "FAISS+ONNX",118, 196),
    ("Planogram aligner",86, 112, C["amber"],   "planogram_aligner",       "graph match",  9,  17),
    ("Price-tag OCR",   112, 132, C["magenta"], "price_tag_ocr",           "PaddleOCR",   62, 104),
    ("Task generator",  132, 150, C["lime"],    "task_generator",          "rules+cost",   4,   8),
]
OVERLAY_OPTS = ["Boxes", "Labels", "Masks", "Heat-map", "Price tags", "Slot links"]
ROSTER = ["Maya K.", "Diego R.", "Priya S.", "Sam T."]
QUALITY = {"Balanced · 1040px": 1040, "High · 1280px": 1280, "Fast · 800px": 800}

SCENES = {
    "Aisle 7 · Breakfast & Cereal": dict(cat="b", sign="AISLE 7 · BREAKFAST & CEREAL", pog="POG-A7-042", cam="CAM-07"),
    "Aisle 3 · Beverages":          dict(cat="v", sign="AISLE 3 · BEVERAGES",          pog="POG-A3-017", cam="CAM-03"),
    "Aisle 12 · Personal Care":     dict(cat="c", sign="AISLE 12 · PERSONAL CARE",     pog="POG-A12-09", cam="CAM-12"),
}
BRANDS = {
    "b": [("Nordfield", 212), ("Krunchy", 26), ("PeakOat", 14), ("Solano", 47)],
    "v": [("BrewLab", 262), ("PureNest", 188), ("Aurora", 322), ("CrispCo", 2)],
    "c": [("Lumina", 200), ("Dermora", 338), ("Silq", 282), ("Verdana", 138)],
}
LINES = {
    "b": ["Rolled Oats", "Granola Clusters", "Honey Loops", "Protein Muesli", "Oat Squares", "Choco Puffs", "Bran Flakes", "Seed Crunch"],
    "v": ["Cold Brew", "Green Tea", "Sparkling Yuzu", "Energy Surge", "Orange Press", "Berry Blend", "Cola Zero", "Tonic Water"],
    "c": ["Shampoo Repair", "Body Wash", "Toothpaste Mint", "Hand Soap", "Face Gel", "Deodorant", "Conditioner", "Sun Lotion"],
}
SIZES = {"b": ["375g", "500g", "750g"], "v": ["250ml", "330ml", "500ml", "1L"], "c": ["200ml", "250ml", "75ml", "400ml"]}
PACKS = {"b": ["box", "pouch"], "v": ["bottle", "can"], "c": ["bottle", "box"]}
PRICE_RANGE = {"b": (2.49, 6.99), "v": (1.29, 4.99), "c": (1.99, 8.99)}

# ---------------------------------------------------------------- small utilities
def clamp(v, a, b): return max(a, min(b, v))
def lerp(a, b, t): return a + (b - a) * t
def smooth(t): t = clamp(t, 0.0, 1.0); return t * t * (3 - 2 * t)

def hex_rgb(h):
    h = h.lstrip("#"); return tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))

def hue_hex(h, s=0.72, l=0.55):
    r, g, b = colorsys.hls_to_rgb((h % 360) / 360.0, l, s)
    return "#%02x%02x%02x" % (int(r * 255), int(g * 255), int(b * 255))

def rgba(h, a):
    r, g, b = hex_rgb(h); return (r, g, b, int(a))

FONT_CANDIDATES = [
    "C:/Windows/Fonts/arial.ttf", "C:/Windows/Fonts/segoeui.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    "/System/Library/Fonts/Supplemental/Arial.ttf",
]
BOLD_CANDIDATES = [
    "C:/Windows/Fonts/arialbd.ttf", "C:/Windows/Fonts/seguisb.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
]
MONO_CANDIDATES = [
    "C:/Windows/Fonts/consola.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationMono-Regular.ttf",
    "/System/Library/Fonts/Menlo.ttc",
]

@lru_cache(maxsize=128)
def font(size: int, bold: bool = False, mono: bool = False) -> ImageFont.ImageFont:
    paths = MONO_CANDIDATES if mono else (BOLD_CANDIDATES if bold else FONT_CANDIDATES)
    for p in paths:
        try:
            return ImageFont.truetype(p, size)
        except Exception:
            continue
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()

def b64img(img: Image.Image) -> str:
    buf = io.BytesIO(); img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()

def tc(f: float) -> str:
    s = f / FPS
    return f"{int(s // 60):02d}:{s % 60:04.1f}"

def money(v: float) -> str: return f"${v:.2f}"

def full_rerun():
    if HAS_FRAG:
        st.rerun(scope="app")
    else:
        st.rerun()

def toast(msg, icon="✅"):
    if hasattr(st, "toast"):
        st.toast(msg, icon=icon)

# ---------------------------------------------------------------- data generation
@st.cache_data(show_spinner=False)
def build_gallery(seed: int, n: int) -> list[dict]:
    """Deterministic 200+ SKU catalogue (the open-set reference gallery)."""
    rng = random.Random(seed * 31 + 7)
    skus, i = [], 0
    while len(skus) < n:
        cat = ["b", "v", "c"][i % 3]
        brand, hue = rng.choice(BRANDS[cat])
        line = rng.choice(LINES[cat]); size = rng.choice(SIZES[cat])
        pack = rng.choice(PACKS[cat])
        lo, hi = PRICE_RANGE[cat]
        h = (hue + rng.randint(-14, 14)) % 360
        lab = "".join(w[:3] for w in line.split())[:6].upper()
        sku = dict(
            id=f"S{i:04d}", code=f"{brand[:2].upper()}-{lab}-{size.replace(' ', '')}",
            short=f"{brand[:2].upper()}·{lab[:4]}", name=f"{brand} {line} {size}",
            brand=brand, cat=cat, size=size, pack=pack, hue=h,
            hue2=(h + rng.choice([150, 180, 210])) % 360,
            price=round(rng.uniform(lo, hi), 2), novel=rng.random() < 0.30,
        )
        if sku["code"] not in {s["code"] for s in skus}:
            skus.append(sku); i += 1
        else:
            i += 1
    return skus

def _grad_rect(w, h, top, bottom):
    a, b = np.array(hex_rgb(top), float), np.array(hex_rgb(bottom), float)
    t = np.linspace(0, 1, h)[:, None, None]
    arr = (a[None, None, :] * (1 - t) + b[None, None, :] * t).astype(np.uint8)
    return Image.fromarray(np.repeat(arr, w, axis=1)).convert("RGBA")

def draw_product(d: ImageDraw.ImageDraw, x, y, w, h, sku: dict, rng: random.Random):
    """Procedural packaging: box / bottle / can / pouch with brand-consistent colour."""
    body = hue_hex(sku["hue"], 0.68, 0.50)
    dark = hue_hex(sku["hue"], 0.70, 0.34)
    lite = hue_hex(sku["hue"], 0.62, 0.66)
    acc = hue_hex(sku["hue2"], 0.85, 0.58)
    pack = sku["pack"]
    d.ellipse([x + 6, y + h - 8, x + w - 6, y + h + 6], fill=(0, 0, 0, 70))
    if pack == "bottle":
        nw = int(w * 0.30)
        d.rounded_rectangle([x + w / 2 - nw / 2, y, x + w / 2 + nw / 2, y + 16], 4, fill=dark)
        d.rounded_rectangle([x + w / 2 - nw / 2 - 3, y - 8, x + w / 2 + nw / 2 + 3, y + 2], 3, fill=acc)
        d.rounded_rectangle([x + 4, y + 14, x + w - 4, y + h], 14, fill=body)
        d.rounded_rectangle([x + 4, y + 14, x + 16, y + h], 10, fill=lite)
        ly, lh = y + int(h * 0.34), int(h * 0.40)
        d.rounded_rectangle([x + 8, ly, x + w - 8, ly + lh], 6, fill="#F6F1E6")
    elif pack == "can":
        d.rounded_rectangle([x + 8, y + 4, x + w - 8, y + h], 10, fill=body)
        d.ellipse([x + 8, y, x + w - 8, y + 14], fill="#C9D2DE")
        d.ellipse([x + 20, y + 3, x + w - 20, y + 11], fill="#8E99A8")
        d.rectangle([x + 8, y + h - 14, x + w - 8, y + h - 4], fill=dark)
        ly, lh = y + 24, int(h * 0.42)
        d.rounded_rectangle([x + 12, ly, x + w - 12, ly + lh], 5, fill="#F6F1E6")
    elif pack == "pouch":
        d.polygon([(x + 10, y + 12), (x + w - 10, y + 12), (x + w - 2, y + h), (x + 2, y + h)], fill=body)
        d.rectangle([x + 8, y, x + w - 8, y + 12], fill=dark)
        for zx in range(x + 10, x + w - 10, 10):
            d.line([zx, y + 2, zx + 5, y + 10], fill=lite, width=2)
        ly, lh = y + int(h * 0.30), int(h * 0.42)
        d.rounded_rectangle([x + 14, ly, x + w - 14, ly + lh], 8, fill="#F6F1E6")
    else:  # box
        d.rounded_rectangle([x + 4, y, x + w - 4, y + h], 6, fill=body)
        d.rectangle([x + 4, y, x + w - 4, y + 12], fill=lite)
        d.rectangle([x + w - 16, y + 12, x + w - 4, y + h], fill=dark)
        ly, lh = y + int(h * 0.26), int(h * 0.46)
        d.rounded_rectangle([x + 10, ly, x + w - 20, ly + lh], 5, fill="#F6F1E6")
    # label text
    lx0, lx1 = x + 14, x + w - 22
    fb, fn, fs = font(15, bold=True), font(12), font(10, mono=True)
    d.text((lx0, ly + 4), sku["brand"][:11], font=fb, fill=hex_rgb(dark))
    words = sku["name"].split()[1:-1]
    l1 = " ".join(words[:2])[:14]; l2 = " ".join(words[2:])[:14]
    d.text((lx0, ly + 22), l1, font=fn, fill="#3A3F4A")
    if l2:
        d.text((lx0, ly + 36), l2, font=fn, fill="#3A3F4A")
    d.rounded_rectangle([lx0, ly + lh - 16, lx0 + 44, ly + lh - 2], 4, fill=hex_rgb(acc))
    d.text((lx0 + 5, ly + lh - 15), sku["size"], font=fs, fill="#101418")
    bx = lx1 - 34
    for k in range(9):
        bw = 1 + rng.randint(0, 2)
        d.rectangle([bx + k * 4, ly + lh - 16, bx + k * 4 + bw, ly + lh - 3], fill="#20242C")
    d.rectangle([x + 6, y + h - 6, x + w - 6, y + h - 1], fill=hex_rgb(acc))

def draw_exemplar(sku: dict, w=220, h=250) -> Image.Image:
    """Gallery reference card image for one SKU."""
    img = _grad_rect(w, h, hue_hex(sku["hue"], 0.45, 0.16), "#0D1424")
    d = ImageDraw.Draw(img)
    rng = random.Random(hash(sku["id"]) & 0xFFFF)
    pw, ph = int(w * 0.62), int(h * 0.66)
    draw_product(d, (w - pw) // 2, int(h * 0.14), pw, ph, sku, rng)
    d.rectangle([0, h - 3, w, h], fill=hex_rgb(hue_hex(sku["hue2"], 0.85, 0.58)))
    return img

def _draw_panorama(scene_meta: dict, cells: list[dict]) -> Image.Image:
    img = Image.new("RGBA", (PW, PH), C["bg"])
    img.paste(_grad_rect(PW, TOP, "#070C16", "#101A2E"), (0, 0))
    img.paste(_grad_rect(PW, PH - 842, "#131C2D", "#05080F"), (0, 842))
    d = ImageDraw.Draw(img)
    rng = random.Random(99)
    for lx in (330, 1030, 1730):
        d.rounded_rectangle([lx, 34, lx + 240, 48], 7, fill=(240, 246, 255, 210))
        d.rounded_rectangle([lx - 14, 30, lx + 254, 52], 10, outline=(120, 200, 255, 60), width=3)
    d.rounded_rectangle([PW // 2 - 400, 92, PW // 2 + 400, 158], 12, fill="#101B30", outline=hex_rgb(C["cyan"]), width=2)
    d.text((PW // 2, 125), scene_meta["sign"], font=font(30, bold=True), fill="#DCE9F7", anchor="mm")
    for fy in range(880, PH, 40):
        d.line([0, fy, PW, fy], fill=(255, 255, 255, 8), width=1)
    # shelf carcass
    d.rectangle([LEFT - 16, 196, RIGHT + 16, 212], fill="#232E47")
    d.rectangle([LEFT - 16, 210, LEFT, 842], fill="#1B2438")
    d.rectangle([RIGHT, 210, RIGHT + 16, 842], fill="#1B2438")
    d.rectangle([LEFT, 210, RIGHT, 842], fill="#151D2E")
    for px in range(LEFT + 14, RIGHT, 30):
        for py in range(224, 842, 30):
            d.ellipse([px, py, px + 3, py + 3], fill=(255, 255, 255, 10))
    d.rectangle([LEFT - 16, 842, RIGHT + 16, 872], fill="#0C1220")
    for cell in cells:
        r, c = cell["r"], cell["c"]
        row_top = TOP + r * ROW_H
        board_y = row_top + 132
        if cell["obs"] is not None:
            prng = random.Random(hash(cell["obs"]["id"]) & 0xFFFF)
            draw_product(d, cell["x"], cell["y"], cell["w"], cell["h"], cell["obs"], prng)
            if cell["issue"] == "lowconf":
                glare = Image.new("RGBA", (cell["w"] + 30, cell["h"] + 30), (0, 0, 0, 0))
                gd = ImageDraw.Draw(glare)
                gd.ellipse([6, 8, cell["w"] - 4, cell["h"] - 10], fill=(255, 255, 255, 120))
                gd.polygon([(0, cell["h"]), (cell["w"] // 2, 0), (cell["w"] // 2 + 22, 0), (24, cell["h"])],
                           fill=(255, 255, 255, 80))
                glare = glare.filter(ImageFilter.GaussianBlur(6))
                img.alpha_composite(glare, (cell["x"] - 12, cell["y"] - 10))
        # shelf board + price tag strip
        d.rectangle([LEFT, board_y, RIGHT, board_y + 26], fill="#2A3550")
        d.rectangle([LEFT, board_y, RIGHT, board_y + 3], fill="#43537A")
        t = cell["tag"]
        d.rounded_rectangle([t[0], t[1], t[0] + t[2], t[1] + t[3]], 3, fill="#F4F6F8")
        d.text((t[0] + 6, t[1] + 2), money(cell["tag_obs"]), font=font(15, bold=True), fill="#141821")
        d.text((t[0] + 62, t[1] + 4), cell["exp"]["short"], font=font(10, mono=True), fill="#5A6472")
        for k in range(8):
            d.rectangle([t[0] + 118 + k * 3, t[1] + 5, t[0] + 119 + k * 3, t[1] + 15], fill="#20242C")
    return img

def _build_heat(cells: list[dict]) -> Image.Image:
    acc = np.zeros((PH, PW), dtype=np.float32)
    rad = 90
    yy, xx = np.mgrid[-rad:rad + 1, -rad:rad + 1].astype(np.float32)
    g = np.exp(-(xx ** 2 + yy ** 2) / (2 * 52.0 ** 2))
    for cell in cells:
        if cell["obs"] is None:
            continue
        cx, cy = int(cell["cx"]), int(cell["cy"])
        x0, x1 = max(0, cx - rad), min(PW, cx + rad + 1)
        y0, y1 = max(0, cy - rad), min(PH, cy + rad + 1)
        acc[y0:y1, x0:x1] += g[y0 - (cy - rad):y1 - (cy - rad), x0 - (cx - rad):x1 - (cx - rad)]
    v = acc / max(acc.max(), 1e-6)
    stops = [(0.0, (11, 18, 32)), (0.35, (53, 200, 255)), (0.65, (245, 217, 10)), (1.0, (255, 77, 94))]
    lut = np.zeros((256, 3), dtype=np.uint8)
    for ch in range(3):
        lut[:, ch] = np.interp(np.linspace(0, 1, 256), [s[0] for s in stops], [s[1][ch] for s in stops]).astype(np.uint8)
    idx = (v * 255).astype(np.uint8)
    rgb = lut[idx]
    alpha = (np.clip(v * 1.15, 0, 1) * 165).astype(np.uint8)
    out = np.dstack([rgb, alpha])
    return Image.fromarray(out, "RGBA")

@st.cache_data(show_spinner=False)
def build_scene(scene_id: str, seed: int, hard: bool) -> dict:
    """Seeded synthetic shelf: 40 planogram slots, exactly 3 OOS + 1 swap + 1 tag error."""
    meta = SCENES[scene_id]
    rng = random.Random(seed * 101 + 13)
    pool = [s for s in build_gallery(seed, 200) if s["cat"] == meta["cat"]]
    chosen = rng.sample(pool, 26)
    chosen.sort(key=lambda s: (s["brand"], s["name"]))
    seq = list(chosen)
    for k in range(40 - len(seq)):
        seq.insert(min(len(seq), k * 2 + 1), seq[k * 2])
    seq = seq[:40]
    cells = []
    for i, sku in enumerate(seq):
        r, c = divmod(i, COLS)
        x = LEFT + c * CW + 14
        y = TOP + r * ROW_H + 16
        w, h = CW - 28, 104
        board_y = TOP + r * ROW_H + 132
        cells.append(dict(
            i=i, r=r, c=c, x=x, y=y, w=w, h=h, cx=x + w / 2, cy=y + h / 2,
            tag=(x + 4, board_y + 3, 150, 20), exp=sku, obs=sku, issue="ok", pair=-1,
            conf=round(rng.uniform(0.84, 0.985), 3), sim=round(rng.uniform(0.87, 0.975), 3),
            tag_obs=sku["price"], tag_exp=sku["price"], alts=[],
        ))
    oos_idx = rng.sample(range(40), 3)
    for i in oos_idx:
        cells[i]["issue"] = "oos"; cells[i]["obs"] = None
    swap_candidates = [i for i in range(39)
                       if i % COLS != COLS - 1 and cells[i]["issue"] == "ok" and cells[i + 1]["issue"] == "ok"
                       and cells[i]["exp"]["id"] != cells[i + 1]["exp"]["id"]]
    si = rng.choice(swap_candidates)
    cells[si]["obs"], cells[si + 1]["obs"] = cells[si + 1]["exp"], cells[si]["exp"]
    cells[si]["issue"] = cells[si + 1]["issue"] = "swap"
    cells[si]["pair"] = cells[si + 1]["pair"] = si
    ok_idx = [c["i"] for c in cells if c["issue"] == "ok"]
    pi = rng.choice(ok_idx)
    cells[pi]["issue"] = "price"
    cells[pi]["tag_obs"] = round(cells[pi]["tag_exp"] + 1.0, 2)
    ok_idx.remove(pi)
    lc = rng.sample(ok_idx, 3 if hard else 1)
    for i in lc:
        cells[i]["issue"] = "lowconf"
        cells[i]["conf"] = round(rng.uniform(0.48, 0.56), 3)
        cells[i]["sim"] = round(rng.uniform(0.50, 0.60), 3)
    for cell in cells:
        if cell["obs"] is None:
            continue
        others = rng.sample([s for s in pool if s["id"] != cell["obs"]["id"]], 2)
        cell["alts"] = [(others[0], round(clamp(cell["sim"] - rng.uniform(0.09, 0.22), 0.05, 0.9), 3)),
                        (others[1], round(clamp(cell["sim"] - rng.uniform(0.24, 0.40), 0.02, 0.8), 3))]
    present = [c for c in cells if c["obs"] is not None]
    n_review = sum(1 for c in present if c["issue"] == "lowconf")
    tasks = []
    tid = 101
    for cell in cells:
        if cell["issue"] == "oos":
            tasks.append(dict(id=f"T-{tid}", kind="restock", icon="📦", prio="High",
                              title=f"Restock {cell['exp']['name']}", loc=f"R{cell['r'] + 1}·C{cell['c'] + 1:02d}",
                              sku=cell["exp"]["code"], conf=0.97, eta="4 min", cell=cell["i"]))
            tid += 1
    sw = cells[si]
    tasks.append(dict(id=f"T-{tid}", kind="swap", icon="⇄", prio="Medium",
                      title=f"Swap {sw['exp']['brand']} ↔ {cells[si + 1]['exp']['brand']} facings",
                      loc=f"R{sw['r'] + 1}·C{sw['c'] + 1:02d}↔C{sw['c'] + 2:02d}",
                      sku=f"{sw['exp']['code']} / {cells[si + 1]['exp']['code']}", conf=0.93, eta="2 min", cell=si))
    tid += 1
    pc = cells[pi]
    tasks.append(dict(id=f"T-{tid}", kind="price", icon="🏷", prio="High",
                      title=f"Fix price tag {money(pc['tag_obs'])} → {money(pc['tag_exp'])} ({pc['exp']['brand']})",
                      loc=f"R{pc['r'] + 1}·C{pc['c'] + 1:02d}", sku=pc["exp"]["code"], conf=0.96, eta="1 min", cell=pi))
    tid += 1
    for i in lc:
        cell = cells[i]
        tasks.append(dict(id=f"T-{tid}", kind="review", icon="🔍", prio="Low",
                          title=f"Verify facing — low confidence ({cell['conf']:.2f})",
                          loc=f"R{cell['r'] + 1}·C{cell['c'] + 1:02d}", sku=cell["obs"]["code"],
                          conf=cell["conf"], eta="1 min", cell=i))
        tid += 1
    compliance = round(100 * (40 - 3 - 2) / 40, 1)
    top1 = round(100 * (len(present) - n_review) / len(present), 1)
    rb = random.Random(seed * 7 + 3)
    bench = dict(
        map=round(0.905 + rb.random() * 0.02, 3), novel_top1=round(0.928 + rb.random() * 0.025, 3),
        comp_acc=round(0.958 + rb.random() * 0.018, 3), ece=round(0.016 + rb.random() * 0.012, 3),
        p95_s=round(1.32 + rb.random() * 0.25, 2), throughput=round(21 + rb.random() * 5, 1),
        promo=round(90 + rb.random() * 6, 1),
        slices=[round(0.915 + rb.random() * 0.065, 3) for _ in range(9)],
        drift=[round(0.03 + rb.random() * 0.085, 3) for _ in range(14)],
        calib=[round(clamp(b / 10 + rb.uniform(-0.03, 0.018), 0, 1), 3) for b in range(10)],
        taxonomy=[("Glare / specular", 2 + rb.randint(0, 3)), ("Motion blur", 1 + rb.randint(0, 3)),
                  ("Occlusion", 1 + rb.randint(0, 2)), ("Near-identical pack", 2 + rb.randint(0, 2)),
                  ("Tag glare", rb.randint(1, 2))],
    )
    quality = dict(blur=rb.randint(88, 110) if hard else rb.randint(150, 220),
                   exp=round(rb.uniform(0.55, 0.70), 2), domain=round(0.78 if hard else rb.uniform(0.86, 0.93), 2))
    share_exp, share_obs = {}, {}
    for cell in cells:
        share_exp[cell["exp"]["brand"]] = share_exp.get(cell["exp"]["brand"], 0) + 1
        if cell["obs"] is not None:
            share_obs[cell["obs"]["brand"]] = share_obs.get(cell["obs"]["brand"], 0) + 1
    events = [
        (0, "info", "boot", f"job ST-{seed:05d} accepted · {meta['cam']} walk-by · 150 frames @ {FPS:.0f}fps"),
        (16, "ok" if not hard else "warn", "gate",
         f"quality gate {'MARGINAL — degraded mode' if hard else 'PASS'} · blur {quality['blur']} · domain {quality['domain']}"),
        (54, "ok", "det", f"facings detector: {len(present)} facings · class-agnostic · mAP proxy 0.91"),
        (86, "ok", "ret", f"gallery retrieval: top-1 {top1}% · {n_review} abstained → human review · FAISS cosine"),
        (110, "warn", "align", "planogram aligner: 3 out-of-stocks · 1 swap pair · graph match converged"),
        (132, "warn", "ocr", f"price-tag OCR: 1 mismatch {money(pc['tag_obs'])} ≠ {money(pc['tag_exp'])}"),
        (148, "ok", "tasks", f"task generator: {len(tasks)} staff tasks · est. {sum(int(t['eta'][0]) for t in tasks)} min floor work"),
        (150, "ok", "done", f"analysis complete · compliance {compliance}% · audit 3.5 min vs 22 min manual"),
    ]
    pano = _draw_panorama(meta, cells)
    heat = _build_heat(cells)
    return dict(meta=meta, cells=cells, pano=pano, heat=heat, tasks=tasks, events=events,
                bench=bench, quality=quality, compliance=compliance, top1=top1,
                n_present=len(present), share_exp=share_exp, share_obs=share_obs,
                swap_i=si, price_i=pi, pool=pool)

# ---------------------------------------------------------------- frame renderer
def _dashed_rect(d, box, color, width=2, dash=10, gap=7):
    x0, y0, x1, y1 = box
    edges = [((x0, y0), (x1, y0)), ((x1, y0), (x1, y1)), ((x1, y1), (x0, y1)), ((x0, y1), (x0, y0))]
    for (ax, ay), (bx, by) in edges:
        ln = math.hypot(bx - ax, by - ay)
        if ln == 0:
            continue
        ux, uy = (bx - ax) / ln, (by - ay) / ln
        t = 0.0
        while t < ln:
            e = min(t + dash, ln)
            d.line([ax + ux * t, ay + uy * t, ax + ux * e, ay + uy * e], fill=color, width=width)
            t = e + gap

def _chip(d, x, y, text, fg, bg, f, pad=5):
    bb = d.textbbox((0, 0), text, font=f)
    w, h = bb[2] - bb[0], bb[3] - bb[1]
    d.rounded_rectangle([x, y, x + w + pad * 2, y + h + pad * 2], 5, fill=bg)
    d.text((x + pad, y + pad - bb[1]), text, font=f, fill=fg)
    return w + pad * 2, h + pad * 2

def _camera(f: float):
    if f < 96:
        u = smooth(f / 96)
        w = 1400.0; x = lerp(0, PW - 1400, u)
        y = 206 + math.sin(f * 0.32) * 7 * (1 - 0.3 * u)
    elif f < 140:
        v = smooth((f - 96) / 44)
        w = lerp(1400, PW, v); x = lerp(PW - 1400, 0, v)
        y = lerp(206, 0, v) + math.sin(f * 0.32) * 7 * (1 - v)
    else:
        w, x, y = float(PW), 0.0, 0.0
    h = w / 2.2
    return x, y, w, h

def render_frame(scene: dict, frame: float, thr: float, overlays, out_w: int, hud: bool = True) -> Image.Image:
    """Pure renderer: camera window + staged overlays + HUD. Same inputs → same pixels."""
    f = float(frame)
    ov = set(overlays)
    out_h = int(round(out_w / 2.2))
    wx, wy, ww, wh = _camera(f)
    crop = scene["pano"].crop((int(wx), int(wy), int(wx + ww), int(wy + wh))).resize((out_w, out_h), Image.BILINEAR)
    sx, sy = out_w / ww, out_h / wh
    s = clamp(out_w / 1040, 0.7, 1.35)
    def M(px, py): return (px - wx) * sx, (py - wy) * sy
    layer = Image.new("RGBA", (out_w, out_h), (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    fmono = font(max(9, int(12 * s)), mono=True)
    fbold = font(max(9, int(12 * s)), bold=True)
    fsmall = font(max(8, int(10 * s)), mono=True)
    det_p = clamp((f - 16) / 38, 0, 1); scan_x = lerp(60, 2140, det_p)
    ret_p = clamp((f - 54) / 32, 0, 1); ret_x = lerp(60, 2140, ret_p)
    ocr_p = clamp((f - 112) / 20, 0, 1); ocr_x = lerp(60, 2140, ocr_p)
    pulse = 0.62 + 0.38 * math.sin(f * 0.5)
    if "Heat-map" in ov and f >= 16:
        hc = scene["heat"].crop((int(wx), int(wy), int(wx + ww), int(wy + wh))).resize((out_w, out_h), Image.BILINEAR)
        layer.alpha_composite(hc)
        d = ImageDraw.Draw(layer)
    for cell in scene["cells"]:
        x0, y0 = M(cell["x"], cell["y"]); x1, y1 = M(cell["x"] + cell["w"], cell["y"] + cell["h"])
        if x1 < -20 or x0 > out_w + 20:
            continue
        appeared = f >= 16 and cell["cx"] <= scan_x
        labeled = f >= 54 and cell["cx"] <= ret_x
        aligned = f >= 86 + cell["i"] * 0.6
        tag_on = f >= 112 and (cell["tag"][0] + 75) <= ocr_x
        issue = cell["issue"]
        if cell["obs"] is None:
            if aligned and "Boxes" in ov:
                col = rgba(C["red"], int(230 * pulse))
                hatch = Image.new("RGBA", (max(2, int(x1 - x0)), max(2, int(y1 - y0))), (0, 0, 0, 0))
                hd = ImageDraw.Draw(hatch)
                hh = y1 - y0
                for hx in range(-int(hh), int(x1 - x0), max(8, int(14 * s))):
                    hd.line([hx, hh, hx + hh, 0], fill=rgba(C["red"], 70), width=max(1, int(2 * s)))
                layer.alpha_composite(hatch, (int(x0), int(y0)))
                d = ImageDraw.Draw(layer)
                _dashed_rect(d, (x0, y0, x1, y1), col, max(2, int(2.4 * s)))
                _chip(d, x0, y0 - 20 * s, f"OOS · R{cell['r'] + 1}C{cell['c'] + 1:02d}", (255, 235, 238),
                      rgba(C["red"], 225), fbold)
                if "Labels" in ov:
                    d.text((x0 + 4, (y0 + y1) / 2 - 6 * s), cell["exp"]["short"], font=fsmall, fill=rgba(C["red"], 200))
            continue
        if not appeared:
            continue
        review = cell["conf"] < thr or issue == "lowconf"
        if f < 54 or not labeled:
            col, dash = C["cyan"], False
        elif review:
            col, dash = (C["violet"] if issue == "lowconf" else C["slate"]), True
        elif issue == "swap" and aligned:
            col, dash = C["amber"], False
        else:
            col, dash = C["teal"], False
        if "Masks" in ov:
            d.rounded_rectangle([x0, y0, x1, y1], 8 * s, fill=rgba(hue_hex(cell["obs"]["hue"]), 60))
        if "Boxes" in ov:
            wpx = max(2, int(2.2 * s))
            if dash:
                _dashed_rect(d, (x0, y0, x1, y1), rgba(col, 235), wpx)
            else:
                d.rounded_rectangle([x0, y0, x1, y1], 6 * s, outline=rgba(col, 235), width=wpx)
                L = 10 * s
                for cx_, cy_, dx_, dy_ in [(x0, y0, 1, 1), (x1, y0, -1, 1), (x1, y1, -1, -1), (x0, y1, 1, -1)]:
                    d.line([cx_, cy_, cx_ + dx_ * L, cy_], fill=rgba(col, 255), width=wpx + 1)
                    d.line([cx_, cy_, cx_, cy_ + dy_ * L], fill=rgba(col, 255), width=wpx + 1)
        if "Labels" in ov and labeled:
            txt = f"{cell['obs']['short']} {cell['conf']:.2f}"
            if review:
                txt += " ?"
            _chip(d, x0, y0 - 19 * s, txt, (233, 239, 247), rgba(col, 210), fmono, pad=4)
        if "Slot links" in ov and aligned:
            ok = issue in ("ok", "price") and not review
            mark = "✓" if ok else ("⇄" if issue == "swap" else "?")
            _chip(d, x0, y1 + 3 * s, f"R{cell['r'] + 1}·C{cell['c'] + 1:02d} {mark}",
                  (233, 239, 247), rgba(C["teal"] if ok else C["amber"] if issue == "swap" else C["violet"], 190),
                  fsmall, pad=3)
        if "Price tags" in ov and tag_on:
            t = cell["tag"]
            tx0, ty0 = M(t[0], t[1]); tx1, ty1 = M(t[0] + t[2], t[1] + t[3])
            bad = issue == "price"
            pc = C["red"] if bad else C["cyan"]
            d.rectangle([tx0, ty0, tx1, ty1], outline=rgba(pc, 235), width=max(1, int(1.6 * s)))
            label = f"TAG {money(cell['tag_obs'])} ≠ POG {money(cell['tag_exp'])}" if bad else money(cell["tag_obs"])
            _chip(d, tx0, ty1 + 2 * s, label, (240, 246, 252), rgba(pc, 215), fsmall, pad=3)
    if "Boxes" in ov:
        sw = scene["cells"][scene["swap_i"]]
        if f >= 86 + sw["i"] * 0.6:
            ax, ay = M(sw["cx"], sw["cy"]); bx, by = M(sw["cx"] + CW, sw["cy"])
            col = rgba(C["amber"], int(235 * pulse))
            d.line([ax, ay, bx, by], fill=col, width=max(2, int(3 * s)))
            for px_, py_, dir_ in [(ax, ay, 1), (bx, by, -1)]:
                d.polygon([(px_, py_), (px_ + dir_ * 12 * s, py_ - 7 * s), (px_ + dir_ * 12 * s, py_ + 7 * s)], fill=col)
            _chip(d, (ax + bx) / 2 - 24 * s, ay - 30 * s, "SWAP", (30, 22, 6), rgba(C["amber"], 235), fbold, pad=4)
    if hud:
        if 16 <= f < 54:
            lx, _ = M(scan_x, 0)
            if -60 < lx < out_w + 60:
                for k in range(6):
                    d.rectangle([lx - (k + 1) * 14 * s, 0, lx - k * 14 * s, out_h], fill=rgba(C["teal"], 26 - k * 4))
                d.line([lx, 0, lx, out_h], fill=rgba(C["teal"], 230), width=max(2, int(2 * s)))
                _chip(d, lx + 6 * s, 40 * s, "SCAN", (6, 20, 14), rgba(C["teal"], 220), fsmall, pad=3)
        d.rectangle([0, 0, out_w, 32 * s], fill=(9, 14, 26, 175))
        d.line([0, 32 * s, out_w, 32 * s], fill=rgba(C["teal"], 90), width=1)
        if int(f) % 12 < 7:
            d.ellipse([12 * s, 11 * s, 22 * s, 21 * s], fill=hex_rgb(C["red"]))
        d.text((30 * s, 9 * s), f"WALK-BY · {scene['meta']['cam']} · {scene['meta']['pog']}", font=fmono, fill=(220, 230, 242))
        stage = STAGES[0]
        for stg in STAGES:
            if f >= stg[1]:
                stage = stg
        st_name = "COMPLETE" if f >= END else stage[0].upper()
        st_col = C["teal"] if f >= END else stage[3]
        right = f"{tc(f)}  ·  {st_name}"
        bb = d.textbbox((0, 0), right, font=fmono)
        d.text((out_w - (bb[2] - bb[0]) - 14 * s, 9 * s), right, font=fmono, fill=hex_rgb(st_col))
        q = scene["quality"]
        gate_ok = q["blur"] >= 120 and q["domain"] >= 0.8
        qx = 12 * s
        for txt, ok_ in [(f"BLUR {q['blur']}", q["blur"] >= 120), (f"EXP {q['exp']:.2f}", True), (f"DOMAIN {q['domain']:.2f}", q["domain"] >= 0.8)]:
            wch, _ = _chip(d, qx, out_h - 46 * s, txt + (" ✓" if ok_ else " !"),
                           (225, 235, 246), rgba(C["teal"] if ok_ else C["amber"], 160), fsmall, pad=3)
            qx += wch + 6 * s
        if f >= 132:
            n_tasks = len(scene["tasks"])
            if f >= END:
                msg = f"✓ COMPLETE · {n_tasks} TASKS · COMPLIANCE {scene['compliance']}%"
                bgc = rgba(C["teal"], 225); fgc = (6, 22, 15)
            else:
                shown = int(clamp((f - 132) / 16, 0, 1) * n_tasks)
                msg = f"GENERATING TASKS… {shown}/{n_tasks}"
                bgc = rgba(C["violet"], 225); fgc = (240, 238, 252)
            bb = d.textbbox((0, 0), msg, font=fbold)
            mw = bb[2] - bb[0] + 20 * s
            _chip(d, (out_w - mw) / 2, out_h - 52 * s, msg, fgc, bgc, fbold, pad=8)
        seg_y = out_h - 8 * s
        total = END
        for name, a, b, col, *_ in STAGES:
            x_a, x_b = out_w * a / total, out_w * b / total
            d.rectangle([x_a, seg_y, x_b - 1, out_h], fill=rgba(col, 45))
            fill_to = clamp((f - a) / (b - a), 0, 1)
            if fill_to > 0:
                d.rectangle([x_a, seg_y, x_a + (x_b - x_a) * fill_to, out_h], fill=rgba(col, 235))
        if not gate_ok and f < 16:
            _chip(d, out_w / 2 - 90 * s, 44 * s, "QUALITY MARGINAL — DEGRADED MODE", (35, 25, 5), rgba(C["amber"], 225), fbold, pad=6)
    return Image.alpha_composite(crop.convert("RGBA"), layer).convert("RGB")

@st.cache_data(show_spinner=False)
def export_png(scene_id: str, seed: int, hard: bool, thr: float, out_w: int) -> bytes:
    scene = build_scene(scene_id, seed, hard)
    img = render_frame(scene, END, thr, tuple(OVERLAY_OPTS), out_w, hud=True)
    buf = io.BytesIO(); img.save(buf, format="PNG")
    return buf.getvalue()

# ---------------------------------------------------------------- live stats
def live_stats(scene: dict, f: float, thr: float) -> dict:
    det_p = clamp((f - 16) / 38, 0, 1); scan_x = lerp(60, 2140, det_p)
    ret_p = clamp((f - 54) / 32, 0, 1); ret_x = lerp(60, 2140, ret_p)
    ocr_p = clamp((f - 112) / 20, 0, 1); ocr_x = lerp(60, 2140, ocr_p)
    accepted = labeled = correct = oos = swap_cells = price = review = aligned_n = 0
    for cell in scene["cells"]:
        aligned = f >= 86 + cell["i"] * 0.6
        if aligned:
            aligned_n += 1
        if cell["obs"] is None:
            if aligned:
                oos += 1
            continue
        if f >= 16 and cell["cx"] <= scan_x and cell["conf"] >= thr:
            accepted += 1
        if f >= 54 and cell["cx"] <= ret_x:
            labeled += 1
            if cell["issue"] != "lowconf":
                correct += 1
            else:
                review += 1
        if aligned and cell["issue"] == "swap":
            swap_cells += 1
        if f >= 112 and (cell["tag"][0] + 75) <= ocr_x and cell["issue"] == "price":
            price += 1
    return dict(accepted=accepted, labeled=labeled, correct=correct, oos=oos,
                swap_pairs=1 if swap_cells == 2 else 0, price=price, review=review,
                top1=(100 * correct / labeled) if labeled else None,
                compliance=scene["compliance"] if aligned_n >= 40 else None,
                saved=84 if f >= 132 else None, aligned_n=aligned_n)

# ---------------------------------------------------------------- CSS
CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@400;500;600;700&family=IBM+Plex+Mono:wght@400;500;600&display=swap');
:root{--bg:#0B1220;--sf:#101A2C;--sf2:#152238;--ln:#22304A;--tx:#E9EFF7;--mut:#93A0B4;
--teal:#2EE6A6;--cyan:#35C8FF;--vio:#8B5CF6;--amb:#FFB020;--red:#FF4D5E;--mag:#FF3DA6;--lime:#B6F09C;}
html,body,[class*="st-"],.stMarkdown p{font-family:'Space Grotesk',system-ui,sans-serif;}
code,pre,.mono{font-family:'IBM Plex Mono',ui-monospace,monospace!important;}
.stApp{background:var(--bg);color:var(--tx);}
.stApp::before{content:"";position:fixed;inset:0;z-index:0;pointer-events:none;
background:radial-gradient(900px 480px at 8% -6%,rgba(46,230,166,.10),transparent 60%),
radial-gradient(820px 500px at 96% 4%,rgba(139,92,246,.13),transparent 60%),
radial-gradient(700px 520px at 55% 108%,rgba(53,200,255,.08),transparent 60%),
linear-gradient(180deg,#0B1220 0%,#0A101D 100%);}
.stApp::after{content:"";position:fixed;inset:0;z-index:0;pointer-events:none;opacity:.05;
background-image:url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='140' height='140'%3E%3Cfilter id='n'%3E%3CfeTurbulence type='fractalNoise' baseFrequency='0.9' numOctaves='2'/%3E%3C/filter%3E%3Crect width='140' height='140' filter='url(%23n)' opacity='0.6'/%3E%3C/svg%3E");}
[data-testid="stHeader"]{background:transparent;}
[data-testid="stToolbar"],[data-testid="stDecoration"],[data-testid="stStatusWidget"],#MainMenu,footer{display:none!important;}
[data-testid="stSidebar"]{background:linear-gradient(180deg,#0D1526,#0A111F);border-right:1px solid var(--ln);position:relative;z-index:2;}
[data-testid="stSidebar"] *{color:var(--tx);}
[data-testid="stSidebarCollapsedControl"]{color:var(--teal)!important;background:var(--sf);border:1px solid var(--ln);border-radius:10px;}
[data-testid="stMain"],[data-testid="stSidebar"]{position:relative;z-index:1;}
.block-container{padding-top:1.1rem;padding-bottom:3rem;max-width:1560px;}
h1,h2,h3,h4{color:var(--tx);letter-spacing:-.01em;}
[data-testid="stCaptionContainer"],.stCaption{color:var(--mut)!important;}
::-webkit-scrollbar{width:10px;height:10px;}
::-webkit-scrollbar-track{background:#0A101D;}
::-webkit-scrollbar-thumb{background:linear-gradient(180deg,var(--teal),var(--cyan));border-radius:8px;border:2px solid #0A101D;}
::-webkit-scrollbar-thumb:hover{background:linear-gradient(180deg,var(--cyan),var(--vio));}
*{scrollbar-color:#2EE6A6 #0A101D;scrollbar-width:thin;}
::selection{background:rgba(46,230,166,.35);}
.stButton>button,.stDownloadButton>button{background:linear-gradient(135deg,#12203A,#0F1B31);color:var(--tx);
border:1px solid #2A3B5C;border-radius:10px;font-weight:600;transition:all .18s ease;}
.stButton>button:hover,.stDownloadButton>button:hover{border-color:var(--teal);color:var(--teal);
box-shadow:0 0 0 1px rgba(46,230,166,.35),0 6px 18px rgba(46,230,166,.12);transform:translateY(-1px);}
.stButton>button:active{transform:translateY(0);}
div[data-baseweb="select"]>div{background:var(--sf);border-color:var(--ln);color:var(--tx);border-radius:10px;}
div[data-baseweb="popover"] li{background:var(--sf);color:var(--tx);}
div[data-baseweb="popover"] li:hover{background:var(--sf2);}
.stTextInput input,.stNumberInput input{background:var(--sf);color:var(--tx);border-color:var(--ln);border-radius:10px;}
[data-baseweb="slider"] [role="slider"]{background:var(--teal);border-color:var(--teal);box-shadow:0 0 10px rgba(46,230,166,.5);}
input[type="checkbox"]{accent-color:var(--teal);}
[data-testid="stPills"] button{background:var(--sf);border:1px solid var(--ln);color:var(--mut);border-radius:999px;font-weight:600;}
[data-testid="stPills"] button[aria-pressed="true"],[data-testid="stPills"] button[kind="pillsActive"]{
background:linear-gradient(135deg,rgba(46,230,166,.22),rgba(53,200,255,.22));border-color:var(--teal);color:var(--teal);}
[data-testid="stTabs"] [data-baseweb="tab-list"]{gap:6px;border-bottom:1px solid var(--ln);overflow-x:auto;}
[data-testid="stTabs"] [data-baseweb="tab"]{color:var(--mut);font-weight:600;background:transparent;border-radius:10px 10px 0 0;padding:10px 16px;}
[data-testid="stTabs"] [aria-selected="true"]{color:var(--teal)!important;background:linear-gradient(180deg,rgba(46,230,166,.10),transparent);}
[data-testid="stTabs"] [data-baseweb="tab-highlight"]{background:linear-gradient(90deg,var(--teal),var(--cyan));height:3px;}
[data-testid="stFileUploaderDropzone"]{background:var(--sf);border:1px dashed #33507A;border-radius:12px;}
[data-testid="stExpander"]{background:var(--sf);border:1px solid var(--ln);border-radius:12px;}
[data-testid="stAlert"]{background:var(--sf);border:1px solid var(--ln);border-radius:12px;color:var(--tx);}
pre{background:#0D1526!important;border:1px solid var(--ln);border-radius:12px;}
.st-key-hero{position:sticky;top:0;z-index:40;background:rgba(11,18,32,.82);backdrop-filter:blur(12px);
border:1px solid var(--ln);border-radius:16px;padding:14px 20px;margin-bottom:14px;
box-shadow:0 10px 34px rgba(0,0,0,.4);}
.hero{display:flex;align-items:center;gap:16px;flex-wrap:wrap;}
.hero h1{font-size:1.7rem;margin:0;line-height:1.05;font-weight:700;}
.grad{background:linear-gradient(92deg,#2EE6A6 0%,#35C8FF 45%,#8B5CF6 80%,#FF3DA6 100%);
-webkit-background-clip:text;background-clip:text;color:transparent;}
.hero .sub{color:var(--mut);font-size:.82rem;margin-top:2px;}
.chip{display:inline-flex;align-items:center;gap:6px;padding:4px 11px;border-radius:999px;font-size:.72rem;
font-weight:600;border:1px solid var(--ln);background:var(--sf);color:var(--mut);white-space:nowrap;}
.chip.live{border-color:rgba(46,230,166,.5);color:var(--teal);}
.dot{width:8px;height:8px;border-radius:50%;background:var(--teal);box-shadow:0 0 8px var(--teal);animation:blink 1.6s infinite;}
@keyframes blink{0%,100%{opacity:1}50%{opacity:.35}}
@keyframes fadeUp{from{opacity:0;transform:translateY(10px)}to{opacity:1;transform:none}}
@keyframes pulseRed{0%,100%{box-shadow:0 0 0 0 rgba(255,77,94,.45)}50%{box-shadow:0 0 0 5px rgba(255,77,94,0)}}
.kpis{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:10px;margin:2px 0 12px;}
.kpi{background:linear-gradient(180deg,var(--sf),#0D1626);border:1px solid var(--ln);border-top:3px solid var(--kc,#2EE6A6);
border-radius:12px;padding:10px 13px;animation:fadeUp .5s ease both;}
.kpi:nth-child(2){animation-delay:.05s}.kpi:nth-child(3){animation-delay:.1s}.kpi:nth-child(4){animation-delay:.15s}
.kpi:nth-child(5){animation-delay:.2s}.kpi:nth-child(6){animation-delay:.25s}
.kpi .l{color:var(--mut);font-size:.68rem;text-transform:uppercase;letter-spacing:.09em;font-weight:600;}
.kpi .v{font-size:1.5rem;font-weight:700;color:var(--kc,#2EE6A6);line-height:1.15;font-family:'IBM Plex Mono',monospace;}
.kpi .s{color:var(--mut);font-size:.68rem;}
.rail{display:flex;gap:6px;flex-wrap:wrap;margin-top:10px;}
.stage{flex:1;min-width:118px;border:1px solid var(--ln);border-radius:10px;padding:7px 10px;background:var(--sf);
border-left:3px solid var(--sc);opacity:.45;transition:all .3s;}
.stage.done{opacity:1;}
.stage.active{opacity:1;background:linear-gradient(180deg,var(--sf2),var(--sf));box-shadow:0 0 14px rgba(53,200,255,.12);animation:blink 2.2s infinite;}
.stage .n{font-size:.72rem;font-weight:700;color:var(--tx);}
.stage .m{font-size:.62rem;color:var(--mut);font-family:'IBM Plex Mono',monospace;}
.ticker{margin-top:8px;font-family:'IBM Plex Mono',monospace;font-size:.7rem;color:var(--mut);
background:#0D1526;border:1px solid var(--ln);border-radius:8px;padding:6px 10px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;}
.pog{background:linear-gradient(180deg,var(--sf),#0D1626);border:1px solid var(--ln);border-radius:14px;padding:14px;}
.pog h4{margin:0 0 4px;font-size:.85rem;}
.poggrid{display:grid;grid-template-columns:26px repeat(10,1fr);gap:4px;margin-top:8px;}
.rowlab{color:var(--mut);font-size:.62rem;display:flex;align-items:center;justify-content:center;font-family:'IBM Plex Mono',monospace;}
.tile{aspect-ratio:1.35;border-radius:6px;display:flex;align-items:center;justify-content:center;
font-family:'IBM Plex Mono',monospace;font-size:.55rem;font-weight:600;border:1px solid var(--ln);
background:#121B2D;color:#5F6E86;transition:all .3s;overflow:hidden;}
.tile.ok{background:rgba(46,230,166,.14);border-color:rgba(46,230,166,.55);color:var(--teal);}
.tile.oos{background:rgba(255,77,94,.18);border-color:var(--red);color:#FFB3BA;animation:pulseRed 1.6s infinite;}
.tile.swap{background:rgba(255,176,32,.18);border-color:var(--amb);color:#FFD98A;}
.tile.price{background:rgba(255,61,166,.16);border-color:var(--mag);color:#FFB0D9;}
.tile.low{background:rgba(139,92,246,.16);border-color:var(--vio);color:#CBB8FF;}
.legend{display:flex;gap:6px;flex-wrap:wrap;margin-top:10px;}
.iss{display:flex;align-items:center;gap:8px;font-size:.74rem;padding:5px 8px;border-radius:8px;background:#0D1526;
border:1px solid var(--ln);margin-top:5px;animation:fadeUp .4s ease both;}
.bar{height:8px;border-radius:6px;background:#0D1526;border:1px solid var(--ln);overflow:hidden;margin-top:6px;}
.bar>i{display:block;height:100%;background:linear-gradient(90deg,var(--red),var(--amb),var(--teal));}
.task{border:1px solid var(--ln);border-left:4px solid var(--pc);border-radius:10px;background:var(--sf);
padding:8px 12px;animation:fadeUp .35s ease both;}
.task.done{opacity:.62;}
.task.done .tt{text-decoration:line-through;}
.task.dismissed{opacity:.45;}
.task .tt{font-weight:600;font-size:.84rem;color:var(--tx);}
.task .meta{font-size:.68rem;color:var(--mut);font-family:'IBM Plex Mono',monospace;margin-top:2px;}
.prio{font-size:.6rem;font-weight:700;padding:2px 7px;border-radius:999px;margin-right:6px;}
.altrow{display:flex;align-items:center;gap:8px;font-size:.72rem;margin-top:5px;}
.altbar{flex:1;height:7px;background:#0D1526;border-radius:5px;border:1px solid var(--ln);overflow:hidden;}
.altbar>i{display:block;height:100%;background:linear-gradient(90deg,var(--vio),var(--cyan));}
.gcards{display:grid;grid-template-columns:repeat(auto-fill,minmax(168px,1fr));gap:12px;margin-top:10px;}
.gcard{background:var(--sf);border:1px solid var(--ln);border-radius:12px;overflow:hidden;animation:fadeUp .4s ease both;transition:all .2s;}
.gcard:hover{border-color:var(--cyan);transform:translateY(-2px);box-shadow:0 8px 22px rgba(53,200,255,.12);}
.gcard img{width:100%;height:128px;object-fit:cover;display:block;}
.gcard .b{padding:8px 10px;}
.gcard .nm{font-size:.74rem;font-weight:600;color:var(--tx);line-height:1.25;height:2.5em;overflow:hidden;}
.gcard .cd{font-family:'IBM Plex Mono',monospace;font-size:.62rem;color:var(--mut);margin-top:3px;}
.badge{font-size:.56rem;font-weight:700;padding:2px 6px;border-radius:999px;}
.bnov{background:rgba(255,61,166,.18);color:var(--mag);border:1px solid rgba(255,61,166,.5);}
.bpog{background:rgba(46,230,166,.15);color:var(--teal);border:1px solid rgba(46,230,166,.45);}
.bonb{background:rgba(255,176,32,.16);color:var(--amb);border:1px solid rgba(255,176,32,.5);}
.tbl{width:100%;border-collapse:collapse;font-size:.76rem;}
.tbl th{color:var(--mut);text-transform:uppercase;font-size:.62rem;letter-spacing:.08em;text-align:left;
padding:8px 10px;border-bottom:1px solid var(--ln);}
.tbl td{padding:8px 10px;border-bottom:1px solid #16233B;color:var(--tx);}
.tbl .best{color:var(--teal);font-weight:700;}
.meth{font-family:'IBM Plex Mono',monospace;font-size:.62rem;font-weight:700;padding:2px 8px;border-radius:6px;}
.mget{background:rgba(53,200,255,.15);color:var(--cyan);}
.mpost{background:rgba(46,230,166,.15);color:var(--teal);}
.arch{display:flex;gap:6px;flex-wrap:wrap;align-items:stretch;margin:8px 0;}
.node{flex:1;min-width:130px;background:var(--sf);border:1px solid var(--ln);border-top:3px solid var(--nc);
border-radius:10px;padding:9px 11px;}
.node .t{font-size:.74rem;font-weight:700;color:var(--tx);}
.node .m{font-family:'IBM Plex Mono',monospace;font-size:.6rem;color:var(--mut);margin-top:3px;line-height:1.5;}
.arrow{align-self:center;color:var(--cyan);font-size:1rem;}
.gov{display:grid;grid-template-columns:repeat(auto-fit,minmax(230px,1fr));gap:10px;}
.gov .g{background:var(--sf);border:1px solid var(--ln);border-radius:12px;padding:11px 13px;font-size:.74rem;color:var(--mut);line-height:1.55;}
.gov .g b{color:var(--tx);display:block;margin-bottom:4px;font-size:.78rem;}
.road{display:flex;gap:8px;flex-wrap:wrap;margin-top:6px;}
.rchip{background:var(--sf);border:1px solid var(--ln);border-radius:10px;padding:7px 11px;font-size:.7rem;color:var(--mut);}
.rchip b{color:var(--cyan);display:block;font-size:.66rem;font-family:'IBM Plex Mono',monospace;}
.sechead{font-size:.72rem;font-weight:700;letter-spacing:.14em;text-transform:uppercase;color:var(--cyan);
margin:18px 0 8px;display:flex;align-items:center;gap:8px;}
.sechead::after{content:"";flex:1;height:1px;background:linear-gradient(90deg,var(--ln),transparent);}
.footer{margin-top:26px;padding:14px 18px;border:1px solid var(--ln);border-radius:14px;background:var(--sf);
color:var(--mut);font-size:.72rem;display:flex;gap:10px;flex-wrap:wrap;align-items:center;}
.logbox{background:#0A101D;border:1px solid var(--ln);border-radius:12px;padding:10px 14px;
font-family:'IBM Plex Mono',monospace;font-size:.68rem;line-height:1.8;max-height:280px;overflow-y:auto;}
@media (max-width:900px){
 [data-testid="stHorizontalBlock"]{flex-wrap:wrap;}
 [data-testid="column"]{min-width:100%!important;flex:1 1 100%!important;}
 .st-key-transport [data-testid="column"],.st-key-pillsrow [data-testid="column"],
 .st-key-bulkrow [data-testid="column"],.st-key-gctrl [data-testid="column"],.st-key-pager [data-testid="column"]{
 min-width:0!important;flex:1 1 auto!important;}
 .hero h1{font-size:1.3rem;}
}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)

# ---------------------------------------------------------------- HTML builders
def kpis_html(scene, stats, thr):
    comp = f"{stats['compliance']:.1f}%" if stats["compliance"] is not None else "—"
    top1 = f"{stats['top1']:.1f}%" if stats["top1"] is not None else "—"
    saved = f"{stats['saved']}%" if stats["saved"] is not None else "—"
    comp_col = C["teal"] if stats["compliance"] and stats["compliance"] >= 95 else C["amber"]
    cards = [
        ("Compliance", comp, "target ≥ 95% · graph-aligned", comp_col),
        ("Facings accepted", f"{stats['accepted']}/{scene['n_present']}", f"conf threshold {thr:.2f}", C["cyan"]),
        ("Out-of-stocks", str(stats["oos"]), "3 expected in this clip", C["red"]),
        ("Swap pairs", str(stats["swap_pairs"]), "misplaced facings", C["amber"]),
        ("Top-1 retrieval", top1, f"{stats['review']} abstained → review", C["violet"]),
        ("Audit time saved", saved, "3.5 min vs 22 min manual", C["lime"]),
    ]
    inner = "".join(
        f'<div class="kpi" style="--kc:{col}"><div class="l">{l}</div><div class="v">{v}</div><div class="s">{s}</div></div>'
        for l, v, s, col in cards)
    return f'<div class="kpis">{inner}</div>'

def rail_html(f):
    parts = []
    for name, a, b, col, mod, rt, p50, p95 in STAGES:
        state = "done" if f >= b else ("active" if f >= a else "")
        mark = "✓" if f >= b else ("▶" if f >= a else "·")
        lat = f"{p50}ms p50" if f >= b else rt
        parts.append(f'<div class="stage {state}" style="--sc:{col}"><div class="n">{mark} {name}</div>'
                     f'<div class="m">{mod}<br>{lat}</div></div>')
    return f'<div class="rail">{"".join(parts)}</div>'

def pog_html(scene, f, thr, stats):
    tiles = []
    for r in range(ROWS):
        tiles.append(f'<div class="rowlab">R{r + 1}</div>')
        for c in range(COLS):
            cell = scene["cells"][r * COLS + c]
            aligned = f >= 86 + cell["i"] * 0.6
            labeled = f >= 54 and cell["cx"] <= lerp(60, 2140, clamp((f - 54) / 32, 0, 1))
            tag_on = f >= 112 and cell["issue"] == "price"
            cls, mark = "", ""
            if aligned:
                if cell["issue"] == "oos":
                    cls, mark = "oos", "✕"
                elif cell["issue"] == "swap":
                    cls, mark = "swap", "⇄"
                elif tag_on:
                    cls, mark = "price", "$"
                elif cell["issue"] == "lowconf" and labeled:
                    cls, mark = "low", "?"
                elif labeled and cell["obs"] and cell["conf"] < thr:
                    cls, mark = "low", "?"
                elif labeled:
                    cls, mark = "ok", "✓"
            title = f"{cell['exp']['name']} · {cell['issue']}"
            tiles.append(f'<div class="tile {cls}" title="{title}">{cell["exp"]["short"]}{mark}</div>')
    comp = stats["compliance"]
    comp_txt = f"{comp:.1f}%" if comp is not None else "aligning…"
    width = comp if comp is not None else 0
    legend = (f'<span class="chip" style="color:{C["teal"]}">✓ match</span>'
              f'<span class="chip" style="color:{C["red"]}">✕ OOS · {stats["oos"]}</span>'
              f'<span class="chip" style="color:{C["amber"]}">⇄ swap · {stats["swap_pairs"]}</span>'
              f'<span class="chip" style="color:{C["magenta"]}">$ tag · {stats["price"]}</span>'
              f'<span class="chip" style="color:{C["violet"]}">? review · {stats["review"]}</span>')
    issues = []
    for cell in scene["cells"]:
        aligned = f >= 86 + cell["i"] * 0.6
        if not aligned:
            continue
        if cell["issue"] == "oos":
            issues.append((C["red"], "✕", f"OOS — {cell['exp']['name']}", f"R{cell['r'] + 1}·C{cell['c'] + 1:02d}"))
        elif cell["issue"] == "swap" and cell["pair"] == cell["i"]:
            issues.append((C["amber"], "⇄", f"Swap — {cell['exp']['brand']} ↔ {scene['cells'][cell['i'] + 1]['exp']['brand']}",
                           f"R{cell['r'] + 1}·C{cell['c'] + 1:02d}↔C{cell['c'] + 2:02d}"))
    if stats["price"]:
        pc = scene["cells"][scene["price_i"]]
        issues.append((C["magenta"], "$", f"Tag {money(pc['tag_obs'])} ≠ {money(pc['tag_exp'])}",
                       f"R{pc['r'] + 1}·C{pc['c'] + 1:02d}"))
    iss_html = "".join(
        f'<div class="iss"><span style="color:{col};font-weight:700">{ic}</span>'
        f'<span style="flex:1;color:{C["text"]}">{txt}</span><span class="mono" style="color:{C["mut"]}">{loc}</span></div>'
        for col, ic, txt, loc in issues)
    return (f'<div class="pog"><h4>📐 PLANOGRAM · {scene["meta"]["pog"]}</h4>'
            f'<div style="font-size:.7rem;color:{C["mut"]}">expected layout · 4 shelves × 10 slots · live alignment</div>'
            f'<div class="poggrid">{"".join(tiles)}</div>'
            f'<div class="legend">{legend}</div>'
            f'<div style="margin-top:12px;font-size:.72rem;color:{C["mut"]}">Compliance '
            f'<b style="color:{C["teal"]};font-family:\'IBM Plex Mono\',monospace">{comp_txt}</b> · target 95%</div>'
            f'<div class="bar"><i style="width:{width}%"></i></div>'
            f'<div style="margin-top:10px;font-size:.66rem;color:{C["mut"]};letter-spacing:.1em">DETECTED ISSUES</div>'
            f'{iss_html if iss_html else f"<div class=iss style=color:{C(chr(39)+chr(39)) if False else C["mut"]}>scanning…</div>"}'
            f'</div>')

def task_card_html(t, status, assignee, thr):
    pc = {"High": C["red"], "Medium": C["amber"], "Low": C["violet"]}[t["prio"]]
    st_chip = {"open": "", "done": f'<span class="badge bpog">DONE ✓</span>',
               "dismissed": f'<span class="badge" style="color:{C["mut"]};border:1px solid {C["ln"] if "ln" in C else C["line"]}">DISMISSED</span>'}[status]
    asg = f' · 👤 {assignee}' if assignee else ""
    below = f' · <span style="color:{C["violet"]}">below thr {thr:.2f}</span>' if t["conf"] < thr else ""
    return (f'<div class="task {status}" style="--pc:{pc}">'
            f'<div class="tt"><span class="prio" style="background:{pc}22;color:{pc};border:1px solid {pc}66">{t["prio"].upper()}</span>'
            f'{t["icon"]} {t["title"]} {st_chip}</div>'
            f'<div class="meta">{t["id"]} · {t["loc"]} · {t["sku"]} · conf {t["conf"]:.2f} · est {t["eta"]}{asg}{below}</div></div>')

def alt_html(cell):
    if cell["obs"] is None or not cell["alts"]:
        return ""
    rows = [(cell["obs"], cell["sim"], True)] + [(s, v, False) for s, v in cell["alts"]]
    out = []
    for sku, sim, top in rows:
        col = C["teal"] if top else C["violet"]
        out.append(f'<div class="altrow"><span class="mono" style="width:150px;color:{col if top else C["mut"]}">'
                   f'{"★ " if top else ""}{sku["short"]} {sku["size"]}</span>'
                   f'<div class="altbar"><i style="width:{sim * 100:.0f}%"></i></div>'
                   f'<span class="mono" style="color:{col if top else C["mut"]}">{sim:.3f}</span></div>')
    return "".join(out)

# ---------------------------------------------------------------- plotly figures
def _fig_base(fig, h=260):
    fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      font=dict(color="#C7D0DC", family="Space Grotesk, system-ui"),
                      margin=dict(l=44, r=18, t=18, b=34), height=h,
                      xaxis=dict(gridcolor="rgba(138,148,166,.13)", zerolinecolor="rgba(138,148,166,.2)"),
                      yaxis=dict(gridcolor="rgba(138,148,166,.13)", zerolinecolor="rgba(138,148,166,.2)"),
                      legend=dict(orientation="h", y=-0.22, font=dict(size=10)))
    return fig

@st.cache_data(show_spinner=False)
def figs_static(scene_id: str, seed: int, hard: bool, gallery_n: int) -> dict:
    scene = build_scene(scene_id, seed, hard)
    b = scene["bench"]
    figs = {}
    g = go.Figure(go.Indicator(mode="gauge+number", value=scene["compliance"],
        number=dict(suffix="%", font=dict(size=40, color=C["teal"], family="IBM Plex Mono")),
        gauge=dict(axis=dict(range=[0, 100], tickcolor="#5B6B85"),
                   bar=dict(color=C["teal"], thickness=0.28), bgcolor="rgba(0,0,0,0)",
                   borderwidth=0,
                   steps=[dict(range=[0, 80], color="rgba(255,77,94,.20)"),
                          dict(range=[80, 95], color="rgba(255,176,32,.18)"),
                          dict(range=[95, 100], color="rgba(46,230,166,.16)")],
                   threshold=dict(line=dict(color=C["cyan"], width=3), value=95))))
    g.update_layout(paper_bgcolor="rgba(0,0,0,0)", font=dict(color="#C7D0DC"), height=250,
                    margin=dict(l=24, r=24, t=24, b=8))
    figs["gauge"] = g
    n_low = sum(1 for c in scene["cells"] if c["issue"] == "lowconf")
    donut = go.Figure(go.Pie(labels=["Match", "Out-of-stock", "Swap", "Price tag", "Review"],
        values=[40 - 3 - 2 - 1 - n_low, 3, 2, 1, n_low], hole=0.62, sort=False,
        marker=dict(colors=[C["teal"], C["red"], C["amber"], C["magenta"], C["violet"]],
                    line=dict(color="#0B1220", width=2)),
        textinfo="label+value", textfont=dict(size=10)))
    donut.update_layout(paper_bgcolor="rgba(0,0,0,0)", font=dict(color="#C7D0DC"), height=250,
                        margin=dict(l=8, r=8, t=14, b=8), showlegend=False)
    figs["donut"] = donut
    slice_names = ["Normal", "Low light", "Glare", "Phone", "Head-cam", "Robot", "EU-N", "US-S", "APAC"]
    sl = go.Figure(go.Bar(x=slice_names, y=b["slices"], marker_color=CHART8[:9] if len(CHART8) >= 9 else CHART8 + [C["cyan"]],
                          text=[f"{v:.3f}" for v in b["slices"]], textposition="outside", textfont=dict(size=9)))
    sl.add_hline(y=0.90, line_dash="dash", line_color=C["red"], annotation_text="min 0.90",
                 annotation_font_color=C["red"])
    sl.update_yaxes(range=[0.82, 1.0])
    figs["slices"] = _fig_base(sl, 280)
    brands = sorted(scene["share_exp"], key=lambda k: -scene["share_exp"][k])[:6]
    exp_pct = [100 * scene["share_exp"][br] / 40 for br in brands]
    obs_pct = [100 * scene["share_obs"].get(br, 0) / scene["n_present"] for br in brands]
    deltas = [o - e for o, e in zip(obs_pct, exp_pct)]
    sh = go.Figure()
    sh.add_trace(go.Bar(y=brands, x=exp_pct, orientation="h", name="Planogram", marker_color="#55617A"))
    sh.add_trace(go.Bar(y=brands, x=obs_pct, orientation="h", name="Observed", marker_color=C["teal"],
                        text=[f"{d:+.1f}pt" for d in deltas], textposition="outside", textfont=dict(size=9, color=C["amber"])))
    sh.update_layout(barmode="group")
    figs["share"] = _fig_base(sh, 280)
    retr_scale = (gallery_n / 200) ** 0.35
    p50 = [s[6] * (retr_scale if i == 2 else 1) for i, s in enumerate(STAGES)]
    p95 = [s[7] * (retr_scale if i == 2 else 1) for i, s in enumerate(STAGES)]
    names = [s[0] for s in STAGES]
    lat = go.Figure()
    lat.add_trace(go.Bar(x=names, y=p50, name="p50", marker_color=C["teal"]))
    lat.add_trace(go.Bar(x=names, y=p95, name="p95", marker_color=C["violet"]))
    lat.update_layout(barmode="group", yaxis_title="ms / image (CPU INT8)")
    lat.update_xaxes(tickfont=dict(size=9))
    figs["latency"] = _fig_base(lat, 280)
    bins = [(i + 0.5) / 10 for i in range(10)]
    cal = go.Figure()
    cal.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="perfect",
                             line=dict(color="#55617A", dash="dash")))
    cal.add_trace(go.Scatter(x=bins, y=b["calib"], mode="lines+markers", name="ShelfTruth",
                             line=dict(color=C["teal"], width=3), marker=dict(size=6, color=C["cyan"])))
    cal.update_layout(xaxis_title="confidence", yaxis_title="accuracy")
    figs["calib"] = _fig_base(cal, 260)
    dr = go.Figure(go.Scatter(x=list(range(1, 15)), y=b["drift"], mode="lines", fill="tozeroy",
                              line=dict(color=C["cyan"], width=2), fillcolor="rgba(53,200,255,.14)", name="PSI"))
    dr.add_hline(y=0.20, line_dash="dash", line_color=C["red"], annotation_text="alert 0.20",
                 annotation_font_color=C["red"])
    dr.update_layout(xaxis_title="day", yaxis_title="embedding drift (PSI)")
    figs["drift"] = _fig_base(dr, 220)
    return figs

@st.cache_data(show_spinner=False)
def fig_hist(scene_id: str, seed: int, hard: bool, thr: float) -> go.Figure:
    scene = build_scene(scene_id, seed, hard)
    confs = [c["conf"] for c in scene["cells"] if c["obs"] is not None]
    acc = [v for v in confs if v >= thr]; rev = [v for v in confs if v < thr]
    fig = go.Figure()
    fig.add_trace(go.Histogram(x=acc, nbinsx=18, name="accepted", marker_color=C["teal"], opacity=0.85))
    fig.add_trace(go.Histogram(x=rev, nbinsx=18, name="review", marker_color=C["violet"], opacity=0.85))
    fig.add_vline(x=thr, line_dash="dash", line_color=C["amber"],
                  annotation_text=f"thr {thr:.2f}", annotation_font_color=C["amber"])
    fig.update_layout(barmode="overlay", xaxis_title="detection confidence", yaxis_title="facings")
    return _fig_base(fig, 250)

# ---------------------------------------------------------------- session / callbacks
ss = st.session_state

def reset_run():
    ss.frame = 0.0
    ss.playing = True
    ss.logged = set()
    ss.log = []
    ss.statuses = {}
    ss.assignees = {}
    ss.corrections = 0
    ss.bulk_prev = None
    ss.pop("insp", None)

def init_defaults():
    defs = dict(seed=4217, scene_id="Aisle 7 · Breakfast & Cereal", hard=False, speed=1.0, loop=False,
                thr=0.60, gallery_n=200, quality="Balanced · 1040px", hud=True, overlays=["Boxes", "Labels", "Price tags", "Slot links"],
                frame=0.0, playing=True, logged=set(), log=[], statuses={}, assignees={}, corrections=0,
                bulk_prev=None, last_onb=None, onboarded=[], g_page=0)
    for k, v in defs.items():
        if k not in ss:
            ss[k] = v
    if not HAS_FRAG and "fallback_done" not in ss:
        ss.frame = float(END); ss.playing = False; ss.fallback_done = True

def on_scene_change(): reset_run()
def on_scrub():
    ss.frame = float(ss.ui_scrub)
    ss.playing = False

def sync_logs(scene):
    for f, level, eid, msg in scene["events"]:
        if ss.frame >= f and eid not in ss.logged:
            ss.logged.add(eid)
            ss.log.append(dict(tc=tc(f), level=level, msg=msg))

init_defaults()
scene = build_scene(ss.scene_id, ss.seed, ss.hard)
if not HAS_FRAG:
    sync_logs(scene)

# ---------------------------------------------------------------- sidebar control deck
with st.sidebar:
    st.markdown(f'<div style="display:flex;align-items:center;gap:10px;margin-bottom:4px">'
                f'<svg width="30" height="30" viewBox="0 0 32 32"><rect x="3" y="6" width="26" height="3" rx="1.5" fill="{C["teal"]}"/>'
                f'<rect x="3" y="15" width="26" height="3" rx="1.5" fill="{C["cyan"]}"/>'
                f'<rect x="3" y="24" width="26" height="3" rx="1.5" fill="{C["violet"]}"/>'
                f'<rect x="7" y="9" width="6" height="6" rx="1" fill="{C["amber"]}"/>'
                f'<rect x="16" y="18" width="6" height="6" rx="1" fill="{C["magenta"]}"/>'
                f'<path d="M2 2 h6 M2 2 v6 M30 2 h-6 M30 2 v6 M2 30 h6 M2 30 v-6 M30 30 h-6 M30 30 v-6" stroke="{C["teal"]}" stroke-width="2" fill="none"/></svg>'
                f'<div><b style="font-size:1.02rem">Shelf<span class="grad">Truth</span></b>'
                f'<div style="font-size:.62rem;color:{C["mut"]};letter-spacing:.16em">CONTROL DECK</div></div></div>',
                unsafe_allow_html=True)
    st.selectbox("Sample walk-by clip", list(SCENES.keys()), key="scene_id", on_change=on_scene_change)
    c1, c2 = st.columns(2)
    if c1.button("🎲 Randomize", use_container_width=True):
        ss.seed = random.randint(1, 99999); reset_run(); full_rerun()
    if c2.button("↺ Reset run", use_container_width=True):
        reset_run(); full_rerun()
    if HAS_TOGGLE:
        st.toggle("Hard case · glare + motion blur", key="hard", on_change=on_scene_change,
                  help="Degrades capture quality: quality gate warns, more faces fall below confidence and route to human review.")
    else:
        st.checkbox("Hard case · glare + blur", key="hard", on_change=on_scene_change)
    st.markdown(f'<div class="sechead">Playback</div>', unsafe_allow_html=True)
    st.slider("Speed", 0.5, 3.0, step=0.25, key="speed", format="%.2f×")
    ss.ui_scrub = int(ss.frame)
    st.slider("Scrub frame (pauses)", 0, END, key="ui_scrub", on_change=on_scrub)
    if HAS_TOGGLE:
        st.toggle("Loop playback", key="loop")
    else:
        st.checkbox("Loop playback", key="loop")
    st.markdown(f'<div class="sechead">Recognition</div>', unsafe_allow_html=True)
    st.slider("Confidence threshold", 0.30, 0.95, step=0.01, key="thr", format="%.2f",
              help="Detections below this become dashed REVIEW overlays and feed the active-learning queue.")
    st.slider("Gallery SKUs indexed", 200, 500, step=50, key="gallery_n",
              help="Open-set reference gallery size (FAISS vectors). More distractors → higher retrieval latency.")
    st.markdown(f'<div class="sechead">Render</div>', unsafe_allow_html=True)
    st.selectbox("Frame quality", list(QUALITY.keys()), key="quality")
    if HAS_TOGGLE:
        st.toggle("HUD & scan FX", key="hud")
    else:
        st.checkbox("HUD & scan FX", key="hud")
    st.markdown(f'<div class="sechead">Export</div>', unsafe_allow_html=True)
    report = dict(
        meta=dict(project="ShelfTruth", seed=ss.seed, scene=ss.scene_id, hard_case=ss.hard,
                  threshold=ss.thr, gallery_skus=ss.gallery_n,
                  generated=datetime.now(timezone.utc).isoformat(timespec="seconds"),
                  modules={s[4]: s[5] for s in STAGES}),
        metrics=dict(compliance_pct=scene["compliance"], top1_pct=scene["top1"],
                     facings=scene["n_present"], oos=3, swap_pairs=1, price_mismatch=1,
                     audit_manual_min=22, audit_shelftruth_min=3.5, benchmark=scene["bench"]),
        cells=[dict(slot=f"R{c['r'] + 1}C{c['c'] + 1:02d}", expected=c["exp"]["code"],
                    observed=c["obs"]["code"] if c["obs"] else None, issue=c["issue"],
                    confidence=c["conf"] if c["obs"] else None, similarity=c["sim"] if c["obs"] else None,
                    tag_observed=c["tag_obs"], tag_expected=c["tag_exp"]) for c in scene["cells"]],
        tasks=[dict(**{k: t[k] for k in ("id", "kind", "prio", "title", "loc", "sku", "conf", "eta")},
                    status=ss.statuses.get(t["id"], "open"), assignee=ss.assignees.get(t["id"])) for t in scene["tasks"]],
    )
    st.download_button("⬇ Report JSON", json.dumps(report, indent=2), file_name=f"shelftruth_report_{ss.seed}.json",
                       mime="application/json", use_container_width=True)
    st.download_button("⬇ Annotated frame PNG", export_png(ss.scene_id, ss.seed, ss.hard, ss.thr, QUALITY[ss.quality]),
                       file_name=f"shelftruth_frame_{ss.seed}.png", mime="image/png", use_container_width=True)
    st.markdown(f'<div style="margin-top:14px;font-size:.64rem;color:{C["mut"]};line-height:1.7">'
                f'🟢 100% local · seeded RNG · no API keys<br>seed <span class="mono" style="color:{C["cyan"]}">{ss.seed}</span>'
                f' · gallery {ss.gallery_n} SKUs · CPU-only sim<br>'
                f'<span style="color:{C["teal"]}">■</span> match&nbsp; <span style="color:{C["red"]}">■</span> OOS&nbsp;'
                f'<span style="color:{C["amber"]}">■</span> swap&nbsp; <span style="color:{C["magenta"]}">■</span> tag&nbsp;'
                f'<span style="color:{C["violet"]}">■</span> review</div>', unsafe_allow_html=True)

# ---------------------------------------------------------------- hero
with st.container(key="hero"):
    st.markdown(f'<div class="hero">'
                f'<svg width="42" height="42" viewBox="0 0 32 32"><rect x="3" y="6" width="26" height="3" rx="1.5" fill="{C["teal"]}"/>'
                f'<rect x="3" y="15" width="26" height="3" rx="1.5" fill="{C["cyan"]}"/>'
                f'<rect x="3" y="24" width="26" height="3" rx="1.5" fill="{C["violet"]}"/>'
                f'<rect x="7" y="9" width="6" height="6" rx="1" fill="{C["amber"]}"/>'
                f'<rect x="16" y="18" width="6" height="6" rx="1" fill="{C["magenta"]}"/>'
                f'<path d="M2 2 h6 M2 2 v6 M30 2 h-6 M30 2 v6 M2 30 h6 M2 30 v-6 M30 30 h-6 M30 30 v-6" stroke="{C["teal"]}" stroke-width="2" fill="none"/></svg>'
                f'<div style="flex:1;min-width:220px"><h1>Shelf<span class="grad">Truth</span></h1>'
                f'<div class="sub">Open-set product recognition · planogram compliance from walk-by video — no per-SKU retraining, graph-aligned to the planogram.</div></div>'
                f'<span class="chip live"><span class="dot"></span>LIVE SIM</span>'
                f'<span class="chip">{ss.gallery_n}-SKU gallery · open-set</span>'
                f'<span class="chip">seed {ss.seed}</span>'
                f'<span class="chip">v0.1 demo · local</span></div>', unsafe_allow_html=True)

if not HAS_FRAG:
    st.info("Autoplay animation needs a newer Streamlit (`pip install -U streamlit`). Full results are shown; use Step to walk the pipeline.")

# ---------------------------------------------------------------- live fragment
def render_live():
    if HAS_FRAG and ss.playing:
        ss.frame = min(float(END), ss.frame + ss.speed * 0.96)
        sync_logs(scene)
        if ss.frame >= END:
            if ss.loop:
                ss.frame = 0.0; ss.logged = set(); ss.log = []
                ss.log.append(dict(tc="00:00.0", level="info", msg="loop replay · statuses preserved"))
            else:
                ss.playing = False
                full_rerun()
                return
    f = ss.frame
    thr = ss.thr
    stats = live_stats(scene, f, thr)
    st.markdown(kpis_html(scene, stats, thr), unsafe_allow_html=True)
    left, right = st.columns([2.05, 1.0], gap="medium")
    with left:
        with st.container(key="pillsrow"):
            pc1, pc2 = st.columns([0.16, 0.84])
            pc1.markdown(f'<div style="font-size:.62rem;color:{C["mut"]};letter-spacing:.14em;padding-top:8px">OVERLAYS</div>',
                         unsafe_allow_html=True)
            with pc2:
                if HAS_PILLS:
                    st.pills("overlays", OVERLAY_OPTS, selection_mode="multi", key="overlays", label_visibility="collapsed")
                else:
                    st.multiselect("overlays", OVERLAY_OPTS, key="overlays", label_visibility="collapsed")
        img = render_frame(scene, f, thr, tuple(ss.overlays), QUALITY[ss.quality], hud=ss.hud)
        st.image(img, use_container_width=True)
        with st.container(key="transport"):
            t1, t2, t3, t4 = st.columns([1, 1, 1, 1.7])
            if t1.button("⟲ Replay", use_container_width=True, key="tp_replay"):
                reset_run(); full_rerun()
            if HAS_FRAG:
                if t2.button("⏸ Pause" if ss.playing else "▶ Play", use_container_width=True, key="tp_play"):
                    if not ss.playing and ss.frame >= END:
                        ss.frame = 0.0; ss.logged = set(); ss.log = []
                    ss.playing = not ss.playing; full_rerun()
            else:
                if t2.button("▸ Step +1s", use_container_width=True, key="tp_step"):
                    ss.frame = min(float(END), ss.frame + FPS); sync_logs(scene); full_rerun()
            if t3.button("⏭ Results", use_container_width=True, key="tp_end"):
                ss.frame = float(END); ss.playing = False; sync_logs(scene); full_rerun()
            state_txt = "PLAYING" if ss.playing else ("PAUSED" if f < END else "COMPLETE")
            state_col = C["teal"] if ss.playing else (C["amber"] if f < END else C["cyan"])
            t4.markdown(f'<div class="mono" style="font-size:.72rem;color:{C["mut"]};padding-top:9px;text-align:right">'
                        f'f {int(f):03d}/{END} · {tc(f)} · {ss.speed:.2f}×{" · loop" if ss.loop else ""} · '
                        f'<b style="color:{state_col}">{state_txt}</b></div>', unsafe_allow_html=True)
        st.markdown(rail_html(f), unsafe_allow_html=True)
        last = ss.log[-1] if ss.log else dict(tc="00:00.0", level="info", msg="booting pipeline · loading gallery embeddings…")
        lcol = {"info": C["cyan"], "ok": C["teal"], "warn": C["amber"]}[last["level"]]
        st.markdown(f'<div class="ticker"><span style="color:{lcol}">●</span> '
                    f'<span style="color:{C["cyan"]}">{last["tc"]}</span> {last["msg"]}</div>', unsafe_allow_html=True)
    with right:
        st.markdown(pog_html(scene, f, thr, stats), unsafe_allow_html=True)

if HAS_FRAG:
    st.fragment(run_every=0.08 if ss.playing else None)(render_live)()
else:
    render_live()

# ---------------------------------------------------------------- tasks fragment
def render_tasks():
    f = ss.frame
    gen_p = clamp((f - 132) / 16, 0, 1)
    n_show = len(scene["tasks"]) if f >= END else int(gen_p * len(scene["tasks"]))
    h1, h2, h3 = st.columns([2.2, 1.2, 1.0])
    h1.markdown(f'<div class="sechead" style="margin-top:4px">🧾 Staff task list</div>', unsafe_allow_html=True)
    h2.markdown(f'<div style="padding-top:14px;font-size:.7rem;color:{C["mut"]}">active-learning queue: '
                f'<b class="mono" style="color:{C["violet"]}">{ss.corrections}</b> corrections</div>', unsafe_allow_html=True)
    csv_rows = ["id,kind,priority,location,sku,status,assignee,confidence"]
    for t in scene["tasks"]:
        csv_rows.append(f'{t["id"]},{t["kind"]},{t["prio"]},{t["loc"]},"{t["sku"]}",'
                        f'{ss.statuses.get(t["id"], "open")},{ss.assignees.get(t["id"], "")},{t["conf"]}')
    h3.download_button("⬇ Tasks CSV", "\n".join(csv_rows), file_name=f"shelftruth_tasks_{ss.seed}.csv",
                       mime="text/csv", use_container_width=True, key="dl_tasks")
    with st.container(key="bulkrow"):
        b1, b2, _sp = st.columns([1.2, 1.2, 2.4])
        if b1.button("✓ All restocks done", use_container_width=True, key="bulk_done"):
            ss.bulk_prev = dict(ss.statuses)
            for t in scene["tasks"]:
                if t["kind"] == "restock":
                    ss.statuses[t["id"]] = "done"
            toast("Restock tasks completed", "📦")
        if b2.button("↺ Reopen all", use_container_width=True, key="bulk_undo"):
            if ss.bulk_prev is not None:
                ss.statuses = dict(ss.bulk_prev); ss.bulk_prev = None
            else:
                ss.statuses = {}
            toast("Tasks reopened", "↺")
    if n_show == 0:
        st.markdown(f'<div class="iss" style="margin-top:8px"><span style="color:{C["violet"]}">⏳</span>'
                    f'<span style="color:{C["mut"]}">Task generator fires at 00:11.0 — {stats_pre(f)} issues already detected. '
                    f'Watch the live view or press ⏭ Results.</span></div>', unsafe_allow_html=True)
    for t in scene["tasks"][:n_show]:
        status = ss.statuses.get(t["id"], "open")
        assignee = ss.assignees.get(t["id"])
        r1, r2, r3, r4 = st.columns([3.4, 0.9, 0.8, 0.9])
        r1.markdown(task_card_html(t, status, assignee, ss.thr), unsafe_allow_html=True)
        if status == "open":
            if r2.button("👤 " + (assignee.split()[0] if assignee else "Assign"), key=f"as_{t['id']}", use_container_width=True):
                idx = ROSTER.index(assignee) + 1 if assignee in ROSTER else 0
                ss.assignees[t["id"]] = ROSTER[idx % len(ROSTER)]
            if r3.button("✓ Done", key=f"dn_{t['id']}", use_container_width=True):
                ss.statuses[t["id"]] = "done"
            if r4.button("✕ No issue", key=f"ds_{t['id']}", use_container_width=True):
                ss.statuses[t["id"]] = "dismissed"; ss.corrections += 1
                ss.log.append(dict(tc=tc(ss.frame), level="info",
                                   msg=f"human correction on {t['id']} → active-learning queue ({ss.corrections})"))
                toast("Correction sent to active learning", "🧠")
        else:
            r4.button("↺ Undo", key=f"un_{t['id']}", use_container_width=True,
                      on_click=lambda tid=t["id"]: ss.statuses.__setitem__(tid, "open"))
    st.markdown('<div class="sechead">🔎 Retrieval inspector · explanation artefacts</div>', unsafe_allow_html=True)
    options, lookup = [], {}
    for cell in scene["cells"]:
        if cell["issue"] == "oos":
            lab = f"✕ R{cell['r'] + 1}·C{cell['c'] + 1:02d} · OOS · expected {cell['exp']['name']}"
        elif cell["issue"] == "swap":
            lab = f"⇄ R{cell['r'] + 1}·C{cell['c'] + 1:02d} · SWAP · {cell['obs']['name']}"
        elif cell["issue"] == "price":
            lab = f"$ R{cell['r'] + 1}·C{cell['c'] + 1:02d} · TAG · {cell['exp']['name']}"
        elif cell["issue"] == "lowconf":
            lab = f"? R{cell['r'] + 1}·C{cell['c'] + 1:02d} · REVIEW · {cell['obs']['name']}"
        else:
            lab = f"✓ R{cell['r'] + 1}·C{cell['c'] + 1:02d} · {cell['obs']['name']} · {cell['conf']:.2f}"
        options.append(lab); lookup[lab] = cell
    if "insp" in ss and ss.insp not in options:
        del ss["insp"]
    sel = st.selectbox("Inspect a slot", options, key="insp")
    cell = lookup[sel]
    i1, i2, i3 = st.columns(3)
    pad = 8
    rect = (cell["x"] - pad, cell["y"] - pad, cell["x"] + cell["w"] + pad, cell["y"] + cell["h"] + pad)
    obs_crop = scene["pano"].crop(rect).convert("RGB")
    heat_crop = Image.alpha_composite(Image.new("RGBA", (rect[2] - rect[0], rect[3] - rect[1]), hex_rgb(C["bg"])),
                                      scene["heat"].crop(rect)).convert("RGB")
    if cell["issue"] == "swap":
        i1.image(obs_crop, caption="Observed on shelf", use_container_width=True)
        i2.image(draw_exemplar(cell["exp"]), caption=f"Planogram expects · {cell['exp']['short']}", use_container_width=True)
        i3.image(draw_exemplar(cell["obs"]), caption=f"Retrieved from gallery · {cell['obs']['short']}", use_container_width=True)
        st.markdown(f'<div class="iss"><span style="color:{C["amber"]}">⇄</span>'
                    f'<span style="color:{C["text"]}">Graph alignment: slot expects <b>{cell["exp"]["name"]}</b> but embedding retrieval found '
                    f'<b>{cell["obs"]["name"]}</b> (cosine {cell["sim"]:.3f}). Paired with slot C{cell["c"] + 2 if cell["pair"] == cell["i"] else cell["c"] }.</span></div>',
                    unsafe_allow_html=True)
    elif cell["obs"] is None:
        i1.image(obs_crop, caption="Observed · empty gap", use_container_width=True)
        i2.image(heat_crop, caption="Saliency heat-map · no activation", use_container_width=True)
        i3.image(draw_exemplar(cell["exp"]), caption=f"Planogram expects · {cell['exp']['short']}", use_container_width=True)
        st.markdown(f'<div class="iss"><span style="color:{C["red"]}">✕</span>'
                    f'<span style="color:{C["text"]}">0 facings detected in slot R{cell["r"] + 1}·C{cell["c"] + 1:02d}. '
                    f'Expected <b>{cell["exp"]["name"]}</b> · price tag still present ({money(cell["tag_exp"])}). Restock task generated.</span></div>',
                    unsafe_allow_html=True)
    else:
        i1.image(obs_crop, caption="Observed facing", use_container_width=True)
        i2.image(heat_crop, caption="Saliency heat-map", use_container_width=True)
        i3.image(draw_exemplar(cell["obs"]), caption=f"Matched exemplar · {cell['obs']['short']}", use_container_width=True)
        badges = []
        if cell["obs"]["novel"]:
            badges.append(f'<span class="badge bnov">NOVEL SKU · unseen in training</span>')
        if cell["issue"] == "price":
            badges.append(f'<span class="badge" style="color:{C["magenta"]};border:1px solid {C["magenta"]}66">'
                          f'TAG {money(cell["tag_obs"])} ≠ POG {money(cell["tag_exp"])}</span>')
        if cell["conf"] < ss.thr:
            badges.append(f'<span class="badge" style="color:{C["violet"]};border:1px solid {C["violet"]}66">'
                          f'BELOW THRESHOLD {ss.thr:.2f} → REVIEW</span>')
        margin = cell["sim"] - (cell["alts"][0][1] if cell["alts"] else 0)
        st.markdown(f'<div style="display:flex;gap:6px;flex-wrap:wrap;margin:4px 0">'
                    f'<span class="chip">det conf <b class="mono" style="color:{C["cyan"]}">{cell["conf"]:.3f}</b></span>'
                    f'<span class="chip">cosine <b class="mono" style="color:{C["teal"]}">{cell["sim"]:.3f}</b></span>'
                    f'<span class="chip">margin <b class="mono" style="color:{C["amber"]}">{margin:.3f}</b></span>'
                    f'<span class="chip">{cell["obs"]["code"]} · {money(cell["obs"]["price"])}</span>'
                    f'{"".join(badges)}</div>'
                    f'<div style="font-size:.66rem;color:{C["mut"]};letter-spacing:.1em;margin-top:6px">TOP-3 GALLERY NEIGHBOURS (FAISS cosine)</div>'
                    f'{alt_html(cell)}', unsafe_allow_html=True)

def stats_pre(f):
    s = live_stats(scene, f, ss.thr)
    return s["oos"] + s["swap_pairs"] + s["price"]

# ---------------------------------------------------------------- tabs
tab_review, tab_analytics, tab_gallery, tab_system = st.tabs(
    ["🎯 Review & Tasks", "📊 Analytics & Slices", "🗂 SKU Gallery", "🧭 System & API"])

with tab_review:
    if HAS_FRAG:
        st.fragment(run_every=0.4 if ss.playing else None)(render_tasks)()
    else:
        render_tasks()

with tab_analytics:
    b = scene["bench"]
    figs = figs_static(ss.scene_id, ss.seed, ss.hard, ss.gallery_n)
    retr_scale = (ss.gallery_n / 200) ** 0.35
    edge_ms = int(sum(s[6] * (retr_scale if i == 2 else 1) for i, s in enumerate(STAGES)) + 28)
    chips = [("Facing mAP", f"{b['map']:.3f}", C["teal"]), ("Top-1 novel SKUs", f"{b['novel_top1']:.3f}", C["violet"]),
             ("Compliance acc", f"{b['comp_acc']:.3f}", C["cyan"]), ("ECE", f"{b['ece']:.3f}", C["amber"]),
             ("GPU p95", f"{b['p95_s']:.2f}s / budget 2s", C["lime"]), ("Edge CPU INT8", f"{edge_ms}ms / img", C["magenta"]),
             ("Batch", f"{b['throughput']:.0f} img/s/GPU", C["cyan"]), ("Promo display", f"{b['promo']:.1f}%", C["amber"])]
    st.markdown('<div class="sechead">Full-clip evaluation · gold set 640 images · 3 seeds · 95% CI</div>', unsafe_allow_html=True)
    st.markdown('<div class="kpis">' + "".join(
        f'<div class="kpi" style="--kc:{col}"><div class="l">{l}</div><div class="v" style="font-size:1.05rem">{v}</div></div>'
        for l, v, col in chips) + '</div>', unsafe_allow_html=True)
    a1, a2, a3 = st.columns(3)
    with a1:
        st.caption("Planogram compliance — this clip")
        st.plotly_chart(figs["gauge"], use_container_width=True, config={"displayModeBar": False})
    with a2:
        st.caption("Issue mix — 40 slots")
        st.plotly_chart(figs["donut"], use_container_width=True, config={"displayModeBar": False})
    with a3:
        st.caption("Confidence distribution vs threshold")
        st.plotly_chart(fig_hist(ss.scene_id, ss.seed, ss.hard, ss.thr), use_container_width=True,
                        config={"displayModeBar": False})
    a4, a5 = st.columns(2)
    with a4:
        st.caption("Per-slice Top-1 accuracy · lighting / device / geography (min gate 0.90)")
        st.plotly_chart(figs["slices"], use_container_width=True, config={"displayModeBar": False})
    with a5:
        st.caption("Shelf-share by brand · observed vs planogram (competitor analytics)")
        st.plotly_chart(figs["share"], use_container_width=True, config={"displayModeBar": False})
    a6, a7 = st.columns(2)
    with a6:
        st.caption("Stage latency · CPU INT8 export (ONNX Runtime)")
        st.plotly_chart(figs["latency"], use_container_width=True, config={"displayModeBar": False})
    with a7:
        st.caption(f"Calibration · reliability diagram · ECE {b['ece']:.3f}")
        st.plotly_chart(figs["calib"], use_container_width=True, config={"displayModeBar": False})
    st.caption("Embedding drift monitor · PSI per day · alert at 0.20 (per site / camera / device)")
    st.plotly_chart(figs["drift"], use_container_width=True, config={"displayModeBar": False})
    st.markdown('<div class="sechead">Baseline comparison</div>', unsafe_allow_html=True)
    st.markdown(f'''<table class="tbl">
<tr><th>System</th><th>Facing mAP</th><th>Top-1 novel SKU</th><th>Compliance acc</th><th>Audit time</th><th>Retrain cost / new SKU</th></tr>
<tr><td>Manual shelf audit</td><td>—</td><td>—</td><td>0.880 ±.02</td><td>22 min</td><td>—</td></tr>
<tr><td>Zero-shot foundation model</td><td>0.771 ±.009</td><td>0.624 ±.014</td><td>0.712 ±.011</td><td>9 min (heavy review)</td><td>0 h</td></tr>
<tr><td><b>ShelfTruth full pipeline</b></td><td class="best">{b['map']:.3f} ±.006</td><td class="best">{b['novel_top1']:.3f} ±.008</td><td class="best">{b['comp_acc']:.3f} ±.005</td><td class="best">3.5 min</td><td class="best">0 h — 1 gallery photo</td></tr>
</table>''', unsafe_allow_html=True)
    st.markdown('<div class="sechead">Failure taxonomy · gold set</div>', unsafe_allow_html=True)
    st.markdown('<div class="legend">' + "".join(
        f'<span class="chip" style="color:{CHART8[i % 8]}">{name} · <b class="mono">{n}</b></span>'
        for i, (name, n) in enumerate(b["taxonomy"])) + '</div>', unsafe_allow_html=True)

with tab_gallery:
    gallery = build_gallery(ss.seed, ss.gallery_n)
    all_skus = ss.onboarded + gallery
    pog_codes = {c["exp"]["code"] for c in scene["cells"]}
    g1, g2, g3, g4 = st.columns([1.6, 1.1, 0.9, 1.2])
    with st.container(key="gctrl"):
        g1, g2, g3, g4 = st.columns([1.6, 1.1, 0.9, 1.2])
        q = g1.text_input("Search catalogue", key="g_search", placeholder="brand, name or code…")
        brand_opts = ["All brands"] + sorted({s["brand"] for s in all_skus})
        if "g_brand" in ss and ss.g_brand not in brand_opts:
            del ss["g_brand"]
        brand = g2.selectbox("Brand", brand_opts, key="g_brand")
        novel_only = g3.checkbox("Novel only", key="g_novel")
        g4.markdown(f'<div style="padding-top:26px;font-size:.7rem;color:{C["mut"]}">FAISS IVF · '
                    f'<b class="mono" style="color:{C["teal"]}">{len(all_skus)}</b> vectors · dim 384 · '
                    f'<b class="mono" style="color:{C["violet"]}">{sum(1 for s in all_skus if s["novel"])}</b> novel</div>',
                    unsafe_allow_html=True)
    up = st.file_uploader("🚀 Onboard a novel SKU from a single photo — no retraining, gallery index updates instantly",
                          type=["png", "jpg", "jpeg"], key="onb")
    if up is not None and up.name != ss.last_onb:
        try:
            photo = Image.open(io.BytesIO(up.getvalue())).convert("RGB")
            photo.thumbnail((220, 250))
            card = Image.new("RGB", (220, 250), hex_rgb("#101A2C"))
            card.paste(photo, ((220 - photo.width) // 2, (250 - photo.height) // 2))
            nid = f"ONB-{200 + len(ss.onboarded) + 1:03d}"
            ss.onboarded.insert(0, dict(id=nid, code=nid, short="ONB·NEW", name=up.name.rsplit(".", 1)[0][:28],
                                        brand="Onboarded", cat=scene["meta"]["cat"], size="—", pack="box",
                                        hue=45, hue2=200, price=0.0, novel=True, thumb=b64img(card)))
            ss.last_onb = up.name
            toast(f"{nid} onboarded from 1 photo · FAISS +1 vector", "🚀")
            ss.log.append(dict(tc=tc(ss.frame), level="ok", msg=f"novel-SKU onboarding: {nid} embedded → gallery (no retrain)"))
        except Exception:
            st.warning("Could not read that image — try a PNG or JPG.")
    filt = [s for s in all_skus
            if (brand == "All brands" or s["brand"] == brand)
            and (not novel_only or s["novel"])
            and (not q or q.lower() in (s["name"] + s["code"] + s["brand"]).lower())]
    PAGE = 12
    pages = max(1, math.ceil(len(filt) / PAGE))
    ss.g_page = clamp(ss.g_page, 0, pages - 1)
    page_items = filt[ss.g_page * PAGE:(ss.g_page + 1) * PAGE]
    cards = []
    for s in page_items:
        thumb = s.get("thumb") or b64img(draw_exemplar(s, 200, 230))
        badges = []
        if s["id"].startswith("ONB"):
            badges.append('<span class="badge bonb">✨ 1-PHOTO ONBOARDED</span>')
        if s["novel"]:
            badges.append('<span class="badge bnov">NOVEL</span>')
        if s["code"] in pog_codes:
            badges.append('<span class="badge bpog">IN POG</span>')
        price = money(s["price"]) if s["price"] else "pending"
        cards.append(f'<div class="gcard"><img src="data:image/png;base64,{thumb}" alt="{s["name"]}">'
                     f'<div class="b"><div class="nm">{s["name"]}</div><div class="cd">{s["code"]} · {price}</div>'
                     f'<div style="display:flex;gap:4px;flex-wrap:wrap;margin-top:5px">'
                     f'<span class="badge" style="color:{hue_hex(s["hue"], 0.8, 0.65)};border:1px solid {hue_hex(s["hue"], 0.6, 0.4)}">{s["brand"]}</span>'
                     f'{"".join(badges)}</div></div></div>')
    st.markdown(f'<div class="gcards">{"".join(cards) if cards else "<div class=iss>No SKUs match this filter.</div>"}</div>',
                unsafe_allow_html=True)
    with st.container(key="pager"):
        p1, p2, p3 = st.columns([1, 2, 1])
        if p1.button("← Prev", disabled=ss.g_page == 0, use_container_width=True, key="gp_prev"):
            ss.g_page -= 1; st.rerun()
        p2.markdown(f'<div style="text-align:center;padding-top:8px;font-size:.74rem;color:{C["mut"]}">'
                    f'page <b class="mono" style="color:{C["cyan"]}">{ss.g_page + 1}/{pages}</b> · {len(filt)} SKUs</div>',
                    unsafe_allow_html=True)
        if p3.button("Next →", disabled=ss.g_page >= pages - 1, use_container_width=True, key="gp_next"):
            ss.g_page += 1; st.rerun()

with tab_system:
    st.markdown('<div class="sechead">Vision pipeline · versioned modules, typed I/O</div>', unsafe_allow_html=True)
    nodes = []
    for i, (name, a, b_, col, mod, rt, p50, p95) in enumerate(STAGES):
        nodes.append(f'<div class="node" style="--nc:{col}"><div class="t">{name}</div>'
                     f'<div class="m">{mod}<br>{rt} · {p50}/{p95}ms<br>conf + explanation artefact</div></div>')
        if i < len(STAGES) - 1:
            nodes.append('<div class="arrow">▸</div>')
    st.markdown(f'<div class="arch">{"".join(nodes)}</div>', unsafe_allow_html=True)
    st.markdown(f'<div class="legend"><span class="chip">walk-by video in</span><span class="chip">FastAPI + Redis/Celery jobs</span>'
                f'<span class="chip">Triton / ONNX Runtime / TorchServe</span><span class="chip">PostgreSQL + S3 overlays</span>'
                f'<span class="chip">pgvector / FAISS</span><span class="chip">MLflow registry · DVC · FiftyOne</span>'
                f'<span class="chip">canary rollouts + auto-rollback</span></div>', unsafe_allow_html=True)
    st.markdown('<div class="sechead">API surface · OpenAPI 3.1 · OAuth2/JWT · rate-limited</div>', unsafe_allow_html=True)
    st.markdown('''<table class="tbl">
<tr><th>Method</th><th>Endpoint</th><th>Purpose</th></tr>
<tr><td><span class="meth mpost">POST</span></td><td class="mono">/v1/shelftruth/analyze</td><td>Upload image/video (multipart) or URL → job id</td></tr>
<tr><td><span class="meth mget">GET</span></td><td class="mono">/v1/shelftruth/jobs/{id}</td><td>Status, results JSON + overlay URLs (boxes / masks / heat-maps)</td></tr>
<tr><td><span class="meth mpost">POST</span></td><td class="mono">/v1/shelftruth/jobs/{id}/review</td><td>Human corrections → active-learning queue</td></tr>
<tr><td><span class="meth mget">GET</span></td><td class="mono">/v1/shelftruth/metrics</td><td>Accuracy, drift and latency snapshot · webhooks + gRPC streaming</td></tr>
</table>''', unsafe_allow_html=True)
    cc1, cc2 = st.columns(2)
    cc1.code('curl -X POST https://api.shelftruth.dev/v1/shelftruth/analyze \\\n  -H "Authorization: Bearer <token>" \\\n  -F "media=@aisle7_walkby.mp4" \\\n  -F "planogram=POG-A7-042"', language="bash")
    cc2.code('{\n  "job_id": "ST-04217",\n  "status": "succeeded",\n  "compliance": 87.5,\n  "issues": {"oos": 3, "swap": 1, "price_tag": 1},\n  "tasks": 6,\n  "overlays": {"boxes": "s3://.../boxes.png",\n               "heatmap": "s3://.../heat.png"}\n}', language="json")
    st.markdown('<div class="sechead">Model registry · signed artefacts</div>', unsafe_allow_html=True)
    reg = "".join(f'<tr><td class="mono">{s[4]}</td><td>{s[0]}</td><td>{s[5]}</td>'
                  f'<td class="mono">{s[6]}ms / {s[7]}ms</td><td style="color:{C["teal"]}">signed ✓</td></tr>' for s in STAGES)
    st.markdown(f'<table class="tbl"><tr><th>Module</th><th>Stage</th><th>Runtime</th><th>p50 / p95 CPU</th><th>Integrity</th></tr>{reg}</table>',
                unsafe_allow_html=True)
    st.markdown('<div class="sechead">Safety, privacy & governance</div>', unsafe_allow_html=True)
    st.markdown(f'''<div class="gov">
<div class="g"><b>🔒 Privacy by default</b>People blurred/silhouetted at ingest · on-device option · retention limits · GDPR/BIPA-aware signage & consent. No individual identification features.</div>
<div class="g"><b>⚖️ Fairness & slices</b>Per-slice gates on lighting, device, geography · published model card with failure taxonomy · human-in-the-loop for low confidence.</div>
<div class="g"><b>🛡 Security</b>Signed model artefacts · adversarial & spoofing suite · input validation · secrets in vault · access controls + audit logs · synthetic outputs watermarked.</div>
<div class="g"><b>🗂 Data governance</b>Licence register: SKU-110K, RPC, Grozi-120, Freiburg Groceries, synthetic catalogue shelves · frozen held-out gold set · DVC + FiftyOne versioning · opt-out handling.</div>
</div>''', unsafe_allow_html=True)
    st.markdown('<div class="sechead">Roadmap</div>', unsafe_allow_html=True)
    st.markdown('''<div class="road">
<div class="rchip"><b>W1–2</b>Task & error costs · gold set 300–1000 · annotation schema</div>
<div class="rchip"><b>W3–4</b>Zero-shot baseline · metric harness + slices</div>
<div class="rchip"><b>W5–7</b>Metric-learning retrieval · aligner · synthetic shelves</div>
<div class="rchip"><b>W8–9</b>Calibration · uncertainty · OCR · robustness</div>
<div class="rchip"><b>W10–12</b>Review UI · ONNX export · v0.1 release</div>
<div class="rchip"><b>Q1</b>Novel-SKU onboarding from 1 photo</div>
<div class="rchip"><b>Q2</b>Promotional display compliance</div>
<div class="rchip"><b>Q3</b>Shelf-share analytics by brand</div>
<div class="rchip"><b>Q4</b>Plugin ecosystem · SOC 2 · design partners</div>
</div>''', unsafe_allow_html=True)
    rc1, rc2 = st.columns(2)
    with rc1:
        st.markdown('<div class="sechead">Reproduce locally · Windows + VS Code</div>', unsafe_allow_html=True)
        st.code("python -m venv .venv\n.venv\\Scripts\\activate\npip install -r requirements.txt\nstreamlit run app.py", language="bash")
        st.caption("CPU-only · seeded runs · YAML-configurable pipeline in the full repo (walk_by_video → facings_detector → sku_embedding_retrieval → planogram_aligner → price_tag_ocr → task_generator).")
    with rc2:
        st.markdown('<div class="sechead">90-second demo script</div>', unsafe_allow_html=True)
        st.markdown(f'''<div class="logbox">
<span style="color:{C['cyan']}">00–10s</span> Problem hook: sales lost to OOS & misplaced facings<br>
<span style="color:{C['teal']}">10–60s</span> Play walk-by → detect → retrieve → align → 3 OOS + swap<br>
<span style="color:{C['violet']}">60–80s</span> Hard case: glare, low confidence → human review path<br>
<span style="color:{C['amber']}">80–90s</span> KPI summary vs manual & zero-shot baselines</div>''', unsafe_allow_html=True)
    st.markdown('<div class="sechead">Run log · this session</div>', unsafe_allow_html=True)
    log_lines = []
    for e in ss.log[-40:]:
        col = {"info": C["cyan"], "ok": C["teal"], "warn": C["amber"]}[e["level"]]
        log_lines.append(f'<span style="color:{col}">●</span> <span style="color:{C["cyan"]}">{e["tc"]}</span> {e["msg"]}')
    st.markdown(f'<div class="logbox">{"<br>".join(log_lines) if log_lines else "booting…"}</div>', unsafe_allow_html=True)

st.markdown(f'<div class="footer"><b style="color:{C["text"]}">ShelfTruth</b>'
            f'<span>open-set retail vision · planogram graph alignment · price-tag OCR</span>'
            f'<span class="chip">synthetic demo data</span><span class="chip">seeded · reproducible</span>'
            f'<span class="chip">no API keys</span><span style="flex:1"></span>'
            f'<span class="mono">© 2026 · v0.1 demo build</span></div>', unsafe_allow_html=True)