"""
Анимации, которые можно назначить жесту.

Каждая анимация — это функция draw(frame, e, p, t):
    frame — кадр с камеры (картинка OpenCV, цвета в порядке синий-зелёный-красный);
    e     — словарь с данными: e["pos"] (x, y) — где рука, e["color"] — цвет жеста,
            плюс всё, что ты положил туда в init(e);
    p     — прогресс анимации от 0 до 1;
    t     — время в секундах (удобно для вращения).
Функция возвращает новый кадр.

Чтобы добавить свою анимацию:
    1. Напиши функции init и draw (можно скопировать любую ниже и поменять).
    2. Добавь строчку в словарь EFFECTS внизу файла.
    3. Назначь её жесту: python main.py add "Мой жест" --effect моя_анимация

Где рука и глаза: e["palms"] и e["eyes"] — рисуй прямо на них (см. «Где рисовать» ниже).
"""
import math
import random
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont


# ───────────────────────── Помощники ─────────────────────────
def clamp(x, a=0.0, b=1.0):
    return max(a, min(b, x))


def ease_out(x):
    """Быстро в начале, плавно в конце."""
    return 1 - (1 - clamp(x)) ** 3


def fade(p, fin=0.12, fout=0.2):
    """Прозрачность: плавно появляется в начале и исчезает в конце."""
    return min(clamp(p / fin), clamp((1 - p) / fout))


def col(c, k):
    """Цвет c, умноженный на яркость k (0..1)."""
    return tuple(int(clamp(v * k, 0, 255)) for v in c)


def hex_to_bgr(h):
    h = h.lstrip("#")
    r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    return (b, g, r)


def lighter(c, k=0.5):
    """Осветлить цвет: k=0 — тот же, k=1 — белый."""
    return tuple(int(v + (255 - v) * k) for v in c)


def add_light(frame, layer, blur=10, glow=0.9):
    """Прибавляет светящийся слой к кадру и добавляет мягкое свечение вокруг."""
    g = cv2.GaussianBlur(layer, (0, 0), blur)
    out = cv2.add(frame, layer)
    return cv2.addWeighted(out, 1.0, g, glow, 0)


def blend_patch(frame, bgr, alpha, x0, y0):
    """Накладывает картинку bgr с прозрачностью alpha (H×W×1, 0..1) в точку (x0, y0)."""
    h, w = frame.shape[:2]
    ph, pw = bgr.shape[:2]
    x1, y1 = max(0, x0), max(0, y0)
    x2, y2 = min(w, x0 + pw), min(h, y0 + ph)
    if x1 >= x2 or y1 >= y2:
        return
    sx, sy = x1 - x0, y1 - y0
    a = alpha[sy:sy + y2 - y1, sx:sx + x2 - x1]
    src = bgr[sy:sy + y2 - y1, sx:sx + x2 - x1]
    roi = frame[y1:y2, x1:x2].astype(np.float32)
    frame[y1:y2, x1:x2] = (roi * (1 - a) + src * a).astype(np.uint8)


# ───────────────────────── Текст (OpenCV не умеет кириллицу, поэтому Pillow) ─────────────────────────
FONT_CANDIDATES = [
    "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
    "/System/Library/Fonts/Supplemental/Arial.ttf",
    "/Library/Fonts/Arial.ttf",
    "C:/Windows/Fonts/arialbd.ttf",
    "C:/Windows/Fonts/arial.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
]
_fonts, _texts = {}, {}


def get_font(size):
    if size not in _fonts:
        for path in FONT_CANDIDATES:
            if Path(path).exists():
                _fonts[size] = ImageFont.truetype(path, size)
                break
        else:
            _fonts[size] = ImageFont.load_default()
    return _fonts[size]


def _text_patch(text, size, glow_bgr):
    key = (text, size, glow_bgr)
    if key not in _texts:
        font = get_font(size)
        l, t, r, b = font.getbbox(text)
        pad = max(6, size // 3)
        img = Image.new("RGBA", (r - l + pad * 2, b - t + pad * 2), (0, 0, 0, 0))
        pos = (pad - l, pad - t)
        if glow_bgr:
            glow = Image.new("RGBA", img.size, (0, 0, 0, 0))
            ImageDraw.Draw(glow).text(pos, text, font=font, fill=(*glow_bgr[::-1], 255))
            img = Image.alpha_composite(img, glow.filter(ImageFilter.GaussianBlur(max(2, size / 7))))
        ImageDraw.Draw(img).text(pos, text, font=font, fill=(255, 255, 255, 255))
        arr = np.array(img)
        _texts[key] = (arr[:, :, [2, 1, 0]].astype(np.float32), arr[:, :, 3:4].astype(np.float32) / 255)
    return _texts[key]


def put_text(frame, text, pos, size, alpha=1.0, scale=1.0, glow=None, anchor="center"):
    """Пишет текст (можно по-русски). glow — цвет свечения или None."""
    bgr, a = _text_patch(text, size, tuple(glow) if glow else None)
    if scale != 1.0:
        nw, nh = max(1, int(bgr.shape[1] * scale)), max(1, int(bgr.shape[0] * scale))
        bgr = cv2.resize(bgr, (nw, nh))
        a = cv2.resize(a, (nw, nh))[:, :, None]
    ph, pw = bgr.shape[:2]
    x = int(pos[0] - pw / 2) if anchor == "center" else int(pos[0])
    blend_patch(frame, bgr, a * alpha, x, int(pos[1] - ph / 2))


def particles(n):
    """Случайные частицы: направление, скорость, размер."""
    return [{"ang": random.uniform(0, 2 * math.pi), "sp": random.uniform(0.3, 1.0), "r": random.randint(2, 4),
             "x": random.random(), "y": random.random()} for _ in range(n)]




# ───────────────────────── Где рисовать ─────────────────────────
# Каждый кадр программа кладёт в e:
#   e["palms"]  — ладони [(x, y, размер), ...]; размер — примерно длина ладони в пикселях
#   e["eyes"]   — глаза  [(x, y, размер), ...]
#   e["center"] — середина между руками (или центр экрана)
# Поэтому эффект «приклеен» к тебе и двигается вместе с руками и лицом.

def anchors(e, key, frame):
    pts = e.get(key) or []
    if pts:
        return pts
    h, w = frame.shape[:2]
    cx, cy = e.get("center", (w / 2, h / 2))
    return [(cx, cy, min(w, h) * 0.08)]


def glow_ball(layer, x, y, R, color, a, power=0.7):
    """Мягкий светящийся шар: белый центр, к краю — цвет и прозрачность."""
    R = max(int(R), 1)
    for k in range(R, 0, -2):
        q = k / R
        cv2.circle(layer, (int(x), int(y)), k, col(lighter(color, 1 - q), a * (1 - q) ** power), -1, cv2.LINE_AA)


# ───────────────────────── Анимации ─────────────────────────
def init_eye_glow(e):
    e["sparks"] = particles(40)


def draw_eye_glow(frame, e, p, t):
    """Глаза светятся, от них расходятся кольца, по экрану разлетаются искры."""
    a = fade(p, 0.1, 0.2)
    c = e["color"]
    if not e.get("eyes"):
        return frame  # лица не видно — рисовать некуда
    frame = cv2.convertScaleAbs(frame, alpha=1 - 0.4 * a)  # чуть темнее, чтобы глаза ярче светились
    layer = np.zeros_like(frame)
    for x, y, s in e["eyes"]:
        glow_ball(layer, x, y, s * 2.4 * (1 + 0.15 * math.sin(t * 9)), c, a, power=1.6)
        for k in range(3):
            q = (p * 1.8 + k / 3) % 1
            cv2.circle(layer, (int(x), int(y)), int(s * (1.6 + q * 10)), col(c, (1 - q) * 0.6 * a), 2, cv2.LINE_AA)
        L = int(s * 4 * a)  # блик-звёздочка
        cv2.line(layer, (int(x) - L, int(y)), (int(x) + L, int(y)), col(lighter(c, 0.8), 0.7 * a), 1, cv2.LINE_AA)
        cv2.line(layer, (int(x), int(y) - L // 2), (int(x), int(y) + L // 2), col(lighter(c, 0.8), 0.5 * a), 1,
                 cv2.LINE_AA)
    h, w = frame.shape[:2]
    x0 = sum(x for x, _, _ in e["eyes"]) / len(e["eyes"])
    y0 = sum(y for _, y, _ in e["eyes"]) / len(e["eyes"])
    for sp in e["sparks"]:
        ang = sp["ang"] + t * 0.5
        d = (sp["sp"] * 0.3 + p * 0.6) * max(w, h)
        cv2.circle(layer, (int(x0 + math.cos(ang) * d), int(y0 + math.sin(ang) * d)), sp["r"] - 1,
                   col(lighter(c, 0.5), 0.6 * a * (1 - p)), -1, cv2.LINE_AA)
    return add_light(frame, layer, blur=7, glow=1.2)


def init_palm_orb(e):
    e["parts"] = particles(24)


def draw_palm_orb(frame, e, p, t):
    """Шар энергии на каждой ладони, вокруг кружатся частицы."""
    a = fade(p, 0.1, 0.2)
    c = e["color"]
    layer = np.zeros_like(frame)
    for x, y, s in anchors(e, "palms", frame):
        R = s * 0.9 * ease_out(p / 0.2) * (1 + 0.08 * math.sin(t * 12))
        glow_ball(layer, x, y, R, c, a)
        cv2.circle(layer, (int(x), int(y)), int(R * 1.15), col(c, 0.6 * a), 2, cv2.LINE_AA)
        for sp in e["parts"]:
            ang = sp["ang"] + t * (3 + sp["sp"] * 4)
            d = R * (1.2 + 0.5 * sp["sp"])
            cv2.circle(layer, (int(x + math.cos(ang) * d), int(y + math.sin(ang) * d * 0.6)), sp["r"],
                       col(lighter(c, 0.6), 0.9 * a), -1, cv2.LINE_AA)
    return add_light(frame, layer, blur=9, glow=1.0)


def init_palm_strike(e):
    e["lines"] = particles(24)
    e["parts"] = particles(40)


def draw_palm_strike(frame, e, p, t):
    """Удар ладонью: вспышка на ладони и ударные волны от неё."""
    h, w = frame.shape[:2]
    a = fade(p, 0.05, 0.3)
    c = e["color"]
    R = min(w, h)
    layer = np.zeros_like(frame)
    for x, y, s in anchors(e, "palms", frame):
        cx, cy = int(x), int(y)
        glow_ball(layer, cx, cy, s * 1.1, c, a, power=0.5)
        for k in range(4):
            q = clamp((p - k * 0.1) / 0.55)
            if 0 < q < 1:
                cv2.circle(layer, (cx, cy), int(s * 0.6 + ease_out(q) * R * 0.5), col(c, 1 - q),
                           int((1 - q) * 12) + 1, cv2.LINE_AA)
        for sp in e["lines"]:
            r1 = s * 0.8 + ease_out(p) * sp["sp"] * R * 0.4
            r2 = r1 + R * 0.06
            dx, dy = math.cos(sp["ang"]), math.sin(sp["ang"])
            cv2.line(layer, (int(cx + dx * r1), int(cy + dy * r1)), (int(cx + dx * r2), int(cy + dy * r2)),
                     col(lighter(c, 0.6), 0.7 * (1 - p)), 2, cv2.LINE_AA)
        for sp in e["parts"]:
            d = s * 0.6 + ease_out(p) * sp["sp"] * R * 0.55
            cv2.circle(layer, (int(cx + math.cos(sp["ang"]) * d), int(cy + math.sin(sp["ang"]) * d)), sp["r"],
                       col(lighter(c, 0.4), 1 - p), -1, cv2.LINE_AA)
    return add_light(frame, layer, blur=8, glow=0.8)


def init_spin_shield(e):
    e["parts"] = particles(70)


def draw_spin_shield(frame, e, p, t):
    """Вращающийся щит вокруг тебя; чем шире руки, тем он больше."""
    h, w = frame.shape[:2]
    a = fade(p, 0.08, 0.2)
    c = e["color"]
    cx, cy = e.get("center", (w / 2, h / 2))
    spread = max((math.hypot(px - cx, py - cy) for px, py, _ in e.get("palms") or []), default=0)
    r = max(min(w, h) * 0.3, spread * 1.25) * ease_out(p / 0.25)
    if r < 3:
        return frame
    cx, cy = int(cx), int(cy)
    dome = frame.copy()
    cv2.circle(dome, (cx, cy), int(r), c, -1, cv2.LINE_AA)
    frame = cv2.addWeighted(frame, 1 - 0.15 * a, dome, 0.15 * a, 0)
    layer = np.zeros_like(frame)
    cv2.circle(layer, (cx, cy), int(r), col(lighter(c, 0.7), 0.8 * a), 3, cv2.LINE_AA)
    for i in range(14):
        rr = int(r * (0.55 + i * 0.033))
        start = math.degrees(t * (6 + i * 0.5) + i * 1.3) % 360
        cv2.ellipse(layer, (cx, cy), (rr, rr), 0, start, start + 140 + (i % 4) * 30,
                    col(lighter(c, i / 20), 0.55 * a), 2 + (i % 3) * 2, cv2.LINE_AA)
    for sp in e["parts"]:
        ang = sp["ang"] + t * (5 + sp["sp"] * 4)
        d = r * (0.6 + sp["sp"] * 0.4)
        cv2.circle(layer, (int(cx + math.cos(ang) * d), int(cy + math.sin(ang) * d)), sp["r"],
                   col(lighter(c, 0.7), 0.85 * a), -1, cv2.LINE_AA)
    return add_light(frame, layer, blur=9, glow=0.9)


def init_palm_barrage(e):
    e["hits"], e["next"], e["count"], e["turn"] = [], 0.0, 0, 0


def draw_palm_barrage(frame, e, p, t):
    """Серия быстрых ударов: вспышки по очереди на ладонях и счётчик ударов."""
    h, w = frame.shape[:2]
    a = fade(p, 0.05, 0.15)
    c = e["color"]
    palms = anchors(e, "palms", frame)
    if p < 0.85 and t >= e["next"]:  # новый удар каждые 0.07 с
        e["next"] = t + 0.07
        x, y, s = palms[e["turn"] % len(palms)]
        e["turn"] += 1
        e["count"] += 1
        e["hits"].append((x + random.uniform(-1, 1) * s * 0.8, y + random.uniform(-1, 1) * s * 0.8, s, t))
    layer = np.zeros_like(frame)
    for x, y, s, t0 in e["hits"]:
        q = (t - t0) / 0.2
        if 0 <= q <= 1:
            cv2.circle(layer, (int(x), int(y)), int(s * (0.3 + q * 1.2)), col(c, 1 - q), 3, cv2.LINE_AA)
            glow_ball(layer, x, y, s * 0.4 * (1 - q) + 2, c, 1 - q)
    frame = add_light(frame, layer, blur=6, glow=0.9)
    if e["count"]:
        put_text(frame, f"×{e['count']}", (w / 2, h * 0.18), int(min(w, h) * 0.1), alpha=a,
                 scale=1 + 0.1 * math.sin(t * 30), glow=c)
    return frame


def init_none(e):
    pass


def draw_text_only(frame, e, p, t):
    """Без эффектов, только название жеста внизу."""
    return frame


class Effect:
    def __init__(self, dur, init, draw, desc, anchor):
        self.dur, self.init, self.draw, self.desc, self.anchor = dur, init, draw, desc, anchor


# Название анимации → Effect(длительность в секундах, init, draw, описание, где рисуется)
# anchor "eyes" — на глазах (программа включит поиск лица), "palms" — на ладонях
EFFECTS = {
    "eye_glow":     Effect(3.0, init_eye_glow, draw_eye_glow, "свечение глаз, кольца и искры", "eyes"),
    "palm_orb":     Effect(3.0, init_palm_orb, draw_palm_orb, "шар энергии на каждой ладони", "palms"),
    "palm_strike":  Effect(1.6, init_palm_strike, draw_palm_strike, "удар ладонью: вспышка и ударные волны", "palms"),
    "spin_shield":  Effect(3.0, init_spin_shield, draw_spin_shield, "вращающийся щит вокруг тебя", "palms"),
    "palm_barrage": Effect(3.5, init_palm_barrage, draw_palm_barrage, "серия быстрых ударов ладонями со счётчиком", "palms"),
    "text":         Effect(1.8, init_none, draw_text_only, "только название жеста", "palms"),
}
