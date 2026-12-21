#!/usr/bin/env python3
"""
Мои жесты: распознавание жестов, которым ты сам научил компьютер.

Шаги:
    python main.py add "Огненный щит" --effect spin --color "#ff7a30"   # 1. добавить жест
    python main.py train none                                          # 2. записать «ничего»
    python main.py train "Огненный щит"                                # 3. записать примеры жеста
    python main.py                                                     # 4. запуск

Другие команды:
    python main.py list               # список жестов и сколько у них примеров
    python main.py effects            # какие анимации есть
    python main.py remove "Имя"       # удалить жест и его примеры
    python main.py clear              # удалить все примеры
    python main.py cameras            # найти рабочую камеру

В окне камеры: 1–9 — запустить жест вручную, q или Esc — выход.
"""
import argparse
import json
import math
import ssl
import sys
import time
import urllib.request
from pathlib import Path

import cv2
import numpy as np

try:
    import mediapipe as mp
    from mediapipe.tasks import python as mp_tasks
    from mediapipe.tasks.python import vision
except ImportError:
    sys.exit("Не найден mediapipe. Установи библиотеки: pip install -r requirements.txt")

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))  # чтобы effects.py находился, откуда бы ни запускали
import effects as fx  # noqa: E402
MODEL_PATH = HERE / "hand_landmarker.task"
MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
             "hand_landmarker/float16/1/hand_landmarker.task")
FACE_MODEL_PATH = HERE / "face_landmarker.task"
FACE_MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/face_landmarker/"
                  "face_landmarker/float16/1/face_landmarker.task")
GESTURES_PATH = HERE / "gestures.json"
SAMPLES_PATH = HERE / "samples.json"
WINDOW = "Gestures"
FRAME_WIDTH = 960
NONE = "none"          # специальный класс «ничего»: рука без жеста или рук нет
MIN_SAMPLES = 10       # меньше примеров — модель будет путаться
STABLE_FRAMES = 10     # сколько кадров подряд жест должен держаться (~0.4 с)
CONFIDENCE = 0.6       # минимальная уверенность модели

DEFAULT_COLORS = ["#7fd4ff", "#b9a8ff", "#ff7a30", "#4cff9a", "#ff5fa2", "#ffd84c", "#5f8bff", "#ff4c4c"]


# ───────────────────────── Хранилище жестов и примеров ─────────────────────────
def load_json(path, default):
    if path.exists():
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            print(f"Файл {path.name} повреждён, начинаю с нуля.")
    return default


def save_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")


def load_gestures():
    return load_json(GESTURES_PATH, [])


def load_samples():
    return load_json(SAMPLES_PATH, [])


def counts(samples):
    c = {}
    for s in samples:
        c[s["label"]] = c.get(s["label"], 0) + 1
    return c


def find_gesture(gestures, name):
    for g in gestures:
        if g["name"].lower() == name.lower():
            return g
    return None


# ───────────────────────── Распознавание рук ─────────────────────────
def ensure_model(path=MODEL_PATH, url=MODEL_URL, what="рук"):
    if path.exists():
        return
    print(f"Скачиваю модель распознавания {what}, это нужно один раз…")
    try:
        try:
            import certifi
            ctx = ssl.create_default_context(cafile=certifi.where())
        except ImportError:
            ctx = ssl.create_default_context()
        with urllib.request.urlopen(url, context=ctx, timeout=60) as r:
            path.write_bytes(r.read())
    except Exception as e:  # noqa: BLE001
        path.unlink(missing_ok=True)
        sys.exit(f"Не удалось скачать модель: {e}\nСкачай файл вручную:\n  {url}\nи положи рядом с main.py")
    print("Модель скачана.")


class Detector:
    """Находит руки, а если нужно, и лицо (чтобы знать, где глаза)."""

    def __init__(self, face=False):
        ensure_model()
        self.hands = vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
            base_options=mp_tasks.BaseOptions(model_asset_path=str(MODEL_PATH)),
            running_mode=vision.RunningMode.VIDEO,
            num_hands=2,
            min_hand_detection_confidence=0.6,
            min_tracking_confidence=0.5,
        ))
        self.face = None
        if face:
            ensure_model(FACE_MODEL_PATH, FACE_MODEL_URL, "лица")
            self.face = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
                base_options=mp_tasks.BaseOptions(model_asset_path=str(FACE_MODEL_PATH)),
                running_mode=vision.RunningMode.VIDEO,
                num_faces=1,
            ))
        self.last_ts = 0
        self.eyes = []
        self.eye_angles = []

    def __call__(self, frame):
        """Возвращает руки (21 точка на каждую, от 0 до 1)."""
        ts = max(self.last_ts + 1, int(time.monotonic() * 1000))
        self.last_ts = ts
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        res = self.hands.detect_for_video(image, ts)
        self.eyes = []
        self.eye_angles = []
        if self.face:
            fr = self.face.detect_for_video(image, ts)
            if fr.face_landmarks:
                lm = fr.face_landmarks[0]
                h, w = frame.shape[:2]
                # 468 и 473 — центры зрачков, 33/133 и 362/263 — уголки глаз
                for iris, c1, c2 in ((468, 33, 133), (473, 362, 263)):
                    if iris < len(lm):
                        dx = (lm[c2].x - lm[c1].x) * w
                        dy = (lm[c2].y - lm[c1].y) * h
                        size = math.hypot(dx, dy) * 0.5
                        self.eyes.append((lm[iris].x * w, lm[iris].y * h, max(size, 4)))
                        self.eye_angles.append(math.atan2(dy, dx))
        return [[(p.x, p.y) for p in hand] for hand in res.hand_landmarks]


def palms_of(hands, w, h):
    """Центр и размер каждой ладони в пикселях."""
    out = []
    for lm in hands:
        ids = (0, 5, 9, 13, 17)
        x = sum(lm[i][0] for i in ids) / 5 * w
        y = sum(lm[i][1] for i in ids) / 5 * h
        size = math.hypot((lm[9][0] - lm[0][0]) * w, (lm[9][1] - lm[0][1]) * h)
        out.append((x, y, max(size, 10)))
    return out


def features(hands, aspect):
    """85 чисел, описывающих позу рук: точки относительно запястья, нормированные по размеру руки.
    Так жест узнаётся, где бы рука ни была в кадре и как бы далеко от камеры ни стояла."""
    v = np.zeros(85, np.float32)
    for k, lm in enumerate(sorted(hands, key=lambda h: h[0][0])[:2]):
        size = math.hypot((lm[9][0] - lm[0][0]) * aspect, lm[9][1] - lm[0][1]) or 1.0
        for i, (x, y) in enumerate(lm):
            v[k * 42 + i * 2] = (x - lm[0][0]) * aspect / size
            v[k * 42 + i * 2 + 1] = (y - lm[0][1]) / size
    v[84] = min(len(hands), 2) * 3  # одна рука или две — важный признак
    return v


class KNN:
    """Модель «k ближайших соседей»: ищет среди твоих примеров самые похожие и голосует."""

    def __init__(self, samples, labels, k=7):
        samples = [s for s in samples if s["label"] in labels]
        self.labels = [s["label"] for s in samples]
        self.X = np.array([s["v"] for s in samples], np.float32).reshape(-1, 85)
        self.k = k

    def predict(self, hands, aspect):
        scores = {}
        if not hands or not len(self.X):
            return {NONE: 1.0}
        d = ((self.X - features(hands, aspect)) ** 2).sum(1)
        k = min(self.k, len(d))
        for i in np.argsort(d)[:k]:
            scores[self.labels[i]] = scores.get(self.labels[i], 0) + 1 / k
        return scores


# ───────────────────────── Камера ─────────────────────────
def _try_camera(index, set_size=True):
    cap = cv2.VideoCapture(index)
    if not cap.isOpened():
        return None, "не открылась"
    if set_size:
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    deadline = time.monotonic() + 3  # камере нужно время «проснуться»
    got_frame = False
    while time.monotonic() < deadline:
        ok, frame = cap.read()
        if ok and frame is not None:
            got_frame = True
            if frame.mean() > 3:
                return cap, None
        time.sleep(0.03)
    cap.release()
    return None, "только чёрные кадры" if got_frame else "не отдаёт кадры"


def open_camera(index, verbose=False):
    order = [index] + [i for i in range(4) if i != index]
    results = []
    for i in order:
        for set_size in (True, False):
            cap, err = _try_camera(i, set_size)
            if cap:
                if i != index or verbose:
                    print(f"Работает камера №{i}")
                return cap
        results.append((i, err))
        if verbose:
            print(f"Камера №{i}: {err}")
    msg = "\n".join(f"  камера №{i}: {e}" for i, e in results)
    black = any("чёрн" in e for _, e in results)
    sys.exit("Не нашёл работающую камеру:\n" + msg + "\n\n" + (
        "Камера открывается, но кадры чёрные. Почти всегда это значит, что у программы нет доступа к камере.\n"
        if black else "") +
        "Что сделать:\n"
        "• macOS: Системные настройки → Конфиденциальность и безопасность → Камера →\n"
        "  включи «Visual Studio Code» (или «Терминал», если запускаешь оттуда), затем ПОЛНОСТЬЮ закрой\n"
        "  VS Code (Cmd+Q) и открой снова.\n"
        "• Если VS Code в этом списке нет, выполни в терминале:  tccutil reset Camera com.microsoft.VSCode\n"
        "  перезапусти VS Code и запусти программу снова: появится запрос на доступ к камере, нажми «Разрешить».\n"
        "• Закрой программы, которые могут держать камеру: Zoom, Telegram, FaceTime, браузер.\n"
        "• Проверь, не закрыта ли камера шторкой.")


def read_frame(cap):
    ok, frame = cap.read()
    if not ok or frame is None:
        return None
    frame = cv2.flip(frame, 1)  # зеркально, как в видеозвонке
    h, w = frame.shape[:2]
    if w != FRAME_WIDTH:
        frame = cv2.resize(frame, (FRAME_WIDTH, int(h * FRAME_WIDTH / w)))
    return frame


# ───────────────────────── Рисование поверх видео ─────────────────────────
BONES = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10), (10, 11), (11, 12),
         (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (17, 18), (18, 19), (19, 20), (0, 17)]


def draw_hands(frame, hands):
    h, w = frame.shape[:2]
    for lm in hands:
        pts = [(int(x * w), int(y * h)) for x, y in lm]
        for a, b in BONES:
            cv2.line(frame, pts[a], pts[b], (255, 168, 185), 2, cv2.LINE_AA)
        for q in pts:
            cv2.circle(frame, q, 3, (255, 255, 255), -1, cv2.LINE_AA)


def hands_center(hands, w, h):
    if not hands:
        return w / 2, h / 2
    ps = [(lm[9][0] * w, lm[9][1] * h) for lm in hands]
    return sum(x for x, _ in ps) / len(ps), sum(y for _, y in ps) / len(ps)


def draw_banner(frame, text, age, color):
    if age > 1.8:
        return
    q = age / 1.8
    a = fx.clamp(q / 0.15) if q < 0.15 else (1.0 if q < 0.75 else fx.clamp((1 - q) / 0.25))
    h, w = frame.shape[:2]
    fx.put_text(frame, text, (w / 2, h * 0.88), int(min(w, h) * 0.09), alpha=a,
                scale=1.6 - 0.6 * fx.clamp(q / 0.15), glow=color)


def draw_hud(frame, current, scores, gestures):
    fx.put_text(frame, f"Сейчас: {current}", (14, 26), 22, anchor="left")
    y = 58
    for i, g in enumerate(gestures[:9]):
        fx.put_text(frame, f"{i + 1}. {g['name']}", (14, y), 16, alpha=0.9, anchor="left")
        x0 = 190
        cv2.rectangle(frame, (x0, y - 4), (x0 + 120, y + 4), (64, 37, 42), -1)
        cv2.rectangle(frame, (x0, y - 4), (x0 + int(120 * scores.get(g["name"], 0)), y + 4),
                      fx.hex_to_bgr(g["color"]), -1)
        y += 24
    fx.put_text(frame, "1–9: жест вручную    q: выход", (14, frame.shape[0] - 18), 14, alpha=0.7, anchor="left")


def status_line(text):
    sys.stdout.write("\r" + text.ljust(72))
    sys.stdout.flush()


# ───────────────────────── Команды ─────────────────────────
def cmd_add(args):
    gestures = load_gestures()
    name = args.name.strip()
    if name.lower() in (NONE, "ничего"):
        sys.exit("«none» — встроенный класс «ничего», его не нужно добавлять. Просто запиши: python main.py train none")
    if find_gesture(gestures, name):
        sys.exit(f"Жест «{name}» уже есть. Удалить: python main.py remove \"{name}\"")
    effect = args.effect
    if not effect:
        print("Выбери анимацию:")
        names = list(fx.EFFECTS)
        for i, e in enumerate(names, 1):
            where = "на глазах" if fx.EFFECTS[e].anchor == "eyes" else "на ладонях"
            print(f"  {i}. {e:13} {fx.EFFECTS[e].desc} ({where})")
        ans = input("Номер или название [1]: ").strip() or "1"
        effect = names[int(ans) - 1] if ans.isdigit() and 1 <= int(ans) <= len(names) else ans
    if effect not in fx.EFFECTS:
        sys.exit(f"Нет анимации «{effect}». Список: python main.py effects")
    color = args.color or DEFAULT_COLORS[len(gestures) % len(DEFAULT_COLORS)]
    try:
        fx.hex_to_bgr(color)
    except ValueError:
        sys.exit("Цвет пишется так: \"#ff7a30\"")
    gestures.append({"name": name, "effect": effect, "color": color})
    save_json(GESTURES_PATH, gestures)
    print(f"Добавлен жест «{name}»: анимация {effect}, цвет {color}")
    print(f"Теперь запиши примеры:  python main.py train \"{name}\"")


def cmd_remove(args):
    gestures = load_gestures()
    g = find_gesture(gestures, args.name)
    if not g:
        sys.exit(f"Жеста «{args.name}» нет. Список: python main.py list")
    gestures.remove(g)
    save_json(GESTURES_PATH, gestures)
    samples = [s for s in load_samples() if s["label"] != g["name"]]
    save_json(SAMPLES_PATH, samples)
    print(f"Жест «{g['name']}» и его примеры удалены.")


def cmd_list(_args=None):
    gestures, c = load_gestures(), counts(load_samples())
    if not gestures:
        print("Жестов пока нет. Добавь первый:  python main.py add \"Мой жест\"")
    mark = lambda n: "✓" if n >= MIN_SAMPLES else f"нужно ещё {MIN_SAMPLES - n}"
    print(f"  {'ничего (none)':22} {c.get(NONE, 0):4} примеров   {mark(c.get(NONE, 0))}")
    for i, g in enumerate(gestures, 1):
        n = c.get(g["name"], 0)
        print(f"{i}. {g['name']:22} {n:4} примеров   {mark(n)}    [{g['effect']}, {g['color']}]")


def cmd_effects(_args):
    print("Анимации (добавить свою можно в effects.py):")
    for name, ef in fx.EFFECTS.items():
        where = "на глазах" if ef.anchor == "eyes" else "на ладонях"
        print(f"  {name:13} {ef.desc} ({where}, {ef.dur} с)")


def cmd_clear(_args):
    if input("Удалить все записанные примеры? Жесты останутся. (да/нет): ").strip().lower() in ("да", "д", "y", "yes"):
        SAMPLES_PATH.unlink(missing_ok=True)
        print("Примеры удалены.")


def cmd_cameras(_args):
    cap = open_camera(0, verbose=True)
    cap.release()


def cmd_train(args):
    gestures = load_gestures()
    if args.name.lower() in (NONE, "ничего"):
        label, color = NONE, "#ffffff"
    else:
        g = find_gesture(gestures, args.name)
        if not g:
            sys.exit(f"Жеста «{args.name}» нет. Сначала добавь его: python main.py add \"{args.name}\"")
        label, color = g["name"], g["color"]
    title = "Ничего" if label == NONE else label
    samples = load_samples()
    print("Загружаю распознавание рук…")
    detect = Detector()
    cap = open_camera(args.camera)
    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    t_start = time.monotonic() + 3
    t_end = t_start + args.seconds
    new = []
    hint = "Стой без жеста, двигай руками как обычно или убери их" if label == NONE else "Покажи жест и чуть меняй положение руки"
    print(f"\nЗапись «{title}». {hint}.\nЗапись начнётся через 3 секунды и продлится {args.seconds:g} с.")
    try:
        while True:
            frame = read_frame(cap)
            if frame is None:
                break
            h, w = frame.shape[:2]
            now = time.monotonic()
            hands = detect(frame)
            draw_hands(frame, hands)
            if now < t_start:
                left = math.ceil(t_start - now)
                fx.put_text(frame, f"{title}: приготовься… {left}", (w / 2, h * 0.12), 36, glow=fx.hex_to_bgr(color))
                status_line(f"Приготовься… {left}")
            elif now < t_end:
                if hands or label == NONE:
                    new.append({"label": label, "v": features(hands, w / h).round(4).tolist()})
                cv2.circle(frame, (28, 28), 10, (60, 60, 255), -1, cv2.LINE_AA)
                fx.put_text(frame, f"Запись: {len(new)}", (48, 28), 24, anchor="left")
                if not hands and label != NONE:
                    fx.put_text(frame, "Не вижу руку!", (w / 2, h * 0.5), 40, glow=(60, 60, 255))
                status_line(f"Запись… {len(new)} примеров")
            else:
                break
            cv2.imshow(WINDOW, frame)
            if (cv2.waitKey(1) & 0xFF) in (ord("q"), 27):
                print("\nОтменено, ничего не сохранено.")
                return
    finally:
        cap.release()
        cv2.destroyAllWindows()
    save_json(SAMPLES_PATH, samples + new)
    print(f"\nСохранено {len(new)} примеров «{title}».\n")
    cmd_list()


def cmd_run(args):
    gestures = load_gestures()
    if not gestures:
        sys.exit("Жестов пока нет. Начни так:\n"
                 "  python main.py add \"Мой жест\"\n"
                 "  python main.py train none\n"
                 "  python main.py train \"Мой жест\"\n"
                 "  python main.py")
    samples = load_samples()
    c = counts(samples)
    names = [g["name"] for g in gestures]
    few = [n for n in [NONE, *names] if c.get(n, 0) < MIN_SAMPLES]
    if few:
        print("⚠ Мало примеров (нужно хотя бы {}): {}".format(
            MIN_SAMPLES, ", ".join("ничего (none)" if n == NONE else n for n in few)))
        print("  Без примеров «none» модель будет видеть жест постоянно.\n")
    model = KNN(samples, set(names) | {NONE})
    by_name = {g["name"]: g for g in gestures}

    need_face = any(fx.EFFECTS.get(g["effect"], fx.EFFECTS["text"]).anchor == "eyes" for g in gestures)
    print("Загружаю распознавание рук" + (" и лица…" if need_face else "…"))
    detect = Detector(face=need_face)
    cap = open_camera(args.camera)
    print("\nЖесты:")
    for i, g in enumerate(gestures, 1):
        print(f"  {i}. {g['name']}  →  {g['effect']}")
    print("В окне камеры: 1–9 — жест вручную, q или Esc — выход.\n")

    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    candidate, stable = NONE, 0
    active, cooldown_until, banner = None, 0.0, None
    black_since = None
    try:
        while True:
            frame = read_frame(cap)
            if frame is None:
                print("\nКамера перестала отдавать кадры.")
                break
            h, w = frame.shape[:2]
            now = time.monotonic()

            if frame.mean() < 3:  # кадр полностью чёрный
                black_since = black_since or now
                if now - black_since > 3:
                    print("\nКамера отдаёт чёрные кадры. Скорее всего, нет доступа к камере: "
                          "python main.py cameras покажет подсказки.")
                    black_since = now + 30
            else:
                black_since = None

            hands = detect(frame)
            scores = model.predict(hands, w / h)
            best = max(scores, key=scores.get)
            if scores[best] < CONFIDENCE:
                best = NONE
            stable = stable + 1 if best == candidate else 1
            candidate = best

            def update_anchors(e):
                """Каждый кадр сообщаем эффекту, где сейчас ладони и глаза."""
                e["palms"] = palms_of(hands, w, h) or e.get("palms", [])
                e["eyes"] = detect.eyes or e.get("eyes", [])
                e["eye_angles"] = detect.eye_angles or e.get("eye_angles", [])
                e["center"] = hands_center(hands, w, h) if hands else e.get("center", (w / 2, h / 2))

            def start(name):
                nonlocal active, banner
                g = by_name[name]
                ef = fx.EFFECTS.get(g["effect"], fx.EFFECTS["text"])
                active = {"name": name, "t0": now, "dur": ef.dur, "draw": ef.draw,
                          "color": fx.hex_to_bgr(g["color"])}
                update_anchors(active)
                ef.init(active)
                banner = (name, now, active["color"])
                print(f"\r⚡ {time.strftime('%H:%M:%S')}  {name}".ljust(74))

            if not active and now > cooldown_until and best != NONE and stable >= STABLE_FRAMES:
                start(best)
                stable = 0

            if args.show_hands and hands:
                draw_hands(frame, hands)
            if active:
                p = (now - active["t0"]) / active["dur"]
                if p >= 1:
                    active, cooldown_until = None, now + 0.8
                else:
                    update_anchors(active)
                    frame = active["draw"](frame, active, p, now)
            if banner:
                draw_banner(frame, banner[0], now - banner[1], banner[2])
            current = "—" if best == NONE else best
            draw_hud(frame, current, scores, gestures)
            status_line(f"Руки: {len(hands)}  |  Сейчас: {current}  ({scores.get(best, 0):.0%})")

            cv2.imshow(WINDOW, frame)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if ord("1") <= key <= ord("9") and key - ord("1") < len(gestures) and not active:
                start(gestures[key - ord("1")]["name"])
            if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()
        print("\nПока!")


def main():
    ap = argparse.ArgumentParser(description="Мои жесты: распознавание жестов, которым ты сам научил компьютер")
    ap.add_argument("--camera", type=int, default=0, help="номер камеры (по умолчанию 0)")
    ap.add_argument("--no-hands", dest="show_hands", action="store_false", help="не рисовать скелет руки")
    sub = ap.add_subparsers(dest="cmd")
    p = sub.add_parser("add", help="добавить новый жест")
    p.add_argument("name", help="название жеста, например \"Огненный щит\"")
    p.add_argument("--effect", help="анимация (список: python main.py effects)")
    p.add_argument("--color", help="цвет, например \"#ff7a30\"")
    p = sub.add_parser("train", help="записать примеры жеста (none — «ничего»)")
    p.add_argument("name")
    p.add_argument("--seconds", type=float, default=3, help="сколько секунд записывать")
    p.add_argument("--camera", type=int, default=0)
    p = sub.add_parser("remove", help="удалить жест и его примеры")
    p.add_argument("name")
    sub.add_parser("list", help="список жестов и примеров")
    sub.add_parser("effects", help="список анимаций")
    sub.add_parser("clear", help="удалить все примеры")
    sub.add_parser("cameras", help="найти рабочую камеру")
    args = ap.parse_args()
    {"add": cmd_add, "train": cmd_train, "remove": cmd_remove, "list": cmd_list, "effects": cmd_effects,
     "clear": cmd_clear, "cameras": cmd_cameras}.get(args.cmd, cmd_run)(args)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nПока!")
