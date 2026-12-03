#!/usr/bin/env python3
"""Slit Portrait — приложение: фото -> SVG для резки + PNG-предпросмотр (тёмная тема).

Светлое остаётся целой бумагой, тёмное прорезается щелями (чем темнее, тем шире щель).
Режется красный слой "cut"; слой "tone" нужен только для просмотра/печати.

Запуск:  python slit_portrait_app.py
Нужно:   pip install numpy pillow   (tkinter входит в обычный Python для Windows)
"""
import math
import os
import threading
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageOps, ImageTk

# ---------------- параметры по умолчанию (мм, если не указано иное) ----------------
DEFAULTS = {
    "margin": 10.0,       # поля листа
    "angle": 45.0,        # угол щелей, градусы
    "pitch": 2.0,         # расстояние между осями щелей
    "min_paper": 0.9,     # минимум бумаги между щелями
    "min_slit": 0.4,      # щели тоньше убираются
    "min_len": 3.0,       # куски щелей короче убираются
    "max_len": 30.0,      # расстояние между перемычками вдоль щели
    "bridge": 0.5,        # ширина перемычки
    "step": 0.5,          # шаг выборки вдоль щели
    "gamma": 1.15,        # >1 делает средние тона темнее
    "thicken": 5,         # px: утолщает тонкие тёмные линии (контуры)
}
PAGES = {"A4 портрет": (210.0, 297.0), "A4 альбом": (297.0, 210.0)}


# ---------------- ядро ----------------
def load_gray(path, invert, thicken):
    im = Image.open(path)
    if im.mode in ("RGBA", "LA", "P"):
        im = im.convert("RGBA")
        bg = Image.new("RGBA", im.size, (255, 255, 255, 255) if invert else (0, 0, 0, 255))
        bg.alpha_composite(im)
        im = bg
    g = ImageOps.autocontrast(im.convert("L"), cutoff=1)
    if invert and thicken > 1:
        t = int(thicken)
        g = g.filter(ImageFilter.MinFilter(t if t % 2 else t + 1))
    g = g.filter(ImageFilter.GaussianBlur(0.7))
    a = np.asarray(g, dtype=np.float32) / 255.0
    return 1.0 - a if invert else a


def generate(path, page, invert, p, progress=None):
    """Возвращает (polys, info). polys = [(список точек в мм, средняя 'тёмность' 0..1)]."""
    page_w, page_h = page
    img = load_gray(path, invert, p["thicken"])
    h, w = img.shape
    s = min((page_w - 2 * p["margin"]) / w, (page_h - 2 * p["margin"]) / h)  # мм на пиксель
    pw, ph = w * s, h * s
    ox, oy = (page_w - pw) / 2, (page_h - ph) / 2

    def bright(x, y):
        px = (x - ox) / s
        py = (y - oy) / s
        ok = (px >= 0) & (px < w - 1) & (py >= 0) & (py < h - 1)
        v = img[np.clip(py.astype(int), 0, h - 1), np.clip(px.astype(int), 0, w - 1)]
        return np.where(ok, v, 0.0)

    wmax = max(p["pitch"] - p["min_paper"], 0.1)
    th = math.radians(p["angle"])
    ux, uy = math.cos(th), math.sin(th)
    nx, ny = -uy, ux
    cx, cy = page_w / 2, page_h / 2
    R = math.hypot(pw, ph) / 2 + 2
    t = np.arange(-R, R, p["step"])
    n = len(t)
    ds = np.arange(-R, R, p["pitch"])
    polys = []
    for k, d in enumerate(ds):
        x = cx + ux * t + nx * d
        y = cy + uy * t + ny * d
        v = bright(x, y) ** p["gamma"]
        wd = v * wmax
        wd[wd < p["min_slit"]] = 0
        wd[((t + k * 5.3) % p["max_len"]) < p["bridge"]] = 0   # перемычки со сдвигом от линии к линии
        on = wd > 0
        i = 0
        while i < n:
            if not on[i]:
                i += 1
                continue
            j = i
            while j < n and on[j]:
                j += 1
            if (j - i) * p["step"] >= p["min_len"]:
                idx = np.arange(i, j)
                hw = wd[idx] / 2
                top = [(x[m] + nx * q, y[m] + ny * q) for m, q in zip(idx, hw)]
                bot = [(x[m] - nx * q, y[m] - ny * q) for m, q in zip(idx[::-1], hw[::-1])]
                polys.append((top + bot, float(v[idx].mean())))
            i = j
        if progress and k % 20 == 0:
            progress(k / len(ds))
    return polys, f"{len(polys)} щелей, рисунок {pw:.0f}×{ph:.0f} мм"


def tone(m, invert):
    m = min(1.0, m)
    return int(round(200 * (1 - m))) if invert else int(round(60 + 195 * m))


def render_png(polys, page, invert, ppm):
    pv = Image.new("L", (int(page[0] * ppm), int(page[1] * ppm)), 255 if invert else 0)
    dr = ImageDraw.Draw(pv)
    for pts, m in polys:
        dr.polygon([(a * ppm, b * ppm) for a, b in pts], fill=tone(m, invert))
    return pv


def write_svg(polys, page, invert, out):
    fmt = lambda pts: " ".join(f"{a:.2f},{b:.2f}" for a, b in pts)
    with open(out, "w", encoding="utf-8") as f:
        f.write(f'<svg xmlns="http://www.w3.org/2000/svg" width="{page[0]}mm" height="{page[1]}mm" '
                f'viewBox="0 0 {page[0]} {page[1]}">\n')
        f.write('<g id="tone" stroke="none">\n')
        for pts, m in polys:
            g = tone(m, invert)
            f.write(f'<polygon fill="rgb({g},{g},{g})" points="{fmt(pts)}"/>\n')
        f.write('</g>\n<g id="cut" fill="none" stroke="#ff0000" stroke-width="0.1">\n')
        for pts, m in polys:
            f.write(f'<polygon points="{fmt(pts)}"/>\n')
        f.write('</g>\n</svg>\n')


# ---------------- оформление ----------------
BG, PANEL, FIELD = "#1b1c21", "#252830", "#323640"
FG, MUTED = "#ececef", "#9b9ea8"
ACCENT, ACCENT_HI, OK = "#4f8cff", "#6aa0ff", "#38b26b"
FONT = ("Segoe UI", 10)
FONT_B = ("Segoe UI", 10, "bold")
FONT_H = ("Segoe UI", 17, "bold")

# ключ, название, единица, мин, макс, шаг, подсказка
SLIDERS = [
    ("pitch", "Шаг между щелями", "мм", 1.0, 5.0, 0.1, "Меньше шаг — больше деталей, но щели тоньше."),
    ("min_paper", "Бумага между щелями", "мм", 0.3, 2.5, 0.1, "Толще перемычка между щелями — прочнее лист."),
    ("bridge", "Ширина перемычки", "мм", 0.0, 2.0, 0.1, "Поперечные мостики, чтобы бумага не рассыпалась."),
    ("max_len", "Расстояние между перемычками", "мм", 5.0, 60.0, 1.0, "Меньше — чаще мостики, но линии короче."),
    ("angle", "Угол щелей", "°", 0.0, 180.0, 5.0, "45° — как на образцах."),
    ("gamma", "Контраст средних тонов", "", 0.5, 2.5, 0.05, "Больше — темнее, меньше — светлее."),
    ("thicken", "Утолщение тонких линий", "px", 1.0, 9.0, 2.0, "Помогает не потерять контуры и мелкие линии."),
]
ADVANCED = [
    ("min_slit", "Минимальная ширина щели", "мм", 0.2, 1.5, 0.05, "Более тонкие щели не вырезаются."),
    ("min_len", "Минимальная длина щели", "мм", 1.0, 10.0, 0.5, "Короткие обрывки убираются."),
    ("margin", "Поля листа", "мм", 0.0, 30.0, 1.0, "Отступ рисунка от края листа."),
]
PRESETS = {
    "Ножевой резак": dict(pitch=2.5, min_paper=1.2, bridge=0.7, max_len=20.0, angle=45.0, gamma=1.15,
                          thicken=3, min_slit=0.6, min_len=4.0, margin=10.0),
    "Стандарт": dict(DEFAULTS),
    "Детально": dict(pitch=1.5, min_paper=0.6, bridge=0.4, max_len=40.0, angle=45.0, gamma=1.15,
                     thicken=5, min_slit=0.3, min_len=2.5, margin=10.0),
}


class Tip:
    """Простая всплывающая подсказка."""
    def __init__(self, widget, text):
        self.w, self.text, self.tw = widget, text, None
        widget.bind("<Enter>", self.show, add="+")
        widget.bind("<Leave>", self.hide, add="+")

    def show(self, _e=None):
        if self.tw:
            return
        x, y = self.w.winfo_rootx() + 12, self.w.winfo_rooty() + self.w.winfo_height() + 4
        self.tw = tk.Toplevel(self.w)
        self.tw.wm_overrideredirect(True)
        self.tw.wm_geometry(f"+{x}+{y}")
        tk.Label(self.tw, text=self.text, bg="#000", fg="#fff", font=("Segoe UI", 9),
                 padx=8, pady=4, wraplength=260, justify="left").pack()

    def hide(self, _e=None):
        if self.tw:
            self.tw.destroy()
            self.tw = None


def setup_style(root):
    st = ttk.Style(root)
    st.theme_use("clam")
    root.configure(background=BG)
    st.configure(".", background=PANEL, foreground=FG, font=FONT, borderwidth=0, focuscolor=PANEL)
    st.configure("TFrame", background=PANEL)
    st.configure("Bg.TFrame", background=BG)
    st.configure("TLabel", background=PANEL, foreground=FG)
    st.configure("Muted.TLabel", foreground=MUTED, font=("Segoe UI", 9))
    st.configure("Head.TLabel", background=BG, font=FONT_H)
    st.configure("Sub.TLabel", background=BG, foreground=MUTED)
    st.configure("Sec.TLabel", font=FONT_B, foreground=ACCENT_HI)
    st.configure("Val.TLabel", foreground=ACCENT_HI, font=FONT_B)
    st.configure("TButton", background=FIELD, foreground=FG, padding=(10, 7), relief="flat")
    st.map("TButton", background=[("active", "#3d4250"), ("disabled", "#2a2d35")],
           foreground=[("disabled", "#666a75")])
    st.configure("Accent.TButton", background=ACCENT, foreground="#fff", font=FONT_B, padding=(10, 10))
    st.map("Accent.TButton", background=[("active", ACCENT_HI), ("disabled", "#2f4678")],
           foreground=[("disabled", "#8e9bb8")])
    st.configure("Ok.TButton", background=OK, foreground="#fff", font=FONT_B, padding=(10, 10))
    st.map("Ok.TButton", background=[("active", "#46c47a"), ("disabled", "#2b4a3a")],
           foreground=[("disabled", "#8aa797")])
    st.configure("Chip.TButton", padding=(8, 5), font=("Segoe UI", 9))
    st.configure("TRadiobutton", background=PANEL, foreground=FG)
    st.map("TRadiobutton", background=[("active", PANEL)])
    st.configure("TCheckbutton", background=PANEL, foreground=FG)
    st.map("TCheckbutton", background=[("active", PANEL)])
    st.configure("Horizontal.TScale", background=PANEL, troughcolor=FIELD)
    st.configure("Horizontal.TProgressbar", troughcolor=FIELD, background=ACCENT, thickness=6)
    st.configure("TNotebook", background=BG, borderwidth=0, tabmargins=(0, 0, 0, 0))
    st.configure("TNotebook.Tab", background=PANEL, foreground=MUTED, padding=(18, 8), font=FONT_B)
    st.map("TNotebook.Tab", background=[("selected", "#15161a")], foreground=[("selected", FG)])
    st.configure("TSeparator", background=FIELD)
    st.configure("Vertical.TScrollbar", background=FIELD, troughcolor=PANEL, arrowcolor=MUTED)


class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Slit Portrait — портрет из щелей для резки")
        self.geometry("1220x800")
        self.minsize(1000, 660)
        setup_style(self)
        self.src = None
        self.polys = self.page = self.inv = None
        self.result_img = self.orig_img = None
        self.photos = {}
        self.invert = tk.BooleanVar(value=True)
        self.page_var = tk.StringVar(value="A4 портрет")
        self.vars, self.val_labels, self.specs = {}, {}, {}
        for spec in SLIDERS + ADVANCED:
            self.vars[spec[0]] = tk.DoubleVar(value=float(DEFAULTS.get(spec[0], 0)))
            self.specs[spec[0]] = spec
        self.build()
        self.apply_preset("Стандарт")
        self.bind("<Control-o>", lambda e: self.open_image())
        self.bind("<F5>", lambda e: self.run())
        self.bind("<Control-Return>", lambda e: self.run())
        self.bind("<Control-s>", lambda e: self.save())

    # ---------- построение окна ----------
    def build(self):
        head = ttk.Frame(self, style="Bg.TFrame", padding=(18, 14, 18, 8))
        head.pack(fill="x")
        ttk.Label(head, text="Slit Portrait", style="Head.TLabel").pack(anchor="w")
        ttk.Label(head, text="Фото → портрет из щелей для резака (SVG)", style="Sub.TLabel").pack(anchor="w")

        body = ttk.Frame(self, style="Bg.TFrame", padding=(14, 4, 14, 0))
        body.pack(fill="both", expand=True)

        # --- левая прокручиваемая панель ---
        left_wrap = ttk.Frame(body, style="Bg.TFrame")
        left_wrap.pack(side="left", fill="y")
        cv = tk.Canvas(left_wrap, width=350, background=PANEL, highlightthickness=0)
        sb = ttk.Scrollbar(left_wrap, orient="vertical", command=cv.yview)
        cv.configure(yscrollcommand=sb.set)
        sb.pack(side="right", fill="y")
        cv.pack(side="left", fill="y")
        left = ttk.Frame(cv, padding=(14, 12))
        win = cv.create_window((0, 0), window=left, anchor="nw")
        left.bind("<Configure>", lambda e: cv.configure(scrollregion=cv.bbox("all")))
        cv.bind("<Configure>", lambda e: cv.itemconfigure(win, width=e.width))
        cv.bind("<Enter>", lambda e: cv.bind_all("<MouseWheel>", lambda ev: cv.yview_scroll(int(-ev.delta / 120), "units")))
        cv.bind("<Leave>", lambda e: cv.unbind_all("<MouseWheel>"))

        self.section(left, "1  Картинка")
        self.open_btn = ttk.Button(left, text="Открыть картинку…   Ctrl+O", command=self.open_image)
        self.open_btn.pack(fill="x")
        self.file_lbl = ttk.Label(left, text="Файл не выбран", style="Muted.TLabel", wraplength=300)
        self.file_lbl.pack(anchor="w", pady=(4, 0))

        self.section(left, "2  Лист и режим")
        row = ttk.Frame(left)
        row.pack(fill="x")
        for name in PAGES:
            ttk.Radiobutton(row, text=name, value=name, variable=self.page_var).pack(side="left", padx=(0, 14))
        cb = ttk.Checkbutton(left, text="Светлое — бумага, тёмное — щели", variable=self.invert)
        cb.pack(anchor="w", pady=(6, 0))
        Tip(cb, "Как на образцах: белое не режется, чем темнее, тем шире щели. "
                "Если снять галочку, будет наоборот.")

        self.section(left, "3  Под какой резак")
        chips = ttk.Frame(left)
        chips.pack(fill="x")
        for i, name in enumerate(PRESETS):
            b = ttk.Button(chips, text=name, style="Chip.TButton", command=lambda n=name: self.apply_preset(n))
            b.pack(side="left", expand=True, fill="x", padx=(0 if i == 0 else 4, 0))
        Tip(chips.winfo_children()[0], "Реже и толще щели, прочнее бумага — безопаснее для ножа.")
        Tip(chips.winfo_children()[2], "Тоньше и чаще щели — больше деталей, лучше для лазера.")

        self.section(left, "4  Настройки")
        for spec in SLIDERS:
            self.slider(left, spec)

        self.adv_open = False
        self.adv_btn = ttk.Button(left, text="▸ Дополнительно", style="Chip.TButton", command=self.toggle_adv)
        self.adv_btn.pack(fill="x", pady=(10, 0))
        self.adv_frame = ttk.Frame(left)
        for spec in ADVANCED:
            self.slider(self.adv_frame, spec)

        ttk.Separator(left).pack(fill="x", pady=14)
        self.gen_btn = ttk.Button(left, text="Создать     F5", style="Accent.TButton", command=self.run)
        self.gen_btn.pack(fill="x")
        self.save_btn = ttk.Button(left, text="Сохранить SVG + PNG…   Ctrl+S", style="Ok.TButton",
                                   command=self.save, state="disabled")
        self.save_btn.pack(fill="x", pady=(8, 0))
        ttk.Label(left, text="Резак использует красный слой «cut». Серый слой «tone» — только для просмотра.",
                  style="Muted.TLabel", wraplength=300).pack(anchor="w", pady=(10, 0))

        # --- правая часть: превью ---
        right = ttk.Frame(body, style="Bg.TFrame")
        right.pack(side="left", fill="both", expand=True, padx=(14, 0))
        self.nb = ttk.Notebook(right)
        self.nb.pack(fill="both", expand=True)
        self.res_lbl = tk.Label(self.nb, background="#15161a", foreground=MUTED, font=("Segoe UI", 12),
                                text="Откройте картинку (Ctrl+O) и нажмите «Создать» (F5)")
        self.orig_lbl = tk.Label(self.nb, background="#15161a", foreground=MUTED, font=("Segoe UI", 12),
                                 text="Здесь будет исходная картинка")
        self.nb.add(self.res_lbl, text="Результат")
        self.nb.add(self.orig_lbl, text="Оригинал")
        self.nb.bind("<<NotebookTabChanged>>", lambda e: self.refresh())
        self.res_lbl.bind("<Configure>", lambda e: self.refresh())
        self.orig_lbl.bind("<Configure>", lambda e: self.refresh())

        # --- статус-строка ---
        bar = ttk.Frame(self, style="Bg.TFrame", padding=(18, 8))
        bar.pack(fill="x")
        self.status = ttk.Label(bar, text="Готово к работе", style="Sub.TLabel")
        self.status.pack(side="left")
        self.pb = ttk.Progressbar(bar, maximum=1.0, length=220)
        self.pb.pack(side="right")

    def section(self, parent, text):
        ttk.Label(parent, text=text, style="Sec.TLabel").pack(anchor="w", pady=(16, 6))

    def slider(self, parent, spec):
        key, title, unit, lo, hi, res, tip = spec
        box = ttk.Frame(parent)
        box.pack(fill="x", pady=(4, 0))
        top = ttk.Frame(box)
        top.pack(fill="x")
        name = ttk.Label(top, text=title)
        name.pack(side="left")
        val = ttk.Label(top, text="", style="Val.TLabel")
        val.pack(side="right")
        self.val_labels[key] = val

        def on_move(v, key=key, res=res, unit=unit):
            x = round(float(v) / res) * res
            if key == "thicken":
                x = max(1, int(round(x)))
            self.vars[key].set(x)
            self.show_val(key)

        sc = ttk.Scale(box, from_=lo, to=hi, orient="horizontal", variable=self.vars[key], command=on_move)
        sc.pack(fill="x")
        Tip(name, tip)
        Tip(sc, tip)

    def show_val(self, key):
        _, _, unit, _, _, res, _ = self.specs[key]
        x = self.vars[key].get()
        txt = f"{int(round(x))}" if key == "thicken" else (f"{x:.2f}" if res < 0.1 else f"{x:.1f}")
        self.val_labels[key].config(text=f"{txt} {unit}".strip())

    def toggle_adv(self):
        self.adv_open = not self.adv_open
        if self.adv_open:
            self.adv_frame.pack(fill="x", after=self.adv_btn)
            self.adv_btn.config(text="▾ Дополнительно")
        else:
            self.adv_frame.pack_forget()
            self.adv_btn.config(text="▸ Дополнительно")

    def apply_preset(self, name):
        for k, v in PRESETS[name].items():
            if k in self.vars:
                self.vars[k].set(float(v))
                self.show_val(k)
        self.set_status(f"Пресет: {name}")

    # ---------- действия ----------
    def set_status(self, text):
        self.status.config(text=text)

    def open_image(self):
        path = filedialog.askopenfilename(
            title="Выберите картинку",
            filetypes=[("Изображения", "*.png *.jpg *.jpeg *.bmp *.gif *.webp"), ("Все файлы", "*.*")])
        if not path:
            return
        self.src = path
        self.file_lbl.config(text=os.path.basename(path))
        try:
            im = Image.open(path)
            if im.mode in ("RGBA", "LA", "P"):
                im = im.convert("RGBA")
                bg = Image.new("RGBA", im.size, (255, 255, 255, 255))
                bg.alpha_composite(im)
                im = bg
            self.orig_img = im.convert("RGB")
        except Exception as e:
            messagebox.showerror("Ошибка", f"Не удалось открыть файл:\n{e}")
            return
        self.nb.select(self.orig_lbl)
        self.refresh()
        self.set_status("Картинка загружена. Выберите пресет и нажмите «Создать»")

    def read_params(self):
        p = dict(DEFAULTS)
        for k in self.vars:
            p[k] = float(self.vars[k].get())
        p["thicken"] = int(round(p["thicken"]))
        p["bridge"] = max(p["bridge"], 0.0)
        return p

    def run(self):
        if not self.src:
            messagebox.showinfo("Нет картинки", "Сначала откройте картинку (Ctrl+O).")
            return
        if str(self.gen_btn["state"]) == "disabled":
            return
        p = self.read_params()
        page = PAGES[self.page_var.get()]
        inv = self.invert.get()
        self.gen_btn.config(state="disabled")
        self.save_btn.config(state="disabled")
        self.pb["value"] = 0
        self.set_status("Считаю… это может занять до минуты")

        def work():
            try:
                polys, info = generate(self.src, page, inv, p,
                                       progress=lambda f: self.after(0, lambda: self.pb.config(value=f)))
                self.after(0, lambda: self.done(polys, page, inv, info))
            except Exception as e:
                self.after(0, lambda: self.fail(e))

        threading.Thread(target=work, daemon=True).start()

    def fail(self, e):
        self.gen_btn.config(state="normal")
        self.set_status("Ошибка")
        messagebox.showerror("Ошибка", str(e))

    def done(self, polys, page, inv, info):
        self.polys, self.page, self.inv = polys, page, inv
        self.gen_btn.config(state="normal")
        self.save_btn.config(state="normal")
        self.pb["value"] = 1
        self.set_status(f"Готово: {info}")
        self.result_img = render_png(polys, page, inv, 4).convert("RGB")
        self.nb.select(self.res_lbl)
        self.refresh()

    def refresh(self):
        for lbl, img, key in ((self.res_lbl, self.result_img, "res"), (self.orig_lbl, self.orig_img, "orig")):
            if img is None:
                continue
            w, h = max(lbl.winfo_width() - 16, 60), max(lbl.winfo_height() - 16, 60)
            im = img.copy()
            im.thumbnail((w, h))
            self.photos[key] = ImageTk.PhotoImage(im)
            lbl.config(image=self.photos[key], text="")

    def save(self):
        if not self.polys or str(self.save_btn["state"]) == "disabled":
            return
        base = filedialog.asksaveasfilename(
            title="Куда сохранить (расширение не нужно)", defaultextension=".svg",
            initialfile="portrait", filetypes=[("SVG", "*.svg")])
        if not base:
            return
        stem = os.path.splitext(base)[0]
        write_svg(self.polys, self.page, self.inv, stem + ".svg")
        render_png(self.polys, self.page, self.inv, 8).save(stem + "_preview.png")
        self.set_status(f"Сохранено: {os.path.basename(stem)}.svg и {os.path.basename(stem)}_preview.png")
        messagebox.showinfo("Готово", f"Сохранено:\n{stem}.svg\n{stem}_preview.png")


if __name__ == "__main__":
    import sys
    import traceback
    log = os.path.join(os.path.dirname(os.path.abspath(__file__)), "error_log.txt")
    try:
        App().mainloop()
    except BaseException:
        text = traceback.format_exc()
        with open(log, "w", encoding="utf-8") as f:
            f.write(text)
        print(text)
        print("Ошибка записана в", log)
        input("Нажмите Enter, чтобы закрыть...")
        sys.exit(1)
