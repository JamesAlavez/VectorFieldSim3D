"""Tema visual oscuro para Tkinter/ttk (ventana principal y asistente de calibración).

Uso:
    enable_dpi_awareness()          # antes de crear tk.Tk(): texto nítido en Windows
    root = tk.Tk()
    apply_theme(root)
    S(12)                           # 12 px lógicos -> px reales según la escala de pantalla
"""
import os
import sys
import tkinter as tk
from tkinter import ttk, font as tkfont

# Paleta
BG = "#0e1217"          # fondo de la ventana
SURFACE = "#161b22"     # tarjetas
SURFACE_2 = "#1f2630"   # campos de entrada, botones secundarios
SURFACE_3 = "#2a3340"   # hover
BORDER = "#2b3440"
TEXT = "#e6edf3"
MUTED = "#8d99a6"
FAINT = "#5b6673"
ACCENT = "#3d8bfd"
ACCENT_HOVER = "#5b9dff"
ACCENT_PRESS = "#2f74d6"
GOOD = "#3fb950"
WARN = "#d6a23a"
BAD = "#f2615a"
VIDEO_BG = "#07090c"

# Colores de los vectores (los mismos significados que en el video anotado)
C_R = "#4c9be8"          # posición r (medida)
C_TEO = "#8d99a6"        # trayectoria teórica
C_V = "#3fb950"          # velocidad v
C_A = "#f2615a"          # aceleración a

_scale = 1.0
_dpi_aware = False


def enable_dpi_awareness():
    """Pide a Windows píxeles reales (sin esto la ventana se ve borrosa al 125-150 %)."""
    global _dpi_aware
    if _dpi_aware or sys.platform != "win32":
        return
    try:
        import ctypes
        try:
            ctypes.windll.shcore.SetProcessDpiAwareness(1)      # Windows 8.1+
        except (AttributeError, OSError):
            ctypes.windll.user32.SetProcessDPIAware()          # Windows 7
        _dpi_aware = True
    except (AttributeError, OSError):
        pass


def S(px):
    """Convierte píxeles «de diseño» (pantalla al 100 %) a píxeles reales."""
    return int(round(px * _scale))


def scale():
    return _scale


def fit_geometry(win, w, h, min_w=None, min_h=None):
    """Tamaño inicial y mínimo escalados, sin pasar del 94 % de la pantalla."""
    x0, y0, sw, sh = _work_area(win)
    chrome = S(64)                     # barra de título + menú (fuera de la geometría en Windows)
    W, H = min(S(w), int(sw * 0.96)), min(S(h), sh - chrome - S(8))
    win.geometry(f"{W}x{H}+{x0 + max((sw - W) // 2, 0)}+{y0 + max((sh - H - chrome) // 2, 0)}")
    if min_w and min_h:
        win.minsize(min(S(min_w), W), min(S(min_h), H))


def _work_area(win):
    """Área útil de la pantalla (sin la barra de tareas): (x, y, ancho, alto)."""
    if sys.platform == "win32":
        try:
            import ctypes
            from ctypes import wintypes
            r = wintypes.RECT()
            if ctypes.windll.user32.SystemParametersInfoW(0x0030, 0, ctypes.byref(r), 0):  # SPI_GETWORKAREA
                return r.left, r.top, r.right - r.left, r.bottom - r.top
        except (AttributeError, OSError):
            pass
    sw, sh = win.winfo_screenwidth(), win.winfo_screenheight()
    return 0, 0, sw, int(sh * 0.93)


def _family(root, *names):
    have = set(tkfont.families(root))
    for n in names:
        if n in have:
            return n
    return tkfont.nametofont("TkDefaultFont", root).actual("family")


def apply_theme(root):
    """Aplica el tema a toda la aplicación (también a las ventanas Toplevel)."""
    global _scale
    _scale = max(1.0, root.winfo_fpixels("1i") / 96.0) if _dpi_aware else 1.0
    ui = _family(root, "Segoe UI", "SF Pro Text", "Inter", "Cantarell", "DejaVu Sans")
    mono = _family(root, "Cascadia Mono", "Consolas", "SF Mono", "DejaVu Sans Mono")
    for name, fam, size, weight in [("TkDefaultFont", ui, 10, "normal"),
                                    ("TkTextFont", ui, 10, "normal"),
                                    ("TkMenuFont", ui, 10, "normal"),
                                    ("TkHeadingFont", ui, 10, "bold"),
                                    ("TkFixedFont", mono, 10, "normal")]:
        try:
            tkfont.nametofont(name, root).configure(family=fam, size=size, weight=weight)
        except tk.TclError:
            pass
    root.fonts = {
        "ui": (ui, 10), "small": (ui, 9), "bold": (ui, 10, "bold"),
        "title": (ui, 15, "bold"), "card": (ui, 10, "bold"), "tag": (ui, 8, "bold"),
        "mono": (mono, 10), "mono_big": (mono, 12), "mono_small": (mono, 9),
    }
    root.configure(background=BG)
    root.option_add("*TCombobox*Listbox.background", SURFACE_2)
    root.option_add("*TCombobox*Listbox.foreground", TEXT)
    root.option_add("*TCombobox*Listbox.selectBackground", ACCENT)
    root.option_add("*TCombobox*Listbox.selectForeground", "white")
    root.option_add("*TCombobox*Listbox.font", root.fonts["ui"])
    root.option_add("*Menu.background", SURFACE)
    root.option_add("*Menu.foreground", TEXT)
    root.option_add("*Menu.activeBackground", ACCENT)
    root.option_add("*Menu.activeForeground", "white")

    st = ttk.Style(root)
    st.theme_use("clam")
    pad = (S(10), S(5))
    st.configure(".", background=BG, foreground=TEXT, fieldbackground=SURFACE_2,
                 bordercolor=BORDER, lightcolor=BORDER, darkcolor=BORDER,
                 troughcolor=SURFACE_2, focuscolor=ACCENT, selectbackground=ACCENT,
                 selectforeground="white", insertcolor=TEXT, font=root.fonts["ui"])
    st.map(".", foreground=[("disabled", FAINT)])

    # Marcos, tarjetas y etiquetas
    st.configure("TFrame", background=BG)
    st.configure("Card.TFrame", background=SURFACE)
    st.configure("Header.TFrame", background=SURFACE)
    st.configure("TLabel", background=BG, foreground=TEXT)
    st.configure("Card.TLabel", background=SURFACE, foreground=TEXT)
    st.configure("Muted.TLabel", background=BG, foreground=MUTED)
    st.configure("CardMuted.TLabel", background=SURFACE, foreground=MUTED)
    st.configure("CardTitle.TLabel", background=SURFACE, foreground=TEXT, font=root.fonts["card"])
    st.configure("CardTag.TLabel", background=SURFACE, foreground=ACCENT, font=root.fonts["tag"])
    st.configure("Title.TLabel", background=SURFACE, foreground=TEXT, font=root.fonts["title"])
    st.configure("Subtitle.TLabel", background=SURFACE, foreground=MUTED, font=root.fonts["small"])
    st.configure("Value.TLabel", background=SURFACE, foreground=TEXT, font=root.fonts["mono"])
    st.configure("BigValue.TLabel", background=SURFACE, foreground=TEXT, font=root.fonts["mono_big"])
    st.configure("Status.TLabel", background=SURFACE, foreground=MUTED, font=root.fonts["small"],
                 padding=(S(10), S(4)))
    st.configure("TLabelframe", background=BG, bordercolor=BORDER, relief="solid", borderwidth=1)
    st.configure("TLabelframe.Label", background=BG, foreground=MUTED, font=root.fonts["bold"])
    st.configure("TSeparator", background=BORDER)

    # Botones
    st.configure("TButton", background=SURFACE_2, foreground=TEXT, bordercolor=BORDER,
                 lightcolor=SURFACE_2, darkcolor=SURFACE_2, padding=pad, relief="flat",
                 focusthickness=0, anchor="center")
    st.map("TButton",
           background=[("disabled", SURFACE), ("pressed", BORDER), ("active", SURFACE_3)],
           bordercolor=[("focus", ACCENT), ("active", SURFACE_3)],
           lightcolor=[("active", SURFACE_3)], darkcolor=[("active", SURFACE_3)],
           foreground=[("disabled", FAINT)])
    st.configure("Accent.TButton", background=ACCENT, foreground="white", bordercolor=ACCENT,
                 lightcolor=ACCENT, darkcolor=ACCENT, font=root.fonts["bold"])
    st.map("Accent.TButton",
           background=[("disabled", SURFACE_2), ("pressed", ACCENT_PRESS), ("active", ACCENT_HOVER)],
           bordercolor=[("disabled", BORDER), ("active", ACCENT_HOVER)],
           lightcolor=[("disabled", SURFACE_2), ("active", ACCENT_HOVER)],
           darkcolor=[("disabled", SURFACE_2), ("active", ACCENT_HOVER)],
           foreground=[("disabled", FAINT)])
    # Selector segmentado (radiobuttons con aspecto de botón)
    st.configure("Seg.TRadiobutton", background=SURFACE_2, foreground=MUTED, padding=(S(12), S(5)),
                 indicatorthickness=0, indicatormargin=0, borderwidth=0, anchor="center")
    st.layout("Seg.TRadiobutton", [("Radiobutton.padding", {"sticky": "nswe", "children": [
        ("Radiobutton.label", {"sticky": "nswe"})]})])
    st.map("Seg.TRadiobutton",
           background=[("selected", ACCENT), ("active", SURFACE_3)],
           foreground=[("selected", "white"), ("active", TEXT)])

    # Casillas y opciones
    for w in ("TCheckbutton", "TRadiobutton"):
        st.configure(w, background=BG, foreground=TEXT, indicatorbackground=SURFACE_2,
                     indicatorforeground=TEXT, indicatorrelief="flat", indicatormargin=(0, 0, S(6), 0))
        st.map(w, background=[("active", BG)],
               indicatorbackground=[("selected", ACCENT), ("active", SURFACE_3)],
               indicatorforeground=[("selected", "white")])
        st.configure("Card." + w, background=SURFACE)
        st.map("Card." + w, background=[("active", SURFACE)])

    # Campos
    for w in ("TEntry", "TCombobox", "TSpinbox"):
        st.configure(w, fieldbackground=SURFACE_2, foreground=TEXT, background=SURFACE_2,
                     bordercolor=BORDER, lightcolor=SURFACE_2, darkcolor=SURFACE_2,
                     arrowcolor=MUTED, padding=(S(6), S(3)), insertcolor=TEXT)
        st.map(w, bordercolor=[("focus", ACCENT)], lightcolor=[("focus", ACCENT)],
               fieldbackground=[("readonly", SURFACE_2), ("disabled", SURFACE)],
               foreground=[("disabled", FAINT)], arrowcolor=[("active", TEXT)],
               background=[("active", SURFACE_3), ("readonly", SURFACE_2)])

    st.map("TCombobox", selectbackground=[("readonly", SURFACE_2)],
           selectforeground=[("readonly", TEXT)])

    # Deslizadores
    st.configure("Horizontal.TScale", background=ACCENT, troughcolor=SURFACE_2, bordercolor=SURFACE,
                 lightcolor=ACCENT, darkcolor=ACCENT, sliderlength=S(14), sliderthickness=S(14),
                 gripcount=0, troughrelief="flat")
    st.map("Horizontal.TScale", background=[("active", ACCENT_HOVER)])

    # Pestañas (asistente)
    st.configure("TNotebook", background=BG, bordercolor=BORDER, tabmargins=(0, S(4), 0, 0))
    st.configure("TNotebook.Tab", background=SURFACE, foreground=MUTED, padding=(S(12), S(6)),
                 bordercolor=BORDER, lightcolor=SURFACE, darkcolor=SURFACE)
    st.map("TNotebook.Tab", background=[("selected", SURFACE_2), ("active", SURFACE_3)],
           foreground=[("selected", TEXT), ("active", TEXT)],
           lightcolor=[("selected", ACCENT)])

    st.configure("Vertical.TScrollbar", background=SURFACE_2, troughcolor=BG, bordercolor=BG,
                 arrowcolor=MUTED, lightcolor=SURFACE_2, darkcolor=SURFACE_2)
    st.configure("TProgressbar", background=ACCENT, troughcolor=SURFACE_2, bordercolor=SURFACE_2)
    return st


def card(parent, tag, title, padding=12, right=None):
    """Tarjeta con encabezado («A · Video procesado»). Devuelve (marco, cuerpo, encabezado)."""
    outer = tk.Frame(parent, background=SURFACE, highlightthickness=1,
                     highlightbackground=BORDER, highlightcolor=BORDER)
    head = ttk.Frame(outer, style="Card.TFrame", padding=(S(padding), S(9), S(padding), S(4)))
    head.pack(fill="x")
    ttk.Label(head, text=tag, style="CardTag.TLabel").pack(side="left", padx=(0, S(8)))
    ttk.Label(head, text=title, style="CardTitle.TLabel").pack(side="left")
    body = ttk.Frame(outer, style="Card.TFrame", padding=(S(padding), S(4), S(padding), S(padding)))
    body.pack(fill="both", expand=True)
    return outer, body, head


class Pill(tk.Label):
    """Etiqueta redondeada de estado (Calibrado, Fuente, Modo)."""
    KINDS = {"ok": ("#12301b", GOOD), "warn": ("#33280f", WARN), "bad": ("#3a1717", BAD),
             "info": ("#13253f", ACCENT_HOVER), "muted": (SURFACE_2, MUTED)}

    def __init__(self, parent, text="", kind="muted", **kw):
        super().__init__(parent, text=text, padx=S(9), pady=S(2), borderwidth=0, **kw)
        self.set(text, kind)

    def set(self, text, kind="muted"):
        bg, fg = self.KINDS.get(kind, self.KINDS["muted"])
        self.configure(text=f"●  {text}", background=bg, foreground=fg)
        f = getattr(self._root(), "fonts", {}).get("tag")
        if f:
            self.configure(font=f)


def style_axes_3d(fig, ax):
    """Matplotlib 3D con los colores del tema."""
    fig.patch.set_facecolor(SURFACE)
    ax.set_facecolor(SURFACE)
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.set_pane_color((0.12, 0.15, 0.19, 1.0))
        axis.pane.set_edgecolor(BORDER)
        axis._axinfo["grid"].update(color=(0.24, 0.29, 0.35, 0.8), linewidth=0.6)
        axis.label.set_color(MUTED)
        axis.set_tick_params(colors=MUTED, labelsize=7)
    ax.title.set_color(MUTED)


if os.environ.get("VFS_NO_DPI"):          # escape por si alguna pantalla da problemas
    enable_dpi_awareness = lambda: None   # noqa: E731
