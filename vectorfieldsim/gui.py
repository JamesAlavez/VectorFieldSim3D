"""Interfaz gráfica (Entregable 3, sección 5): Tkinter + Matplotlib.

Paneles: A video procesado · B curva 3D de r(t) · C controles ·
D telemetría y vectores · barra de estado.

Atajos: Espacio iniciar/pausar · R reiniciar · Ctrl+O abrir video · Ctrl+E exportar.
"""
import os
import queue
import tkinter as tk
from tkinter import ttk, filedialog, messagebox

import numpy as np
from PIL import Image, ImageTk
import matplotlib
matplotlib.use("TkAgg")
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

from . import config
from . import theme as th
from .theme import S
from .app_controller import AppController

C_MED, C_TEO, C_V, C_A = th.C_R, th.C_TEO, th.C_V, th.C_A
SOURCES = [("Cámara", "camara"), ("Simulación", "simulacion"), ("Video", "archivo")]
SOURCE_NAMES = {v: k for k, v in SOURCES}
PLACEHOLDER = "Sin señal\n\nElige una fuente y pulsa  ▶ Iniciar"


class MainWindow(tk.Tk):
    def __init__(self, ctl: AppController):
        th.enable_dpi_awareness()
        super().__init__()
        th.apply_theme(self)
        self.ctl = ctl
        self.title("VectorFieldSim 3D")
        th.fit_geometry(self, 1360, 820, 1100, 680)
        if os.environ.get("VFS_DEBUG"):
            print("pantalla", self.winfo_screenwidth(), self.winfo_screenheight(),
                  "escala", th.scale(), "geometria", self.geometry(), flush=True)
        self._photo = None
        self._tick = 0
        self._ended = False
        self._build_menu()
        self._build_header()
        self._build_statusbar()                       # antes del cuerpo: nunca se recorta
        self.body = ttk.Frame(self)
        self.body.pack(fill="both", expand=True)
        self.body.columnconfigure(0, weight=5, uniform="col")
        self.body.columnconfigure(1, weight=4, uniform="col")
        self.body.rowconfigure(0, weight=1)
        self._build_video()
        self._build_plot3d()
        self._build_controls()
        self._build_telemetry()
        self._bind_keys()
        self._refresh_buttons()
        self.protocol("WM_DELETE_WINDOW", self.on_close)
        self.after(33, self.poll)

    # ------------------------------------------------------------------
    # Construcción de los paneles
    # ------------------------------------------------------------------
    def _build_menu(self):
        m = tk.Menu(self)
        arch = tk.Menu(m, tearoff=0)
        arch.add_command(label="Abrir video…", accelerator="Ctrl+O", command=self.open_video)
        arch.add_command(label="Exportar datos (CSV)…", accelerator="Ctrl+E", command=self.export)
        arch.add_separator()
        arch.add_command(label="Salir", command=self.on_close)
        m.add_cascade(label="Archivo", menu=arch)
        fuente = tk.Menu(m, tearoff=0)
        for lab, val in SOURCES:
            fuente.add_command(label=lab, command=lambda v=val: self._set_source(v))
        m.add_cascade(label="Fuente", menu=fuente)
        calm = tk.Menu(m, tearoff=0)
        calm.add_command(label="Asistente de calibración…", command=self.open_wizard)
        calm.add_command(label="Calibrar solo el plano (cámara)", command=self.calibrate_plane_only)
        calm.add_command(label="Calibrar la cámara virtual (simulación)", command=self.calibrate_sim)
        m.add_cascade(label="Calibración", menu=calm)
        campo = tk.Menu(m, tearoff=0)
        campo.add_command(label="Ver campo en 3D (PyVista)", command=self.show_pyvista)
        m.add_cascade(label="Campo", menu=campo)
        ayuda = tk.Menu(m, tearoff=0)
        ayuda.add_command(label="Atajos de teclado", command=lambda: messagebox.showinfo(
            "Atajos", "Espacio  iniciar / pausar\nR  reiniciar\nCtrl+O  abrir video\n"
                      "Ctrl+E  exportar datos", parent=self))
        ayuda.add_command(label="Acerca de", command=lambda: messagebox.showinfo(
            "VectorFieldSim 3D", "Visión artificial aplicada al cálculo vectorial\n"
            "ITT Tuxtepec · Cálculo Vectorial · Equipo 8 · 2026", parent=self))
        m.add_cascade(label="Ayuda", menu=ayuda)
        self.config(menu=m)

    def _build_header(self):
        h = ttk.Frame(self, style="Header.TFrame", padding=(S(16), S(10)))
        h.pack(side="top", fill="x")
        logo = tk.Canvas(h, width=S(30), height=S(30), background=th.SURFACE, highlightthickness=0)
        logo.pack(side="left", padx=(0, S(10)))
        c = S(15)
        logo.create_oval(c - S(13), c - S(13), c + S(13), c + S(13), outline=th.BORDER, width=2)
        logo.create_line(c, c, c + S(11), c - S(6), fill=C_V, width=S(3), arrow="last",
                         arrowshape=(S(6), S(7), S(3)))
        logo.create_line(c, c, c - S(2), c + S(11), fill=C_A, width=S(3), arrow="last",
                         arrowshape=(S(6), S(7), S(3)))
        logo.create_oval(c - S(3), c - S(3), c + S(3), c + S(3), fill=th.WARN, outline="")
        txt = ttk.Frame(h, style="Header.TFrame")
        txt.pack(side="left")
        ttk.Label(txt, text="VectorFieldSim 3D", style="Title.TLabel").pack(anchor="w")
        ttk.Label(txt, text="Visión artificial aplicada al cálculo vectorial · r(t), v(t), a(t)",
                  style="Subtitle.TLabel").pack(anchor="w")
        pills = ttk.Frame(h, style="Header.TFrame")
        pills.pack(side="right")
        self.p_run = th.Pill(pills)
        self.p_src = th.Pill(pills)
        self.p_cal = th.Pill(pills)
        for p in (self.p_run, self.p_src, self.p_cal):
            p.pack(side="right", padx=(S(6), 0))

    def _build_video(self):
        outer, body, head = th.card(self.body, "A", "Video procesado")
        outer.grid(row=0, column=0, sticky="nsew", padx=(S(12), S(6)), pady=(S(12), S(6)))
        self.video_info = ttk.Label(head, text="", style="CardMuted.TLabel")
        self.video_info.pack(side="right")
        box = tk.Frame(body, background=th.VIDEO_BG, width=S(560), height=S(315))
        box.pack(fill="both", expand=True)
        box.pack_propagate(False)                     # la imagen no agranda el panel
        self.video = tk.Label(box, background=th.VIDEO_BG, foreground=th.FAINT, text=PLACEHOLDER,
                              font=self.fonts["ui"], justify="center")
        self.video.place(relx=0, rely=0, relwidth=1, relheight=1)

    def _build_plot3d(self):
        outer, body, head = th.card(self.body, "B", "Trayectoria 3D de r(t)")
        outer.grid(row=0, column=1, sticky="nsew", padx=(S(6), S(12)), pady=(S(12), S(6)))
        for txt, col, dash in [("a", C_A, False), ("v", C_V, False),
                               ("teórica", C_TEO, True), ("medida", C_MED, False)]:
            f = ttk.Frame(head, style="Card.TFrame")
            f.pack(side="right", padx=(S(10), 0))
            sw = tk.Canvas(f, width=S(16), height=S(10), background=th.SURFACE, highlightthickness=0)
            sw.create_line(0, S(5), S(16), S(5), fill=col, width=S(2), dash=(3, 2) if dash else None)
            sw.pack(side="left", padx=(0, S(4)))
            ttk.Label(f, text=txt, style="CardMuted.TLabel").pack(side="left")
        box = ttk.Frame(body, style="Card.TFrame", width=S(440), height=S(315))
        box.pack(fill="both", expand=True)
        box.pack_propagate(False)
        self.fig = Figure(figsize=(4.4, 3.2), dpi=100 * th.scale())
        self.fig.subplots_adjust(left=0.0, right=0.97, bottom=0.04, top=1.0)
        self.ax3 = self.fig.add_subplot(111, projection="3d")
        self.canvas = FigureCanvasTkAgg(self.fig, master=box)
        w = self.canvas.get_tk_widget()
        w.configure(background=th.SURFACE, highlightthickness=0)
        w.pack(fill="both", expand=True)
        self._setup_axes()

    def _setup_axes(self):
        ax = self.ax3
        ax.cla()
        pw = getattr(self.ctl.cal, "plane_w", config.PLANE_W) if self.ctl.cal else config.PLANE_W
        ph = getattr(self.ctl.cal, "plane_h", config.PLANE_H) if self.ctl.cal else config.PLANE_H
        ax.set_xlim(0, pw)
        ax.set_ylim(0, config.DOMAIN_DEPTH)
        ax.set_zlim(0, ph)
        ax.xaxis.set_major_locator(MaxNLocator(4))
        ax.set_yticks([round(config.DOMAIN_DEPTH, 2)])
        ax.zaxis.set_major_locator(MaxNLocator(3))
        ax.set_xlabel("x (m)", labelpad=9)
        ax.set_ylabel("z (m)", labelpad=4)
        ax.set_zlabel("y (m)", labelpad=6)
        ax.set_box_aspect((pw, config.DOMAIN_DEPTH * 1.5, ph), zoom=0.92)
        ax.view_init(elev=18, azim=-62)
        th.style_axes_3d(self.fig, ax)

    def _slider(self, parent, row, label, var, frm, to, fmt, cb):
        ttk.Label(parent, text=label, style="CardMuted.TLabel").grid(
            row=row, column=0, sticky="w", padx=(0, S(10)), pady=S(3))
        s = ttk.Scale(parent, from_=frm, to=to, variable=var, command=lambda _=None: cb())
        s.grid(row=row, column=1, sticky="ew", pady=S(3))
        val = ttk.Label(parent, width=10, anchor="e", style="Value.TLabel")
        val.grid(row=row, column=2, sticky="e", padx=(S(10), 0))
        var.trace_add("write", lambda *_: val.config(text=fmt(var.get())))
        val.config(text=fmt(var.get()))
        return s

    def _build_controls(self):
        outer, f, _ = th.card(self.body, "C", "Controles")
        outer.grid(row=1, column=0, sticky="nsew", padx=(S(12), S(6)), pady=(S(6), S(10)))
        f.columnconfigure(0, weight=3)
        f.columnconfigure(1, weight=2)
        p = self.ctl.params

        left = ttk.Frame(f, style="Card.TFrame")
        left.grid(row=0, column=0, sticky="nsew", padx=(0, S(18)))
        left.columnconfigure(1, weight=1)
        ttk.Label(left, text="CAMPO DE FUERZA (SIMULACIÓN)", style="CardTag.TLabel").grid(
            row=0, column=0, columnspan=3, sticky="w", pady=(0, S(4)))
        self.v_mag = tk.DoubleVar(value=p["magnitude"])
        self.v_theta = tk.DoubleVar(value=p["theta"])
        self.v_g = tk.DoubleVar(value=p["g"])
        self.v_m = tk.DoubleVar(value=p["mass"] * 1000)
        self._slider(left, 1, "F viento", self.v_mag, 0.0, 0.03, lambda x: f"{x:.3f} N", self.on_params)
        self._slider(left, 2, "Dirección θ", self.v_theta, 0, 360, lambda x: f"{x:.0f}°", self.on_params)
        self._slider(left, 3, "Gravedad g", self.v_g, 1, 20, lambda x: f"{x:.2f} m/s²", self.on_params)
        self._slider(left, 4, "Masa m", self.v_m, 1, 10, lambda x: f"{x:.1f} g", self.on_params)
        ttk.Label(left, text="Tipo de campo", style="CardMuted.TLabel").grid(
            row=5, column=0, sticky="w", pady=(S(6), 0))
        self.v_field = tk.StringVar(value=p["field"])
        cb = ttk.Combobox(left, textvariable=self.v_field, state="readonly", width=14,
                          values=["Constante", "Remolino", "Fuente", "Cizalladura"])
        cb.grid(row=5, column=1, sticky="w", pady=(S(6), 0))
        cb.bind("<<ComboboxSelected>>", lambda _: self.on_params())

        right = ttk.Frame(f, style="Card.TFrame")
        right.grid(row=0, column=1, sticky="nsew")
        right.columnconfigure(0, weight=1)
        ttk.Label(right, text="FUENTE DE DATOS", style="CardTag.TLabel").grid(
            row=0, column=0, sticky="w", pady=(0, S(6)))
        seg = tk.Frame(right, background=th.BORDER, padx=1, pady=1)
        seg.grid(row=1, column=0, sticky="w")
        self.v_source = tk.StringVar(value=self.ctl.source_kind)
        for i, (lab, val) in enumerate(SOURCES):
            ttk.Radiobutton(seg, text=lab, value=val, variable=self.v_source, style="Seg.TRadiobutton",
                            takefocus=False,
                            command=lambda: self._set_source(self.v_source.get())).grid(
                row=0, column=i, padx=(0 if i == 0 else 1, 0), sticky="nsew")
        cam = ttk.Frame(right, style="Card.TFrame")
        cam.grid(row=2, column=0, sticky="w", pady=(S(10), 0))
        ttk.Label(cam, text="N.º de cámara", style="CardMuted.TLabel").pack(side="left")
        self.v_cam = tk.StringVar(value=str(self.ctl.camera_index))
        sp = ttk.Spinbox(cam, from_=0, to=9, width=3, textvariable=self.v_cam,
                         command=self.on_camera_index)
        sp.pack(side="left", padx=(S(8), 0))
        sp.bind("<Return>", lambda _: self.on_camera_index())
        sp.bind("<FocusOut>", lambda _: self.on_camera_index())
        self.v_mode3d = tk.BooleanVar(value=False)
        ttk.Checkbutton(right, text="Modo 3D (profundidad por tamaño aparente)",
                        variable=self.v_mode3d, style="Card.TCheckbutton",
                        command=self.on_mode).grid(row=3, column=0, sticky="w", pady=(S(10), 0))
        self.src_hint = ttk.Label(right, text="", style="CardMuted.TLabel", wraplength=S(260),
                                  justify="left")
        self.src_hint.grid(row=4, column=0, sticky="w", pady=(S(8), 0))

        ttk.Separator(f).grid(row=1, column=0, columnspan=2, sticky="ew", pady=(S(12), S(10)))
        bar = ttk.Frame(f, style="Card.TFrame")
        bar.grid(row=2, column=0, columnspan=2, sticky="ew")
        self.b_start = ttk.Button(bar, text="▶  Iniciar", style="Accent.TButton", command=self.on_start)
        self.b_pause = ttk.Button(bar, text="⏸  Pausa", command=self.on_pause)
        self.b_reset = ttk.Button(bar, text="⟲  Reiniciar", command=self.on_reset)
        self.b_cal = ttk.Button(bar, text="◎  Calibrar", command=self.on_calibrate)
        self.b_exp = ttk.Button(bar, text="⤓  Exportar", command=self.export)
        for i, b in enumerate((self.b_start, self.b_pause, self.b_reset, self.b_cal, self.b_exp)):
            b.configure(takefocus=False)
            b.grid(row=0, column=i, sticky="ew", padx=(0 if i == 0 else S(6), 0))
            bar.columnconfigure(i, weight=1, uniform="btn")

    def _build_telemetry(self):
        outer, f, _ = th.card(self.body, "D", "Telemetría y vectores")
        outer.grid(row=1, column=1, sticky="nsew", padx=(S(6), S(12)), pady=(S(6), S(10)))
        f.columnconfigure(3, weight=1)
        self.tele = {}
        rows = [("r", "Posición r", "(x, y, z) m", C_MED),
                ("v", "Velocidad v", "(vx, vy, vz) m/s", C_V),
                ("a", "Aceleración a", "(ax, ay, az) m/s²", C_A),
                ("mod", "Magnitudes", "|v| · |a|", th.MUTED),
                ("F", "Fuerza F", "resultante (N)", th.WARN),
                ("div", "∇·F  ·  ∇×F", "campo de viento", th.WARN),
                ("fps", "Rendimiento", "fps · ms/cuadro · RMSE", th.FAINT)]
        for i, (k, name, unit, col) in enumerate(rows):
            tk.Frame(f, background=col, width=S(3), height=S(18)).grid(
                row=i, column=0, sticky="ns", pady=S(3), padx=(0, S(10)))
            ttk.Label(f, text=name, style="Card.TLabel").grid(row=i, column=1, sticky="w")
            ttk.Label(f, text=unit, style="CardMuted.TLabel", font=self.fonts["small"]).grid(
                row=i, column=2, sticky="w", padx=(S(8), S(14)))
            v = tk.StringVar(value="—")
            ttk.Label(f, textvariable=v, style="Value.TLabel").grid(row=i, column=3, sticky="w")
            self.tele[k] = v
        self._last_t = None
        self._fps = 0.0

    def _build_statusbar(self):
        bar = ttk.Frame(self, style="Header.TFrame")
        bar.pack(side="bottom", fill="x")
        self.dot = tk.Label(bar, text="●", background=th.SURFACE, foreground=th.MUTED,
                            font=self.fonts["small"])
        self.dot.pack(side="left", padx=(S(12), 0))
        self.status = tk.StringVar(value=self.ctl.status)
        ttk.Label(bar, textvariable=self.status, style="Status.TLabel").pack(side="left")
        ttk.Label(bar, text="Espacio iniciar/pausar · R reiniciar · Ctrl+E exportar",
                  style="Status.TLabel", foreground=th.FAINT).pack(side="right")

    def _bind_keys(self):
        def guarded(fn):
            def h(e):
                if e.widget.winfo_class() in ("TEntry", "TSpinbox", "TCombobox", "Entry", "Spinbox"):
                    return None
                fn()
                return "break"
            return h
        self.bind("<space>", guarded(self.on_space))
        self.bind("<KeyPress-r>", guarded(self.on_reset))
        self.bind("<Control-o>", lambda e: self.open_video())
        self.bind("<Control-e>", lambda e: self.export())

    # ------------------------------------------------------------------
    # Estado visible (pastillas, botones, barra de estado)
    # ------------------------------------------------------------------
    def _refresh_buttons(self):
        ctl = self.ctl
        self.b_start.config(state="normal")             # sin calibración, Iniciar la pide
        self.b_pause.config(state="normal" if ctl.running else "disabled",
                            text="▶  Continuar" if (ctl.running and ctl.paused) else "⏸  Pausa")
        self.status.set(ctl.status)
        self._refresh_state()

    def _refresh_state(self):
        ctl = self.ctl
        kind = self.v_source.get()
        if ctl.calibrated:
            self.p_cal.set("Calibrado" + (" (cámara virtual)" if kind == "simulacion" else ""), "ok")
        else:
            self.p_cal.set("Sin calibrar", "bad")
        src = SOURCE_NAMES.get(kind, kind)
        if kind == "camara":
            src += f" {ctl.camera_index}"
        self.p_src.set(src, "info")
        if ctl.running and ctl.paused:
            self.p_run.set("En pausa", "warn")
            self.dot.config(foreground=th.WARN)
        elif ctl.running:
            self.p_run.set("En curso", "ok")
            self.dot.config(foreground=th.GOOD)
        else:
            self.p_run.set("Terminado" if self._ended else "Detenido", "muted")
            self.dot.config(foreground=th.MUTED)
        self.b_pause.config(state="normal" if ctl.running else "disabled",
                            text="▶  Continuar" if (ctl.running and ctl.paused) else "⏸  Pausa")
        hints = {"camara": "Calibra con el asistente (lente, plano y color) antes de iniciar.",
                 "simulacion": "Calibrar crea la calibración de la cámara virtual en segundos.",
                 "archivo": "Video: " + (ctl.video_path.replace("\\", "/").rsplit("/", 1)[-1]
                                         if ctl.video_path else "ninguno (Ctrl+O)")}
        self.src_hint.config(text=hints.get(kind, ""))

    def _clear_view(self):
        self._photo = None
        self._ended = False
        self.video.config(image="", text=PLACEHOLDER)
        self.video_info.config(text="")
        for v in self.tele.values():
            v.set("—")
        self._last_t, self._fps = None, 0.0
        self._setup_axes()
        self.canvas.draw_idle()

    # ------------------------------------------------------------------
    # Acciones
    # ------------------------------------------------------------------
    def on_params(self):
        self.ctl.update_params(field=self.v_field.get(), magnitude=self.v_mag.get(),
                               theta=self.v_theta.get(), g=self.v_g.get(),
                               mass=self.v_m.get() / 1000)

    def on_mode(self):
        self.ctl.mode = "3d" if self.v_mode3d.get() else "plano"
        if self.ctl.running:
            self.ctl.pipeline.mode = self.ctl.mode
            self.ctl.pipeline.reset()

    def on_camera_index(self):
        """Cambia de cámara: cierra la actual y la siguiente se abre al iniciar o calibrar."""
        try:
            idx = int(self.v_cam.get())
        except ValueError:
            self.v_cam.set(str(self.ctl.camera_index))
            return
        if idx == self.ctl.camera_index:
            return
        self.ctl.camera_index = idx
        if self.v_source.get() == "camara":
            self.ctl.stop()
            self.ctl.close_source()
            self.ctl.status = f"Cámara {idx} seleccionada. Calibra el plano y pulsa Iniciar."
            self._refresh_buttons()

    def _set_source(self, kind):
        self.ctl.select_source(kind)
        self.v_source.set(kind)
        self._clear_view()
        self.ctl.status = f"Fuente: {SOURCE_NAMES.get(kind, kind)}. Calibra si cambiaste de escena."
        if kind == "archivo" and not self.open_video():
            self.ctl.status = "Elige un video con Archivo → Abrir video… (Ctrl+O)"
        self._refresh_buttons()

    def open_video(self):
        path = filedialog.askopenfilename(parent=self, title="Abrir video",
                                          filetypes=[("Video", "*.mp4 *.avi *.mov *.mkv"),
                                                     ("Todos", "*")])
        if not path:
            return False
        try:
            if self.ctl.source_kind != "archivo":
                self.ctl.select_source("archivo")
            self.ctl.stop()
            self.ctl.open_source("archivo", path=path)
        except Exception as e:                       # noqa: BLE001 - se informa al usuario
            messagebox.showerror("Abrir video", str(e), parent=self)
            return False
        self.v_source.set("archivo")
        self._clear_view()
        self.ctl.status = f"Video listo: {path}. Pulsa ▶ Iniciar."
        self._refresh_buttons()
        return True

    def open_wizard(self):
        """Abre el asistente; la cámara se libera mientras tanto (solo un programa a la vez)."""
        from .calib_wizard import CalibrationWizard
        if getattr(self, "_wizard", None) is not None and self._wizard.win.winfo_exists():
            self._wizard.win.deiconify()
            self._wizard.win.lift()
            self._wizard.win.focus_force()
            return
        self.ctl.stop()
        self.ctl.close_source()
        self.ctl.status = "Asistente de calibración abierto…"
        self._refresh_buttons()

        def done():
            self._wizard = None
            from .calibration import Calibration
            try:
                cal = Calibration.load(self.ctl.calibration_path)
                if cal.H is not None:
                    if self.v_source.get() == "simulacion":
                        self.ctl.select_source("camara")
                        self.v_source.set("camara")
                    self.ctl.set_real_calibration(cal)
                    if cal.camera_index is not None:
                        self.ctl.camera_index = cal.camera_index
                        self.v_cam.set(str(cal.camera_index))
                    if cal.camera_resolution:
                        self.ctl.camera_resolution = tuple(cal.camera_resolution)
                    self.ctl.camera_backend = cal.camera_backend
                    if cal.hsv:
                        self.ctl.tracker.set_hsv(*cal.hsv)
                    self.ctl.status = "Calibración cargada del asistente. Pulsa ▶ Iniciar."
                else:
                    self.ctl.status = "El asistente se cerró sin calibrar el plano."
            except (FileNotFoundError, KeyError, ValueError):
                self.ctl.status = "El asistente se cerró sin guardar la calibración."
            self._setup_axes()
            self.canvas.draw_idle()
            self._refresh_buttons()

        try:
            self._wizard = CalibrationWizard(self, self.ctl.calibration_path, self.ctl.camera_index,
                                             self.ctl.camera_resolution, on_close=done)
        except Exception as e:                       # noqa: BLE001
            self._wizard = None
            messagebox.showerror("Calibración", f"No se pudo abrir el asistente:\n{e}", parent=self)
            self._refresh_buttons()

    def calibrate_sim(self, quiet=False):
        """Calibración de la cámara virtual: tablero y marcadores renderizados."""
        self.config(cursor="watch")
        self.ctl.status = "Calibrando la cámara virtual…"
        self.status.set(self.ctl.status)
        self.update_idletasks()
        try:
            if self.ctl.source_kind != "simulacion":
                self.ctl.select_source("simulacion")
            self.ctl.stop()
            self.ctl.close_source()
            self.v_source.set("simulacion")
            rep_a, rep_b = self.ctl.calibrate_simulation()
            self._clear_view()
            if not quiet:
                messagebox.showinfo("Calibración (simulación)",
                                    f"Cámara virtual calibrada.\n\nLente: RMS {rep_a.rms_px:.2f} px\n"
                                    f"Plano: {rep_b.rms_mm:.2f} mm RMS · {rep_b.scale_mm_per_px:.2f} mm/px"
                                    "\n\nPulsa ▶ Iniciar.", parent=self)
        except Exception as e:                       # noqa: BLE001
            messagebox.showerror("Calibración", str(e), parent=self)
        finally:
            self.config(cursor="")
            self._refresh_buttons()

    def calibrate_plane_only(self):
        """Recalibra solo el plano con un cuadro de la cámara (la lente sale de calibration.json)."""
        self.config(cursor="watch")
        self.update_idletasks()
        try:
            if self.ctl.source is None or self.ctl.source_kind != "camara":
                if self.ctl.source_kind != "camara":
                    self.ctl.select_source("camara")
                self.v_source.set("camara")
                self.ctl.status = f"Ajustando la cámara a la luz ({config.CAMERA_WARMUP_S:g} s)..."
                self.status.set(self.ctl.status)
                self.update_idletasks()
                self.ctl.open_source("camara")
            frame, _, _ = self.ctl.source.read()
            if frame is None:
                raise RuntimeError("No hay cuadro disponible")
            rep = self.ctl.calibrate_plane_from_camera(frame)
            messagebox.showinfo("Plano", self.ctl.status, parent=self)
            return rep
        except FileNotFoundError:
            if messagebox.askyesno("Calibración", "Todavía no hay calibración de la cámara.\n"
                                   "¿Abrir el asistente de calibración?", parent=self):
                self.config(cursor="")
                self.open_wizard()
        except Exception as e:                       # noqa: BLE001 - se informa al usuario
            messagebox.showerror("Calibración", str(e), parent=self)
        finally:
            self.config(cursor="")
            self._refresh_buttons()

    def on_calibrate(self):
        """Botón Calibrar: asistente con cámara o video; calibración virtual en simulación."""
        if self.v_source.get() == "simulacion":
            self.calibrate_sim()
        else:
            self.open_wizard()

    def on_start(self):
        if not self.ctl.calibrated:
            if self.v_source.get() != "simulacion":
                self.open_wizard()
                return
            self.calibrate_sim(quiet=True)           # la simulación se calibra sola
            if not self.ctl.calibrated:
                return
        try:
            if self.ctl.source is None or self.ctl.finished:
                if self.v_source.get() == "camara":
                    self.ctl.status = f"Ajustando la cámara a la luz ({config.CAMERA_WARMUP_S:g} s)..."
                    self.status.set(self.ctl.status)
                    self.update_idletasks()
                self.ctl.open_source(self.v_source.get())
            self.on_params()
            self._clear_view()
            self.ctl.start()
            self.ctl.status = f"En curso · fuente: {SOURCE_NAMES.get(self.v_source.get())}"
        except Exception as e:                       # noqa: BLE001
            messagebox.showerror("Iniciar", str(e), parent=self)
        self._refresh_buttons()

    def on_pause(self):
        if not self.ctl.running:
            return
        self.ctl.pause()
        self.ctl.status = "En pausa" if self.ctl.paused else \
            f"En curso · fuente: {SOURCE_NAMES.get(self.v_source.get())}"
        self._refresh_buttons()

    def on_space(self):
        if self.ctl.running:
            self.on_pause()
        else:
            self.on_start()

    def on_reset(self):
        try:
            self.on_params()
            self.ctl.reset(restart=True)
            self._clear_view()
            if self.ctl.running:
                self.ctl.status = f"Reiniciado · fuente: {SOURCE_NAMES.get(self.v_source.get())}"
            elif not self.ctl.calibrated:
                self.ctl.status = "Reiniciado. Calibra antes de iniciar."
            else:
                self.ctl.status = "Reiniciado."
        except Exception as e:                       # noqa: BLE001
            messagebox.showerror("Reiniciar", str(e), parent=self)
        self._refresh_buttons()

    def export(self):
        if not len(self.ctl.logger):
            messagebox.showinfo("Exportar", "Aún no hay datos", parent=self)
            return
        path = filedialog.asksaveasfilename(parent=self, defaultextension=".csv",
                                            filetypes=[("CSV", "*.csv")])
        if path:
            self.ctl.logger.to_csv(path)
            self.fig.savefig(path.rsplit(".", 1)[0] + "_curva3d.png", dpi=200,
                             facecolor=self.fig.get_facecolor())
            self.ctl.status = f"Datos exportados: {path}"
            self.status.set(self.ctl.status)

    def show_pyvista(self):
        try:
            import pyvista as pv
        except ImportError:
            messagebox.showinfo("PyVista", "Instala PyVista: pip install pyvista", parent=self)
            return
        engine = self.ctl.engine or self.ctl.build_engine()
        f = engine.field
        X, Y, Z = np.meshgrid(np.linspace(0.05, 0.95, 10), np.linspace(0.05, 0.51, 6),
                              np.linspace(0.0, 0.2, 3), indexing="ij")
        pts = np.column_stack([X.ravel(), Y.ravel(), Z.ravel()])
        vec = np.array([f.force(p) for p in pts])
        mag = np.linalg.norm(vec, axis=1)
        cloud = pv.PolyData(pts)
        cloud["F"] = vec
        cloud["|F| (N)"] = mag
        glyphs = cloud.glyph(orient="F", scale="|F| (N)", factor=0.08 / max(mag.max(), 1e-9))
        pl = pv.Plotter(title="Campo de fuerza F(x, y, z)")
        pl.add_mesh(glyphs, scalars="|F| (N)", cmap="Blues")
        pl.add_axes(xlabel="x", ylabel="y", zlabel="z")
        pl.show()                                    # bloquea hasta cerrar la ventana

    # ------------------------------------------------------------------
    # Actualización periódica (30 Hz el video, 10 Hz la curva y la telemetría)
    # ------------------------------------------------------------------
    def poll(self):
        item = None
        try:
            while True:
                item = self.ctl.out_q.get_nowait()
        except queue.Empty:
            pass
        if item is not None:
            kind, img, s = item
            if kind == "fin":
                self._ended = True
                self.ctl.status = "Fin del video. Pulsa ⟲ Reiniciar o ▶ Iniciar para verlo otra vez."
                self._refresh_buttons()
            else:
                self._show_frame(img)
                self._tick += 1
                if self._tick % 3 == 0:
                    self._update_plot()
                    self._update_telemetry(s)
        if self._tick % 10 == 0:
            self._refresh_state()
        self.after(33, self.poll)

    def _show_frame(self, bgr):
        bw, bh = max(self.video.winfo_width(), 160), max(self.video.winfo_height(), 90)
        h, w = bgr.shape[:2]
        k = min(bw / w, bh / h)
        im = Image.fromarray(bgr[:, :, ::-1]).resize((max(int(w * k), 1), max(int(h * k), 1)),
                                                     Image.BILINEAR)
        self._photo = ImageTk.PhotoImage(im)
        self.video.config(image=self._photo, text="")
        self.video_info.config(text=f"{w} × {h}")

    def _update_plot(self):
        ax = self.ax3
        self._setup_axes()
        try:                                          # copias: el hilo de visión las modifica
            tr = np.array(list(self.ctl.trail)) if self.ctl.trail else None
            th_ = np.array(list(self.ctl.theory_trail)) if self.ctl.theory_trail else None
        except RuntimeError:
            return
        if th_ is not None and len(th_) > 1:
            ax.plot(th_[:, 0], th_[:, 2], th_[:, 1], "--", color=C_TEO, lw=1.2)
        if tr is not None and len(tr) > 1:
            ax.plot(tr[:, 0], tr[:, 2], tr[:, 1], "-", color=C_MED, lw=2)
            ax.scatter([tr[-1, 0]], [tr[-1, 2]], [tr[-1, 1]], color=th.WARN, s=18, depthshade=False)
            st = self.ctl.pipeline.last_state if hasattr(self.ctl, "pipeline") else None
            if st is not None:
                r, v, a = st
                ax.quiver(r[0], r[2], r[1], v[0] * 0.2, v[2] * 0.2, v[1] * 0.2, color=C_V, lw=1.6)
                ax.quiver(r[0], r[2], r[1], a[0] * 0.02, a[2] * 0.02, a[1] * 0.02, color=C_A, lw=1.6)
        self.canvas.draw_idle()

    def _update_telemetry(self, s):
        fmt = lambda a, b, c, n=3: f"({a:+.{n}f}, {b:+.{n}f}, {c:+.{n}f})"
        if not np.isnan(s.x):
            self.tele["r"].set(fmt(s.x, s.y, s.z))
            self.tele["v"].set(fmt(s.vx, s.vy, s.vz, 2))
            self.tele["a"].set(fmt(s.ax, s.ay, s.az, 2))
            self.tele["mod"].set(f"{np.linalg.norm([s.vx, s.vy, s.vz]):.2f} m/s · "
                                 f"{np.linalg.norm([s.ax, s.ay, s.az]):.2f} m/s²")
            if self.ctl.source_kind == "simulacion":
                div, curl, F = self.ctl.field_info(np.array([s.x, s.y, s.z]))
                self.tele["F"].set(fmt(*F, 4))
                self.tele["div"].set(f"{div:+.3f} · {fmt(*curl)}")
            else:                                     # con datos reales no hay campo modelado
                self.tele["F"].set("— (solo en simulación)")
                self.tele["div"].set("— (solo en simulación)")
        if self._last_t is not None and s.t > self._last_t:
            self._fps = 0.8 * self._fps + 0.2 * (3 / (s.t - self._last_t))
        self._last_t = s.t
        rm = self.ctl.logger.rmse("r", (0, 1))
        rm_txt = "—" if np.isnan(rm) else f"{rm * 1000:.2f} mm"
        self.tele["fps"].set(f"{self._fps:4.1f} fps · {s.ms:4.1f} ms · {rm_txt}")

    def on_close(self):
        self.ctl.stop()
        self.ctl.close_source()
        self.destroy()


def run_gui(calibration_path="calibration.json", camera_index=0, resolution=None):
    ctl = AppController(calibration_path)
    ctl.camera_index = int(camera_index)
    ctl.camera_resolution = resolution
    try:                                              # carga una calibración previa
        from .calibration import Calibration
        cal = Calibration.load(calibration_path)
        if cal.H is not None:
            ctl.source_kind = "camara"
            ctl.set_real_calibration(cal)
            if cal.camera_index is not None and int(camera_index) == 0:
                ctl.camera_index = cal.camera_index
            if cal.hsv:
                ctl.tracker.set_hsv(*cal.hsv)
            ctl.status = "Calibración cargada de " + calibration_path + ". Pulsa ▶ Iniciar."
    except (FileNotFoundError, KeyError, ValueError):
        pass
    MainWindow(ctl).mainloop()
