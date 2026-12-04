"""Asistente de calibración con ventana propia (Tkinter).

    python -m vectorfieldsim calibrar [--camara 1] [--resolucion 2560x1440]

Pestañas: 1 Cámara · 2 Lente · 3 Plano · 4 Color · 5 Guardar. La lógica está en
calib_session.py; aquí solo se dibuja la ventana y se conectan los botones.
"""
import os
import threading
import time
import tkinter as tk
from tkinter import ttk, messagebox, filedialog

import numpy as np
import cv2
from PIL import Image, ImageTk

from . import config
from . import theme as th
from .theme import S
from .calibration import Calibration
from .calib_session import CalibrationSession, MIN_VISTAS, CELDAS_OBLIGATORIAS

VIEW_W = 960                       # ancho de la imagen en la ventana
TILTS = ("frente", "izquierda", "derecha", "arriba", "abajo")
ZONAS = {0: "arriba-izq.", 2: "arriba-der.", 4: "centro", 6: "abajo-izq.", 8: "abajo-der."}


class LoopingVideo:
    """Video que vuelve a empezar al terminar (para tomar el color de una grabación)."""

    def __init__(self, path):
        self.path = path
        self.cap = cv2.VideoCapture(str(path))
        if not self.cap.isOpened():
            raise RuntimeError(f"No se pudo abrir {path}")
        self.fps = self.cap.get(cv2.CAP_PROP_FPS) or 30.0
        self.lock = threading.Lock()
        self.frame = None
        self.alive = True
        self.lock_msg = ""
        self.th = threading.Thread(target=self._run, daemon=True)
        self.th.start()

    def _run(self):
        while self.alive:
            ok, f = self.cap.read()
            if not ok:
                self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                continue
            with self.lock:
                self.frame = f
            time.sleep(1 / self.fps)

    def peek(self):
        with self.lock:
            return self.frame

    def release(self):
        self.alive = False
        self.th.join(timeout=1.0)
        self.cap.release()


def rect_moves(pos, min_m=0.012):
    """Cuánto mover M3 y M4 (dejando M1 y M2 fijos) para formar un rectángulo."""
    pos = np.asarray(pos, float)
    w = pos[1, 0]
    h = (pos[2, 1] + pos[3, 1]) / 2
    target = {2: (w, h), 3: (0.0, h)}
    parts = []
    for i, (tx, ty) in target.items():
        dx, dy = tx - pos[i, 0], ty - pos[i, 1]
        mv = []
        if abs(dx) >= min_m:
            mv.append(f"{abs(dx) * 100:.1f} cm a la {'derecha' if dx > 0 else 'izquierda'}")
        if abs(dy) >= min_m:
            mv.append(f"{abs(dy) * 100:.1f} cm hacia {'arriba' if dy > 0 else 'abajo'}")
        if mv:
            parts.append(f"M{i + 1}: " + " y ".join(mv))
    if not parts:
        return "Revisa las distancias con la cinta."
    return ("Dejando fijos M1 y M2, mueve " + "; ".join(parts) +
            " (estimado por la cámara, ±1 cm).")


def recommend_mode(cams, min_fps=25.0, ideal_w=1920):
    """Elige cámara, resolución y sistema: al menos 1280x720 y min_fps. Prefiere
    1920x1080 (buena precisión sin hacer lento el procesamiento); si no hay, la
    resolución más alta que cumpla. Devuelve (índice, ancho, alto, sistema) o None."""
    ok = [(i, w, h, fps, api) for i, modes in cams for w, h, fps, _c, api in modes
          if w >= 1280 and h >= 720 and fps >= min_fps]
    if not ok:
        return None
    ok.sort(key=lambda m: (m[1] != ideal_w, -m[1] * m[2], -m[3]))
    i, w, h, _fps, api = ok[0]
    return i, w, h, api


class CalibrationWizard:
    def __init__(self, master=None, calibration_path="calibration.json", camera_index=0,
                 resolution=None, on_close=None):
        self.path = calibration_path
        self.on_close = on_close
        self.own_root = master is None
        if master is None:
            th.enable_dpi_awareness()
            self.win = tk.Tk()
            th.apply_theme(self.win)
        else:
            self.win = tk.Toplevel(master)
            self.win.configure(background=th.BG)
            self.win.transient(master)             # siempre delante de la ventana principal
        self.win.title("VectorFieldSim 3D · Asistente de calibración")
        th.fit_geometry(self.win, 1400, 780, 1100, 640)
        cal = None
        if os.path.exists(calibration_path):
            try:
                cal = Calibration.load(calibration_path)
            except (ValueError, KeyError):
                cal = None
        self.s = CalibrationSession(cal)
        if cal is not None and cal.camera_index is not None and camera_index == 0:
            camera_index = cal.camera_index
        if cal is not None and cal.camera_resolution and resolution is None:
            resolution = cal.camera_resolution
        self._saved_backend = cal.camera_backend if cal is not None else None
        self.reader = None
        self.opening = False
        self.open_t0 = None
        self.frame = None
        self.frozen = None
        self.scale = 1.0
        self._photo = None
        self._drag = None
        self._size_samples = None
        self._build(camera_index, resolution or config.CAMERA_RESOLUTION)
        self.win.protocol("WM_DELETE_WINDOW", self.close)
        self.win.lift()
        self.win.focus_force()
        self.win.after(40, self.loop)

    # ==================================================================
    # Construcción
    # ==================================================================
    def _build(self, cam_idx, res):
        self.win.columnconfigure(0, weight=3)
        self.win.columnconfigure(1, weight=2)
        self.win.rowconfigure(0, weight=1)
        left = ttk.Frame(self.win, padding=S(8))
        left.grid(row=0, column=0, sticky="nsew")
        self.canvas = tk.Canvas(left, width=S(VIEW_W * 0.75), height=S(VIEW_W * 0.75 * 9 / 16), bg=th.VIDEO_BG,
                                highlightthickness=0)
        self.canvas.pack(fill="both", expand=True)
        self.canvas.bind("<ButtonPress-1>", self.on_press)
        self.canvas.bind("<B1-Motion>", self.on_drag)
        self.canvas.bind("<ButtonRelease-1>", self.on_release)
        self.img_item = None
        right = ttk.Frame(self.win, padding=S(8))
        right.grid(row=0, column=1, sticky="nsew")
        self.nb = ttk.Notebook(right)
        self.nb.pack(fill="both", expand=True)
        self._tab_camera(cam_idx, res)
        self._tab_lens()
        self._tab_plane()
        self._tab_color()
        self._tab_save()
        self.status = tk.StringVar(value="Elige la cámara y pulsa «Abrir cámara».")
        ttk.Label(self.win, textvariable=self.status, anchor="w", style="Status.TLabel"
                  ).grid(row=1, column=0, columnspan=2, sticky="ew")

    def _text(self, parent, text, wrap=420):
        lab = ttk.Label(parent, text=text, wraplength=S(wrap), justify="left")
        lab.pack(anchor="w", pady=(0, 8))
        return lab

    def _tab_camera(self, cam_idx, res):
        f = ttk.Frame(self.nb, padding=S(12))
        self.nb.add(f, text="1 · Cámara")
        self._text(f, "Elige la cámara y la resolución. Al abrirla, espera la cuenta regresiva "
                      f"({config.CAMERA_WARMUP_S:g} s) mientras ajusta la exposición. Calibra y "
                      "graba siempre con la misma resolución.")
        row = ttk.Frame(f)
        row.pack(anchor="w", pady=4)
        ttk.Label(row, text="N.º de cámara").pack(side="left")
        self.v_cam = tk.StringVar(value=str(cam_idx))
        ttk.Spinbox(row, from_=0, to=9, width=4, textvariable=self.v_cam).pack(side="left", padx=6)
        ttk.Label(row, text="Resolución").pack(side="left", padx=(12, 0))
        self.v_res = tk.StringVar(value=f"{res[0]}x{res[1]}")
        ttk.Combobox(row, textvariable=self.v_res, width=11,
                     values=[f"{w}x{h}" for w, h in config.RESOLUCIONES_COMUNES]).pack(side="left", padx=6)
        row1 = ttk.Frame(f)
        row1.pack(anchor="w", pady=4)
        ttk.Label(row1, text="Sistema (Windows)").pack(side="left")
        self.v_api = tk.StringVar(value={"auto": "Automático", "dshow": "DirectShow",
                                         "msmf": "Media Foundation"}.get(getattr(self, "_saved_backend", None) or config.CAMERA_BACKEND,
                                              "Automático"))
        ttk.Combobox(row1, textvariable=self.v_api, width=17, state="readonly",
                     values=["Automático", "DirectShow", "Media Foundation"]).pack(side="left", padx=6)
        row2 = ttk.Frame(f)
        row2.pack(anchor="w", pady=8)
        ttk.Button(row2, text="Abrir cámara", style="Accent.TButton", command=self.open_camera).pack(side="left")
        ttk.Button(row2, text="Buscar cámaras", command=self.scan_cameras).pack(side="left", padx=6)
        ttk.Button(row2, text="Usar un video…", command=self.open_video).pack(side="left")
        self.cam_info = tk.StringVar(value="")
        ttk.Label(f, textvariable=self.cam_info, wraplength=S(420), justify="left",
                  font=("Consolas", 9)).pack(anchor="w", pady=6)

    def _tab_lens(self):
        f = ttk.Frame(self.nb, padding=S(12))
        self.nb.add(f, text="2 · Lente")
        self._text(f, "Sostén el tablero de ajedrez en la mano (pegado en un cartón rígido). "
                      "Llévalo a las 4 esquinas y al centro de la imagen e inclínalo hacia "
                      "los lados, arriba y abajo. Con captura automática, cada vista se guarda "
                      "sola cuando el tablero está quieto y es distinta de las anteriores "
                      "(recuadro verde = vista nueva; amarillo = repetida; rojo = borrosa o "
                      "muy lejos).")
        self.v_auto = tk.BooleanVar(value=True)
        ttk.Checkbutton(f, text="Captura automática", variable=self.v_auto,
                        command=lambda: setattr(self.s, "auto_capture", self.v_auto.get())).pack(anchor="w")
        row = ttk.Frame(f)
        row.pack(anchor="w", pady=6)
        ttk.Button(row, text="Capturar vista", command=self.capture_view).pack(side="left")
        ttk.Button(row, text="Quitar la última", command=self.s.remove_last_view).pack(side="left", padx=6)
        ttk.Button(row, text="Borrar todas", command=lambda: self.s.views.clear()).pack(side="left")
        self.lens_progress = tk.StringVar(value="")
        ttk.Label(f, textvariable=self.lens_progress, justify="left",
                  font=("Consolas", 10)).pack(anchor="w", pady=6)
        self.b_lens = ttk.Button(f, text="Calcular calibración de la lente", style="Accent.TButton",
                                command=self.compute_lens)
        self.b_lens.pack(anchor="w", pady=4)
        self.lens_result = tk.StringVar(value="")
        ttk.Label(f, textvariable=self.lens_result, wraplength=S(420), justify="left").pack(anchor="w")

    def _tab_plane(self):
        f = ttk.Frame(self.nb, padding=S(12))
        self.nb.add(f, text="3 · Plano")
        self._text(f, "Mide con cinta métrica la distancia ENTRE CENTROS de los marcadores "
                      "y escríbela aquí. M1 va abajo a la izquierda, M2 abajo a la derecha, "
                      "M3 arriba a la derecha y M4 arriba a la izquierda.")
        grid = ttk.Frame(f)
        grid.pack(anchor="w", pady=4)
        self.v_pw = tk.StringVar(value=f"{self.s.cal.plane_w:.3f}")
        self.v_ph = tk.StringVar(value=f"{self.s.cal.plane_h:.3f}")
        ttk.Label(grid, text="Ancho M1 → M2 (m)").grid(row=0, column=0, sticky="w")
        ttk.Entry(grid, textvariable=self.v_pw, width=8).grid(row=0, column=1, padx=6)
        ttk.Label(grid, text="Alto M1 → M4 (m)").grid(row=1, column=0, sticky="w")
        ttk.Entry(grid, textvariable=self.v_ph, width=8).grid(row=1, column=1, padx=6)
        self.v_dist = tk.StringVar(value="")
        ttk.Label(grid, text="Distancia cámara → pared (m, opcional)").grid(row=2, column=0, sticky="w")
        ttk.Entry(grid, textvariable=self.v_dist, width=8).grid(row=2, column=1, padx=6)
        ttk.Label(f, text="Si la escribes (medida con cinta, perpendicular a la pared), se usa para "
                          "fijar la distancia focal de la lente, que el tablero chico casi no determina.",
                  wraplength=S(420), justify="left").pack(anchor="w")
        self.diag = tk.StringVar(value="")
        ttk.Label(f, textvariable=self.diag, wraplength=S(420), justify="left").pack(anchor="w", pady=4)
        for v in (self.v_pw, self.v_ph):
            v.trace_add("write", lambda *_: self._update_diag())
        self._update_diag()
        ttk.Button(f, text="Calibrar plano con la imagen actual", style="Accent.TButton",
                   command=self.calibrate_plane).pack(anchor="w", pady=8)
        self.plane_result = tk.StringVar(value="")
        ttk.Label(f, textvariable=self.plane_result, wraplength=S(420), justify="left").pack(anchor="w")
        self.b_use_meas = ttk.Button(f, text="Usar las medidas de la cámara",
                                     command=self._use_camera_measures, state="disabled")
        self.b_use_meas.pack(anchor="w", pady=6)
        self._meas = None

    def _tab_color(self):
        f = ttk.Frame(self.nb, padding=S(12))
        self.nb.add(f, text="4 · Color")
        self._text(f, "Pon el objeto frente a la cámara y haz CLIC sobre él (o arrastra un "
                      "rectángulo dentro de él). Lo que coincide con el color se marca en "
                      "violeta; debe quedar solo el objeto. Si el objeto se mueve, usa "
                      "«Congelar imagen» para elegirlo con calma.")
        row = ttk.Frame(f)
        row.pack(anchor="w")
        self.v_freeze = tk.BooleanVar(value=False)
        ttk.Checkbutton(row, text="Congelar imagen", variable=self.v_freeze,
                        command=self._toggle_freeze).pack(side="left")
        self.v_mask = tk.BooleanVar(value=False)
        ttk.Checkbutton(row, text="Ver máscara", variable=self.v_mask).pack(side="left", padx=10)
        ttk.Button(row, text="Restablecer", command=self._reset_color).pack(side="left")
        self.hsv_vars = []
        box = ttk.LabelFrame(f, text="Ajuste fino (H 0-179, S y V 0-255)", padding=6)
        box.pack(fill="x", pady=8)
        lo, hi = self.s.tracker.p.hsv_low, self.s.tracker.p.hsv_high
        labels = [("H mín.", 179, lo[0]), ("H máx.", 179, hi[0]), ("S mín.", 255, lo[1]),
                  ("S máx.", 255, hi[1]), ("V mín.", 255, lo[2]), ("V máx.", 255, hi[2])]
        for i, (lab, mx, val) in enumerate(labels):
            ttk.Label(box, text=lab, width=7).grid(row=i, column=0, sticky="w")
            v = tk.IntVar(value=int(val))
            ttk.Scale(box, from_=0, to=mx, variable=v, command=lambda _=None: self._hsv_from_sliders()
                      ).grid(row=i, column=1, sticky="ew")
            ttk.Label(box, textvariable=v, width=4).grid(row=i, column=2)
            self.hsv_vars.append(v)
        box.columnconfigure(1, weight=1)
        self.color_info = tk.StringVar(value="")
        ttk.Label(f, textvariable=self.color_info, wraplength=S(420), justify="left").pack(anchor="w")
        sz = ttk.LabelFrame(f, text="Opcional · tamaño aparente (modo 3D)", padding=6)
        sz.pack(fill="x", pady=8)
        rowd = ttk.Frame(sz)
        rowd.pack(anchor="w", pady=2)
        ttk.Label(rowd, text="Diámetro real de la pelota (cm)").pack(side="left")
        self.v_ball = tk.StringVar(value=f"{self.s.cal.ball_diameter * 100:.2f}")
        ttk.Entry(rowd, textvariable=self.v_ball, width=7).pack(side="left", padx=6)
        ttk.Label(sz, text="(si mides la circunferencia con una cinta, divídela entre 3.1416). "
                           "Después apoya la pelota en el centro del plano y pulsa:",
                  wraplength=S(400)).pack(anchor="w")
        ttk.Button(sz, text="Medir tamaño", command=self.start_size).pack(anchor="w", pady=4)
        self.size_result = tk.StringVar(value="")
        ttk.Label(sz, textvariable=self.size_result, wraplength=S(400)).pack(anchor="w")

    def _tab_save(self):
        f = ttk.Frame(self.nb, padding=S(12))
        self.nb.add(f, text="5 · Guardar")
        self._text(f, "Revisa el resumen y guarda. El programa principal y los comandos usan "
                      f"este archivo: {self.path}")
        self.summary = tk.StringVar(value="")
        ttk.Label(f, textvariable=self.summary, justify="left", wraplength=S(440),
                  font=("Consolas", 10)).pack(anchor="w", pady=6)
        row = ttk.Frame(f)
        row.pack(anchor="w", pady=8)
        ttk.Button(row, text="Guardar calibración", style="Accent.TButton", command=self.save).pack(side="left")
        ttk.Button(row, text="Cerrar", command=self.close).pack(side="left", padx=8)

    # ==================================================================
    # Cámara
    # ==================================================================
    def _parse_res(self):
        try:
            w, h = self.v_res.get().lower().replace("×", "x").split("x")
            return int(w), int(h)
        except ValueError:
            raise ValueError("Resolución con formato ANCHOxALTO, por ejemplo 2560x1440")

    def _close_reader(self):
        if self.reader is not None:
            self.reader.release()
        self.reader = None
        self.frame = None

    def open_camera(self):
        if self.opening:
            return
        try:
            idx = int(self.v_cam.get())
            res = self._parse_res()
        except ValueError as e:
            messagebox.showerror("Cámara", str(e), parent=self.win)
            return
        self._close_reader()
        self.opening = True
        self.open_t0 = time.monotonic()
        self.status.set(f"Abriendo la cámara {idx}…")

        def work():
            from .sources import CameraSource
            from .app_controller import LatestFrameReader
            try:
                api = {"DirectShow": "dshow", "Media Foundation": "msmf"}.get(self.v_api.get(), "auto")
                src = CameraSource(idx, resolution=res, backend=api)
                self.reader = LatestFrameReader(src)
                self.s.cal.camera_index = idx
                self.s.cal.camera_resolution = res
                self.s.cal.camera_backend = getattr(src, "backend", None)   # el que sí funcionó
                self.open_t0 = time.monotonic()
            except Exception as e:                        # noqa: BLE001 - se muestra al usuario
                msg = str(e)
                self.open_t0 = None
                self.win.after(0, lambda: messagebox.showerror("Cámara", msg, parent=self.win))
            finally:
                self.opening = False
        threading.Thread(target=work, daemon=True).start()

    def open_video(self):
        path = filedialog.askopenfilename(parent=self.win,
                                          filetypes=[("Video", "*.mp4 *.avi *.mov"), ("Todos", "*")])
        if not path:
            return
        self._close_reader()
        try:
            self.reader = LoopingVideo(path)
            self.open_t0 = None
            self.status.set(f"Video: {path} (se repite en bucle)")
        except RuntimeError as e:
            messagebox.showerror("Video", str(e), parent=self.win)

    def scan_cameras(self):
        self._close_reader()
        self.cam_info.set("Buscando cámaras y resoluciones… (unos segundos)")

        def work():
            from .sources import list_cameras
            cams = list_cameras()
            if not cams:
                txt = "No se encontró ninguna cámara. Cierra otros programas que la usen."
            else:
                lines = []
                for i, modes in cams:
                    lines.append(f"Cámara {i}:")
                    lines += [f"   {w}x{h}  ~{fps:.0f} fps  {api}"
                              + (f" · {codec}" if codec != "no informado" else "")
                              for w, h, fps, codec, api in modes]
                best = recommend_mode(cams)
                if best is not None:
                    i, w, h, api = best
                    lines.append(f"Recomendado: cámara {i}, {w}x{h}, sistema {api or 'Automático'} "
                                 "(ya quedó seleccionado; pulsa «Abrir cámara»).")
                else:
                    lines.append("Ninguna cámara llega a 25 fps en 1280x720 o más.")
                txt = "\n".join(lines)

            def show():
                self.cam_info.set(txt)
                if cams and best is not None:
                    self.v_cam.set(str(best[0]))
                    self.v_res.set(f"{best[1]}x{best[2]}")
                    self.v_api.set(best[3] or "Automático")
            self.win.after(0, show)
        threading.Thread(target=work, daemon=True).start()

    # ==================================================================
    # Acciones de cada paso
    # ==================================================================
    def capture_view(self):
        if self.frame is not None:
            self.s.lens_step(self.frame, capture=True)

    def compute_lens(self):
        if len(self.s.views) < 8:
            messagebox.showinfo("Lente", "Se necesitan al menos 8 vistas (recomendado: 15).",
                                parent=self.win)
            return
        if not self.s.lens_ready():
            faltan = "\n".join("• " + m for m in self.s.lens_missing())
            if not messagebox.askyesno("Lente", "Todavía falta variedad en las vistas:\n" + faltan +
                                       "\n\n¿Calcular de todos modos?", parent=self.win):
                return
        self.win.config(cursor="watch")
        self.win.update_idletasks()
        try:
            rep = self.s.compute_lens()
        except Exception as e:                            # noqa: BLE001
            messagebox.showerror("Lente", str(e), parent=self.win)
            return
        finally:
            self.win.config(cursor="")
        txt = (f"RMS {rep.rms_px:.3f} px con {rep.n_used} vistas · f = {rep.K[0, 0]:.0f} px · "
               f"centro ({rep.K[0, 2]:.0f}, {rep.K[1, 2]:.0f}) · modelo {getattr(self.s.cal, 'lens_model', '')}\n")
        if getattr(self.s, "removed_views", 0):
            txt += f"Se descartaron {self.s.removed_views} vistas con error alto.\n"
        try:
            folder = self.s.save_views(os.path.join(os.path.dirname(os.path.abspath(self.path)),
                                                    "vistas_lente"))
            err = np.array(rep.per_view_px)
            worst = np.argsort(err)[::-1][:3]
            txt += ("Peores vistas: " + ", ".join(f"n.º {i + 1} ({self.s.views[i].tilt}) "
                                                  f"{err[i]:.2f} px" for i in worst)
                    + f" · imágenes guardadas en {folder.name}\n")
        except (OSError, IndexError):
            pass
        if rep.accepted:
            txt += "ACEPTADA. Sigue con la pestaña 3 · Plano."
        else:
            txt += "NO ACEPTADA:\n" + "\n".join("• " + p for p in rep.problems)
            txt += ("\nCausas más comunes: el tablero se dobla (pégalo en cartón rígido), se movió "
                    "al capturar (imagen borrosa: agrega luz) o la cámara da muy pocos fps "
                    "(baja la resolución). Pulsa «Borrar todas» y repite.")
        self.lens_result.set(txt)

    def _update_diag(self):
        try:
            w, h = float(self.v_pw.get()), float(self.v_ph.get())
            self.diag.set(f"Comprobación: las dos diagonales (M1→M3 y M2→M4) deben medir "
                          f"{np.hypot(w, h):.3f} m. Si no son iguales, los marcadores no forman "
                          f"un rectángulo.")
        except ValueError:
            self.diag.set("Escribe las distancias en metros, por ejemplo 1.000 y 0.560")

    def calibrate_plane(self):
        if self.frame is None:
            messagebox.showinfo("Plano", "Abre la cámara primero.", parent=self.win)
            return
        focal_txt = ""
        try:
            self.s.set_plane(float(self.v_pw.get()), float(self.v_ph.get()))
            dist_txt = self.v_dist.get().strip().replace(",", ".")
            if dist_txt:
                lrep = self.s.fix_focal(self.frame, float(dist_txt), os.path.dirname(
                    os.path.abspath(self.path)))
                focal_txt = (f"Lente ajustada con la distancia de {float(dist_txt):.3f} m: "
                             f"f = {lrep.K[0, 0]:.0f} px, RMS del tablero {lrep.rms_px:.2f} px\n")
            rep = self.s.calibrate_plane(self.frame)
        except Exception as e:                            # noqa: BLE001
            messagebox.showerror("Plano", str(e), parent=self.win)
            return
        txt = focal_txt + (f"Error {rep.rms_mm:.2f} mm RMS y {rep.max_mm:.2f} mm máximo · "
                           f"{rep.scale_mm_per_px:.2f} mm por píxel\n")
        rot = rep.marker_rot_deg or {}
        if rot:
            txt += ("Giro de cada marcador (se descuenta, no afecta la medición): " +
                    ", ".join(f"M{i + 1} {a:+.1f}°" for i, a in rot.items()) + "\n")
        meas_txt, problems = self._camera_check()
        if rep.accepted and not problems:
            txt += "ACEPTADO. Sigue con la pestaña 4 · Color."
        elif rep.accepted:
            txt += "El ajuste es bueno, pero revisa lo de abajo antes de seguir."
        else:
            txt += "NO ACEPTADO (criterio: menos de 2 mm)."
            if not problems:
                txt += (" Revisa que los cuatro marcadores estén bien pegados, planos y "
                        "derechos (sin girar).")
        self.plane_result.set(txt + meas_txt)
        try:                                              # para poder revisarla después
            cv2.imwrite(os.path.join(os.path.dirname(os.path.abspath(self.path)),
                                     "calibracion_plano.jpg"), self.frame,
                        [cv2.IMWRITE_JPEG_QUALITY, 95])
        except cv2.error:
            pass

    def _camera_check(self):
        """Distancias entre marcadores medidas con la cámara (comprobación de la cinta)."""
        try:
            m = self.s.cal.measure_markers(self.frame)
        except Exception as e:                            # noqa: BLE001
            self._meas = None
            self.b_use_meas.config(state="disabled")
            return f"\n(No se pudo medir con la cámara: {e})", []
        self._meas = m
        self.b_use_meas.config(state="normal")
        w, h = self.s.cal.plane_w, self.s.cal.plane_h
        txt = (f"\n\nLa cámara mide (±1 %): ancho {m['ancho_abajo']:.3f} m abajo y "
               f"{m['ancho_arriba']:.3f} m arriba · alto {m['alto_izq']:.3f} m izq. y "
               f"{m['alto_der']:.3f} m der. · diagonales {m['diag_13']:.3f} y {m['diag_24']:.3f} m · "
               f"cámara a {m['distancia_camara']:.2f} m, plano inclinado {m['inclinacion_grados']:.0f}°.")
        problems = list(m["avisos"])
        dw, dh = m["ancho"] / w - 1, m["alto"] / h - 1
        if abs(dw) > 0.015 or abs(dh) > 0.015:
            problems.append(f"escribiste {w:.3f} × {h:.3f} m y la cámara mide {m['ancho']:.3f} × "
                            f"{m['alto']:.3f} m: vuelve a medir con la cinta entre los CENTROS")
        # la cámara estima cada distancia con ±1 %: solo se avisa de diferencias claras
        tol = lambda v: max(0.025 * v, 0.012)
        not_rect = (abs(m["ancho_abajo"] - m["ancho_arriba"]) > tol(m["ancho"]) or
                    abs(m["alto_izq"] - m["alto_der"]) > tol(m["alto"]) or
                    abs(m["diag_13"] - m["diag_24"]) > tol(max(m["diag_13"], m["diag_24"])))
        if not_rect:
            problems.append("los marcadores no forman un rectángulo. " + rect_moves(m["pos"]) +
                            " Después confirma con la cinta: arriba = abajo, izquierda = derecha "
                            "y diagonales iguales (diferencias de 2-3 mm como máximo)")
        if problems:
            txt += "\nRevisa:\n" + "\n".join("• " + p for p in problems)
        if m.get("en_el_borde"):
            names = ", ".join(f"M{i + 1}" for i in m["en_el_borde"])
            verbo = "quedan" if len(m["en_el_borde"]) > 1 else "queda"
            txt += (f"\nSugerencia (no impide aceptar): {names} {verbo} muy cerca del borde de la "
                    "imagen; si alejas un poco la cámara, la pelota no saldrá de cuadro en las orillas.")
        return txt, problems

    def _use_camera_measures(self):
        if self._meas is None:
            return
        self.v_pw.set(f"{self._meas['ancho']:.3f}")
        self.v_ph.set(f"{self._meas['alto']:.3f}")
        self.status.set("Medidas de la cámara copiadas. Compáralas con la cinta y vuelve a calibrar.")

    def _toggle_freeze(self):
        self.frozen = self.frame.copy() if (self.v_freeze.get() and self.frame is not None) else None

    def _reset_color(self):
        lo, hi = config.HSV_RANGES[config.BALL_COLOR]
        self.s.set_hsv(lo, hi)
        self._sliders_from_hsv()

    def _sliders_from_hsv(self):
        lo, hi = self.s.tracker.p.hsv_low, self.s.tracker.p.hsv_high
        for v, val in zip(self.hsv_vars, (lo[0], hi[0], lo[1], hi[1], lo[2], hi[2])):
            v.set(int(val))

    def _hsv_from_sliders(self):
        h0, h1, s0, s1, v0, v1 = (int(float(v.get())) for v in self.hsv_vars)
        self.s.set_hsv((h0, min(s0, s1), min(v0, v1)), (h1, max(s0, s1), max(v0, v1)))

    def start_size(self):
        if self.s.cal.H is None:
            messagebox.showinfo("Tamaño", "Primero calibra el plano (pestaña 3).", parent=self.win)
            return
        try:
            dcm = float(self.v_ball.get().replace(",", "."))
            if not 0.5 <= dcm <= 30:
                raise ValueError
            self.s.cal.ball_diameter = dcm / 100
        except ValueError:
            messagebox.showerror("Tamaño", "Escribe el diámetro de la pelota en cm (p. ej. 4.77).",
                                 parent=self.win)
            return
        self._size_samples = []
        self.size_result.set("Midiendo… no muevas la pelota")

    def save(self):
        try:
            dcm = float(self.v_ball.get().replace(",", "."))
            if 0.5 <= dcm <= 30:
                self.s.cal.ball_diameter = dcm / 100
        except (ValueError, AttributeError):
            pass
        if not self.s.can_save():
            if not messagebox.askyesno("Guardar", "La lente o el plano no están calibrados o no "
                                       "fueron aceptados. ¿Guardar de todos modos?", parent=self.win):
                return
        try:
            self.s.save(self.path)
        except Exception as e:                            # noqa: BLE001
            messagebox.showerror("Guardar", str(e), parent=self.win)
            return
        self.status.set(f"Calibración guardada en {self.path}")
        messagebox.showinfo("Guardar", f"Calibración guardada en {self.path}", parent=self.win)

    # ==================================================================
    # Ratón (pestaña Color)
    # ==================================================================
    def _to_frame(self, x, y):
        ox, oy = getattr(self, "_off", (0, 0))
        return (x - ox) / self.scale, (y - oy) / self.scale

    def on_press(self, e):
        if self.nb.index("current") != 3:
            return
        self._drag = (e.x, e.y)
        self.canvas.delete("sel")

    def on_drag(self, e):
        if self._drag is None:
            return
        self.canvas.delete("sel")
        self.canvas.create_rectangle(*self._drag, e.x, e.y, outline="#ff00ff", width=2, tags="sel")

    def on_release(self, e):
        if self._drag is None:
            return
        x0, y0 = self._drag
        self._drag = None
        self.canvas.delete("sel")
        frame = self.frozen if self.frozen is not None else self.frame
        if frame is None:
            return
        try:
            if abs(e.x - x0) + abs(e.y - y0) < 8:
                fx, fy = self._to_frame(e.x, e.y)
                self.s.pick_color(frame, fx, fy)
            else:
                a, b = self._to_frame(x0, y0), self._to_frame(e.x, e.y)
                self.s.pick_color(frame, 0, 0, rect=(a[0], a[1], b[0], b[1]))
        except ValueError as err:
            self.status.set(str(err))
            return
        self._sliders_from_hsv()
        st = self.s.color_stats
        msg = f"Color tomado: H {st['h']:.0f}, S {st['s']:.0f}, V {st['v']:.0f}"
        if st.get("oscuro"):
            msg += (" · objeto oscuro: se detecta por lo oscuro (brillo V ≤ "
                    f"{self.s.tracker.p.hsv_high[2]}); los marcadores se ignoran solos")
        if "aviso" in st:
            msg += " · " + st["aviso"]
        self.status.set(msg)

    # ==================================================================
    # Ciclo de actualización (~25 Hz)
    # ==================================================================
    def loop(self):
        try:
            self._tick()
        except Exception as e:                            # noqa: BLE001 - no detener la ventana
            self.status.set(f"Error: {e}")
        if self.win.winfo_exists():
            self.win.after(40, self.loop)

    def _tick(self):
        if self.reader is not None:
            f = self.reader.peek()
            if f is not None:
                self.frame = f
                msg = getattr(self.reader, "lock_msg", "")
                fps = getattr(self.reader, "fps", 0.0)
                src = getattr(self.reader, "source", None)
                codec = src.codec() if hasattr(src, "codec") else ""
                if self.open_t0 is not None:
                    self.status.set("Cámara lista" + (f" · {msg}" if msg else ""))
                    self.open_t0 = None
                if fps:
                    aviso = ("\nMUY POCOS fps: baja la resolución (1920x1080 o 1280x720) o agrega luz."
                             if fps < 20 else "")
                    self.cam_info.set(f"Imagen: {f.shape[1]} × {f.shape[0]} · {fps:.0f} fps · códec {codec}"
                                      + (f"\n{msg}" if msg else "") + aviso)
            elif self.open_t0 is not None:
                left = config.CAMERA_WARMUP_S - (time.monotonic() - self.open_t0)
                self.status.set(f"Ajustando la cámara a la luz… {max(left, 0):.0f} s")
        tab = self.nb.index("current")
        frame = self.frozen if (tab == 3 and self.frozen is not None) else self.frame
        if frame is None:
            self._update_texts(tab)
            return
        if tab == 1:
            vis, _ = self.s.lens_step(frame, frame_id=id(frame))
        elif tab == 2:
            vis, _ = self.s.plane_step(frame)
        elif tab == 3:
            vis, info = self.s.color_step(frame, self.v_mask.get())
            self._color_text(info)
            if self._size_samples is not None:
                self._size_tick(frame)
        else:
            vis = frame
        self._show(vis)
        self._update_texts(tab)

    def _size_tick(self, frame):
        smp = self.s.size_sample(frame)
        if smp is not None:
            self._size_samples.append(smp)
        if len(self._size_samples) >= 30:
            try:
                off, std = self.s.calibrate_size(self._size_samples)
                self.size_result.set(f"Corrección del diámetro: {off:+.2f} px (σ = {std:.2f} px)")
            except RuntimeError as e:
                self.size_result.set(str(e))
            self._size_samples = None

    def _color_text(self, info):
        if info.get("detectado"):
            t = (f"Detectado: {info['diametro_px']:.0f} px de diámetro, circularidad "
                 f"{info['circularidad']:.2f}.")
            if info["fondo_pct"] > 30:
                t += (f" El {info['fondo_pct']:.0f} % de lo marcado está fuera del objeto: "
                      "sube S mín. o V mín., o mejora la luz.")
        else:
            t = "Objeto no detectado."
        self.color_info.set(t)

    def _update_texts(self, tab):
        if tab == 1:
            cells, tilts = self.s.coverage()
            zonas = "  ".join(("✓ " if c in cells else "· ") + ZONAS[c] for c in sorted(CELDAS_OBLIGATORIAS))
            incl = "  ".join(("✓ " if t in tilts else "· ") + t for t in TILTS)
            falta = self.s.lens_missing()
            if self.frame is not None and not self.s.views:
                probs = self.s.loaded_lens_problems(self.frame.shape[1::-1])
                if probs:
                    self.lens_result.set("La lente guardada en calibration.json NO sirve para esta "
                                         "cámara: " + "; ".join(probs) + ". Haz este paso completo.")
            self.lens_progress.set(f"Vistas: {len(self.s.views)} / {MIN_VISTAS}\n"
                                   f"Zonas:  {zonas}\nInclinación:  {incl}\n" +
                                   ("Listo para calcular." if not falta else "Falta: " + "; ".join(falta)))
        elif tab == 4:
            self.summary.set("\n".join(self.s.summary()))

    def _show(self, bgr):
        cw = max(self.canvas.winfo_width(), 320)
        ch = max(self.canvas.winfo_height(), 180)
        h, w = bgr.shape[:2]
        self.scale = min(cw / w, ch / h)
        dw, dh = int(w * self.scale), int(h * self.scale)
        img = cv2.resize(bgr, (dw, dh), interpolation=cv2.INTER_AREA)
        self._photo = ImageTk.PhotoImage(Image.fromarray(img[:, :, ::-1]))
        self._off = ((cw - dw) // 2, (ch - dh) // 2)          # imagen centrada en el panel
        if self.img_item is None:
            self.img_item = self.canvas.create_image(*self._off, anchor="nw", image=self._photo)
        else:
            self.canvas.coords(self.img_item, *self._off)
            self.canvas.itemconfig(self.img_item, image=self._photo)

    def close(self):
        self._close_reader()
        self.win.destroy()
        if self.on_close is not None:
            self.on_close()

    def run(self):
        if self.own_root:
            self.win.mainloop()


def run_wizard(calibration_path="calibration.json", camera_index=0, resolution=None):
    CalibrationWizard(None, calibration_path, camera_index, resolution).run()
