"""Orquestación de hilos, colas y modos de operación (Entregable 3, Tabla 4).

Ajuste del Entregable 4: la captura tiene su propio hilo solo con la cámara
real (guarda únicamente el cuadro más reciente para no acumular retraso);
con archivo y simulación, la lectura y la visión comparten un hilo porque
la propia fuente marca el ritmo.
"""
import queue
import threading
import time
from collections import deque
import numpy as np

from . import config
from .calibration import Calibration
from .fields import FIELD_TYPES, ConstantField
from .kinematics import Kinematics
from .logger import DataLogger
from .pipeline import VisionPipeline, annotate_frame
from .sim_engine import SimEngine
from .sources import CameraSource, FileSource, LiveSimSource, SimSource
from .virtual_camera import VirtualCamera, FrameClock, chessboard_object_points
from .vision import ColorTracker


class LatestFrameReader:
    """Hilo de captura: lee la cámara sin pausa y conserva solo el último cuadro.

    Al empezar descarta los cuadros del ajuste automático de la cámara
    (config.CAMERA_WARMUP_S) y después fija exposición y enfoque.
    """

    def __init__(self, source, warmup_s=None):
        self.source = source
        self.warmup_s = config.CAMERA_WARMUP_S if warmup_s is None else warmup_s
        self.lock = threading.Lock()
        self.item = None
        self.new = threading.Event()
        self.ready = threading.Event()
        self.alive = True
        self.lock_msg = ""
        self.th = threading.Thread(target=self._run, daemon=True)
        self.th.start()

    def _run(self):
        if hasattr(self.source, "warmup"):
            ref = self.source.warmup(self.warmup_s)
            if config.CAMERA_LOCK_SETTINGS:
                self.lock_msg = self.source.lock_settings(ref)
        self.ready.set()
        self.fps = 0.0
        n, t0 = 0, time.monotonic()
        while self.alive:
            item = self.source.read()
            n += 1
            if time.monotonic() - t0 >= 1.0:              # fps reales, cada segundo
                self.fps = n / (time.monotonic() - t0)
                n, t0 = 0, time.monotonic()
            with self.lock:
                self.item = item
            self.new.set()
            if item[0] is None:
                break

    def peek(self):
        """Último cuadro sin esperar (None mientras la cámara se ajusta)."""
        if not self.ready.is_set():
            return None
        with self.lock:
            return self.item[0] if self.item is not None else None

    def read(self):
        self.ready.wait(timeout=self.warmup_s + 10)   # espera a que termine el ajuste
        self.new.wait(timeout=2.0)
        self.new.clear()
        with self.lock:
            return self.item if self.item is not None else (None, None, None)

    def release(self):
        self.alive = False
        self.th.join(timeout=1.0)          # espera a que termine la lectura en curso
        self.source.release()


def field_from_controls(kind, magnitude, theta_deg, center=(0.5, 0.28, 0.02)):
    """Convierte los controles de la GUI en un campo de viento.

    Para los campos no uniformes, k = magnitud / 0.25 m: así la fuerza a
    0.25 m del centro (o a 0.25 m de altura, en la cizalladura) tiene la
    magnitud elegida en el deslizador.
    """
    if kind == "Constante":
        return ConstantField.from_polar(magnitude, theta_deg)
    k = magnitude / 0.25
    cls = FIELD_TYPES[kind]
    if kind == "Cizalladura":
        return cls(k)
    return cls(k, center)


class AppController:
    def __init__(self, calibration_path="calibration.json"):
        self.calibration_path = calibration_path
        self.cal: Calibration | None = None   # la calibración de la fuente activa
        self._cal_real: Calibration | None = None    # cámara real / videos grabados
        self._cal_sim: Calibration | None = None     # cámara virtual
        self.tracker = ColorTracker()
        self.kin = Kinematics()
        self.logger = DataLogger()
        self.out_q = queue.Queue(maxsize=2)
        self.source = None
        self.source_kind = "simulacion"
        self.video_path = None                # último video abierto (para reiniciarlo)
        self.finished = False                 # la fuente actual llegó al final
        self.camera_index = 0                 # 0 = integrada; 1, 2… = cámaras USB
        self.camera_resolution = None         # None = config.CAMERA_RESOLUTION
        self.camera_backend = None            # None = config.CAMERA_BACKEND
        self.mode = "plano"
        self.thread = None
        self._gen = 0                         # identifica la corrida activa del hilo
        self.running = False
        self.paused = False
        self.trail = deque(maxlen=240)
        self.theory_trail = deque(maxlen=240)
        self.params = dict(field="Constante", magnitude=0.006, theta=0.0,
                           g=config.G_STANDARD, mass=config.BALL_MASS,
                           r0=(0.08, 0.06, 0.02), v0=(1.0, 3.0, 0.0))
        self.engine = None
        self.virtual_camera = None
        self.last_launch = None
        self.status = "Sin calibrar"

    # ------------------------------------------------------------------
    # Calibración
    # ------------------------------------------------------------------
    @property
    def calibrated(self):
        return self.cal is not None and self.cal.H is not None

    def calibrate_simulation(self, n_views=15, seed=3):
        """Calibra la cámara virtual igual que una real: tablero + marcadores."""
        self.virtual_camera = VirtualCamera()
        self.tracker.set_hsv(*config.HSV_RANGES[config.SIM_BALL_COLOR])
        imgs = [self.virtual_camera.render_chessboard(rv, tv)
                for rv, tv in random_board_poses(self.virtual_camera, n_views, seed)]
        cal = Calibration()
        rep_a = cal.calibrate_camera(imgs)
        rep_b = cal.calibrate_plane(self.virtual_camera.render_scene(None))
        self.cal = self._cal_sim = cal
        self.status = (f"Calibrado (simulación): RMS {rep_a.rms_px:.2f} px, "
                       f"plano {rep_b.rms_mm:.2f} mm, {rep_b.scale_mm_per_px:.2f} mm/px")
        return rep_a, rep_b

    def calibrate_plane_from_camera(self, frame):
        """Parte B con la cámara real; la parte A se carga de calibration.json."""
        if self.cal is None or self.cal.K is None:
            self.cal = Calibration.load(self.calibration_path)
        rep = self.cal.calibrate_plane(frame)
        self.cal.save(self.calibration_path)
        self._cal_real = self.cal
        self.status = (f"Plano calibrado: {rep.rms_mm:.2f} mm RMS "
                       f"({'aceptado' if rep.accepted else 'repetir'})")
        return rep

    def set_real_calibration(self, cal):
        """Calibración de la cámara real (del asistente o de calibration.json)."""
        self._cal_real = cal
        if self.source_kind != "simulacion":
            self.cal = cal

    def select_source(self, kind):
        """Cambia de fuente y activa la calibración que le corresponde.

        La simulación usa la cámara virtual; la cámara y los videos, la real. Si la
        real todavía no está en memoria se intenta leer de calibration.json.
        """
        self.stop()
        self.close_source()
        if self.cal is not None:                      # guarda la de la fuente anterior
            if self.source_kind == "simulacion":
                self._cal_sim = self.cal
            else:
                self._cal_real = self.cal
        self.source_kind = kind
        if kind == "simulacion":
            self.cal = self._cal_sim
        else:
            if self._cal_real is None:
                try:
                    cal = Calibration.load(self.calibration_path)
                    self._cal_real = cal if cal.H is not None else None
                    if cal.hsv:
                        self.tracker.set_hsv(*cal.hsv)
                except (FileNotFoundError, KeyError, ValueError):
                    pass
            self.cal = self._cal_real

    # ------------------------------------------------------------------
    # Fuentes
    # ------------------------------------------------------------------
    def build_engine(self):
        p = self.params
        wind = field_from_controls(p["field"], p["magnitude"], p["theta"])
        return SimEngine(wind, mass=p["mass"], g=p["g"], r0=p["r0"], v0=p["v0"])

    def update_params(self, **kw):
        """Llamado por la GUI en cada movimiento de un deslizador."""
        self.params.update(kw)
        if self.engine is not None:
            p = self.params
            self.engine.set_params(wind=field_from_controls(p["field"], p["magnitude"], p["theta"]),
                                   g=p["g"], mass=p["mass"])

    def open_source(self, kind, path=None, camera_index=None, live=True, realtime=True):
        self.close_source()
        self.source_kind = kind
        if kind == "simulacion":
            self.tracker.set_hsv(*config.HSV_RANGES[config.SIM_BALL_COLOR])
        elif self.cal is not None and self.cal.hsv is not None:
            self.tracker.set_hsv(*self.cal.hsv)          # color tomado en el asistente
        else:
            self.tracker.set_hsv(*config.HSV_RANGES[config.BALL_COLOR])
        if kind == "camara":
            if camera_index is not None:
                self.camera_index = int(camera_index)
            backend = self.camera_backend
            if backend is None and self.cal is not None:
                backend = getattr(self.cal, "camera_backend", None)
            self.source = LatestFrameReader(CameraSource(self.camera_index,
                                                         resolution=self.camera_resolution,
                                                         backend=backend))
        elif kind == "archivo":
            path = path or self.video_path
            if not path:
                raise RuntimeError("Elige un video: Archivo → Abrir video…")
            self.source = FileSource(path, realtime=realtime)
            self.video_path = path
        else:
            if self.virtual_camera is None:
                self.virtual_camera = VirtualCamera()
            self.engine = self.build_engine()
            if live:
                self.source = LiveSimSource(self.engine, self.virtual_camera)
            else:
                self.source = SimSource(self.engine, self.virtual_camera, FrameClock(),
                                        realtime=True)
        self.finished = False
        return self.source

    def close_source(self):
        if self.source is not None:
            self.source.release()
        self.source = None
        self.finished = False

    # ------------------------------------------------------------------
    # Ciclo de procesamiento
    # ------------------------------------------------------------------
    def make_pipeline(self):
        return VisionPipeline(self.cal, self.tracker, self.kin, mode=self.mode,
                              source_name=self.source_kind)

    def start(self):
        if not self.calibrated:
            raise RuntimeError("Calibra antes de iniciar")
        if self.running:
            self.paused = False
            return
        if self.source is None or self.finished:      # un video terminado se vuelve a abrir
            self.open_source(self.source_kind)
        self.pipeline = self.make_pipeline()
        self._clear_run()
        self.running = True
        self.paused = False
        self._gen += 1
        self.thread = threading.Thread(target=self._loop, args=(self._gen,), daemon=True)
        self.thread.start()

    def _clear_run(self):
        """Borra los datos de la corrida anterior (registro, trazas y cola de cuadros)."""
        self.logger.clear()
        self.trail.clear()
        self.theory_trail.clear()
        self.last_launch = None
        try:
            while True:
                self.out_q.get_nowait()
        except queue.Empty:
            pass

    def pause(self):
        self.paused = not self.paused

    def stop(self):
        self.running = False
        self._gen += 1                                 # un hilo atrasado ya no publica nada
        if self.thread is not None:
            self.thread.join(timeout=2.0)
        self.thread = None

    def reset(self, restart=True):
        """Vuelve al inicio: el video desde el primer cuadro y la simulación desde r0.

        La cámara no se cierra (evita repetir el ajuste de exposición); solo se borran
        los datos y el filtro. Si restart=True y hay calibración, arranca de nuevo.
        """
        self.stop()
        self.paused = False
        kind = self.source_kind
        if kind == "camara" and self.source is not None and not self.finished:
            pass                                       # la cámara sigue abierta
        else:
            self.close_source()
            if kind != "archivo" or self.video_path:
                self.open_source(kind)
        self._clear_run()
        if hasattr(self, "pipeline"):
            self.pipeline.reset()
        if restart and self.calibrated and self.source is not None:
            self.start()

    def _loop(self, gen=None):
        gen = self._gen if gen is None else gen
        source = self.source
        was_paused = False
        while self.running and gen == self._gen:
            if self.paused:
                was_paused = True
                time.sleep(0.05)
                continue
            if was_paused and hasattr(source, "resync"):
                source.resync()
                was_paused = False
            frame, t, truth = source.read()
            if gen != self._gen:                       # hubo stop/reinicio durante la lectura
                break
            if frame is None:
                self.running = False
                self.finished = True
                self._push(("fin", None, None))
                break
            if truth is not None and truth.get("launch") != self.last_launch:
                self.last_launch = truth.get("launch")
                self.pipeline.reset()                 # nuevo lanzamiento
                self.trail.clear()
                self.theory_trail.clear()
            s = self.pipeline.process(frame, t, truth)
            self.logger.append(s)
            if not np.isnan(s.x):
                self.trail.append((s.x, s.y, s.z))
            if truth is not None:
                self.theory_trail.append(tuple(truth["r"]))
            img = annotate_frame(frame, self.pipeline, s, list(self.trail))
            if gen != self._gen:
                break
            self._push(("cuadro", img, s))

    def _push(self, item):
        try:
            self.out_q.put_nowait(item)
        except queue.Full:                            # descarta el más viejo
            try:
                self.out_q.get_nowait()
            except queue.Empty:
                pass
            self.out_q.put_nowait(item)

    def field_info(self, r):
        """∇·F y ∇×F del campo de viento activo en la posición r."""
        if self.engine is None or self.engine.wind is None:
            return 0.0, np.zeros(3), np.zeros(3)
        w = self.engine.wind
        return w.divergence(r), w.curl(r), self.engine.field.force(r)


def random_board_poses(cam: VirtualCamera, n, seed=0, max_tries=6000, cover_corners=True):
    """Poses variadas del tablero que quedan completas dentro de la imagen.

    cover_corners=True reparte la mitad de las vistas cerca de las cuatro
    esquinas de la imagen (ajuste del Entregable 4).
    """
    import cv2
    rng = np.random.default_rng(seed)
    obj = chessboard_object_points()
    cx_b = obj[:, 0].max() / 2
    cy_b = obj[:, 1].max() / 2
    poses = []
    for _ in range(max_tries):
        if len(poses) >= n:
            break
        ang = np.radians(rng.uniform([-35, -35, -20], [35, 35, 20]))
        R = cv2.Rodrigues(ang)[0]
        dist = rng.uniform(0.35, 0.80)
        if cover_corners and len(poses) % 2 == 1:
            sx, sy = [(-1, -1), (1, -1), (1, 1), (-1, 1)][(len(poses) // 2) % 4]
            off = np.array([sx * rng.uniform(0.28, 0.42), sy * rng.uniform(0.15, 0.24)]) * dist
            dist = rng.uniform(0.35, 0.55)
            off = off / max(np.linalg.norm(off), 1e-9) * np.linalg.norm(off)
        else:
            off = rng.uniform([-0.18, -0.10], [0.18, 0.10]) * dist
        center_cam = np.array([off[0], off[1], dist])
        t = center_cam - R @ np.array([cx_b, cy_b, 0.0])
        rv = cv2.Rodrigues(R)[0].ravel()
        px = cam.chessboard_corners_true(rv, t)
        Zc = (R @ obj.T).T[:, 2] + t[2]
        m = 12 if cover_corners else 40
        if (Zc > 0.1).all() and (px[:, 0] > m).all() and (px[:, 0] < cam.W - m).all() and \
                (px[:, 1] > m).all() and (px[:, 1] < cam.H - m).all():
            poses.append((rv, t))
    return poses
