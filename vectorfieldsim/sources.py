"""Fuentes de video (Entregable 3, Figura 2): cámara, archivo y simulación.

Todas devuelven (cuadro BGR, t en segundos, verdad) desde `read()`; `verdad`
solo existe en la simulación y contiene la posición exacta de la pelota.
"""
from abc import ABC, abstractmethod
import os
import time
import numpy as np
import cv2

from . import config
from .sim_engine import SimEngine
from .virtual_camera import VirtualCamera, FrameClock


class FrameSource(ABC):
    name = "fuente"

    @abstractmethod
    def read(self):
        """Devuelve (frame, t, truth) o (None, None, None) al terminar."""

    def release(self):
        pass


class CameraSource(FrameSource):
    """Cámara web UVC a 1280 × 720 y 30 fps con exposición manual."""
    name = "camara"

    def __init__(self, index=0, exposure=None, resolution=None, backend=None):
        """Abre la cámara pidiendo MJPG a la resolución dada.

        En Windows hay dos sistemas para abrir cámaras: DirectShow y Media
        Foundation. Algunas cámaras solo entregan MJPG (30 fps) con uno de ellos;
        con el otro mandan YUY2 sin comprimir y el USB las limita a 5-10 fps. Si con
        DirectShow no hay MJPG, se prueba Media Foundation y se queda el más rápido.
        backend: None (automático), "dshow" o "msmf".
        """
        w, h = resolution or config.CAMERA_RESOLUTION
        names = {"dshow": cv2.CAP_DSHOW, "msmf": cv2.CAP_MSMF}
        backend = backend or config.CAMERA_BACKEND
        if os.name != "nt":
            order = [("auto", cv2.CAP_ANY)]
        elif backend in names:
            order = [(backend, names[backend])]
        else:
            order = [("dshow", cv2.CAP_DSHOW), ("msmf", cv2.CAP_MSMF)]
        best = None                                   # (fps, nombre, cap)
        for k, (name, api) in enumerate(order):
            cap = cv2.VideoCapture(index, api)
            if not cap.isOpened():
                cap.release()
                continue
            self._configure(cap, w, h)
            if len(order) == 1:
                best = (None, name, cap)
                break
            if k == 0 and _fourcc_text(cap) == "MJPG":   # DirectShow ya dio MJPG: listo
                best = (None, name, cap)
                break
            fps = _measure_fps(cap)
            if best is None or fps > best[0] * 1.2:
                if best is not None:
                    best[2].release()
                best = (fps, name, cap)
            else:
                cap.release()
        if best is None:
            raise RuntimeError(f"No se pudo abrir la cámara {index}")
        self.measured_fps, self.backend, self.cap = best
        if exposure is not None:                    # el valor depende del controlador
            self.cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.25)
            self.cap.set(cv2.CAP_PROP_EXPOSURE, exposure)
        self.t0 = time.monotonic()

    @staticmethod
    def _configure(cap, w, h):
        # Restaura los modos automáticos: algunos controladores recuerdan un balance de
        # blancos o una exposición fijados en una sesión anterior (imagen azulada)
        cap.set(cv2.CAP_PROP_AUTO_WB, 1)
        cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.75 if os.name != "nt" else 1)
        cap.set(cv2.CAP_PROP_AUTOFOCUS, 1)
        # MJPG antes y después del tamaño: cada controlador lo acepta en un momento distinto
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, w)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, h)
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FPS, config.FPS)

    def warmup(self, seconds=None, on_frame=None):
        """Descarta los cuadros mientras la cámara ajusta exposición y enfoque.

        on_frame(frame, restante_s) permite mostrar una cuenta regresiva.
        Devuelve el brillo medio de los últimos cuadros (referencia para el bloqueo).
        """
        seconds = config.CAMERA_WARMUP_S if seconds is None else seconds
        t_end = time.monotonic() + seconds
        last = []
        while time.monotonic() < t_end:
            ok, frame = self.cap.read()
            if not ok:
                break
            last = (last + [frame.reshape(-1, 3).mean(axis=0)])[-5:]
            if on_frame is not None:
                on_frame(frame, t_end - time.monotonic())
        self.t0 = time.monotonic()                 # el tiempo empieza tras el ajuste
        return np.mean(last, axis=0) if last else None          # (B, G, R) medios

    def lock_settings(self, ref_color=None):
        """Fija exposición y enfoque en sus valores actuales.

        El balance de blancos se deja en automático: con DirectShow el valor que
        reporta la cámara no es confiable y fijarlo dejaba la imagen azulada.
        Si después de fijar cambia el brillo o el color de algún canal más de 15 %,
        se vuelve al modo automático. Devuelve un texto que describe lo que pasó.
        """
        cap = self.cap
        exp = cap.get(cv2.CAP_PROP_EXPOSURE)
        foc = cap.get(cv2.CAP_PROP_FOCUS)
        manual = 0.25 if os.name != "nt" else 0          # V4L2 usa 0.25; DirectShow, 0
        cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, manual)
        cap.set(cv2.CAP_PROP_EXPOSURE, exp)
        cap.set(cv2.CAP_PROP_AUTOFOCUS, 0)
        if foc > 0:
            cap.set(cv2.CAP_PROP_FOCUS, foc)
        vals = []
        for _ in range(8):                              # deja que se apliquen
            ok, frame = cap.read()
            if ok:
                vals.append(frame.reshape(-1, 3).mean(axis=0))
        now = np.mean(vals[-3:], axis=0) if vals else None
        if ref_color is not None and now is not None:
            ref = np.maximum(np.asarray(ref_color, float), 1.0)
            if np.abs(now - ref).max() > 0.15 * ref.max() or \
                    np.abs(now / now.sum() - ref / ref.sum()).max() > 0.03:
                self.restore_auto()
                return ("la cámara cambió el brillo o el color al fijar la exposición; "
                        "se dejó todo en automático: evita cambios de luz durante la prueba")
        return (f"exposición ({exp:g}) y enfoque fijados; el color y el brillo se mantuvieron "
                f"(el balance de blancos sigue en automático)")

    def restore_auto(self):
        """Vuelve exposición, enfoque y balance de blancos a automático."""
        self.cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.75 if os.name != "nt" else 1)
        self.cap.set(cv2.CAP_PROP_AUTOFOCUS, 1)
        self.cap.set(cv2.CAP_PROP_AUTO_WB, 1)

    def release(self):
        self.restore_auto()                             # no dejar la cámara bloqueada
        self.cap.release()

    def codec(self):
        """Códec y sistema de captura (MJPG permite 30 fps; YUY2 suele bajar a 5-10 fps)."""
        names = {"dshow": "DirectShow", "msmf": "Media Foundation", "auto": ""}
        sistema = names.get(getattr(self, "backend", "auto"), "")
        return _fourcc_text(self.cap) + (f" ({sistema})" if sistema else "")

    def info(self):
        return (int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
                int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
                self.cap.get(cv2.CAP_PROP_FPS))

    def read(self):
        ok, frame = self.cap.read()
        t = time.monotonic() - self.t0              # reloj monotónico real
        return (frame, t, None) if ok else (None, None, None)


def _fourcc_text(cap):
    v = int(cap.get(cv2.CAP_PROP_FOURCC))
    txt = "".join(chr((v >> (8 * i)) & 0xFF) for i in range(4))
    return txt if txt.isprintable() and txt.strip() else "no informado"


def _measure_fps(cap, n=12, t_max=2.0):
    """fps reales con unos cuantos cuadros (descarta el primero, que suele tardar más)."""
    cap.read()
    t0 = time.monotonic()
    k = 0
    while k < n and time.monotonic() - t0 < t_max:
        if not cap.read()[0]:
            break
        k += 1
    dt = time.monotonic() - t0
    return k / dt if dt > 0 else 0.0


def list_cameras(max_index=6, resolutions=None):
    """Prueba los índices 0..max_index-1. Devuelve, por cámara, las resoluciones que
    realmente entrega con sus fps medidos y el sistema que los logra:
    [(índice, [(ancho, alto, fps, códec, sistema), ...]), ...]."""
    resolutions = resolutions or config.RESOLUCIONES_COMUNES
    apis = [("DirectShow", cv2.CAP_DSHOW), ("Media Foundation", cv2.CAP_MSMF)] \
        if os.name == "nt" else [("", cv2.CAP_ANY)]
    found = []
    for i in range(max_index):
        modes = {}
        for api_name, api in apis:
            cap = cv2.VideoCapture(i, api)
            if not cap.isOpened():
                cap.release()
                continue
            for w, h in resolutions:
                CameraSource._configure(cap, w, h)
                ok, frame = cap.read()
                if not ok or frame is None:
                    continue
                got = (frame.shape[1], frame.shape[0])
                fps = _measure_fps(cap, n=10, t_max=1.5)
                if got not in modes or fps > modes[got][2] * 1.2:
                    modes[got] = (got[0], got[1], fps, _fourcc_text(cap), api_name)
            cap.release()
        if modes:
            found.append((i, sorted(modes.values(), reverse=True)))
    return found


def regularize_times(times, half_window=15):
    """Corrige el «temblor» de los tiempos de lectura.

    La cámara captura a ritmo casi constante, pero el programa recibe los cuadros a
    destiempo (p. ej. 32, 32, 32, 49 ms…). Ese desfase no es del movimiento y
    arruina la aceleración (la segunda derivada amplifica cualquier error de t).
    Cada intervalo se cuenta como un número entero de periodos (1 = normal,
    2 o más = cuadros perdidos) y cada tiempo se reemplaza por una recta ajustada a
    los ±half_window cuadros vecinos (≈ 1 s), que sigue los cambios lentos de fps.
    """
    t = np.asarray(times, float)
    n = len(t)
    if n < 2 * half_window + 1:
        return list(t)
    dt = np.diff(t)
    if np.any(dt <= 0):
        return list(t)
    ker = np.ones(2 * half_window + 1)
    num = np.convolve(dt, ker, mode="same")
    den = np.convolve(np.ones_like(dt), ker, mode="same")
    p_local = num / den                                  # periodo medio local
    steps = np.maximum(1, np.round(dt / p_local))
    k = np.concatenate([[0.0], np.cumsum(steps)])
    out = np.empty(n)
    for i in range(n):
        j0, j1 = max(0, i - half_window), min(n, i + half_window + 1)
        a1, a0 = np.polyfit(k[j0:j1], t[j0:j1], 1)
        out[i] = a0 + a1 * k[i]
    out = np.maximum.accumulate(out)                     # nunca hacia atrás
    return list(out)


class FileSource(FrameSource):
    """Video grabado; t se toma de la posición del archivo (ms)."""
    name = "archivo"

    def __init__(self, path, realtime=False):
        """realtime=True reproduce el video a su velocidad grabada (para la GUI);
        con False se procesa tan rápido como se pueda (comando `rastrear`)."""
        from pathlib import Path
        self.path = str(path)
        self.realtime = realtime
        self._wall0 = None
        self.cap = cv2.VideoCapture(str(path))
        if not self.cap.isOpened():
            raise RuntimeError(f"No se pudo abrir {path}")
        self.fps = self.cap.get(cv2.CAP_PROP_FPS) or config.FPS
        self.n = 0
        self.times = None                       # tiempos reales grabados por `grabar`
        tpath = Path(path).with_name(Path(path).stem + "_tiempos.csv")
        if tpath.exists():
            rows = tpath.read_text(encoding="utf-8").strip().splitlines()[1:]
            self.times = regularize_times([float(r.split(",")[1]) for r in rows])

    def read(self):
        ok, frame = self.cap.read()
        if not ok:
            return None, None, None
        if self.times is not None and self.n < len(self.times):
            t = self.times[self.n]
        else:
            t_ms = self.cap.get(cv2.CAP_PROP_POS_MSEC)
            t = t_ms / 1000 if t_ms > 0 else self.n / self.fps
        self.n += 1
        if self.realtime:
            if self._wall0 is None:
                self._wall0 = time.monotonic() - t
            delay = self._wall0 + t - time.monotonic()
            if delay > 0:
                time.sleep(min(delay, 0.5))
        return frame, t, None

    def resync(self):
        """Tras una pausa, el reloj sigue desde el cuadro actual (no corre para alcanzar)."""
        self._wall0 = None

    def release(self):
        self.cap.release()


class SimSource(FrameSource):
    """Cuadros sintéticos de la cámara virtual a partir del motor de simulación."""
    name = "simulacion"

    def __init__(self, engine: SimEngine, camera: VirtualCamera | None = None,
                 clock: FrameClock | None = None, t_max=3.0, exposure=config.EXPOSURE_S,
                 blur_samples=5, occlusions=(), realtime=False):
        self.engine = engine
        self.camera = camera or VirtualCamera()
        self.clock = clock or FrameClock()
        self.exposure = exposure
        self.blur_samples = blur_samples
        self.occlusions = list(occlusions)      # intervalos (t0, t1) sin pelota visible
        self.realtime = realtime
        engine.reset()
        traj = engine.run(t_max)                # duración real dentro del dominio
        self.t_end = traj[-1].t
        self.times = self.clock.times(self.t_end)
        self.i = 0
        self._wall0 = None

    def resync(self):
        self._wall0 = None

    def _occluded(self, t):
        return any(a <= t <= b for a, b in self.occlusions)

    def read(self):
        if self.i >= len(self.times):
            return None, None, None
        t = float(self.times[self.i])
        self.i += 1
        offs = np.linspace(-self.exposure / 2, self.exposure / 2, self.blur_samples)
        centers = [self.engine.state_at(max(t + o, 0.0)).r for o in offs]
        state = self.engine.state_at(t)
        frame = self.camera.render_scene(np.array(centers), occluded=self._occluded(t))
        if self.realtime:                       # para la GUI: respeta el reloj
            if self._wall0 is None:
                self._wall0 = time.monotonic() - t
            delay = self._wall0 + t - time.monotonic()
            if delay > 0:
                time.sleep(delay)
        truth = {"r": state.r, "v": state.v, "a": state.a,
                 "visible": not self._occluded(t)}
        return frame, t, truth


class LiveSimSource(FrameSource):
    """Simulación en vivo para la GUI: el motor avanza con el reloj real y
    toma los parámetros actuales de los deslizadores en cada cuadro. Cuando la
    pelota sale del dominio, se relanza desde r0."""
    name = "simulacion"

    def __init__(self, engine: SimEngine, camera: VirtualCamera | None = None,
                 fps=config.FPS, exposure=config.EXPOSURE_S, blur_samples=3):
        self.engine = engine
        self.camera = camera or VirtualCamera()
        self.period = 1.0 / fps
        self.exposure = exposure
        self.blur_samples = blur_samples
        self.engine.reset()
        self.t_launch = 0.0          # tiempo global del lanzamiento actual
        self.t = 0.0
        self.launches = 1
        self._next = time.monotonic()

    def read(self):
        now = time.monotonic()
        if now < self._next:
            time.sleep(self._next - now)
        self._next = max(self._next + self.period, time.monotonic())
        self.t += self.period
        local = self.t - self.t_launch
        state = self.engine.state_at(local)
        if not self.engine.running:              # salió del dominio: nuevo lanzamiento
            self.engine.reset()
            self.t_launch = self.t
            self.launches += 1
            state = self.engine.state_at(0.0)
            local = 0.0
        offs = np.linspace(-self.exposure / 2, self.exposure / 2, self.blur_samples)
        centers = [self.engine.state_at(max(local + o, 0.0)).r for o in offs]
        frame = self.camera.render_scene(np.array(centers))
        truth = {"r": state.r, "v": state.v, "a": state.a, "visible": True,
                 "launch": self.launches}
        return frame, self.t, truth
