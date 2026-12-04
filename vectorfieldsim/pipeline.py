"""Procesamiento completo de un cuadro (Entregable 3, Figura 3, pasos 2 a 12)."""
import time
import numpy as np
import cv2

from . import config
from .calibration import Calibration
from .vision import ColorTracker, roi_around, ideal_diameter
from .kinematics import Kinematics
from .logger import Sample

# Colores de los vectores (Tabla 8 del Entregable 3), en BGR
COL_R = (220, 120, 30)       # azul
COL_V = (60, 170, 40)        # verde
COL_A = (40, 40, 220)        # rojo
COL_ROI = (200, 200, 200)


class VisionPipeline:
    def __init__(self, calibration: Calibration, tracker: ColorTracker | None = None,
                 kinematics: Kinematics | None = None, mode="plano", use_roi=True,
                 undistort_frame=False, source_name="", extra_px_noise=0.0, seed=0):
        self.cal = calibration
        self.tracker = tracker or ColorTracker()
        self.kin = kinematics or Kinematics()
        self.mode = mode
        self.use_roi = use_roi
        self.undistort_frame = undistort_frame
        self.source_name = source_name
        self.extra_px_noise = extra_px_noise     # solo para pruebas de sensibilidad
        self._rng = np.random.default_rng(seed)
        self.reset()

    def reset(self):
        self.kin.reset()
        self.lost = 0
        self.last_det = None
        self.last_roi = None
        self.last_state = None

    # ------------------------------------------------------------------
    def _search_window(self, t):
        """Paso 3: ventana centrada en la posición predicha por el filtro."""
        if not (self.use_roi and self.kin.initialized) or self.lost >= config.MAX_LOST_FRAMES:
            return None
        p = self.kin.predict_position(t)
        u, v = self.cal.world_to_px(p[None])[0]
        rad = self.last_det.radius_px if self.last_det else 25.0
        speed = np.linalg.norm(self.kin.x[:2, 1])
        scale = (self.cal.scale_mm_per_px or 0.8) / 1000
        disp = speed * (t - self.kin.t) / scale
        sig = self.kin.position_sigma(t)[:2].max() / scale     # incertidumbre predicha
        half = max(3 * rad, 1.5 * disp, 3 * sig)
        return roi_around(u, v, half)

    def _touches_border(self, det, margin=2):
        """True si el contorno toca el borde de la ventana (pelota recortada)."""
        x0, y0, x1, y1 = self.tracker.last_roi
        c = det.contour.reshape(-1, 2)
        return (c[:, 0].min() <= x0 + margin or c[:, 1].min() <= y0 + margin or
                c[:, 0].max() >= x1 - 1 - margin or c[:, 1].max() >= y1 - 1 - margin)

    def _measure(self, det):
        """Pasos 9 y 10: centro y diámetro -> posición en metros."""
        d_ideal = None
        if self.mode == "3d":
            d_ideal = ideal_diameter(self.cal, det)
        r = self.cal.px_to_world(det.u, det.v, d_ideal, mode=self.mode)
        return r, d_ideal

    def process(self, frame, t, truth=None):
        t0 = time.perf_counter()
        if not getattr(self, "_size_ok", False):
            self.cal.check_frame_size(frame)
            self._size_ok = True
            dark = self.tracker.p.hsv_low[2] < 50          # el rango incluye el negro
            if (dark and self.source_name != "simulacion" and not self.undistort_frame and
                    getattr(self.tracker, "exclude", None) is None):
                self.tracker.exclude = self.cal.marker_exclusion_mask(
                    (frame.shape[1], frame.shape[0]))
        if self.undistort_frame:                     # paso 2 (opcional, ver sección 6)
            frame = self.cal.undistort(frame)
        roi = self._search_window(t)
        self.last_roi = roi
        det = self.tracker.detect(frame, roi)
        if roi is not None and (det is None or self._touches_border(det)):
            det = self.tracker.detect(frame, None)   # reintento en todo el cuadro
        s = Sample(t=t, fuente=self.source_name)
        z = None
        sigma = None
        if det is not None:
            self.lost = 0
            if self.extra_px_noise > 0:
                det.u += self._rng.normal(0, self.extra_px_noise)
                det.v += self._rng.normal(0, self.extra_px_noise)
            self.last_det = det
            r_meas, d_ideal = self._measure(det)
            z = r_meas
            s.u, s.v = det.u, det.v
            s.d = d_ideal if d_ideal else 2 * det.radius_px
            s.x_med, s.y_med, s.z_med = r_meas
            s.detectada = True
            if self.mode == "3d":
                sigma = np.array([0.0015, 0.0015, 0.012])
        else:
            self.lost += 1
        out = self.kin.update(t, z, sigma)
        if out is not None:
            r, v, a = out
            if self.mode != "3d":                     # sin información de profundidad
                r[2] = getattr(self.cal, "ball_diameter", config.BALL_DIAMETER) / 2
                v[2] = a[2] = 0.0
            s.x, s.y, s.z = r
            s.vx, s.vy, s.vz = v
            s.ax, s.ay, s.az = a
            self.last_state = (r, v, a)
        if truth is not None:
            s.x_teo, s.y_teo, s.z_teo = truth["r"]
            s.vx_teo, s.vy_teo, s.vz_teo = truth["v"]
            s.ax_teo, s.ay_teo, s.az_teo = truth["a"]
        s.ms = (time.perf_counter() - t0) * 1000
        return s


def annotate_frame(frame, pipe: VisionPipeline, sample: Sample, trail=None,
                   v_scale=0.2, a_scale=0.02, show_mask=False):
    """Panel A: contorno, ventana de búsqueda, estela y flechas de v y a."""
    img = frame.copy()
    if show_mask and pipe.tracker.last_mask is not None and pipe.tracker.last_roi:
        x0, y0, x1, y1 = pipe.tracker.last_roi
        m = pipe.tracker.last_mask
        tint = img[y0:y1, x0:x1]
        tint[m > 0] = (0.5 * tint[m > 0] + 0.5 * np.array([255, 255, 255])).astype(np.uint8)
    if pipe.last_roi is not None:
        x0, y0, x1, y1 = map(int, pipe.last_roi)
        cv2.rectangle(img, (x0, y0), (x1, y1), COL_ROI, 1, cv2.LINE_AA)
    if trail is not None and len(trail) > 1:
        pts = pipe.cal.world_to_px(np.asarray(trail)).astype(np.int32)
        cv2.polylines(img, [pts.reshape(-1, 1, 2)], False, COL_R, 2, cv2.LINE_AA)
    if sample.detectada and pipe.last_det is not None:
        cv2.drawContours(img, [pipe.last_det.contour.astype(np.int32)], -1, (255, 255, 255), 1,
                         cv2.LINE_AA)
    if pipe.last_state is not None:
        r, v, a = pipe.last_state
        p0 = pipe.cal.world_to_px(r[None])[0]
        pv = pipe.cal.world_to_px((r + v * v_scale)[None])[0]
        pa = pipe.cal.world_to_px((r + a * a_scale)[None])[0]
        P = lambda q: (int(round(q[0])), int(round(q[1])))
        cv2.arrowedLine(img, P(p0), P(pv), COL_V, 3, cv2.LINE_AA, tipLength=0.15)
        cv2.arrowedLine(img, P(p0), P(pa), COL_A, 3, cv2.LINE_AA, tipLength=0.15)
        txt = (f"t={sample.t:5.2f}s  |v|={np.linalg.norm(v):4.2f} m/s  "
               f"|a|={np.linalg.norm(a):5.2f} m/s2")
        cv2.putText(img, txt, (16, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2,
                    cv2.LINE_AA)
    return img
