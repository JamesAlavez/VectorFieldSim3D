"""Segmentación por color y detección de la pelota (Figura 3, pasos 3 a 9)."""
from dataclasses import dataclass
import numpy as np
import cv2

from .config import TrackerParams


@dataclass
class Detection:
    u: float               # centro (píxeles reales), momentos de la imagen
    v: float
    radius_px: float       # radio del círculo mínimo envolvente
    area_px: float
    circularity: float
    contour: np.ndarray    # contorno en coordenadas del cuadro completo


class ColorTracker:
    def __init__(self, params: TrackerParams | None = None):
        self.p = params or TrackerParams()
        k = self.p.kernel_size
        self.kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        self.last_mask = None
        self.last_roi = None
        self.exclude = None         # máscara del cuadro completo: 255 = no buscar (marcadores)

    def set_hsv(self, low, high):
        self.p.hsv_low, self.p.hsv_high = tuple(low), tuple(high)

    def _scale(self, frame_w):
        """Ajusta núcleos y áreas a la resolución (los valores base son para 1280 px)."""
        f = frame_w / 1280.0
        if getattr(self, "_f", None) != f:
            self._f = f
            k = max(3, int(round(self.p.kernel_size * f)) | 1)        # impar
            b = max(3, int(round(self.p.blur_size * f)) | 1)
            self.kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
            self._blur = b
            self._min_area = self.p.min_area * f * f
            self._max_area = self.p.max_area * f * f
        return f

    def segment(self, bgr):
        """Pasos 4 a 6: HSV, umbral y morfología (apertura y cierre)."""
        b = getattr(self, "_blur", self.p.blur_size)
        hsv = cv2.cvtColor(cv2.GaussianBlur(bgr, (b, b), 0), cv2.COLOR_BGR2HSV)
        lo, hi = np.array(self.p.hsv_low), np.array(self.p.hsv_high)
        if lo[0] <= hi[0]:
            mask = cv2.inRange(hsv, lo, hi)
        else:                       # tono que cruza 0/180 (objetos rojos)
            mask = cv2.inRange(hsv, lo, np.array([179, hi[1], hi[2]])) | \
                cv2.inRange(hsv, np.array([0, lo[1], lo[2]]), hi)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, self.kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, self.kernel)
        return mask

    def detect(self, frame, roi=None):
        """Pasos 7 a 9. `roi` = (x0, y0, x1, y1); None = cuadro completo."""
        H, W = frame.shape[:2]
        self._scale(W)
        if roi is None:
            x0, y0, x1, y1 = 0, 0, W, H
        else:
            x0, y0 = max(int(roi[0]), 0), max(int(roi[1]), 0)
            x1, y1 = min(int(roi[2]), W), min(int(roi[3]), H)
            if x1 - x0 < 8 or y1 - y0 < 8:
                x0, y0, x1, y1 = 0, 0, W, H
        self.last_roi = (x0, y0, x1, y1)
        mask = self.segment(frame[y0:y1, x0:x1])
        if self.exclude is not None and self.exclude.shape[:2] == (H, W):
            mask[self.exclude[y0:y1, x0:x1] > 0] = 0
        self.last_mask = mask
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        best = None                       # el contorno válido más grande (paso 8)
        for c in sorted(contours, key=cv2.contourArea, reverse=True):
            if cv2.contourArea(c) < self._min_area:
                break
            # La cara en sombra de la pelota queda fuera del umbral y el borde sale
            # «mordido»: la envolvente convexa recupera la forma redonda.
            hull = cv2.convexHull(c)
            area = cv2.contourArea(hull)
            if area > self._max_area:
                continue
            per = cv2.arcLength(hull, True)
            circ = 4 * np.pi * area / (per * per) if per > 0 else 0.0
            if circ >= self.p.min_circularity:
                best = (hull, area, circ)
                break
        if best is None:
            return None
        c, area, circ = best
        bx, by, bw, bh = cv2.boundingRect(c)
        if bx + x0 <= 1 or by + y0 <= 1 or bx + x0 + bw >= W - 1 or by + y0 + bh >= H - 1:
            return None                 # pelota cortada por el borde: su centro saldría corrido
        m = cv2.moments(c)
        if m["m00"] == 0:
            return None
        u = m["m10"] / m["m00"] + x0
        v = m["m01"] / m["m00"] + y0
        (_, _), rad = cv2.minEnclosingCircle(c)
        c_full = c + np.array([[[x0, y0]]])
        return Detection(float(u), float(v), float(rad), float(area), float(circ), c_full)


def ideal_diameter(cal, det):
    """Diámetro equivalente (px ideales) a partir del área del contorno corregido."""
    pts = det.contour.reshape(-1, 2).astype(np.float64)
    ideal = cal.undistort_points(pts).astype(np.float32)
    return 2 * np.sqrt(cv2.contourArea(ideal) / np.pi)


def roi_around(u, v, half):
    """Ventana de búsqueda cuadrada centrada en (u, v)."""
    return (u - half, v - half, u + half, v + half)
